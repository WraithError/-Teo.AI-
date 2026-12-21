"""
ai/training/checkpoint_io.py

Saving and loading Teo's transformer checkpoints.

No pickle anywhere (docs/PRINCIPLES.md #2: safety before convenience). A
checkpoint is a file people download and share, and unpickling an untrusted file
can run arbitrary code. So:
    weights     → .safetensors   (raw tensors, nothing executable)
    optimizer   → .safetensors for the tensors + JSON for the settings
    metadata    → .json

Layout (ai/training/checkpoints/transformer/):
    model_card.json            what the model is + loss history   (commit this)
    best_weights.safetensors   lowest validation loss so far       (the one inference loads)
    resume/epoch_00040/        everything needed to continue EXACTLY where training stopped:
        weights.safetensors, optimizer.safetensors, rng.safetensors, train_state.json, DONE

Why rng.safetensors: dropout draws its masks from torch's random-number generator. Weights and
optimizer state alone are not enough: without the generator's state, the resumed run drops
different units than the uninterrupted run would have, and the very next loss differs. So the
CPU generator (and every CUDA generator, when there is a GPU) is saved too. Shuffle order needs
no saved state: it is derived from (seed, epoch). Bit-identical resume holds on the same kind of
hardware; moving a checkpoint between CPU and GPU (or a different GPU count) still resumes
correctly but cannot reproduce the same masks, and load_resume reports that.

A resume folder is written to a temp name and renamed only when complete, and the
DONE marker is written last — so a power cut or a killed Kaggle session can never
leave a half-written checkpoint that looks valid.

torch and safetensors are imported inside the functions that need them, so the
pure-Python parts (flatten/unflatten, folder discovery) work and are testable anywhere.
"""

from __future__ import annotations
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "ai" / "transformer"))
sys.path.insert(0, str(ROOT / "ai" / "tokenizer"))

CHECKPOINT_ROOT = ROOT / "ai" / "training" / "checkpoints"
CHECKPOINT_DIR = CHECKPOINT_ROOT / "transformer"      # the run the engine and generate_transformer.py serve
RUN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
BEST_FILES = ("best_weights.safetensors", "model_card.json", "tokenizer_snapshot.json")
MANIFEST = "best_manifest.json"


def run_dir(name: str, root: Path = CHECKPOINT_ROOT) -> Path:  # Time: O(1)  Space: O(1)
    """One named folder per training run: checkpoints/<name>/. Names are validated so a typo can't escape the folder."""
    if not RUN_NAME_RE.fullmatch(name or ""):
        raise ValueError(f"Run name must be 1-64 characters of letters, digits, '.', '_' or '-', starting with a letter or digit. "
                         f"Got {name!r}. Example: --run-name small_rope_v2")
    return Path(root) / name


# ─────────────────────────────────────────────────────────────────────────────
# Optimizer state <-> (tensors, json)
# ─────────────────────────────────────────────────────────────────────────────

def flatten_optimizer_state(opt_state: dict) -> tuple[dict, dict]:
    """
    torch's optimizer.state_dict() is a nested dict:
        {"state": {param_index: {"exp_avg": tensor, "step": tensor, ...}}, "param_groups": [...]}
    Tensors go to a flat {"state.<index>.<key>": tensor} dict (for safetensors);
    everything else (learning rate, betas, plain numbers) goes to JSON-able meta.
    """
    arrays: dict = {}
    scalars: dict = {}
    for index, per_param in opt_state["state"].items():
        for key, value in per_param.items():
            name = f"state.{int(index)}.{key}"
            if hasattr(value, "shape"):
                arrays[name] = value
            else:
                scalars[name] = value
    return arrays, {"param_groups": opt_state["param_groups"], "scalars": scalars}


def unflatten_optimizer_state(arrays: dict, meta: dict) -> dict:
    """Exact inverse of flatten_optimizer_state."""
    state: dict[int, dict] = {}
    for name, value in list(arrays.items()) + list(meta["scalars"].items()):
        _, index, key = name.split(".", 2)
        state.setdefault(int(index), {})[key] = value
    return {"state": state, "param_groups": meta["param_groups"]}


# ─────────────────────────────────────────────────────────────────────────────
# Files
# ─────────────────────────────────────────────────────────────────────────────

def write_json_atomic(path: Path, obj: dict) -> None:
    path = Path(path)
    temp = path.with_name(f".tmp_{path.name}")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _cpu_tensors(tensors: dict) -> dict:
    return {k: v.detach().cpu().contiguous() for k, v in tensors.items()}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest(folder: Path, names: list[str], manifest_name: str) -> None:  # Time: O(S)  Space: O(F)
    """Checksums of the listed files. Written LAST, so it only ever describes files that are fully there."""
    folder = Path(folder)
    write_json_atomic(folder / manifest_name, {name: file_sha256(folder / name) for name in names})


def check_manifest(folder: Path, manifest_name: str) -> list[str]:  # Time: O(S)  Space: O(F)
    """Problems found (empty list = every file present and byte-identical to what was saved)."""
    folder = Path(folder)
    path = folder / manifest_name
    if not path.is_file():
        return [f"{manifest_name} is missing"]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"{manifest_name} is not valid JSON ({e})"]
    problems = []
    for name, expected in manifest.items():
        if not (folder / name).is_file():
            problems.append(f"{name} is missing")
        elif file_sha256(folder / name) != expected:
            problems.append(f"{name} fails its checksum (corrupted, or changed after saving)")
    return problems or ([] if manifest else [f"{manifest_name} is empty"])


def verify_best(root: Path) -> list[str]:  # Time: O(S)  Space: O(F)
    """Problems with the best-model files in `root`. A folder from before manifests existed is reported as 'legacy'."""
    root = Path(root)
    if not (root / MANIFEST).is_file():
        missing = [n for n in BEST_FILES if not (root / n).is_file()]
        return [f"legacy checkpoint without {MANIFEST} (integrity not checkable)"] + [f"{n} is missing" for n in missing]
    return check_manifest(root, MANIFEST)


def read_card(root: Path) -> dict | None:  # Time: O(S)  Space: O(S)
    path = Path(root) / "model_card.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except json.JSONDecodeError:
        return None


def save_best(root: Path, model, card: dict, tokenizer_path: Path) -> None:  # Time: O(P+S)  Space: O(P)
    """Weights first, card second: a card never points at weights that aren't there.
    The tokenizer file is copied next to the weights: token ids only mean something
    together with the exact vocabulary they were trained with. If build_bpe.py is
    run again later, this checkpoint keeps its own copy and stays loadable."""
    from safetensors.torch import save_file
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tokenizer_path, root / "tokenizer_snapshot.json")
    temp = root / ".tmp_best_weights.safetensors"
    save_file(_cpu_tensors(model.state_dict()), str(temp))
    os.replace(temp, root / "best_weights.safetensors")
    write_json_atomic(root / "model_card.json", card)
    write_manifest(root, list(BEST_FILES), MANIFEST)          # last: a crash before this line is detected on load, never mixed silently


def save_resume(root: Path, epoch: int, model, optimizer, train_state: dict, keep_last: int = 2) -> Path:  # Time: O(P+S)  Space: O(P)
    from safetensors.torch import save_file
    resume_dir = Path(root) / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)
    final = resume_dir / f"epoch_{epoch:05d}"
    temp = resume_dir / f".tmp_{final.name}"
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir()

    save_file(_cpu_tensors(model.state_dict()), str(temp / "weights.safetensors"))
    arrays, meta = flatten_optimizer_state(optimizer.state_dict())
    save_file(_cpu_tensors(arrays), str(temp / "optimizer.safetensors"))
    import torch
    rng = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        for index, state in enumerate(torch.cuda.get_rng_state_all()):
            rng[f"cuda.{index}"] = state
    save_file(_cpu_tensors(rng), str(temp / "rng.safetensors"))
    (temp / "train_state.json").write_text(
        json.dumps({**train_state, "optimizer_meta": meta}, indent=1), encoding="utf-8"
    )
    write_manifest(temp, ["weights.safetensors", "optimizer.safetensors", "rng.safetensors", "train_state.json"], "DONE")

    shutil.rmtree(final, ignore_errors=True)
    temp.rename(final)
    for old in sorted(p for p in resume_dir.glob("epoch_*") if p.is_dir())[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def check_resume_dir(path: Path) -> list[str]:  # Time: O(S)  Space: O(F)
    """Empty list = a complete, uncorrupted resume checkpoint. (A DONE file holding just 'ok' is the older format.)"""
    path = Path(path)
    done = path / "DONE"
    if not done.is_file():
        return ["DONE marker missing (the checkpoint was never finished)"]
    if done.read_text(encoding="utf-8").strip() == "ok":
        return [] if all((path / n).is_file() for n in ("weights.safetensors", "optimizer.safetensors", "train_state.json")) else ["files missing"]
    return check_manifest(path, "DONE")


def list_resumes(root: Path) -> list[tuple[int, Path, list[str]]]:  # Time: O(R*S)  Space: O(R)
    """Every resume checkpoint, newest first, with the problems found in it."""
    found = []
    for path in (Path(root) / "resume").glob("epoch_*"):
        match = re.fullmatch(r"epoch_(\d+)", path.name)
        if match and path.is_dir():
            found.append((int(match.group(1)), path, check_resume_dir(path)))
    return sorted(found, reverse=True)


def find_latest_resume(root: Path) -> Path | None:  # Time: O(R*S)  Space: O(R)
    """Newest checkpoint that is complete AND uncorrupted. A damaged newer one is skipped LOUDLY, never trusted."""
    for epoch, path, problems in list_resumes(root):
        if not problems:
            return path
        print(f"  ATTENTION: skipping damaged resume checkpoint {path.name}: {'; '.join(problems)}")
    return None


def read_resume_state(path: Path) -> dict:  # Time: O(S)  Space: O(S)
    """Just the small train_state.json (settings fingerprint, counters), WITHOUT loading any weights. The trainer
    compares this with the requested run first, so a mismatch is explained in words instead of crashing inside torch."""
    return json.loads((Path(path) / "train_state.json").read_text(encoding="utf-8"))


def load_resume(path: Path, model, optimizer) -> dict:  # Time: O(P)  Space: O(P)
    """Restore weights, optimizer and random-number generators into the given objects.
    Returns the train_state dict; its "rng_note" key is None when the generators were restored
    exactly, or a sentence explaining why the dropout masks can't match an uninterrupted run."""
    import torch
    from safetensors.torch import load_file
    path = Path(path)
    model.load_state_dict(load_file(str(path / "weights.safetensors")))   # strict: shapes must match
    state = json.loads((path / "train_state.json").read_text(encoding="utf-8"))
    meta = state.pop("optimizer_meta")
    optimizer.load_state_dict(unflatten_optimizer_state(load_file(str(path / "optimizer.safetensors")), meta))

    rng_path = path / "rng.safetensors"
    if not rng_path.is_file():
        raise FileNotFoundError(
            f"{rng_path} is missing, so this checkpoint cannot resume exactly (dropout would draw different masks). "
            f"Use --fresh to start over."
        )
    rng = load_file(str(rng_path))
    torch.set_rng_state(rng["cpu"])
    cuda_keys = sorted((k for k in rng if k.startswith("cuda.")), key=lambda k: int(k.split(".")[1]))
    now_cuda = torch.cuda.device_count() if torch.cuda.is_available() else 0
    note = None
    if len(cuda_keys) == now_cuda:
        if cuda_keys:
            torch.cuda.set_rng_state_all([rng[k] for k in cuda_keys])
    else:
        note = (f"saved with {len(cuda_keys)} GPU generator(s), now {now_cuda}: training continues correctly, "
                f"but dropout masks will not match an uninterrupted run")
    state["rng_note"] = note
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Loading a trained model for inference
# ─────────────────────────────────────────────────────────────────────────────

def load_tokenizer_for(card: dict, root: Path = CHECKPOINT_DIR):
    """Rebuild the tokenizer the model was trained with. Uses the snapshot saved next to the
    weights, and refuses to continue if its hash differs from the one in the model card."""
    data = card["data"]
    path = Path(root) / "tokenizer_snapshot.json"
    if not path.is_file():
        path = ROOT / data["tokenizer"]
    if data.get("tokenizer_sha256") and file_sha256(path) != data["tokenizer_sha256"]:
        raise ValueError(
            f"Tokenizer {path} does not match the one this model was trained with "
            f"(hash differs from model_card.json). Token ids would be wrong. "
            f"Restore the original tokenizer_snapshot.json, or retrain with --fresh."
        )
    if data["tokenizer_kind"] == "bpe":
        from bpe_tokenizer import ByteBPETokenizer
        return ByteBPETokenizer.load(str(path))
    if data["tokenizer_kind"] == "char":
        from tokenizer import CharTokenizer
        return CharTokenizer.load(str(path))
    raise ValueError(f"model_card.json: unknown tokenizer_kind {data['tokenizer_kind']!r}. Expected 'bpe' or 'char'.")


def load_trained_model(root: Path = CHECKPOINT_DIR, device: str = "cpu"):  # Time: O(P)  Space: O(P)
    """Returns (model in eval mode, model_card). Raises FileNotFoundError with the fix if nothing is trained yet."""
    import torch
    from safetensors.torch import load_file
    from teo_config import TeoGPTConfig
    from teo_gpt import TeoGPT

    root = Path(root)
    card_path, weights_path = root / "model_card.json", root / "best_weights.safetensors"
    if not (card_path.is_file() and weights_path.is_file()):
        raise FileNotFoundError(
            f"No trained transformer in {root}. Run: python ai/training/train_transformer.py"
        )
    if (root / MANIFEST).is_file():
        problems = check_manifest(root, MANIFEST)
        if problems:
            raise ValueError(f"Checkpoint {root} is damaged: {'; '.join(problems)}. "
                             f"Restore it from a backup, or promote another run: python tools/teo_runs.py list")
    card = json.loads(card_path.read_text(encoding="utf-8"))
    model = TeoGPT(TeoGPTConfig.from_dict(card["architecture"]))
    model.load_state_dict(load_file(str(weights_path)))
    model.to(torch.device(device)).eval()
    return model, card
