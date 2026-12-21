"""
ai/training/train_transformer.py

Trains Teo's transformer (TeoGPT) from scratch on datasets/train/*.jsonl.
This is Toy Teo / Dummy Teo: the same data, the same
<START> user <SEP> assistant <EOS> exchange format and the same assistant-only
loss mask as train_language_model.py (the LSTM), but a transformer, a byte-level
BPE tokenizer, PyTorch, and a GPU (Kaggle) instead of NumPy on a Core i5.

What changed compared with the LSTM trainer:
  #1  Model: ai/transformer/teo_gpt.py (pre-norm, causal, nanonet-twin).
  #2  Tokenizer: byte-level BPE by default. --tokenizer char reproduces the
      LSTM-era vocabulary so the two can be compared fairly.
  #3  Metric: bits-per-char (bpc) next to perplexity. Perplexity is per TOKEN, so
      it can't be compared across tokenizers; bpc can. The old LSTM scored
      val_loss 1.6369 per char = 2.36 bpc.
  #4  Checkpoints: safetensors + JSON, never pickle. Exact resume: weights,
      AdamW state, epoch, loss history (see checkpoint_io.py).
  #5  Never overwrites old checkpoints silently. Pass --resume to continue or
      --fresh to archive the old ones and start over.
  #6  --debug names the exact parameter whose gradient goes NaN/Inf.
  #7  Bad JSON in the dataset stops training with file:line instead of being skipped.
  #8  Plain float32. At this size mixed precision buys nothing and costs stability.

Teo upgrade (foolproof + easy to manage):
  #9  One JSON "run file" holds a whole experiment:  --config configs/teo_small_rope.json
      (command-line flags still override it; --save-config writes the resolved settings out).
  #10 Named runs: --run-name small_rope_v2 trains into checkpoints/small_rope_v2/. Compare, verify and
      promote runs with  python tools/teo_runs.py  (list / status / verify / compare / promote / doctor).
  #11 Resume checks EVERYTHING that changes the result (every setting, the dataset content, the
      tokenizer), not just the model shape, and says exactly what differs. --extend-schedule is the
      explicit way to lengthen a run on purpose.
  #12 Warnings are loud, repeated at the end, saved to warnings.txt, and --strict turns them into errors.
  #13 Validation split is by content hash: adding data never moves an old example between splits,
      and an example can never be in both (leak check).
  #14 Model switches (rope / rmsnorm / swiglu / grouped-query / sdpa) are flags or JSON values.

Usage:
    cd Teo.AI
    python ai/training/build_bpe.py                      # once, and after big dataset changes
    python ai/training/train_transformer.py --dry-run    # 3 epochs, throwaway checkpoint folder
    python ai/training/train_transformer.py              # full run (small preset, 300 epochs)
    python ai/training/train_transformer.py --preset tiny --epochs 100     # CPU-friendly
    python ai/training/train_transformer.py --preset base --epochs 400     # when the dataset has grown
    python ai/training/train_transformer.py --resume     # continue after an interruption
    python ai/training/train_transformer.py --stop-after-epoch 50   # run 50 epochs now, --resume the rest later
    python ai/training/train_transformer.py --tokenizer char               # compare with the LSTM era
    python ai/training/train_transformer.py --config configs/teo_small_rope.json --run-name rope_v1
    python tools/teo_runs.py doctor --config configs/teo_small_rope.json      # preflight check, trains nothing
"""

from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "ai" / "transformer"))
sys.path.insert(0, str(ROOT / "ai" / "tokenizer"))
sys.path.insert(0, str(ROOT / "ai" / "training"))

from teo_config import PRESETS, TeoGPTConfig                              # noqa: E402
from teo_gpt import TeoGPT                                            # noqa: E402
from bpe_tokenizer import PAD, ByteBPETokenizer                       # noqa: E402
from tokenizer import CharTokenizer                                   # noqa: E402
from checkpoint_io import (                                           # noqa: E402
    CHECKPOINT_ROOT, file_sha256, find_latest_resume, list_resumes, load_resume, read_card, read_resume_state, run_dir,
    save_best, save_resume, write_json_atomic,
)
from datasets_io import read_jsonl_dir                                # noqa: E402

DATA_ROOT  = ROOT / "datasets"
DRY_RUN_DIR = CHECKPOINT_ROOT / "transformer_dry_run"
VERSION = "0.6-teo"

# Settings that do NOT change the trained result, so they may differ between a run and its resume.
BOOKKEEPING = {"resume", "fresh", "dry_run", "debug", "stop_after_epoch", "log_every", "save_every", "patience",
               "device", "profile_timing", "strict", "config", "save_config", "run_name", "checkpoint_root",
               "data_root", "extend_schedule", "preset"}   # preset is already inside the resolved architecture


def rel(path: Path) -> str:  # Time: O(1)  Space: O(1)
    """Path relative to the project when it is inside it (nicer messages), the full path otherwise."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


# ─────────────────────────────────────────────────────────────────────────────
# Warnings: loud, repeated at the end, saved, and fatal under --strict
# ─────────────────────────────────────────────────────────────────────────────

class Warnings:
    """The old trainer printed one quiet 'Warning' line that a `grep -v Warning` in a terminal command hid.
    These are labelled ATTENTION, shown in a box at the start AND the end, and saved to warnings.txt."""

    def __init__(self, strict: bool = False) -> None:  # Time: O(1)  Space: O(1)
        self.items: list[str] = []
        self.strict = strict

    def add(self, text: str) -> None:  # Time: O(1)  Space: O(1)
        self.items.append(text)

    def show(self, title: str) -> None:  # Time: O(w)  Space: O(1)
        if not self.items:
            return
        print("!" * 60)
        print(f"  ATTENTION ({title}): {len(self.items)} thing(s) to read before you trust this run")
        for i, item in enumerate(self.items, 1):
            print(f"   {i}. {item}")
        print("!" * 60)

    def enforce(self) -> None:  # Time: O(w)  Space: O(1)
        if self.strict and self.items:
            raise SystemExit("--strict: refusing to train with warnings:\n  - " + "\n  - ".join(self.items))

    def save(self, folder: Path) -> None:  # Time: O(w)  Space: O(1)
        path = Path(folder) / "warnings.txt"
        if self.items:
            Path(folder).mkdir(parents=True, exist_ok=True)
            path.write_text("\n".join(self.items) + "\n", encoding="utf-8")
        elif path.exists():
            path.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

class Sample(NamedTuple):
    x: np.ndarray        # input ids        (T,)
    y: np.ndarray        # target ids       (T,)  = x shifted left by one
    mask: np.ndarray     # True where the loss counts: from <SEP> to <EOS> (the assistant's reply)
    n_chars: int         # characters the masked targets stand for (for bits-per-char)


def encode_rows_report(rows: list[dict], tokenizer, max_seq_len: int) -> tuple[list[Sample], int, int]:  # Time: O(N*L)  Space: O(N*L)
    """Returns (samples, skipped, truncated). `truncated` counts exchanges cut at max_seq_len: their reply
    loses its <EOS>, so the model never sees that reply finish. Never silent."""
    samples: list[Sample] = []
    skipped = truncated = 0
    for d in rows:
        ids, sep_index = tokenizer.encode_exchange(d["user"], d["assistant"])
        if len(ids) > max_seq_len + 1:
            truncated += 1
        ids = ids[: max_seq_len + 1]                       # +1: x and y are each one shorter than ids
        if sep_index >= len(ids) - 1:                      # the question alone fills the window: nothing to learn
            skipped += 1
            continue
        x = np.asarray(ids[:-1], dtype=np.int64)
        y = np.asarray(ids[1:], dtype=np.int64)
        mask = np.zeros(len(x), dtype=bool)
        mask[sep_index:] = True                            # position of <SEP> predicts the first reply token
        n_chars = len(tokenizer.decode(y[mask].tolist())) + (1 if ids[-1] == 3 else 0)   # +1 for <EOS>
        samples.append(Sample(x, y, mask, n_chars))
    return samples, skipped, truncated


def encode_rows(rows: list[dict], tokenizer, max_seq_len: int) -> tuple[list[Sample], int]:  # Time: O(N*L)  Space: O(N*L)
    samples, skipped, _ = encode_rows_report(rows, tokenizer, max_seq_len)
    return samples, skipped


def pad_batch(samples: list[Sample], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # Time: O(B*T)  Space: O(B*T)
    """Right-pad to the longest sample. Pad positions are never in the loss mask, and a causal
    model can't look ahead at them, so no attention padding mask is needed."""
    longest = max(len(s.x) for s in samples)
    x = np.full((len(samples), longest), PAD, dtype=np.int64)
    y = np.full((len(samples), longest), PAD, dtype=np.int64)
    m = np.zeros((len(samples), longest), dtype=bool)
    for i, s in enumerate(samples):
        x[i, : len(s.x)] = s.x
        y[i, : len(s.y)] = s.y
        m[i, : len(s.mask)] = s.mask
    return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(m).to(device))


def load_tokenizer(kind: str, data_root: Path = DATA_ROOT):  # Time: O(V)  Space: O(V)
    bpe_path, vocab_path = Path(data_root) / "tokenizer" / "bpe.json", Path(data_root) / "tokenizer" / "vocab.json"
    if kind == "bpe":
        if not bpe_path.exists():
            raise SystemExit(f"{rel(bpe_path)} not found. Run first: python ai/training/build_bpe.py")
        return ByteBPETokenizer.load(str(bpe_path)), bpe_path
    if not vocab_path.exists():
        raise SystemExit(f"{rel(vocab_path)} not found. Run first: python ai/training/build_vocab.py")
    return CharTokenizer.load(str(vocab_path)), vocab_path


def row_key(row: dict) -> str:  # Time: O(L)  Space: O(L)
    return hashlib.sha256((row["user"] + "\x00" + row["assistant"]).encode("utf-8")).hexdigest()


def rows_sha256(rows: list[dict]) -> str:  # Time: O(N log N)  Space: O(N)
    """Order-independent fingerprint of dataset CONTENT. Same rows -> same hash, however the files are ordered."""
    return hashlib.sha256("\n".join(sorted(row_key(r) for r in rows)).encode("utf-8")).hexdigest()


def split_rows(rows: list[dict], val_split: float) -> tuple[list[dict], list[dict]]:  # Time: O(N*L)  Space: O(N)
    """Validation = rows whose content hash falls in the lowest `val_split` fraction. Adding or removing
    other rows never moves a row between train and validation (a seeded shuffle would)."""
    train, val = [], []
    for r in rows:
        (val if int(row_key(r)[:8], 16) % 10_000 / 10_000 < val_split else train).append(r)
    return train, val


def check_no_leak(train_rows: list[dict], val_rows: list[dict]) -> int:  # Time: O(N*L)  Space: O(N)
    """Raises if any exchange is in BOTH sets (validation loss would be a lie). Returns duplicates inside train."""
    tkeys = [row_key(r) for r in train_rows]
    overlap = {row_key(r) for r in val_rows} & set(tkeys)
    if overlap:
        raise SystemExit(f"{len(overlap)} exchange(s) appear in BOTH the training and validation data, so validation loss "
                         f"would not measure generalisation. Remove the duplicates (python tools/validate_dataset.py).")
    return len(tkeys) - len(set(tkeys))


def make_batches(lengths: list[int], batch_size: int, seed: int, epoch: int, bucket: bool) -> list[list[int]]:  # Time: O(N log N)  Space: O(N)
    """Deterministic for (seed, epoch): same batches on every run and after every resume.
    bucket=True groups similar-length exchanges (less padding, same maths); bucket=False is the original order."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(lengths)).tolist()
    if not bucket:
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    block = batch_size * 16
    batches: list[list[int]] = []
    for i in range(0, len(order), block):
        chunk = sorted(order[i : i + block], key=lambda j: (lengths[j], j))
        batches += [chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size)]
    return [batches[o] for o in rng.permutation(len(batches)).tolist()]


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

def lr_at(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:  # Time: O(1)  Space: O(1)
    """Linear warmup, then cosine decay to 10% of base_lr. Transformers need the warmup:
    with a fresh random init, full-size steps in the first few updates can wreck the weights."""
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def build_optimizer(model: TeoGPT, lr: float, weight_decay: float, fused: bool = False) -> torch.optim.AdamW:  # Time: O(#tensors)  Space: O(#tensors)
    """Weight decay only on matrices. Biases and norm gains are not 'big weights' to shrink."""
    decay    = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True if fused else None)


def find_bad_gradient(model: TeoGPT) -> str | None:  # Time: O(P)  Space: O(1)
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return name
    return None


@torch.no_grad()
def evaluate(model: TeoGPT, samples: list[Sample], batch_size: int, device: torch.device) -> tuple[float, float]:  # Time: O(N*T^2*d)  Space: O(B*T*vocab)
    """Returns (mean loss per assistant token, bits per assistant character)."""
    model.eval()
    loss_sum, tokens, chars = 0.0, 0, 0
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        x, y, m = pad_batch(batch, device)
        _, loss = model(x, y, m)
        n = int(m.sum())
        loss_sum += float(loss) * n
        tokens += n
        chars += sum(s.n_chars for s in batch)
    model.train()
    return loss_sum / max(tokens, 1), loss_sum / max(chars, 1) / math.log(2)


def sync(device: torch.device) -> None:  # Time: O(1)  Space: O(1)
    if device.type == "cuda":
        torch.cuda.synchronize()


def check_args(a: argparse.Namespace) -> None:  # Time: O(1)  Space: O(1)
    def fail(flag, rule, got, example):  # Time: O(1)  Space: O(1)
        raise SystemExit(f"{flag}: {rule}. Got {got!r}. Example: {example}")
    for flag, value in (("--epochs", a.epochs), ("--batch-size", a.batch_size), ("--max-seq-len", a.max_seq_len),
                        ("--log-every", a.log_every), ("--save-every", a.save_every)):
        if value < 1:
            fail(flag, "must be >= 1", value, f"{flag} 10")
    if a.lr <= 0:
        fail("--lr", "must be > 0", a.lr, "--lr 5e-4")
    if a.grad_clip <= 0:
        fail("--grad-clip", "must be > 0 (0 would flatten every gradient to zero and stop all learning)", a.grad_clip, "--grad-clip 1.0")
    if a.warmup_steps < 0:
        fail("--warmup-steps", "must be >= 0", a.warmup_steps, "--warmup-steps 100")
    if a.weight_decay < 0:
        fail("--weight-decay", "must be >= 0", a.weight_decay, "--weight-decay 0.1")
    if a.patience < 0:
        fail("--patience", "must be >= 0 (0 = never stop early)", a.patience, "--patience 50")
    if a.stop_after_epoch < 0:
        fail("--stop-after-epoch", "must be >= 0 (0 = off)", a.stop_after_epoch, "--stop-after-epoch 50")
    if not 0.0 <= a.val_split < 1.0:
        fail("--val-split", "must be in [0, 1)", a.val_split, "--val-split 0.1")
    if a.resume and a.fresh:
        fail("--resume/--fresh", "pick one, they contradict each other", "both", "--resume")
    if a.extend_schedule and not a.resume:
        fail("--extend-schedule", "only makes sense together with --resume", "without --resume", "--resume --extend-schedule --epochs 400")
    if a.fused_adamw and not (a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())):
        fail("--fused-adamw", "needs a CUDA GPU", a.device, "--fused-adamw --device cuda")
    try:
        run_dir(a.run_name)                                               # validates the name
    except ValueError as e:
        raise SystemExit(str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Fingerprint: everything that makes this run THIS run
# ─────────────────────────────────────────────────────────────────────────────

def make_fingerprint(a: argparse.Namespace, cfg: TeoGPTConfig, tok_sha: str, train_sha: str, val_sha: str) -> dict:  # Time: O(m)  Space: O(m)
    fp = {f"arch.{k}": v for k, v in asdict(cfg).items()}
    fp.update({k: v for k, v in sorted(vars(a).items()) if k not in BOOKKEEPING and not k.startswith("arch_")
               and k not in ("n_layer", "n_head", "n_embd", "dropout", "activation", "pos_encoding", "norm", "ffn",
                             "n_kv_head", "rope_base", "attn_impl", "max_seq_len")})
    fp.update(tokenizer_sha256=tok_sha, train_data_sha256=train_sha, val_data_sha256=val_sha)
    return fp


def diff_fingerprints(saved: dict, now: dict) -> list[str]:  # Time: O(m)  Space: O(m)
    out = []
    for key in sorted(set(saved) | set(now)):
        if saved.get(key, "<absent>") != now.get(key, "<absent>"):
            out.append(f"{key}: checkpoint has {saved.get(key, '<absent>')!r}, this run asks for {now.get(key, '<absent>')!r}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def write_status(folder: Path, status: str, **extra) -> None:  # Time: O(1)  Space: O(1)
    """run_status.json: what `teo_runs.py list` reads, so you never have to open a checkpoint to know how a run is doing."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(folder) / "run_status.json", {"status": status, "updated_at": datetime.now().isoformat(timespec="seconds"), **extra})


def train(a: argparse.Namespace) -> None:  # Time: O(E*N*T^2*d)  Space: O(P+B*T*vocab)
    check_args(a)
    warnings = Warnings(strict=a.strict)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else ("cpu" if a.device == "auto" else a.device))
    data_root = Path(a.data_root)
    train_dir, val_dir = data_root / "train", data_root / "validation"

    # ── Data ──
    tokenizer, tok_path = load_tokenizer(a.tokenizer, data_root)
    tok_sha = file_sha256(tok_path)
    rows = read_jsonl_dir(train_dir, a.max_difficulty)
    if not rows:
        raise SystemExit(f"No samples in {rel(train_dir)} (max difficulty: {a.max_difficulty}). See datasets/README.md.")
    val_rows = read_jsonl_dir(val_dir, a.max_difficulty) if val_dir.exists() else []
    if val_rows:
        if a.val_split > 0:
            print(f"  Note: {rel(val_dir)} exists, so it is the validation set and --val-split {a.val_split} is not used.")
    elif a.val_split > 0:
        rows, val_rows = split_rows(rows, a.val_split)
        if not rows or not val_rows:
            raise SystemExit(f"--val-split {a.val_split} left {len(rows)} training and {len(val_rows)} validation rows. "
                             f"Add data or change --val-split.")
    elif not a.no_validation:
        raise SystemExit("There is no validation data: --val-split is 0 and datasets/validation is empty, so training loss would be "
                         "reported as validation loss and overfitting would be invisible. Use --val-split 0.1, add validation "
                         "files, or pass --no-validation if you really mean it.")
    n_dupes = check_no_leak(rows, val_rows)
    train_samples, skipped_t, trunc_t = encode_rows_report(rows, tokenizer, a.max_seq_len)
    val_samples, skipped_v, trunc_v = encode_rows_report(val_rows, tokenizer, a.max_seq_len)
    if not train_samples:
        raise SystemExit("No usable training samples after encoding. Is --max-seq-len too small?")
    train_sha, val_sha = rows_sha256(rows), rows_sha256(val_rows)
    if skipped_t + skipped_v:
        warnings.add(f"{skipped_t + skipped_v} exchange(s) skipped: the question alone fills --max-seq-len {a.max_seq_len}.")
    if trunc_t + trunc_v:
        warnings.add(f"{trunc_t + trunc_v} exchange(s) are longer than --max-seq-len {a.max_seq_len} and get CUT: the model never "
                     f"sees those replies finish (<EOS> lost). Raise --max-seq-len, or shorten them.")
    if n_dupes:
        warnings.add(f"{n_dupes} duplicate exchange(s) inside the training data (they count double).")
    if not val_samples:
        warnings.add("No validation data: 'val' numbers are TRAINING numbers, so overfitting is invisible.")

    # ── Model ──
    cfg = TeoGPTConfig.from_preset(
        a.preset, vocab_size=tokenizer.vocab_size, max_seq_len=a.max_seq_len, dropout=a.dropout,
        activation=a.activation, n_layer=a.n_layer, n_head=a.n_head, n_embd=a.n_embd, pos_encoding=a.pos_encoding,
        norm=a.norm, ffn=a.ffn, n_kv_head=a.n_kv_head, rope_base=a.rope_base, attn_impl=a.attn_impl,
    )
    model = TeoGPT(cfg).to(device)
    optimizer = build_optimizer(model, a.lr, a.weight_decay, fused=a.fused_adamw)
    steps_per_epoch = math.ceil(len(train_samples) / a.batch_size)
    total_steps = steps_per_epoch * a.epochs
    train_tokens = sum(int(s.mask.sum()) for s in train_samples)
    fingerprint = make_fingerprint(a, cfg, tok_sha, train_sha, val_sha)
    if model.num_params() > 20 * train_tokens:
        warnings.add(f"{model.num_params():,} parameters for {train_tokens:,} trained tokens = {model.num_params() / train_tokens:.0f} "
                     f"parameters per token (rule of thumb: stay under 20). Expect memorisation: val loss will turn upward. "
                     f"Try --preset tiny, more data, or rely on the best-checkpoint saving.")

    print("=" * 60)
    print("  Teo — transformer training" + ("  [DRY RUN]" if a.dry_run else ""))
    print("=" * 60)
    print(f"  Run          : {'(dry run)' if a.dry_run else a.run_name}")
    print(f"  Device       : {device}")
    print(f"  Tokenizer    : {a.tokenizer} (vocab {tokenizer.vocab_size})")
    print(f"  Samples      : {len(train_samples)} train / {len(val_samples)} validation"
          f"  (difficulty <= {a.max_difficulty})")
    print(f"  Architecture : Embedding({cfg.vocab_size}→{cfg.n_embd}) → {cfg.describe()} → Linear({cfg.n_embd}→{cfg.vocab_size})")
    print(f"  Parameters   : {model.num_params():,}")
    print(f"  Batch        : {a.batch_size}{' (length-bucketed)' if a.bucket else ''}   steps/epoch: {steps_per_epoch}   lr: {a.lr} (warmup {a.warmup_steps})")
    if a.debug:
        for name, shape, n in model.parameter_table():
            print(f"      {name:<34} {str(shape):<16} {n:>9,}")

    # ── Checkpoint folder: never overwrite silently ──
    ckpt_dir = DRY_RUN_DIR if a.dry_run else run_dir(a.run_name, Path(a.checkpoint_root))
    if a.dry_run:
        shutil.rmtree(ckpt_dir, ignore_errors=True)                       # throwaway folder, safe to clear
    previous = (ckpt_dir / "model_card.json").exists() or find_latest_resume(ckpt_dir) is not None or bool(list_resumes(ckpt_dir))
    state = {"epoch": 0, "best_val_loss": float("inf"), "epochs_since_best": 0, "loss_history": []}
    if a.resume:
        latest = find_latest_resume(ckpt_dir)
        if latest is None and previous:
            raise SystemExit(
                f"--resume: {rel(ckpt_dir)} holds a model but no usable resume checkpoint, "
                f"so exact continuation is impossible and training from scratch would overwrite it.\n"
                f"  Check it with: python tools/teo_runs.py verify {a.run_name}\n"
                f"  Or use --fresh to archive it and start over.")
        if latest is None:
            print("  --resume: nothing to resume from, starting fresh.")
        else:
            _check_resume_matches(read_resume_state(latest), cfg, a, steps_per_epoch, tok_sha, fingerprint)   # BEFORE touching any weights
            state = load_resume(latest, model, optimizer)
            rng_note = state.pop("rng_note", None)
            if rng_note:
                warnings.add(rng_note)
            card = read_card(ckpt_dir)
            if card and card.get("val_loss", float("inf")) < state["best_val_loss"]:     # crash between best-save and resume-save
                state["best_val_loss"] = card["val_loss"]
                state["epochs_since_best"] = max(0, state["epoch"] - card.get("saved_epoch", state["epoch"]))
                print(f"  Note: best checkpoint (epoch {card.get('saved_epoch')}) was newer than the resume point; keeping it.")
            print(f"  RESUMED from {latest.name}: epoch {state['epoch']}, best val {state['best_val_loss']:.4f}")
    elif previous:
        if not a.fresh:
            raise SystemExit(
                f"{rel(ckpt_dir)} already holds a trained model.\n"
                f"  --resume   continue training it\n"
                f"  --fresh    start over (the old folder is moved aside, never deleted)\n"
                f"  --run-name NAME   train into a new, separate run instead")
        archive = ckpt_dir.with_name(f"{ckpt_dir.name}_archived_{datetime.now():%Y%m%d_%H%M%S}")
        ckpt_dir.rename(archive)
        print(f"  Old checkpoints moved to {rel(archive)}")

    warnings.show("start")
    warnings.enforce()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    warnings.save(ckpt_dir)
    print("=" * 60)
    if not (ckpt_dir / "run_config.json").exists():
        write_json_atomic(ckpt_dir / "run_config.json", {"settings": {k: v for k, v in vars(a).items() if k not in ("config", "save_config")},
                                                         "architecture": asdict(cfg), "parameters": model.num_params(),
                                                         "fingerprint": fingerprint, "version": VERSION,
                                                         "created_at": datetime.now().isoformat(timespec="seconds")})

    # ── Epoch loop ──
    start_epoch = state["epoch"]
    last_epoch = start_epoch + 3 if a.dry_run else a.epochs
    last_epoch = min(last_epoch, a.epochs)
    if a.stop_after_epoch > 0:
        last_epoch = min(last_epoch, a.stop_after_epoch)      # stop early but keep the schedule of the full run
    lengths = [len(s.x) for s in train_samples]
    model.train()
    run_started = time.perf_counter()
    status_name = "finished"
    try:
        write_status(ckpt_dir, "running", epoch=start_epoch, epochs=a.epochs, best_val_loss=_num(state["best_val_loss"]))
        for epoch in range(start_epoch + 1, last_epoch + 1):
            batches = make_batches(lengths, a.batch_size, a.seed, epoch, a.bucket)       # same batches if resumed
            loss_sum, tokens, grad_norms = 0.0, 0, []
            t_fwd = t_bwd = t_opt = 0.0
            epoch_started = time.perf_counter()
            for b, idx in enumerate(batches):
                x, y, m = pad_batch([train_samples[i] for i in idx], device)
                step = (epoch - 1) * steps_per_epoch + b
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step, a.lr, a.warmup_steps, total_steps)

                if a.profile_timing:
                    sync(device)                                  # only when asked: syncing every step slows the GPU
                t0 = time.perf_counter()
                _, loss = model(x, y, m)
                if a.profile_timing:
                    sync(device)
                t1 = time.perf_counter()
                loss_value = float(loss.detach())                 # one tiny GPU->CPU copy per step: the price of failing loudly on NaN
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Loss is {loss_value} at epoch {epoch}, batch {b}. Try a lower --lr, or re-run with --debug.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if a.profile_timing:
                    sync(device)
                t2 = time.perf_counter()
                if a.debug:
                    bad = find_bad_gradient(model)
                    if bad is not None:
                        raise RuntimeError(f"Non-finite gradient in '{bad}' at epoch {epoch}, batch {b}.")
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip))
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Gradient norm is {grad_norm} at epoch {epoch}, batch {b}. Re-run with --debug to find the parameter.")
                optimizer.step()
                if a.profile_timing:
                    sync(device)
                t3 = time.perf_counter()

                n = int(m.sum())
                loss_sum += loss_value * n
                tokens += n
                grad_norms.append(grad_norm)
                t_fwd += t1 - t0; t_bwd += t2 - t1; t_opt += t3 - t2

            train_loss = loss_sum / max(tokens, 1)
            val_loss, val_bpc = evaluate(model, val_samples, a.batch_size, device) if val_samples else (train_loss, float("nan"))
            ppl = math.exp(min(val_loss, 30.0))
            state["loss_history"].append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5)})
            state["epoch"] = epoch

            improved = val_loss < state["best_val_loss"]
            if improved:
                state["best_val_loss"], state["epochs_since_best"] = val_loss, 0
                save_best(ckpt_dir, model, build_model_card(a, cfg, model, tok_path, tok_sha, epoch, train_loss, val_loss, ppl,
                                                            val_bpc, len(train_samples), len(val_samples), state["loss_history"],
                                                            fingerprint, train_sha, val_sha),
                          tok_path)
            else:
                state["epochs_since_best"] += 1

            epoch_s = time.perf_counter() - epoch_started
            with open(ckpt_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
                                    "ppl": round(ppl, 3), "bpc": _num(val_bpc), "gnorm": round(float(np.mean(grad_norms)), 3),
                                    "seconds": round(epoch_s, 2), "best": improved}) + "\n")
            write_status(ckpt_dir, "running", epoch=epoch, epochs=a.epochs, best_val_loss=_num(state["best_val_loss"]))

            if epoch % a.log_every == 0 or epoch == start_epoch + 1 or improved and epoch <= 5 or epoch == last_epoch:
                mark = "  ← best" if improved else ""
                print(f"  Epoch {epoch:>4}  train={train_loss:.4f}  val={val_loss:.4f}  ppl={ppl:.2f}  bpc={val_bpc:.3f}"
                      f"  gnorm={np.mean(grad_norms):.2f}{mark}")
                detail = f"fwd={t_fwd * 1000:.0f}ms  bwd={t_bwd * 1000:.0f}ms  opt={t_opt * 1000:.0f}ms  " if a.profile_timing else ""
                print(f"             {detail}total={epoch_s * 1000:.0f}ms/epoch")

            stop = a.patience > 0 and state["epochs_since_best"] >= a.patience
            if epoch % a.save_every == 0 or epoch == last_epoch or stop:
                save_resume(ckpt_dir, epoch, model, optimizer, _train_state(state, cfg, a, steps_per_epoch, tok_sha, fingerprint))
            if stop:
                print(f"  Early stop: no validation improvement for {a.patience} epochs.")
                status_name = "early_stopped"
                break
        else:
            if state["epoch"] < a.epochs:
                status_name = "paused"                            # --stop-after-epoch / --dry-run: continue later with --resume
    except KeyboardInterrupt:
        write_status(ckpt_dir, "interrupted", epoch=state["epoch"], epochs=a.epochs, best_val_loss=_num(state["best_val_loss"]))
        raise
    except BaseException as exc:
        write_status(ckpt_dir, "failed", epoch=state["epoch"], epochs=a.epochs, best_val_loss=_num(state["best_val_loss"]),
                     error=f"{type(exc).__name__}: {exc}"[:500], traceback=traceback.format_exc()[-1500:])
        raise
    write_status(ckpt_dir, status_name, epoch=state["epoch"], epochs=a.epochs, best_val_loss=_num(state["best_val_loss"]))

    print("=" * 60)
    print(f"  Done in {time.perf_counter() - run_started:.1f}s.  Best val loss {state['best_val_loss']:.4f}"
          f" (ppl {math.exp(min(state['best_val_loss'], 30.0)):.2f})")
    print(f"  Checkpoint: {rel(ckpt_dir)}/   status: {status_name}")
    warnings.show("end")
    if a.dry_run:
        print("  Dry run OK — the pipeline works. Now run without --dry-run.")
    else:
        print(f"  Next:  python tools/teo_runs.py verify {a.run_name}   then   python tools/teo_runs.py promote {a.run_name}")
    print("=" * 60)


def _num(x: float):  # Time: O(1)  Space: O(1)
    return None if (x is None or math.isnan(x) or math.isinf(x)) else round(float(x), 5)


def _train_state(state: dict, cfg: TeoGPTConfig, a: argparse.Namespace, steps_per_epoch: int, tok_sha: str, fingerprint: dict) -> dict:  # Time: O(m)  Space: O(m)
    return {**state, "architecture": asdict(cfg), "tokenizer_kind": a.tokenizer, "tokenizer_sha256": tok_sha,
            "steps_per_epoch": steps_per_epoch, "seed": a.seed, "fingerprint": fingerprint}


def _check_resume_matches(state: dict, cfg: TeoGPTConfig, a: argparse.Namespace, steps_per_epoch: int, tok_sha: str, fingerprint: dict) -> None:  # Time: O(m)  Space: O(m)
    """Resuming with different settings would silently train a different model. Refuse, and say exactly what differs."""
    saved = state.get("fingerprint")
    if saved is not None:
        ignore = {"epochs"} if a.extend_schedule else set()                 # lengthening a run is allowed only when asked for
        problems = diff_fingerprints({k: v for k, v in saved.items() if k not in ignore},
                                     {k: v for k, v in fingerprint.items() if k not in ignore})
        if problems:
            hint = ("\n  (To lengthen a run ON PURPOSE: --resume --extend-schedule --epochs N. The lr curve will then differ from the original.)"
                    if any(p.startswith("epochs:") for p in problems) else "")
            raise SystemExit("Cannot resume: this is not the same experiment as the checkpoint.\n  - " + "\n  - ".join(problems) +
                             "\n  Use the original settings, or --fresh / a new --run-name to start over." + hint)
        return
    # Checkpoint from before fingerprints existed: only the old, partial checks are possible.
    print("  ATTENTION: this checkpoint predates full resume checks; only architecture, tokenizer, data size and seed are compared.")
    problems = []
    if TeoGPTConfig.normalize(state["architecture"]) != asdict(cfg):
        saved_arch = TeoGPTConfig.normalize(state["architecture"])
        diff = {k: (saved_arch.get(k), v) for k, v in asdict(cfg).items() if saved_arch.get(k) != v}
        problems.append(f"architecture differs (saved vs now): {diff}")
    if state["tokenizer_kind"] != a.tokenizer:
        problems.append(f"tokenizer differs (saved {state['tokenizer_kind']!r}, now {a.tokenizer!r})")
    if state["tokenizer_sha256"] != tok_sha:
        problems.append("the tokenizer file changed since this run started (token ids would no longer match the weights)")
    if state["steps_per_epoch"] != steps_per_epoch:
        problems.append(f"data or batch size changed (saved {state['steps_per_epoch']} steps/epoch, now {steps_per_epoch})")
    if state["seed"] != a.seed:
        problems.append(f"seed differs (saved {state['seed']}, now {a.seed}), so the validation split would change")
    if problems:
        raise SystemExit("Cannot resume: " + "; ".join(problems) + ".\n  Use the same settings as the original run, or --fresh to start over.")


def build_model_card(a, cfg, model, tok_path, tok_sha, epoch, train_loss, val_loss, ppl, val_bpc,  # Time: O(h)  Space: O(h)
                     n_train, n_val, history, fingerprint=None, train_sha=None, val_sha=None) -> dict:
    return {
        "version": VERSION,
        "saved_epoch": epoch,
        "train_loss": round(train_loss, 5),
        "val_loss": round(val_loss, 5),
        "perplexity": round(ppl, 4),
        "val_bits_per_char": None if math.isnan(val_bpc) else round(val_bpc, 4),
        "architecture": {"type": "TeoGPT", **asdict(cfg)},
        "parameters": model.num_params(),
        "training": {
            "preset": a.preset, "epochs_requested": a.epochs, "batch_size": a.batch_size, "lr": a.lr,
            "warmup_steps": a.warmup_steps, "weight_decay": a.weight_decay, "grad_clip": a.grad_clip,
            "seed": a.seed, "max_difficulty": a.max_difficulty, "precision": "float32", "bucket": a.bucket,
            "run_name": a.run_name,
        },
        "data": {
            "train_samples": n_train, "val_samples": n_val,
            "tokenizer_kind": a.tokenizer, "tokenizer": rel(tok_path).replace("\\", "/"),
            "tokenizer_snapshot": "tokenizer_snapshot.json", "tokenizer_sha256": tok_sha,
            "train_data_sha256": train_sha, "val_data_sha256": val_sha,
        },
        "fingerprint": fingerprint,
        "loss_history": history,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Command line + run files
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:  # Time: O(1)  Space: O(1)
    p = argparse.ArgumentParser(description="Train Teo's transformer (Toy Teo)")
    p.add_argument("--config", default=None, help="JSON run file with any of the settings below; command-line flags override it")
    p.add_argument("--save-config", default=None, help="write the resolved settings to this JSON file (reusable with --config) and continue")
    p.add_argument("--run-name", default="transformer", help="train into checkpoints/<name>/ (default 'transformer', the one the app serves)")
    p.add_argument("--preset", choices=sorted(PRESETS), default="small", help="model size (default small, ~3.7M parameters)")
    p.add_argument("--n-layer", type=int, default=None, help="override the preset")
    p.add_argument("--n-head", type=int, default=None, help="override the preset")
    p.add_argument("--n-embd", type=int, default=None, help="override the preset")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--activation", choices=["relu", "gelu"], default="relu")
    p.add_argument("--pos-encoding", choices=["learned", "rope"], default=None, help="learned (default) or rotary positions")
    p.add_argument("--norm", choices=["layernorm", "rmsnorm"], default=None)
    p.add_argument("--ffn", choices=["mlp", "swiglu"], default=None)
    p.add_argument("--n-kv-head", type=int, default=None, help="grouped-query attention: key/value heads (must divide n_head)")
    p.add_argument("--rope-base", type=float, default=None)
    p.add_argument("--attn-impl", choices=["manual", "sdpa"], default=None, help="manual (inspectable) or sdpa (PyTorch fused, faster)")
    p.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe")
    p.add_argument("--max-seq-len", type=int, default=320, help="tokens per exchange the model can see")
    p.add_argument("--max-difficulty", choices=["easy", "medium", "hard", "expert"], default="expert",
                   help="curriculum: only train on samples up to this difficulty")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--bucket", action=argparse.BooleanOptionalAction, default=True, help="group similar-length exchanges per batch (less padding)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--fused-adamw", action="store_true", help="CUDA-only fused optimizer step (faster on GPU)")
    p.add_argument("--val-split", type=float, default=0.1)
    p.add_argument("--no-validation", action="store_true", help="allow training with no validation data at all (not recommended)")
    p.add_argument("--patience", type=int, default=50, help="stop after this many epochs without val improvement (0 = never)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=5, help="write a resume checkpoint every N epochs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda")
    p.add_argument("--data-root", default=str(DATA_ROOT), help="folder holding train/, validation/ and tokenizer/")
    p.add_argument("--checkpoint-root", default=str(CHECKPOINT_ROOT), help="folder that holds all runs")
    p.add_argument("--resume", action="store_true", help="continue from the latest resume checkpoint")
    p.add_argument("--extend-schedule", action="store_true", help="with --resume: allow a different --epochs (the lr curve changes, on purpose)")
    p.add_argument("--fresh", action="store_true", help="archive existing checkpoints and start over")
    p.add_argument("--stop-after-epoch", type=int, default=0,
                   help="stop once this epoch is done (the lr schedule still assumes --epochs); continue later with --resume")
    p.add_argument("--strict", action="store_true", help="treat every ATTENTION warning as an error")
    p.add_argument("--profile-timing", action="store_true", help="measure forward/backward/optimizer time separately (slower: syncs the GPU)")
    p.add_argument("--dry-run", action="store_true", help="3 epochs into a throwaway folder: checks the pipeline")
    p.add_argument("--debug", action="store_true", help="print the parameter table, check every gradient")
    return p


def load_run_file(path: str, parser: argparse.ArgumentParser) -> dict:  # Time: O(m)  Space: O(m)
    """A run file is a JSON object whose keys are the flag names with underscores (\"batch_size\": 16)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"--config: {path} not found. Example: --config configs/teo_small_rope.json")
    except json.JSONDecodeError as e:
        raise SystemExit(f"--config {path}: not valid JSON ({e}).")
    if not isinstance(data, dict):
        raise SystemExit(f"--config {path}: must be a JSON object like {{\"preset\": \"tiny\", \"epochs\": 100}}.")
    actions = {act.dest: act for act in parser._actions if act.dest != "help"}
    unknown = sorted(set(data) - set(actions) - {"_comment"})
    if unknown:
        raise SystemExit(f"--config {path}: unknown setting(s) {unknown}. Valid: {sorted(actions)}")
    data.pop("_comment", None)
    for key, value in data.items():
        act = actions[key]
        if value is None:
            continue                                                      # null = 'not set', keep the default
        if act.choices is not None and value not in act.choices:
            raise SystemExit(f"--config {path}: {key} must be one of {list(act.choices)}. Got {value!r}.")
        if act.type in (int, float) and value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise SystemExit(f"--config {path}: {key} must be a number. Got {value!r}.")
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:  # Time: O(m)  Space: O(m)
    parser = build_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        parser.set_defaults(**load_run_file(pre.config, parser))
    a = parser.parse_args(argv)
    if a.save_config:
        saved = {k: v for k, v in vars(a).items() if k not in ("config", "save_config", "resume", "fresh", "dry_run", "debug", "stop_after_epoch", "extend_schedule") and v is not None}
        Path(a.save_config).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save_config).write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  Settings saved to {a.save_config}  (reuse with --config {a.save_config})")
    return a


if __name__ == "__main__":
    train(parse_args())
