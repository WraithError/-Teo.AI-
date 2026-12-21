"""
tools/teo_runs.py — manage Teo's training runs. Nothing here trains anything.

    python tools/teo_runs.py doctor  --config configs/teo_small_rope.json   preflight: is this run safe to start?
    python tools/teo_runs.py list                                           every run: status, best loss, size
    python tools/teo_runs.py status  small_rope_v2                          one run in detail
    python tools/teo_runs.py verify  small_rope_v2                          checksum every checkpoint file
    python tools/teo_runs.py compare small_v1 small_rope_v2                 what differs, and who is better (if comparable)
    python tools/teo_runs.py promote small_rope_v2                          make it the model the app serves
    python tools/teo_runs.py clean-tmp                                      delete half-written temp files

Workflow:  train into named runs (--run-name), compare them, promote the winner. The run called
"transformer" is the SERVING slot (what the app and generate_transformer.py load): don't train in it.
"""

from __future__ import annotations
import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ("transformer", "tokenizer", "training"):
    sys.path.insert(0, str(ROOT / "ai" / sub))

from checkpoint_io import (BEST_FILES, CHECKPOINT_ROOT, MANIFEST, check_manifest, list_resumes, read_card,  # noqa: E402
                           run_dir, verify_best, write_json_atomic, write_manifest)

SERVING = "transformer"


# ─────────────────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────────────────

def _json(path: Path) -> dict | None:  # Time: O(S)  Space: O(S)
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else None
    except json.JSONDecodeError:
        return None


def _all_runs(root: Path) -> list[Path]:  # Time: O(F)  Space: O(F)
    if not Path(root).is_dir():
        return []
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and ((p / "run_status.json").exists() or (p / "model_card.json").exists()
                                                                      or (p / "resume").exists()))


def _arch_tag(arch: dict | None) -> str:  # Time: O(1)  Space: O(1)
    if not arch:
        return "?"
    parts = [f"L{arch.get('n_layer')}d{arch.get('n_embd')}h{arch.get('n_head')}"]
    extras = [arch[k] for k in ("pos_encoding", "norm", "ffn") if arch.get(k) not in (None, "learned", "layernorm", "mlp")]
    if arch.get("n_kv_head"):
        extras.append(f"kv{arch['n_kv_head']}")
    return parts[0] + ("+" + "/".join(extras) if extras else "")


def _fmt(x, spec: str = ".4f") -> str:  # Time: O(1)  Space: O(1)
    return "-" if x is None else format(x, spec)


def _need_run(name: str, root: Path) -> Path:  # Time: O(1)  Space: O(1)
    folder = run_dir(name, root)
    if not folder.is_dir():
        known = ", ".join(p.name for p in _all_runs(root)) or "(none yet)"
        raise SystemExit(f"No run named {name!r} in {root}. Existing runs: {known}")
    return folder


# ─────────────────────────────────────────────────────────────────────────────
# commands
# ─────────────────────────────────────────────────────────────────────────────

def cmd_list(a: argparse.Namespace) -> int:  # Time: O(R*S)  Space: O(R)
    runs = _all_runs(a.checkpoint_root)
    if not runs:
        print(f"No runs in {a.checkpoint_root}. Train one: python ai/training/train_transformer.py --run-name my_first_run")
        return 0
    print(f"{'RUN':<28}{'STATUS':<13}{'EPOCH':<11}{'BEST VAL':<10}{'PPL':<9}{'PARAMS':<11}ARCHITECTURE")
    for p in runs:
        st, card, cfg = _json(p / "run_status.json") or {}, read_card(p) or {}, _json(p / "run_config.json") or {}
        arch = card.get("architecture") or cfg.get("architecture")
        epoch = f"{st.get('epoch', card.get('saved_epoch', '?'))}/{st.get('epochs', '?')}"
        tag = "  <- served by the app" if p.name == SERVING else ("  (archived)" if "_archived_" in p.name else "")
        print(f"{p.name:<28}{st.get('status', 'legacy'):<13}{epoch:<11}{_fmt(card.get('val_loss')):<10}{_fmt(card.get('perplexity'), '.1f'):<9}"
              f"{(format(card['parameters'], ',') if card.get('parameters') else '-'):<11}{_arch_tag(arch)}{tag}")
    return 0


def cmd_status(a: argparse.Namespace) -> int:  # Time: O(S)  Space: O(S)
    p = _need_run(a.run, a.checkpoint_root)
    st, card, cfg = _json(p / "run_status.json") or {}, read_card(p) or {}, _json(p / "run_config.json") or {}
    print(f"Run {p.name}   [{st.get('status', 'legacy (no run_status.json)')}]   updated {st.get('updated_at', '?')}")
    if st.get("error"):
        print(f"  FAILED: {st['error']}")
    print(f"  Epoch {st.get('epoch', '?')} of {st.get('epochs', '?')}   best val loss {_fmt(card.get('val_loss'))} (epoch {card.get('saved_epoch', '?')}, "
          f"ppl {_fmt(card.get('perplexity'), '.2f')}, bpc {_fmt(card.get('val_bits_per_char'), '.3f')})")
    print(f"  Architecture: {_arch_tag(card.get('architecture') or cfg.get('architecture'))}   parameters: {card.get('parameters', '?')}")
    settings = cfg.get("settings", {})
    keys = ("lr", "batch_size", "epochs", "warmup_steps", "weight_decay", "dropout", "seed", "tokenizer", "bucket", "attn_impl")
    print("  Settings: " + ", ".join(f"{k}={settings[k]}" for k in keys if k in settings))
    log = Path(p / "train_log.jsonl")
    if log.is_file():
        print("  Last epochs:")
        for line in log.read_text(encoding="utf-8").strip().splitlines()[-5:]:
            e = json.loads(line)
            print(f"    epoch {e['epoch']:>4}  train {e['train_loss']:.4f}  val {e['val_loss']:.4f}  ppl {e['ppl']}  {e['seconds']}s{'  <- best' if e.get('best') else ''}")
    warns = p / "warnings.txt"
    if warns.is_file():
        print("  ATTENTION (warnings.txt):")
        for line in warns.read_text(encoding="utf-8").strip().splitlines():
            print(f"    - {line}")
    res = list_resumes(p)
    print(f"  Resume checkpoints: " + (", ".join(f"{r[1].name}{' (DAMAGED)' if r[2] else ''}" for r in res) if res else "none"))
    return 0


def cmd_verify(a: argparse.Namespace) -> int:  # Time: O(S)  Space: O(F)
    p = _need_run(a.run, a.checkpoint_root)
    bad = 0
    best = verify_best(p)
    if not (p / "best_weights.safetensors").exists() and not (p / "model_card.json").exists():
        print("  best model : none yet (nothing saved)")
    elif not best:
        print("  best model : OK (all files match their checksums)")
    elif best[0].startswith("legacy"):
        print(f"  best model : LEGACY — {'; '.join(best)}")
    else:
        bad += 1
        print(f"  best model : DAMAGED — {'; '.join(best)}")
    for epoch, path, problems in list_resumes(p):
        if problems:
            bad += 1
            print(f"  {path.name}: DAMAGED — {'; '.join(problems)}")
        else:
            print(f"  {path.name}: OK")
    print("VERIFIED: everything checks out." if not bad else f"PROBLEMS: {bad} damaged item(s). Do not resume from or promote damaged files.")
    return 1 if bad else 0


def cmd_compare(a: argparse.Namespace) -> int:  # Time: O(S)  Space: O(S)
    pa, pb = _need_run(a.run_a, a.checkpoint_root), _need_run(a.run_b, a.checkpoint_root)
    ca, cb = _json(pa / "run_config.json") or {}, _json(pb / "run_config.json") or {}
    flat = lambda c: {**{f"arch.{k}": v for k, v in (c.get("architecture") or {}).items()}, **(c.get("settings") or {})}  # noqa: E731
    fa, fb = flat(ca), flat(cb)
    skip = {"run_name", "resume", "fresh", "stop_after_epoch", "checkpoint_root", "data_root", "log_every", "save_every", "dry_run", "debug"}
    diffs = [(k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k) and k not in skip]
    print(f"{'SETTING':<26}{a.run_a:<26}{a.run_b:<26}")
    for k, x, y in diffs:
        print(f"{k:<26}{str(x):<26}{str(y):<26}")
    if not diffs:
        print("(identical settings)")
    mca, mcb = read_card(pa) or {}, read_card(pb) or {}
    print()
    for label, key, spec in (("best val loss", "val_loss", ".4f"), ("perplexity", "perplexity", ".2f"), ("bits/char", "val_bits_per_char", ".3f"),
                             ("saved at epoch", "saved_epoch", "d"), ("parameters", "parameters", ",")):
        print(f"{label:<26}{_fmt(mca.get(key), spec):<26}{_fmt(mcb.get(key), spec):<26}")
    da, db = (mca.get("data") or {}), (mcb.get("data") or {})
    same_val = da.get("val_data_sha256") and da.get("val_data_sha256") == db.get("val_data_sha256")
    same_tok = da.get("tokenizer_sha256") == db.get("tokenizer_sha256")
    print()
    if mca.get("val_loss") is None or mcb.get("val_loss") is None:
        print("Verdict: one run has no best model yet.")
    elif same_val and same_tok:
        w = a.run_a if mca["val_loss"] < mcb["val_loss"] else a.run_b
        print(f"Verdict: same validation data and tokenizer, so the losses are directly comparable. Lower is better: {w} wins.")
    elif same_val:
        w = a.run_a if (mca.get('val_bits_per_char') or 9e9) < (mcb.get('val_bits_per_char') or 9e9) else a.run_b
        print(f"Verdict: DIFFERENT tokenizers, so loss/perplexity are NOT comparable. Bits per character is: {w} wins on that.")
    else:
        print("Verdict: NOT comparable. The runs were validated on different data, so a lower number proves nothing.")
    return 0


def cmd_promote(a: argparse.Namespace) -> int:  # Time: O(S)  Space: O(S)
    src, dst = _need_run(a.run, a.checkpoint_root), run_dir(a.to, a.checkpoint_root)
    problems = verify_best(src)
    if problems and not (a.allow_legacy and problems[0].startswith("legacy") and len(problems) == 1):
        raise SystemExit(f"Refusing to promote {a.run}: {'; '.join(problems)}.\n  Run: python tools/teo_runs.py verify {a.run}")
    if src.resolve() == dst.resolve():
        raise SystemExit(f"{a.run} is already the serving slot.")
    card = read_card(src) or {}
    print(f"Promote {a.run} -> {a.to}: val loss {_fmt(card.get('val_loss'))}, {_arch_tag(card.get('architecture'))}, epoch {card.get('saved_epoch')}")
    if dst.is_dir() and (dst / "resume").exists() and not a.force:
        raise SystemExit(f"{a.to}/ contains a training run (resume checkpoints). Promoting into it would mix two runs.\n"
                         f"  Use a dedicated serving slot, or pass --force if you know what you are doing.")
    if not a.yes and input("Continue? [y/N] ").strip().lower() != "y":
        print("Cancelled.")
        return 1
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / ".tmp_promote"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for name in BEST_FILES:
        shutil.copyfile(src / name, tmp / name)
    write_manifest(tmp, list(BEST_FILES), MANIFEST)
    if check_manifest(tmp, MANIFEST):
        raise SystemExit("The copy does not match the source (disk problem?). Nothing was changed.")
    old = [n for n in (*BEST_FILES, MANIFEST) if (dst / n).exists()]
    if old:
        keep = dst / "_previous" / datetime.now().strftime("%Y%m%d_%H%M%S")
        keep.mkdir(parents=True)
        for n in old:
            shutil.move(str(dst / n), str(keep / n))
        print(f"  Previous model kept in {keep}")
    for n in (*BEST_FILES, MANIFEST):
        (tmp / n).replace(dst / n)
    shutil.rmtree(tmp, ignore_errors=True)
    write_json_atomic(dst / "promoted_from.json", {"run": a.run, "promoted_at": datetime.now().isoformat(timespec="seconds"),
                                                   "val_loss": card.get("val_loss"), "saved_epoch": card.get("saved_epoch")})
    print(f"DONE. {a.to}/ now serves {a.run}. Restart the backend to load it.")
    return 0


def cmd_clean_tmp(a: argparse.Namespace) -> int:  # Time: O(F)  Space: O(1)
    n = 0
    for p in Path(a.checkpoint_root).glob("**/.tmp_*"):
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        n += 1
    print(f"Removed {n} half-written temp item(s).")
    return 0


def cmd_doctor(a: argparse.Namespace, rest: list[str]) -> int:  # Time: O(N*L)  Space: O(N*L)
    """Everything that could waste a training run, checked in seconds. Accepts the same flags as train_transformer.py."""
    try:
        import train_transformer as T
    except ImportError as e:
        print(f"doctor needs torch and numpy installed (they are what training uses): {e}")
        return 2
    findings: list[tuple[str, str]] = []

    def add(level: str, text: str) -> None:  # Time: O(1)  Space: O(1)
        findings.append((level, text))
        print(f"  {level:<5} {text}")

    print("Teo doctor — checking before you spend GPU time\n")
    try:
        args = T.parse_args(rest)
        T.check_args(args)
        add("OK", "settings are valid")
    except SystemExit as e:
        add("FAIL", f"settings: {e}")
        return _verdict(findings)
    import torch
    add("OK" if torch.cuda.is_available() else "INFO", f"device: {'CUDA ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only (fine for --preset tiny; use Kaggle GPU for small/base)'}")
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    add("OK" if free_gb > 1 else "FAIL", f"free disk space: {free_gb:.1f} GB")
    data_root = Path(args.data_root)
    try:
        tokenizer, tok_path = T.load_tokenizer(args.tokenizer, data_root)
        rows = T.read_jsonl_dir(data_root / "train", args.max_difficulty)
        val_rows = T.read_jsonl_dir(data_root / "validation", args.max_difficulty) if (data_root / "validation").exists() else []
        if not rows:
            raise SystemExit("no training rows")
        if not val_rows and args.val_split > 0:
            rows, val_rows = T.split_rows(rows, args.val_split)
        dupes = T.check_no_leak(rows, val_rows)
        add("OK", f"data: {len(rows)} train / {len(val_rows)} validation exchanges, no train/validation overlap" + (f", {dupes} duplicate(s) inside train" if dupes else ""))
        if dupes:
            add("WARN", f"{dupes} duplicate exchange(s) in training data")
        if not val_rows:
            add("FAIL" if not args.no_validation else "WARN", "no validation data: overfitting would be invisible")
    except SystemExit as e:
        add("FAIL", f"data: {e}")
        return _verdict(findings)
    bad = [r["user"][:40] for r in rows[:2000] if tokenizer.decode(tokenizer.encode(r["user"])) != r["user"] or tokenizer.decode(tokenizer.encode(r["assistant"])) != r["assistant"]]
    add("OK" if not bad else "WARN", "tokenizer round-trips every exchange losslessly" if not bad else f"tokenizer is NOT lossless on {len(bad)} exchange(s), e.g. {bad[:2]}")
    samples, skipped, trunc = T.encode_rows_report(rows, tokenizer, args.max_seq_len)
    longest = max((len(s.x) + 1 for s in samples), default=0)
    add("OK" if not (skipped or trunc) else "WARN", f"longest exchange {longest} tokens vs --max-seq-len {args.max_seq_len}" + (f"; {trunc} would be CUT, {skipped} skipped" if trunc or skipped else ""))
    cfg = T.TeoGPTConfig.from_preset(args.preset, vocab_size=tokenizer.vocab_size, max_seq_len=args.max_seq_len, dropout=args.dropout, activation=args.activation,
                                     n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, pos_encoding=args.pos_encoding, norm=args.norm, ffn=args.ffn,
                                     n_kv_head=args.n_kv_head, rope_base=args.rope_base, attn_impl=args.attn_impl)
    tokens = sum(int(s.mask.sum()) for s in samples)
    params = cfg.estimate_params()
    ratio = params / max(tokens, 1)
    add("INFO", f"model: {cfg.describe()}")
    add("OK" if ratio <= 20 else "WARN", f"{params:,} parameters / {tokens:,} trained tokens = {ratio:.1f} per token" + ("" if ratio <= 20 else " (over 20: expect memorisation; try --preset tiny or add data)"))
    folder = run_dir(args.run_name, Path(args.checkpoint_root))
    if folder.exists() and any(folder.iterdir()):
        st = (_json(folder / "run_status.json") or {}).get("status", "legacy")
        add("INFO", f"run '{args.run_name}' already exists (status: {st}): start with --resume, --fresh, or pick another --run-name")
    stale = list(folder.glob("**/.tmp_*")) if folder.exists() else []
    if stale:
        add("INFO", f"{len(stale)} half-written temp item(s) from a crashed save (harmless; `clean-tmp` removes them)")
    return _verdict(findings)


def _verdict(findings: list[tuple[str, str]]) -> int:  # Time: O(f)  Space: O(1)
    fails = sum(1 for lv, _ in findings if lv == "FAIL")
    warns = sum(1 for lv, _ in findings if lv == "WARN")
    print()
    if fails:
        print(f"NOT READY: {fails} problem(s) above must be fixed first.")
        return 1
    print("READY." if not warns else f"READY, but read the {warns} WARN line(s) above first (add --strict to make warnings stop the run).")
    return 0


# ─────────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:  # Time: O(S)  Space: O(S)
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description="Manage Teo training runs", formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    for name in ("status", "verify"):
        sub.add_parser(name).add_argument("run")
    c = sub.add_parser("compare"); c.add_argument("run_a"); c.add_argument("run_b")
    pr = sub.add_parser("promote"); pr.add_argument("run"); pr.add_argument("--to", default=SERVING)
    pr.add_argument("--yes", action="store_true"); pr.add_argument("--force", action="store_true"); pr.add_argument("--allow-legacy", action="store_true")
    sub.add_parser("clean-tmp")
    sub.add_parser("doctor", help="takes the same flags as train_transformer.py")
    if argv and argv[0] == "--checkpoint-root":                       # allow the global flag before the command
        pre, argv = argv[:2], argv[2:]
    else:
        pre = []
    if argv and argv[0] == "doctor":
        root = pre[1] if pre else None
        rest = argv[1:] + (["--checkpoint-root", root] if root else [])
        return cmd_doctor(argparse.Namespace(), rest)
    a = p.parse_args(pre + argv)
    return {"list": cmd_list, "status": cmd_status, "verify": cmd_verify, "compare": cmd_compare, "promote": cmd_promote, "clean-tmp": cmd_clean_tmp}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
