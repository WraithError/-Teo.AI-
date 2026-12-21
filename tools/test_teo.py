"""
tools/test_teo.py

Minimal test suite. No pytest needed — just Python.
Covers the critical contracts: nanonet, tokenizers (char + byte-level BPE), dataset,
API route, and the Toy Teo transformer (config, checkpoints, model). Tests that need
torch are reported as SKIPPED where torch is not installed — they run on Kaggle.

Usage:
    cd Teo.AI
    python tools/test_teo.py
"""

import json
import sys
import traceback
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ai" / "nanonet"))
sys.path.insert(0, str(ROOT / "ai" / "tokenizer"))
sys.path.insert(0, str(ROOT / "app" / "backend"))
sys.path.insert(0, str(ROOT / "ai" / "transformer"))
sys.path.insert(0, str(ROOT / "ai" / "training"))

PASS = "PASS ✓"
FAIL = "FAIL ✗"
SKIP = "SKIP –"


class Skip(unittest.SkipTest):      # pytest understands unittest.SkipTest, so `pytest` reports these as skips
    """Raised by a test that cannot run here (for example: torch is not installed)."""


def need_torch():
    try:
        import torch
    except ImportError:
        raise Skip("torch not installed")
    return torch

results: list[tuple[str, bool, str]] = []


def test(name: str):  # Time: O(1)  Space: O(1)
    """Decorator that runs a test function and records the result."""
    def decorator(fn):
        try:
            fn()
            results.append((name, True, ""))
        except Skip as why:
            results.append((f"{name}  [skipped: {why}]", True, ""))
        except Exception:
            results.append((name, False, traceback.format_exc()))
        return fn
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Test 1: LSTM forward shape + gradient check
# ─────────────────────────────────────────────────────────────────────────────

test.__test__ = False      # the decorator is not itself a test (pytest used to collect it and fail)


@test("LSTM: forward shape + gradient check")
def test_lstm():
    from nanonet.layers.lstm import LSTM

    np.random.seed(0)
    batch, seq_len, input_size, hidden_size = 2, 5, 10, 16

    layer = LSTM(input_size=input_size, hidden_size=hidden_size, return_sequences=True)
    x = np.random.randn(batch, seq_len, input_size) * 0.1

    # Shape check
    out = layer.forward(x)
    assert out.shape == (batch, seq_len, hidden_size), \
        f"Expected {(batch, seq_len, hidden_size)}, got {out.shape}"

    # Gradient check (simplified — just verify backward doesn't crash and
    # produces correct-shaped gradients)
    grad_out = np.ones_like(out) * 0.01
    dx = layer.backward(grad_out)
    assert dx.shape == x.shape, \
        f"dx shape {dx.shape} != x shape {x.shape}"
    assert "W_x" in layer.grads and layer.grads["W_x"].shape == layer.params["W_x"].shape
    assert "W_h" in layer.grads and layer.grads["W_h"].shape == layer.params["W_h"].shape


# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Tokenizer roundtrip + special token positions
# ─────────────────────────────────────────────────────────────────────────────

@test("Tokenizer: build, encode, decode, exchange format")
def test_tokenizer():
    from tokenizer import CharTokenizer, PAD, UNK, START, EOS, SEP

    tok = CharTokenizer.build_from_texts([
        "Accepted! Let me check that. Hello world. Salom. code.py 123"
    ])

    # Special tokens at the expected positions
    assert tok.char_to_id["<PAD>"]   == PAD
    assert tok.char_to_id["<UNK>"]   == UNK
    assert tok.char_to_id["<START>"] == START
    assert tok.char_to_id["<EOS>"]   == EOS
    assert tok.char_to_id["<SEP>"]   == SEP

    # Roundtrip
    text = "Accepted! Let me check that."
    ids  = tok.encode_chars(text)
    out  = tok.decode(ids, strip_special=False)
    assert out == text, f"Roundtrip failed: {out!r} != {text!r}"

    # Exchange format
    ids_ex, sep_idx = tok.encode_exchange("help", "Sure.")
    assert ids_ex[0]       == START
    assert ids_ex[sep_idx] == SEP
    assert ids_ex[-1]      == EOS

    # UNK for unseen character
    unk_ids = tok.encode_chars("™")
    assert unk_ids[0] == UNK


# ─────────────────────────────────────────────────────────────────────────────
# Test 3: Dataset schema integrity
# ─────────────────────────────────────────────────────────────────────────────

@test("Dataset: schema valid, no duplicate IDs, all required fields")
def test_dataset():
    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "validate_dataset.py")],
        capture_output=True, text=True
    )
    assert result.returncode == 0, \
        f"validate_dataset.py failed:\n{result.stdout}\n{result.stderr}"
    assert "All samples valid" in result.stdout


# ─────────────────────────────────────────────────────────────────────────────
# Test 4: teo_engine — get_response is callable and returns a non-empty string
# ─────────────────────────────────────────────────────────────────────────────

@test("API: teo_engine.get_response returns a string")
def test_engine():
    from core.teo_engine import get_response

    response = get_response("Hello Teo")
    assert isinstance(response, str), f"Expected str, got {type(response)}"
    assert len(response) > 0, "Response was empty"


# ─────────────────────────────────────────────────────────────────────────────
# Test 5: One-hot encoding dimensions
# ─────────────────────────────────────────────────────────────────────────────

@test("Training utils: one_hot produces correct shape and sum")
def test_one_hot():
    sys.path.insert(0, str(ROOT / "ai" / "training"))
    try:
        from train_language_model import one_hot
    except ImportError as e:
        # Stale test: the trainer was rewritten around an Embedding layer and one_hot() was removed.
        raise Skip(f"stale test, train_language_model.py no longer defines one_hot ({e.name or 'import error'})")

    ids = np.array([[1, 2, 3], [4, 0, 1]], dtype=np.int32)  # (2, 3)
    V   = 10
    out = one_hot(ids, V)

    assert out.shape == (2, 3, 10), f"Shape mismatch: {out.shape}"
    # Each row should be a valid one-hot vector
    assert np.allclose(out.sum(axis=-1), 1.0), "One-hot rows don't sum to 1"
    # Correct position should be 1
    assert out[0, 0, 1] == 1.0, "Wrong position set"
    assert out[1, 2, 1] == 1.0, "Wrong position set"


# ─────────────────────────────────────────────────────────────────────────────
# Engine: which brain is answering? (a reply alone proves nothing — placeholders are strings too)
# ─────────────────────────────────────────────────────────────────────────────

@test("Engine: with no usable brain it says so — status is not-loaded, reply is the honest placeholder")
def test_engine_no_brain():
    import tempfile
    from core.teo_engine import TeoEngine

    with tempfile.TemporaryDirectory() as d:
        engine = TeoEngine(model_dir=Path(d))
        status = engine.status()
        assert status == {"loaded": False, "kind": None, "parameters": None, "reason": None}, status
        assert not engine.is_model_loaded()
        assert "placeholder" in engine.get_response("hello teo").lower()


@test("Engine: the recovered LSTM checkpoint is reported as unusable, with the reason (never 'loaded')")
def test_engine_legacy_checkpoint_rejected():
    import shutil
    import tempfile
    from core.teo_engine import MODEL_DIR, TeoEngine

    if not ((MODEL_DIR / "model_card.json").exists() and (MODEL_DIR / "best_weights.npz").exists()):
        raise Skip("legacy checkpoint files not present")
    with tempfile.TemporaryDirectory() as d:
        for name in ("model_card.json", "best_weights.npz"):
            shutil.copyfile(MODEL_DIR / name, Path(d) / name)
        engine = TeoEngine(model_dir=Path(d))
        status = engine.status()
        assert status["loaded"] is False and status["kind"] is None, status
        assert "Embedding" in (status["reason"] or ""), status
        assert "could not be used" in engine.get_response("hello"), "the reply must explain, not pretend"


@test("Engine: a trained transformer checkpoint is loaded and is the thing that answers")
def test_engine_loads_trained_transformer():
    torch = need_torch()
    import tempfile
    from dataclasses import asdict
    from bpe_tokenizer import ByteBPETokenizer
    from teo_config import TeoGPTConfig
    from teo_gpt import TeoGPT
    from checkpoint_io import file_sha256, save_best
    from core.teo_engine import TeoEngine

    bpe = ROOT / "datasets" / "tokenizer" / "bpe.json"
    if not bpe.exists():
        raise Skip("run python ai/training/build_bpe.py first")
    torch.manual_seed(0)
    tok = ByteBPETokenizer.load(str(bpe))
    cfg = TeoGPTConfig(vocab_size=tok.vocab_size, max_seq_len=64, n_layer=1, n_head=2, n_embd=32, dropout=0.0)
    model = TeoGPT(cfg)
    card = {"version": "test", "saved_epoch": 1, "perplexity": 1.0, "parameters": model.num_params(),
            "architecture": {"type": "TeoGPT", **asdict(cfg)},
            "data": {"tokenizer_kind": "bpe", "tokenizer": "datasets/tokenizer/bpe.json",
                     "tokenizer_snapshot": "tokenizer_snapshot.json", "tokenizer_sha256": file_sha256(bpe)}}
    with tempfile.TemporaryDirectory() as d:
        save_best(Path(d) / "transformer", model, card, bpe)
        engine = TeoEngine(model_dir=Path(d))
        status = engine.status()
        assert status["loaded"] and status["kind"] == "transformer" and status["parameters"] == model.num_params(), status
        assert engine.gpt is not None and engine.load_error is None
        reply = engine.get_response("hello teo")
        assert isinstance(reply, str) and "placeholder" not in reply.lower() and "could not be used" not in reply, reply
        # The weights really are the ones that were saved: same input, same greedy output as the original model.
        prefix = [2] + tok.encode("hello teo") + [4]
        assert engine.gpt.generate(prefix, 8, greedy=True) == model.generate(prefix, 8, greedy=True)


# ─────────────────────────────────────────────────────────────────────────────
# Test 6-12: Toy Teo — tokenizer, config, checkpoints, data (no torch needed)
# ─────────────────────────────────────────────────────────────────────────────

@test("BPE tokenizer: lossless on English, Uzbek, Cyrillic, code, emoji, typos; special ids match CharTokenizer")
def test_bpe_tokenizer():
    from bpe_tokenizer import ByteBPETokenizer
    from tokenizer import CharTokenizer

    corpus = ["def reverse(s): return s[::-1]", "git commit -m 'fix bug'",
              "Salom, qalaysiz? Yaxshi, rahmat!", "hello hello hello world"] * 5
    tok = ByteBPETokenizer.build_from_texts(corpus, vocab_size=300)
    assert tok.vocab_size > 261, "no merges were learned"
    samples = ["Hello Teo!", "o‘zbek tili, g‘alaba", "Привет, мир", "def f(x):\n\treturn x  # tab + newline",
               "teh quikc brwon fox (typos)", "emoji 🙂🔥 ok", "", "   ", "mixed: Salom, how are you? 123 456.789",
               "snake_case_name and __dunder__"]
    for s in samples:
        assert tok.decode(tok.encode(s)) == s, f"round-trip failed for {s!r}"

    ids, sep = tok.encode_exchange("hi", "yo")
    assert ids[0] == 2 and ids[-1] == 3 and ids[sep] == 4 and ids.count(4) == 1, "special ids moved"
    vocab = ROOT / "datasets" / "tokenizer" / "vocab.json"
    if vocab.exists():
        char_ids, char_sep = CharTokenizer.load(str(vocab)).encode_exchange("a", "b")
        assert (char_ids[0], char_ids[-1], char_ids[char_sep]) == (2, 3, 4), "CharTokenizer ids differ from the contract"
    try:
        tok.decode([tok.vocab_size])
        raise AssertionError("decode accepted an id outside the vocabulary")
    except ValueError:
        pass


@test("BPE tokenizer: saved file is plain JSON and reloads to identical ids")
def test_bpe_save_load():
    import tempfile
    from bpe_tokenizer import ByteBPETokenizer

    tok = ByteBPETokenizer.build_from_texts(["the cat sat on the mat the end"] * 10, vocab_size=280)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "bpe.json"
        tok.save(str(path))
        data = json.loads(path.read_text(encoding="utf-8"))          # must be readable as JSON
        assert data["type"] == "byte_bpe" and len(data["merges"]) == len(tok.merges)
        again = ByteBPETokenizer.load(str(path))
        text = "the cat sat on the mat"
        assert again.encode(text) == tok.encode(text)


@test("BPE tokenizer: every dataset exchange fits the default max_seq_len (320)")
def test_bpe_fits_dataset():
    from bpe_tokenizer import ByteBPETokenizer
    from datasets_io import read_jsonl_dir

    path = ROOT / "datasets" / "tokenizer" / "bpe.json"
    if not path.exists():
        raise Skip("run python ai/training/build_bpe.py first")
    tok = ByteBPETokenizer.load(str(path))
    rows = read_jsonl_dir(ROOT / "datasets" / "train")
    longest = max(len(tok.encode_exchange(d["user"], d["assistant"])[0]) for d in rows)
    assert longest <= 320, f"longest exchange is {longest} tokens; raise --max-seq-len or shorten the sample"


@test("TeoGPTConfig: invalid settings fail loudly with a working example")
def test_config_validation():
    from teo_config import TeoGPTConfig

    TeoGPTConfig.from_preset("small", vocab_size=1024)               # valid
    for overrides, expect in [({"n_head": 5}, "divide n_embd"), ({"dropout": 1.0}, "[0, 1)"),
                              ({"activation": "swish"}, "one of"), ({"n_layer": 0}, ">= 1")]:
        try:
            TeoGPTConfig.from_preset("small", vocab_size=1024, **overrides)
            raise AssertionError(f"accepted invalid {overrides}")
        except ValueError as e:
            assert expect in str(e) and "Example:" in str(e), f"unhelpful error: {e}"


@test("Checkpoint IO: optimizer state flattens to tensors + JSON and back, without pickle")
def test_optimizer_flatten():
    from checkpoint_io import flatten_optimizer_state, unflatten_optimizer_state

    state = {"state": {0: {"step": np.array(5.0), "exp_avg": np.ones((2, 2)), "exp_avg_sq": np.zeros((2, 2))},
                       1: {"step": np.array(5.0), "exp_avg": np.ones(3), "exp_avg_sq": np.ones(3)}},
             "param_groups": [{"lr": 1e-3, "betas": (0.9, 0.95), "params": [0, 1]}]}
    arrays, meta = flatten_optimizer_state(state)
    meta = json.loads(json.dumps(meta))                                # what actually reaches the disk
    back = unflatten_optimizer_state(arrays, meta)
    assert set(back["state"]) == {0, 1} and set(back["state"][0]) == {"step", "exp_avg", "exp_avg_sq"}
    assert np.array_equal(back["state"][1]["exp_avg"], np.ones(3)) and back["param_groups"][0]["params"] == [0, 1]


@test("Checkpoint IO: tokenizer snapshot loads, and a changed tokenizer is refused")
def test_tokenizer_snapshot():
    import shutil
    import tempfile
    from checkpoint_io import file_sha256, load_tokenizer_for

    bpe = ROOT / "datasets" / "tokenizer" / "bpe.json"
    if not bpe.exists():
        raise Skip("run python ai/training/build_bpe.py first")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        shutil.copyfile(bpe, root / "tokenizer_snapshot.json")
        card = {"data": {"tokenizer_kind": "bpe", "tokenizer": "datasets/tokenizer/bpe.json",
                         "tokenizer_sha256": file_sha256(bpe)}}
        assert load_tokenizer_for(card, root).vocab_size > 261
        card["data"]["tokenizer_sha256"] = "0" * 64
        try:
            load_tokenizer_for(card, root)
            raise AssertionError("a tokenizer with the wrong hash was accepted")
        except ValueError as e:
            assert "does not match" in str(e)


@test("Dataset reader: a broken JSON line stops training with file:line (never skipped silently)")
def test_dataset_reader_fails_loudly():
    import tempfile
    from datasets_io import read_jsonl_dir

    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "x.jsonl").write_text('{"user": "a", "assistant": "b"}\n{oops\n', encoding="utf-8")
        try:
            read_jsonl_dir(Path(d))
            raise AssertionError("bad JSON was skipped silently")
        except SystemExit as e:
            assert "x.jsonl:2" in str(e), f"message lacks file:line — {e}"


# ─────────────────────────────────────────────────────────────────────────────
# Test 13-16: Toy Teo — the model itself (needs torch; runs on Kaggle)
# ─────────────────────────────────────────────────────────────────────────────

@test("TeoGPT: output shapes, causality (no peeking ahead), loss counts only masked positions")
def test_teo_gpt():
    torch = need_torch()
    from teo_config import TeoGPTConfig
    from teo_gpt import TeoGPT

    torch.manual_seed(0)
    cfg = TeoGPTConfig(vocab_size=50, max_seq_len=16, n_layer=2, n_head=2, n_embd=16, dropout=0.0)
    model = TeoGPT(cfg).eval()
    x = torch.randint(5, 50, (3, 10))
    logits, loss = model(x)
    assert logits.shape == (3, 10, 50) and loss is None

    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] + 1) % 50                                   # change only the LAST token
    logits2, _ = model(x2)
    assert torch.allclose(logits[:, :-1], logits2[:, :-1], atol=1e-6), "a future token leaked into earlier positions"
    assert not torch.allclose(logits[:, -1], logits2[:, -1]), "the last position ignored its own input"

    y = torch.randint(5, 50, (3, 10))
    mask = torch.zeros(3, 10, dtype=torch.bool)
    mask[:, 6:] = True
    _, masked = model(x, y, mask)
    y_changed = y.clone()
    y_changed[:, :6] = (y_changed[:, :6] + 1) % 50                     # change only UNMASKED targets
    _, masked_again = model(x, y_changed, mask)
    assert abs(masked.item() - masked_again.item()) < 1e-6, "loss moved when only unmasked targets changed"
    try:
        model(torch.randint(0, 50, (1, 17)))
        raise AssertionError("no error for an input longer than max_seq_len")
    except ValueError:
        pass


@test("TeoGPT: can overfit one small batch (the learning loop works end to end)")
def test_teo_gpt_overfits():
    torch = need_torch()
    from teo_config import TeoGPTConfig
    from teo_gpt import TeoGPT

    torch.manual_seed(0)
    cfg = TeoGPTConfig(vocab_size=30, max_seq_len=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = TeoGPT(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x, y = torch.randint(5, 30, (4, 12)), torch.randint(5, 30, (4, 12))
    _, first = model(x, y)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.25 * first.item(), f"loss only went {first.item():.3f} -> {loss.item():.3f}"


@test("Checkpoints: resume reproduces the next step exactly WITH dropout (and a resume without RNG state does not)")
def test_resume_is_exact():
    torch = need_torch()
    import tempfile
    from teo_config import TeoGPTConfig
    from teo_gpt import TeoGPT
    from checkpoint_io import find_latest_resume, load_resume, save_resume

    # dropout MUST be on: with dropout=0.0 the generator is never used and a missing RNG state goes unnoticed.
    cfg = TeoGPTConfig(vocab_size=30, max_seq_len=16, n_layer=2, n_head=2, n_embd=16, dropout=0.2)
    x, y = torch.randint(5, 30, (4, 12)), torch.randint(5, 30, (4, 12))

    def fresh():
        torch.manual_seed(1)
        model = TeoGPT(cfg).train()
        return model, torch.optim.AdamW(model.parameters(), lr=1e-3)

    def step(model, opt):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss.item()

    m1, o1 = fresh()
    assert m1(x, y)[1].item() != m1(x, y)[1].item(), "dropout is not active: this test would prove nothing"
    step(m1, o1)
    step(m1, o1)
    with tempfile.TemporaryDirectory() as d:
        save_resume(Path(d), 2, m1, o1, {"epoch": 2})
        expected = step(m1, o1)                                        # what step 3 does without an interruption
        m2, o2 = fresh()
        state = load_resume(find_latest_resume(Path(d)), m2, o2)
        got = step(m2, o2)                                             # what step 3 does after resuming
        # Negative control: same weights and optimizer, but a different generator state. If this
        # ALSO matched, the test could not tell a correct resume from a broken one.
        m3, o3 = fresh()
        load_resume(find_latest_resume(Path(d)), m3, o3)
        torch.manual_seed(999)
        drifted = step(m3, o3)
    assert state["epoch"] == 2 and abs(expected - got) < 1e-6, f"resume drifted: {expected} vs {got}"
    assert abs(expected - drifted) > 1e-6, "test is blind to the RNG state: it cannot detect a bad resume"


@test("Training data: the loss mask covers exactly the assistant reply, ending with <EOS>")
def test_training_mask():
    need_torch()
    from bpe_tokenizer import ByteBPETokenizer
    from train_transformer import encode_rows

    path = ROOT / "datasets" / "tokenizer" / "bpe.json"
    if not path.exists():
        raise Skip("run python ai/training/build_bpe.py first")
    tok = ByteBPETokenizer.load(str(path))
    row = {"user": "How do I undo a git commit?", "assistant": "Use git reset --soft HEAD~1. Your changes stay staged."}
    samples, skipped = encode_rows([row], tok, 320)
    s = samples[0]
    assert skipped == 0 and not s.mask[0], "the <START> position must not be trained"
    assert tok.decode(s.y[s.mask].tolist()) == row["assistant"]
    assert s.y[s.mask][-1] == 3 and s.n_chars == len(row["assistant"]) + 1


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=" * 60)
    print("TEO TEST SUITE")
    print("=" * 60)

    for name, passed, tb in results:
        status = SKIP if "[skipped:" in name else (PASS if passed else FAIL)
        print(f"  {status}  {name}")
        if not passed and tb:
            # Print just the last line of the traceback for brevity
            lines = [l for l in tb.strip().splitlines() if l.strip()]
            print(f"         → {lines[-1]}")

    print()
    total  = len(results)
    skipped = sum(1 for n, _, _ in results if "[skipped:" in n)
    passed = sum(1 for _, p, _ in results if p) - skipped
    print(f"  {passed}/{total - skipped} passed" + (f"  ({skipped} skipped)" if skipped else ""))

    failed = [(n, t) for n, p, t in results if not p]
    if failed:
        print()
        print("  Full tracebacks:")
        for name, tb in failed:
            print(f"\n  [{name}]")
            print(tb)
        return 1

    print()
    print("  All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
