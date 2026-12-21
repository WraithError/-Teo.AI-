"""
tests/test_teo_enhancements.py — plain pytest (CPU, seconds). Covers the Teo upgrade:
model variants (rope / rmsnorm / swiglu / grouped-query / sdpa / KV cache), the trainer's safety
checks (full resume fingerprint, content-hash split, run files, status/logs), checkpoint integrity,
the run manager (tools/teo_runs.py) and the engine's honest error reporting.

    python -m pytest tests/test_teo_enhancements.py -q
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

import teo_runs
import train_transformer as T
from bpe_tokenizer import EOS as BPE_EOS, PAD as BPE_PAD, SEP as BPE_SEP, START as BPE_START, UNK as BPE_UNK, ByteBPETokenizer
from checkpoint_io import (MANIFEST, check_manifest, find_latest_resume, list_resumes, load_trained_model, read_card,
                           verify_best, write_manifest)
from teo_config import EOS, PAD, SEP, START, UNK, TeoGPTConfig
from teo_gpt import DEFAULT_BANNED_IDS, TeoGPT, apply_rope

VARIANTS = [
    dict(), dict(norm="rmsnorm"), dict(ffn="swiglu"), dict(pos_encoding="rope"), dict(n_kv_head=2), dict(n_kv_head=1),
    dict(pos_encoding="rope", norm="rmsnorm", ffn="swiglu", n_kv_head=2),
    dict(pos_encoding="rope", norm="rmsnorm", ffn="swiglu", n_kv_head=1, activation="gelu"),
]


def tiny(**over) -> TeoGPTConfig:  # Time: O(1)  Space: O(1)
    base = dict(vocab_size=50, max_seq_len=24, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    base.update(over)
    return TeoGPTConfig(**base)


def model_for(**over) -> TeoGPT:  # Time: O(P)  Space: O(P)
    torch.manual_seed(0)
    return TeoGPT(tiny(**over)).eval()


# ═════════════════════════════════════════════════════════════════════════ model

def test_default_config_is_still_the_original_toy_teo():  # Time: O(P)  Space: O(P)
    m = TeoGPT(TeoGPTConfig.from_preset("small", vocab_size=1024))
    assert m.num_params() == 3_765_760
    names = dict(m.named_parameters())
    assert "wpe.weight" in names and "blocks.0.attn.qkv.weight" in names and "blocks.0.ln1.bias" in names and "blocks.0.ffn.fc.weight" in names


@pytest.mark.parametrize("over", VARIANTS)
def test_parameter_estimate_is_exact(over):  # Time: O(P)  Space: O(P)
    cfg = tiny(**over)
    assert cfg.estimate_params() == TeoGPT(cfg).num_params()


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
@pytest.mark.parametrize("over", VARIANTS)
def test_no_peeking_at_the_future(over, impl):  # Time: O(N*T^2*d)  Space: O(T*vocab)
    m = model_for(attn_impl=impl, **over)
    a = torch.randint(5, 50, (2, 20))
    b = a.clone()
    b[:, 12:] = torch.randint(5, 50, (2, 8))                         # change only the FUTURE
    with torch.no_grad():
        la, lb = m(a)[0], m(b)[0]
    assert torch.allclose(la[:, :12], lb[:, :12], atol=1e-5), "an earlier position changed when a later token changed: the model peeks"
    assert not torch.allclose(la[:, 12:], lb[:, 12:], atol=1e-3), "negative control: later positions must react to later tokens"


@pytest.mark.parametrize("over", VARIANTS)
def test_sdpa_and_manual_attention_agree(over):  # Time: O(N*T^2*d)  Space: O(T*vocab)
    manual, fused = model_for(attn_impl="manual", **over), model_for(attn_impl="sdpa", **over)
    fused.load_state_dict(manual.state_dict())
    x = torch.randint(5, 50, (3, 17))
    with torch.no_grad():
        assert torch.allclose(manual(x)[0], fused(x)[0], atol=1e-5)


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
@pytest.mark.parametrize("over", VARIANTS)
def test_kv_cache_gives_the_same_logits_as_a_full_pass(over, impl):  # Time: O(N*T^2*d)  Space: O(T*vocab)
    m = model_for(attn_impl=impl, **over)
    x = torch.randint(5, 50, (1, 15))
    with torch.no_grad():
        full = m(x)[0]
        logits, past = m.forward_step(x[:, :6])
        steps = [logits]
        for t in range(6, 15):
            logits, past = m.forward_step(x[:, t:t + 1], past)
            steps.append(logits)
    assert torch.allclose(torch.cat(steps, dim=1), full, atol=1e-5)


@pytest.mark.parametrize("over", [dict(), dict(pos_encoding="rope", norm="rmsnorm", ffn="swiglu", n_kv_head=2)])
def test_cached_generation_equals_naive_generation_even_past_the_window(over):  # Time: O(n*T^2*d)  Space: O(T*vocab)
    m = model_for(max_seq_len=16, **over)
    prefix = [START, 7, 8, 9, 10, SEP]
    got = m.generate(prefix, max_new_tokens=40, greedy=True, stop_id=None)       # 6 + 40 tokens > 16: the window must slide
    ids = list(prefix)
    want = []
    with torch.no_grad():
        for _ in range(40):
            logits = m(torch.tensor([ids[-16:]]))[0][0, -1].clone()
            for b in DEFAULT_BANNED_IDS:
                logits[b] = float("-inf")
            nxt = int(torch.argmax(logits))
            want.append(nxt)
            ids.append(nxt)
    assert got == want and len(got) == 40


def test_generate_refuses_an_empty_prefix():  # Time: O(1)  Space: O(1)
    with pytest.raises(ValueError, match="prefix_ids is empty"):
        model_for().generate([])


def test_rope_scores_depend_only_on_distance():  # Time: O(T^2)  Space: O(T)
    from teo_gpt import rope_tables
    cos, sin = rope_tables(8, 32, 10000.0)
    v = torch.randn(1, 1, 1, 8)
    def score(i: int, j: int) -> float:  # Time: O(1)  Space: O(1)
        qi = apply_rope(v, cos[i:i + 1], sin[i:i + 1])
        kj = apply_rope(v, cos[j:j + 1], sin[j:j + 1])
        return float((qi * kj).sum())
    assert score(9, 4) == pytest.approx(score(20, 15), abs=1e-5) == pytest.approx(score(5, 0), abs=1e-5)
    assert score(9, 4) != pytest.approx(score(9, 5), abs=1e-3)


def test_special_ids_are_defined_once_and_match_both_tokenizers():  # Time: O(1)  Space: O(1)
    from tokenizer import EOS as C_EOS, PAD as C_PAD, SEP as C_SEP, START as C_START, UNK as C_UNK
    assert (PAD, UNK, START, EOS, SEP) == (BPE_PAD, BPE_UNK, BPE_START, BPE_EOS, BPE_SEP) == (C_PAD, C_UNK, C_START, C_EOS, C_SEP)
    assert DEFAULT_BANNED_IDS == (PAD, UNK, START, SEP) and EOS not in DEFAULT_BANNED_IDS


@pytest.mark.parametrize("bad,needle", [
    (dict(n_kv_head=3), "n_kv_head"), (dict(n_kv_head=0), "n_kv_head"), (dict(pos_encoding="sinus"), "pos_encoding"),
    (dict(norm="batchnorm"), "norm"), (dict(ffn="gelu"), "ffn"), (dict(attn_impl="flash"), "attn_impl"),
    (dict(pos_encoding="rope", n_embd=36, n_head=4), "rope"), (dict(rope_base=1.0), "rope_base"),
])
def test_new_config_fields_fail_loudly(bad, needle):  # Time: O(1)  Space: O(1)
    with pytest.raises(ValueError, match=needle):
        tiny(**bad)


def test_old_model_cards_still_load_and_newer_ones_are_refused():  # Time: O(1)  Space: O(1)
    old = {"type": "TeoGPT", "vocab_size": 1024, "max_seq_len": 320, "n_layer": 4, "n_head": 4, "n_embd": 256, "dropout": 0.2, "activation": "relu"}
    cfg = TeoGPTConfig.from_dict(old)
    assert (cfg.pos_encoding, cfg.norm, cfg.ffn, cfg.n_kv_head, cfg.attn_impl) == ("learned", "layernorm", "mlp", None, "manual")
    assert TeoGPTConfig.normalize(old)["pos_encoding"] == "learned" and "type" not in TeoGPTConfig.normalize(old)
    with pytest.raises(ValueError, match="newer version"):
        TeoGPTConfig.from_dict({**old, "flux_capacitor": 1})


# ═════════════════════════════════════════════════════════════════════════ data helpers

def row(i: int) -> dict:  # Time: O(1)  Space: O(1)
    return {"user": f"question number {i} about topic {i % 7}?", "assistant": f"Answer {i}: topic {i % 7} is handled like so, step {i * 3}.", "difficulty": "easy"}


def test_content_hash_split_is_stable_when_data_grows_and_never_leaks():  # Time: O(N)  Space: O(N)
    old = [row(i) for i in range(300)]
    new = old + [row(i) for i in range(300, 450)]
    t1, v1 = T.split_rows(old, 0.15)
    t2, v2 = T.split_rows(new, 0.15)
    keys = lambda rows: {T.row_key(r) for r in rows}  # noqa: E731
    assert keys(v1) <= keys(v2) and keys(t1) <= keys(t2)               # nobody moved between splits
    assert T.check_no_leak(t2, v2) == 0
    with pytest.raises(SystemExit, match="BOTH"):
        T.check_no_leak(t1, v1 + t1[:1])


def test_dataset_hash_ignores_order_but_sees_content():  # Time: O(N log N)  Space: O(N)
    rows = [row(i) for i in range(20)]
    assert T.rows_sha256(rows) == T.rows_sha256(list(reversed(rows)))
    assert T.rows_sha256(rows) != T.rows_sha256(rows[:-1] + [row(99)])


def test_batches_are_deterministic_cover_everything_and_bucketing_cuts_padding():  # Time: O(N log N)  Space: O(N)
    lengths = [int(x) for x in torch.randint(10, 300, (200,), generator=torch.Generator().manual_seed(1))]
    for bucket in (True, False):
        b = T.make_batches(lengths, 16, 5, 3, bucket)
        assert b == T.make_batches(lengths, 16, 5, 3, bucket) and sorted(i for x in b for i in x) == list(range(200))
        assert b != T.make_batches(lengths, 16, 5, 4, bucket)
    waste = lambda batches: sum(max(lengths[i] for i in b) * len(b) - sum(lengths[i] for i in b) for b in batches)  # noqa: E731
    assert waste(T.make_batches(lengths, 16, 5, 3, True)) < 0.5 * waste(T.make_batches(lengths, 16, 5, 3, False))


# ═════════════════════════════════════════════════════════════════════════ trainer

@pytest.fixture(scope="module")
def world(tmp_path_factory):  # Time: O(N)  Space: O(N)
    """A tiny dataset + tokenizer in a temp 'datasets' folder."""
    root = tmp_path_factory.mktemp("world")
    data = root / "datasets"
    (data / "train").mkdir(parents=True)
    (data / "tokenizer").mkdir()
    rows = [row(i) for i in range(80)]
    (data / "train" / "a.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ByteBPETokenizer.build_from_texts([r["user"] + " " + r["assistant"] for r in rows], vocab_size=300).save(str(data / "tokenizer" / "bpe.json"))
    return data


BASE = ["--preset", "tiny", "--n-layer", "1", "--n-embd", "32", "--n-head", "2", "--max-seq-len", "64", "--epochs", "4", "--batch-size", "8",
        "--warmup-steps", "2", "--save-every", "1", "--log-every", "1000", "--patience", "0", "--val-split", "0.2", "--seed", "3", "--dropout", "0.2"]


def args_for(world: Path, ckpt: Path, *extra: str):  # Time: O(1)  Space: O(1)
    return T.parse_args([*BASE, "--data-root", str(world), "--checkpoint-root", str(ckpt), *extra])


def weights(ckpt: Path, run: str, epoch: int) -> dict:  # Time: O(P)  Space: O(P)
    return load_file(str(ckpt / run / "resume" / f"epoch_{epoch:05d}" / "weights.safetensors"))


def same(a: dict, b: dict) -> bool:  # Time: O(P)  Space: O(1)
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("flags,needle", [
    (["--grad-clip", "0"], "--grad-clip"), (["--warmup-steps", "-1"], "--warmup-steps"), (["--weight-decay", "-0.1"], "--weight-decay"),
    (["--patience", "-1"], "--patience"), (["--stop-after-epoch", "-2"], "--stop-after-epoch"), (["--extend-schedule"], "--extend-schedule"),
    (["--resume", "--fresh"], "--resume/--fresh"), (["--run-name", "../evil"], "Run name"), (["--fused-adamw", "--device", "cpu"], "CUDA"),
])
def test_bad_arguments_are_refused_with_a_reason(world, tmp_path, flags, needle):  # Time: O(1)  Space: O(1)
    with pytest.raises(SystemExit, match=needle):
        T.train(args_for(world, tmp_path, *flags))


def test_no_validation_data_is_refused_unless_you_say_so(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    with pytest.raises(SystemExit, match="no validation data"):
        T.train(args_for(world, tmp_path, "--val-split", "0"))
    T.train(args_for(world, tmp_path, "--val-split", "0", "--no-validation", "--epochs", "1"))
    assert "No validation data" in (tmp_path / "transformer" / "warnings.txt").read_text(encoding="utf-8")


def test_run_file_loads_validates_and_is_overridden_by_flags(world, tmp_path):  # Time: O(1)  Space: O(1)
    cfg = tmp_path / "run.json"
    cfg.write_text(json.dumps({"_comment": "x", "preset": "tiny", "epochs": 7, "lr": 0.01, "pos_encoding": "rope"}))
    a = T.parse_args(["--config", str(cfg), "--lr", "0.02"])
    assert (a.epochs, a.lr, a.pos_encoding, a.preset) == (7, 0.02, "rope", "tiny")           # flag beats file
    for bad, needle in (({"epohcs": 7}, "unknown setting"), ({"preset": "huge"}, "must be one of"), ({"epochs": "many"}, "must be a number")):
        cfg.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match=needle):
            T.parse_args(["--config", str(cfg)])
    out = tmp_path / "saved.json"
    T.parse_args(["--preset", "tiny", "--epochs", "9", "--save-config", str(out)])
    assert T.parse_args(["--config", str(out)]).epochs == 9


def test_a_run_leaves_status_log_card_manifest_and_fingerprint(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "r1"))
    run = tmp_path / "r1"
    st = json.loads((run / "run_status.json").read_text())
    assert st["status"] == "finished" and st["epoch"] == 4
    lines = (run / "train_log.jsonl").read_text().strip().splitlines()
    assert len(lines) == 4 and json.loads(lines[0])["epoch"] == 1
    assert verify_best(run) == [] and (run / "run_config.json").exists()
    card = read_card(run)
    assert card["fingerprint"]["lr"] == 5e-4 and card["data"]["train_data_sha256"] and card["architecture"]["attn_impl"] == "manual"


@pytest.mark.parametrize("variant", [[], ["--pos-encoding", "rope", "--norm", "rmsnorm", "--ffn", "swiglu", "--n-kv-head", "1", "--attn-impl", "sdpa"]])
def test_interrupted_and_resumed_run_equals_an_uninterrupted_run_bit_for_bit(world, tmp_path, variant):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "full", *variant))
    T.train(args_for(world, tmp_path, "--run-name", "cut", "--stop-after-epoch", "2", *variant))
    assert json.loads((tmp_path / "cut" / "run_status.json").read_text())["status"] == "paused"
    T.train(args_for(world, tmp_path, "--run-name", "cut", "--resume", *variant))
    assert same(weights(tmp_path, "full", 4), weights(tmp_path, "cut", 4))
    assert json.loads((tmp_path / "cut" / "run_status.json").read_text())["status"] == "finished"


@pytest.fixture(scope="module")
def paused(world, tmp_path_factory):  # Time: O(E*N)  Space: O(P)
    ckpt = tmp_path_factory.mktemp("paused")
    T.train(args_for(world, ckpt, "--run-name", "p", "--stop-after-epoch", "2"))
    return ckpt


@pytest.mark.parametrize("flags,key", [
    (["--lr", "0.001"], "lr"), (["--epochs", "9"], "epochs"), (["--warmup-steps", "9"], "warmup_steps"), (["--grad-clip", "0.5"], "grad_clip"),
    (["--weight-decay", "0.2"], "weight_decay"), (["--batch-size", "4"], "batch_size"), (["--seed", "4"], "seed"), (["--val-split", "0.3"], "val_split"),
    (["--max-difficulty", "easy"], "max_difficulty"), (["--no-bucket"], "bucket"), (["--dropout", "0.0"], "arch.dropout"),
    (["--attn-impl", "sdpa"], "arch.attn_impl"), (["--norm", "rmsnorm"], "arch.norm"), (["--n-layer", "2"], "arch.n_layer"),
])
def test_resume_refuses_every_setting_that_changes_the_result(world, paused, flags, key):  # Time: O(1)  Space: O(1)
    with pytest.raises(SystemExit, match=rf"(?s)Cannot resume.*{key}"):
        T.train(args_for(world, paused, "--run-name", "p", "--resume", *flags))


def test_resume_refuses_changed_data_or_tokenizer(world, paused, tmp_path):  # Time: O(N)  Space: O(N)
    more = tmp_path / "datasets"
    shutil.copytree(world, more)
    with open(more / "train" / "a.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row(500)) + "\n")
    with pytest.raises(SystemExit, match="train_data_sha256"):
        T.train(args_for(more, paused, "--run-name", "p", "--resume"))
    ByteBPETokenizer.build_from_texts(["completely different corpus " * 30, "other words here " * 30], vocab_size=300).save(str(more / "tokenizer" / "bpe.json"))
    shutil.copyfile(world / "train" / "a.jsonl", more / "train" / "a.jsonl")
    with pytest.raises(SystemExit, match="tokenizer_sha256"):
        T.train(args_for(more, paused, "--run-name", "p", "--resume"))


def test_lengthening_a_run_is_possible_but_only_on_purpose(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "x", "--stop-after-epoch", "2"))
    with pytest.raises(SystemExit, match="extend-schedule"):
        T.train(args_for(world, tmp_path, "--run-name", "x", "--resume", "--epochs", "6"))
    T.train(args_for(world, tmp_path, "--run-name", "x", "--resume", "--epochs", "6", "--extend-schedule", "--stop-after-epoch", "3"))
    assert json.loads((tmp_path / "x" / "run_status.json").read_text())["epoch"] == 3


def test_existing_run_is_never_overwritten(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "keep", "--epochs", "1"))
    with pytest.raises(SystemExit, match="already holds"):
        T.train(args_for(world, tmp_path, "--run-name", "keep", "--epochs", "1"))
    T.train(args_for(world, tmp_path, "--run-name", "keep", "--epochs", "1", "--fresh"))
    assert any(p.name.startswith("keep_archived_") for p in tmp_path.iterdir())


def test_a_better_best_checkpoint_is_not_lost_when_resuming_behind_it(world, tmp_path, capsys):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "g", "--stop-after-epoch", "2"))
    run = tmp_path / "g"
    card = read_card(run)
    card["val_loss"], card["saved_epoch"] = 0.001, 2                    # as if epoch 2's best was saved but the crash came before its resume save
    (run / "model_card.json").write_text(json.dumps(card))
    write_manifest(run, ["best_weights.safetensors", "model_card.json", "tokenizer_snapshot.json"], MANIFEST)
    T.train(args_for(world, tmp_path, "--run-name", "g", "--resume", "--stop-after-epoch", "3"))
    assert "was newer than the resume point" in capsys.readouterr().out
    assert read_card(run)["val_loss"] == 0.001                           # epoch 3 (worse) did not overwrite it


def test_stale_default_warning_is_loud_saved_and_fatal_under_strict(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    big = ["--preset", "base", "--epochs", "1", "--n-layer", "2"]
    with pytest.raises(SystemExit, match="--strict"):
        T.train(args_for(world, tmp_path, "--run-name", "w", *big, "--strict"))
    T.train(args_for(world, tmp_path, "--run-name", "w2", *big))
    assert "parameters per token" in (tmp_path / "w2" / "warnings.txt").read_text(encoding="utf-8")


# ═════════════════════════════════════════════════════════════════════════ checkpoint integrity

def test_damaged_resume_checkpoints_are_skipped_loudly_and_best_is_verified(world, tmp_path, capsys):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "c", "--epochs", "3"))
    run = tmp_path / "c"
    newest = find_latest_resume(run)
    (newest / "weights.safetensors").write_bytes(b"garbage")
    older = find_latest_resume(run)
    assert older is not None and older != newest and "skipping damaged" in capsys.readouterr().out
    assert any(problems for _, _, problems in list_resumes(run))
    shutil.copy(run / "best_weights.safetensors", run / "backup.bin")
    (run / "best_weights.safetensors").write_bytes(b"garbage")
    with pytest.raises(ValueError, match="damaged"):
        load_trained_model(run)
    assert check_manifest(run, MANIFEST)


def test_a_checkpoint_from_before_manifests_still_loads(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "old", "--epochs", "1"))
    run = tmp_path / "old"
    (run / MANIFEST).unlink()
    model, card = load_trained_model(run)
    assert model.num_params() == card["parameters"] and verify_best(run)[0].startswith("legacy")


# ═════════════════════════════════════════════════════════════════════════ run manager

@pytest.fixture()
def runs(world, tmp_path):  # Time: O(E*N)  Space: O(P)
    T.train(args_for(world, tmp_path, "--run-name", "a", "--epochs", "2"))
    T.train(args_for(world, tmp_path, "--run-name", "b", "--epochs", "2", "--norm", "rmsnorm"))
    return tmp_path


def run_cli(root: Path, *argv: str) -> int:  # Time: O(S)  Space: O(S)
    return teo_runs.main(["--checkpoint-root", str(root), *argv])


def test_list_status_and_compare(runs, capsys):  # Time: O(S)  Space: O(S)
    assert run_cli(runs, "list") == 0
    out = capsys.readouterr().out
    assert "a " in out and "b " in out and "finished" in out and "rmsnorm" in out
    assert run_cli(runs, "status", "a") == 0 and "Last epochs" in capsys.readouterr().out
    assert run_cli(runs, "compare", "a", "b") == 0
    out = capsys.readouterr().out
    assert "arch.norm" in out and "directly comparable" in out           # same data + tokenizer -> a real verdict
    with pytest.raises(SystemExit, match="No run named"):
        run_cli(runs, "status", "nope")


def test_compare_refuses_to_crown_a_winner_on_different_data(world, runs, tmp_path_factory, capsys):  # Time: O(E*N)  Space: O(P)
    other = tmp_path_factory.mktemp("otherdata") / "datasets"
    shutil.copytree(world, other)
    with open(other / "train" / "a.jsonl", "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(row(i)) + "\n" for i in range(900, 960)))     # enough rows that some land in validation
    T.train(args_for(other, runs, "--run-name", "c", "--epochs", "1"))
    run_cli(runs, "compare", "a", "c")
    assert "NOT comparable" in capsys.readouterr().out


def test_verify_detects_damage(runs, capsys):  # Time: O(S)  Space: O(S)
    assert run_cli(runs, "verify", "a") == 0
    (runs / "a" / "best_weights.safetensors").write_bytes(b"x")
    assert run_cli(runs, "verify", "a") == 1 and "DAMAGED" in capsys.readouterr().out


def test_promote_copies_verifies_archives_and_refuses_unsafe_targets(runs, capsys):  # Time: O(S)  Space: O(S)
    assert run_cli(runs, "promote", "a", "--yes") == 0
    served = runs / "transformer"
    model, card = load_trained_model(served)
    assert card["training"]["run_name"] == "a" and (served / "promoted_from.json").exists() and not (served / "resume").exists()
    assert run_cli(runs, "promote", "b", "--yes") == 0                   # replacing keeps the previous model
    assert load_trained_model(served)[1]["training"]["run_name"] == "b" and any((served / "_previous").iterdir())
    (runs / "b" / "best_weights.safetensors").write_bytes(b"x")
    with pytest.raises(SystemExit, match="Refusing to promote"):
        run_cli(runs, "promote", "b", "--yes", "--to", "slot2")
    with pytest.raises(SystemExit, match="training run"):                # target holds a training run
        run_cli(runs, "promote", "a", "--yes", "--to", "b")
    assert not (runs / "slot2").exists()


def test_clean_tmp_and_doctor(world, tmp_path, capsys):  # Time: O(S)  Space: O(S)
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / ".tmp_best_weights.safetensors").write_bytes(b"half")
    assert run_cli(tmp_path, "clean-tmp") == 0 and not list(tmp_path.glob("**/.tmp_*"))
    ok = ["doctor", "--data-root", str(world), "--checkpoint-root", str(tmp_path), "--preset", "tiny", "--n-layer", "1", "--n-embd", "32", "--n-head", "2", "--max-seq-len", "64"]
    assert teo_runs.main(ok) == 0 and "READY" in capsys.readouterr().out
    assert teo_runs.main([*ok, "--grad-clip", "0"]) == 1 and "NOT READY" in capsys.readouterr().out
    assert teo_runs.main([*ok, "--max-seq-len", "20"]) == 0 and "CUT" in capsys.readouterr().out    # truncation is called out
    empty = tmp_path / "nodata"
    (empty / "train").mkdir(parents=True)
    assert teo_runs.main(["doctor", "--data-root", str(empty), "--checkpoint-root", str(tmp_path)]) == 1


# ═════════════════════════════════════════════════════════════════════════ engine

def test_engine_reports_a_generation_failure_instead_of_claiming_the_brain_is_untrained(tmp_path):  # Time: O(1)  Space: O(1)
    from core.teo_engine import TeoEngine

    class Broken:
        cfg = type("C", (), {"max_seq_len": 32})()
        def num_params(self): return 1  # noqa: E704
        def generate(self, *a, **k): raise IndexError("index out of range in self")  # noqa: E704

    class Tok:
        def encode(self, text): return [5, 6]  # noqa: E704
        def decode(self, ids): return ""  # noqa: E704

    engine = TeoEngine(model_dir=tmp_path)
    engine.gpt, engine.gpt_tokenizer = Broken(), Tok()
    reply = engine.get_response("hi")
    assert "generating a reply failed" in reply and "IndexError" in reply and "not trained" not in reply.lower().replace("not an untrained", "")
    assert engine.status()["last_error"].startswith("IndexError")
