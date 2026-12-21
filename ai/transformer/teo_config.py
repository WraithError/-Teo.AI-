"""
ai/transformer/teo_config.py

TeoGPTConfig — every number that defines the shape of Teo's transformer.
Pure Python (no torch import) so it can be validated, saved in model_card.json
and tested anywhere.

Validation runs in __post_init__, i.e. BEFORE a single weight is allocated, and
every failure says what is wrong, the rule, the value it got, and a working
example (docs/PRINCIPLES.md #7: fail loudly instead of silently).

Architecture switches (all default to the original Toy Teo, so old checkpoints load unchanged):
    pos_encoding  learned | rope        learned position table, or rotary (no position weights at all)
    norm          layernorm | rmsnorm   RMSNorm: cheaper, no bias/mean
    ffn           mlp | swiglu          mlp uses `activation`; swiglu is the gated Llama-style block
    n_kv_head     None | divisor of n_head   grouped-query attention: fewer key/value heads, smaller KV cache
    attn_impl     manual | sdpa         HOW attention is computed (same weights, same maths): manual is
                                        inspectable, sdpa is PyTorch's fused kernel (faster, less memory)
Change a switch = a different model: it needs a new run (the resume check refuses to mix them).
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from typing import Optional

# Three sizes. "small" is the default because the dataset is small: a model with
# far more parameters than there are training tokens just memorises the data.
# Parameter counts assume vocab_size=1024, max_seq_len=320.
PRESETS: dict[str, dict[str, int]] = {
    "tiny":  dict(n_layer=2, n_head=4, n_embd=128),   # ~0.6 M  — pipeline checks, CPU
    "small": dict(n_layer=4, n_head=4, n_embd=256),   # ~3.6 M  — default for 400-ish samples
    "base":  dict(n_layer=6, n_head=6, n_embd=384),   # ~11 M   — once the dataset passes ~5,000 samples
}

ACTIVATIONS = ("relu", "gelu")
POS_ENCODINGS = ("learned", "rope")
NORMS = ("layernorm", "rmsnorm")
FFNS = ("mlp", "swiglu")
ATTN_IMPLS = ("manual", "sdpa")

# The special token ids are the same in CharTokenizer and ByteBPETokenizer (a test checks both).
# Defined here, once, so the model never has its own copy that could drift.
PAD, UNK, START, EOS, SEP = 0, 1, 2, 3, 4


def _fail(name: str, constraint: str, got, example: str) -> None:  # Time: O(1)  Space: O(1)
    raise ValueError(f"TeoGPTConfig.{name}: {constraint}. Got {got!r}. Example: {example}")


@dataclass
class TeoGPTConfig:
    vocab_size:   int
    max_seq_len:  int   = 320        # covers the longest exchange in the current dataset (285 BPE tokens)
    n_layer:      int   = 4
    n_head:       int   = 4
    n_embd:       int   = 256
    dropout:      float = 0.2
    activation:   str   = "relu"     # used by ffn="mlp"; nanonet's TransformerEncoderLayer uses relu
    pos_encoding: str   = "learned"
    norm:         str   = "layernorm"
    ffn:          str   = "mlp"
    n_kv_head:    Optional[int] = None   # None = same as n_head (ordinary multi-head attention)
    rope_base:    float = 10000.0
    attn_impl:    str   = "manual"

    def __post_init__(self) -> None:  # Time: O(1)  Space: O(1)
        for name in ("vocab_size", "max_seq_len", "n_layer", "n_head", "n_embd"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                _fail(name, "must be an integer >= 1", value, f"TeoGPTConfig(vocab_size=1024, {name}=4)")
        if self.n_embd % self.n_head != 0:
            _fail("n_head", f"must divide n_embd ({self.n_embd}) evenly, so every head gets the same width",
                  self.n_head, "TeoGPTConfig(vocab_size=1024, n_embd=256, n_head=4)")
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool) or not 0.0 <= self.dropout < 1.0:
            _fail("dropout", "must be in [0, 1)", self.dropout, "TeoGPTConfig(vocab_size=1024, dropout=0.2)")
        for name, allowed in (("activation", ACTIVATIONS), ("pos_encoding", POS_ENCODINGS), ("norm", NORMS),
                              ("ffn", FFNS), ("attn_impl", ATTN_IMPLS)):
            if getattr(self, name) not in allowed:
                _fail(name, f"must be one of {allowed}", getattr(self, name), f"TeoGPTConfig(vocab_size=1024, {name}={allowed[-1]!r})")
        if self.n_kv_head is not None:
            if isinstance(self.n_kv_head, bool) or not isinstance(self.n_kv_head, int) or self.n_kv_head < 1:
                _fail("n_kv_head", "must be None or an integer >= 1", self.n_kv_head, "TeoGPTConfig(vocab_size=1024, n_head=4, n_kv_head=2)")
            if self.n_head % self.n_kv_head != 0:
                _fail("n_kv_head", f"must divide n_head ({self.n_head}) evenly: each key/value head serves a whole group of query heads",
                      self.n_kv_head, "TeoGPTConfig(vocab_size=1024, n_head=4, n_kv_head=2)")
        if self.pos_encoding == "rope" and (self.n_embd // self.n_head) % 2 != 0:
            _fail("pos_encoding", f"rope needs an even head width (n_embd/n_head = {self.n_embd // self.n_head})",
                  self.pos_encoding, "TeoGPTConfig(vocab_size=1024, n_embd=256, n_head=4, pos_encoding='rope')")
        if not isinstance(self.rope_base, (int, float)) or isinstance(self.rope_base, bool) or self.rope_base <= 1:
            _fail("rope_base", "must be a number > 1", self.rope_base, "TeoGPTConfig(vocab_size=1024, rope_base=10000.0)")

    # ── derived sizes (one place, so model code and parameter estimates cannot disagree) ──

    @property
    def kv_heads(self) -> int:  # Time: O(1)  Space: O(1)
        return self.n_head if self.n_kv_head is None else self.n_kv_head

    @property
    def head_dim(self) -> int:  # Time: O(1)  Space: O(1)
        return self.n_embd // self.n_head

    @property
    def ffn_hidden(self) -> int:  # Time: O(1)  Space: O(1)
        """mlp: 4d. swiglu: ~8d/3 rounded up to a multiple of 8, so both have about 8d^2 weights."""
        if self.ffn == "mlp":
            return 4 * self.n_embd
        return ((int(8 * self.n_embd / 3) + 7) // 8) * 8

    def estimate_params(self) -> int:  # Time: O(1)  Space: O(1)
        """Exact parameter count without building the model (used by `teo_runs.py doctor`)."""
        d, v, kv = self.n_embd, self.vocab_size, self.kv_heads * self.head_dim
        norm = d if self.norm == "rmsnorm" else 2 * d
        attn = d * (d + 2 * kv) + (d + 2 * kv) + d * d + d            # qkv + proj, with biases
        h = self.ffn_hidden
        ffn = (d * h + h + h * d + d) if self.ffn == "mlp" else (d * 2 * h + 2 * h + h * d + d)
        per_layer = 2 * norm + attn + ffn
        pos = self.max_seq_len * d if self.pos_encoding == "learned" else 0
        return v * d + pos + self.n_layer * per_layer + norm + d * v

    def describe(self) -> str:  # Time: O(1)  Space: O(1)
        kv = "" if self.kv_heads == self.n_head else f", {self.kv_heads} kv-heads"
        return (f"{self.n_layer}× Block({self.n_embd}, {self.n_head} heads{kv}, {self.ffn}"
                f"{'/' + self.activation if self.ffn == 'mlp' else ''}, {self.norm}, {self.pos_encoding} positions, "
                f"{self.attn_impl} attention)")

    # ── (de)serialisation: old model cards have fewer keys, new keys they don't know must fail loudly ──

    @classmethod
    def from_dict(cls, data: dict) -> "TeoGPTConfig":  # Time: O(k)  Space: O(k)
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k != "type"}
        unknown = sorted(set(clean) - known)
        if unknown:
            raise ValueError(f"Architecture has settings this code does not know: {unknown}. "
                             f"The checkpoint was made by a newer version of Teo; update the code, don't guess.")
        return cls(**clean)

    @classmethod
    def normalize(cls, data: dict) -> dict:  # Time: O(k)  Space: O(k)
        """A complete architecture dict (missing keys filled with today's defaults) for comparing old vs new."""
        return asdict(cls.from_dict({"vocab_size": data["vocab_size"], **data}))

    @classmethod
    def from_preset(cls, name: str, vocab_size: int, **overrides) -> "TeoGPTConfig":  # Time: O(k)  Space: O(k)
        if name not in PRESETS:
            _fail("preset", f"must be one of {sorted(PRESETS)}", name, "TeoGPTConfig.from_preset('small', vocab_size=1024)")
        values = {**PRESETS[name], **{k: v for k, v in overrides.items() if v is not None}}
        return cls(vocab_size=vocab_size, **values)
