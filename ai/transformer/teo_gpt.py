"""
ai/transformer/teo_gpt.py

TeoGPT — Teo's decoder-only transformer language model, plain PyTorch.
With the default config it is still the PyTorch twin of nanonet's TransformerEncoderLayer
(pre-norm, learned positions, 4x ReLU feed-forward, LayerNorm). Every modern variant is a
config switch (see teo_config.py), so changing the model is editing one JSON value, not code:

    pos_encoding  learned | rope        norm  layernorm | rmsnorm        ffn  mlp | swiglu
    n_kv_head     grouped-query attention                               attn_impl  manual | sdpa

Architecture (pre-norm: normalisation BEFORE each sub-block, more stable than post-norm):

    token ids (B, T)
      → Embedding(vocab, d) [+ Embedding(position, d) when positions are "learned"] → Dropout
      → N × Block:
            x = x + Dropout( Attention( Norm(x) ) )        causal, multi-head (rotary positions if "rope")
            x = x + Dropout( FFN( Norm(x) ) )              mlp: d → 4d → d      swiglu: gated, ~8d²
      → Norm → Linear(d → vocab)                           logits (B, T, vocab)
      → cross-entropy on the ASSISTANT span only           (loss_mask)

Choices made on purpose (docs/PRINCIPLES.md #3, simplicity before cleverness):
  - attn_impl="manual" writes attention out by hand (scores, mask, softmax, weighted sum) so every
    step can be inspected. attn_impl="sdpa" calls PyTorch's fused kernel: same maths, faster and far
    less memory on long sequences. A test proves the two agree.
  - Output layer NOT tied to the input embedding (simpler saving/loading).
  - Right-padded batches need no padding mask: a causal model never lets a real token look at a
    LATER position, and the loss mask ignores the pad positions.
  - Generation uses a key/value cache: each new token costs one position, not the whole window.
    A test proves cached and uncached generation produce the same tokens.

Example:
    >>> cfg   = TeoGPTConfig.from_preset("small", vocab_size=1024)
    >>> model = TeoGPT(cfg)
    >>> logits, loss = model(x, targets=y, loss_mask=mask)   # x, y: (B, T) int64; mask: (B, T) bool
"""

from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from teo_config import EOS, PAD, SEP, START, UNK, TeoGPTConfig

# Ids that must never be generated: <PAD>, <UNK>, <START>, <SEP>. Only <EOS> ends a reply.
DEFAULT_BANNED_IDS = (PAD, UNK, START, SEP)


class RMSNorm(nn.Module):
    """x / rms(x) * gain. LayerNorm without the mean-subtraction and bias: cheaper, as stable in practice."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:  # Time: O(d)  Space: O(d)
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # Time: O(B*T*d)  Space: O(B*T*d)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def make_norm(cfg: TeoGPTConfig) -> nn.Module:  # Time: O(d)  Space: O(d)
    return RMSNorm(cfg.n_embd) if cfg.norm == "rmsnorm" else nn.LayerNorm(cfg.n_embd)


def rope_tables(head_dim: int, max_seq_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:  # Time: O(L*hd)  Space: O(L*hd)
    """cos/sin for every position and every rotating pair of channels: (max_seq_len, head_dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:  # Time: O(B*h*T*hd)  Space: O(B*h*T*hd)
    """Rotate each (x1, x2) channel pair by an angle that grows with position. x: (B, heads, T, head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TeoGPTConfig) -> None:  # Time: O(L^2 + d^2)  Space: O(L^2 + d^2)
        super().__init__()
        self.n_head, self.kv_heads, self.head_dim = cfg.n_head, cfg.kv_heads, cfg.head_dim
        self.impl = cfg.attn_impl
        kv_dim = cfg.kv_heads * cfg.head_dim
        self.split_sizes = [cfg.n_embd, kv_dim, kv_dim]
        self.qkv  = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * kv_dim)   # queries, keys, values in one matmul
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)                # mixes the heads back together
        self.attn_drop  = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # Lower-triangular matrix: position t may look at positions 0..t and nothing later.
        # persistent=False keeps it out of the saved weights; it is rebuilt on load.
        causal = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).to(torch.bool)
        self.register_buffer("causal_mask", causal.view(1, 1, cfg.max_seq_len, cfg.max_seq_len), persistent=False)

    def forward(self, x: torch.Tensor, rope=None, past=None, use_cache: bool = False):  # Time: O(B*T^2*d)  Space: O(B*h*T^2)
        B, T, C = x.shape
        if past is not None and T != 1:
            raise ValueError(f"CausalSelfAttention: with a key/value cache, feed exactly one new token at a time. Got {T}. "
                             f"Example: model.forward_step(ids[:, -1:], past)")
        q, k, v = self.qkv(x).split(self.split_sizes, dim=2)
        # (B, T, C) → (B, heads, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:                                   # rotate BEFORE caching: cached keys keep their own positions
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        present = (k, v) if use_cache else None
        if self.kv_heads != self.n_head:                       # grouped-query attention: each kv head serves a group of query heads
            rep = self.n_head // self.kv_heads
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        if self.impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0,
                                                 is_causal=past is None)
        else:
            # How much should each position look at each earlier position?
            # Dividing by sqrt(head_dim) keeps the scores from growing with width,
            # which would push softmax into a flat, no-gradient corner.
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)      # (B, heads, T, T_total)
            if past is None:
                scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
            out = self.attn_drop(F.softmax(scores, dim=-1)) @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)                   # back to (B, T, C)
        return self.resid_drop(self.proj(out)), present


class FeedForward(nn.Module):
    def __init__(self, cfg: TeoGPTConfig) -> None:  # Time: O(d*h)  Space: O(d*h)
        super().__init__()
        h = cfg.ffn_hidden
        self.gated = cfg.ffn == "swiglu"
        self.fc   = nn.Linear(cfg.n_embd, 2 * h if self.gated else h)   # swiglu: gate and value in one matmul
        self.act  = nn.ReLU() if cfg.activation == "relu" else nn.GELU()
        self.proj = nn.Linear(h, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # Time: O(B*T*d*h)  Space: O(B*T*h)
        if self.gated:
            gate, value = self.fc(x).chunk(2, dim=-1)
            return self.drop(self.proj(F.silu(gate) * value))
        return self.drop(self.proj(self.act(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: TeoGPTConfig) -> None:  # Time: O(L^2 + d^2)  Space: O(L^2 + d^2)
        super().__init__()
        self.ln1  = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2  = make_norm(cfg)
        self.ffn  = FeedForward(cfg)

    def forward(self, x: torch.Tensor, rope=None, past=None, use_cache: bool = False):  # Time: O(B*T^2*d)  Space: O(B*h*T^2)
        # Residual connections: the signal (and its gradient) can always flow
        # straight through; each sub-block only has to learn a correction.
        attn_out, present = self.attn(self.ln1(x), rope, past, use_cache)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x, present


class TeoGPT(nn.Module):
    def __init__(self, cfg: TeoGPTConfig) -> None:  # Time: O(P)  Space: O(P)
        super().__init__()
        self.cfg = cfg
        self.wte  = nn.Embedding(cfg.vocab_size, cfg.n_embd)                                   # token embedding
        self.wpe  = nn.Embedding(cfg.max_seq_len, cfg.n_embd) if cfg.pos_encoding == "learned" else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks  = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f    = make_norm(cfg)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.pos_encoding == "rope":
            cos, sin = rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = self.rope_sin = None

        self.apply(self._init_weights)
        # Residual-branch outputs are summed N times; shrinking their initial scale
        # by 1/sqrt(2N) keeps the variance of the residual stream from growing with depth.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:  # Time: O(P_module)  Space: O(1)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _run(self, idx: torch.Tensor, past, use_cache: bool):  # Time: O(N*B*T^2*d)  Space: O(B*T*d + N*B*h*T*hd)
        B, T = idx.shape
        offset = 0 if past is None else past[0][0].shape[2]
        if T > self.cfg.max_seq_len:
            raise ValueError(
                f"TeoGPT.forward: sequence length must be <= max_seq_len ({self.cfg.max_seq_len}). "
                f"Got {T}. Example: cut the input with ids[-{self.cfg.max_seq_len}:] or train with a larger --max-seq-len."
            )
        if offset + T > self.cfg.max_seq_len:
            raise ValueError(f"TeoGPT: cache ({offset}) + new tokens ({T}) exceeds max_seq_len ({self.cfg.max_seq_len}). "
                             f"Start a fresh window (generate() does this for you).")
        x = self.wte(idx)
        if self.wpe is not None:
            x = x + self.wpe(torch.arange(offset, offset + T, device=idx.device))
        x = self.drop(x)
        rope = None if self.rope_cos is None else (self.rope_cos[offset:offset + T], self.rope_sin[offset:offset + T])
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block(x, rope, None if past is None else past[i], use_cache)
            presents.append(present)
        return self.lm_head(self.ln_f(x)), (presents if use_cache else None)               # (B, T, vocab)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:  # Time: O(N*B*T^2*d)  Space: O(B*T*(d+vocab))
        """idx, targets: (B, T) int64. loss_mask: (B, T) bool, True = count this position in the loss."""
        B, T = idx.shape
        logits, _ = self._run(idx, None, False)
        if targets is None:
            return logits, None
        per_token = F.cross_entropy(
            logits.view(-1, self.cfg.vocab_size), targets.reshape(-1), reduction="none"
        ).view(B, T)
        mask = torch.ones_like(per_token) if loss_mask is None else loss_mask.to(per_token.dtype)
        loss = (per_token * mask).sum() / mask.sum().clamp(min=1.0)           # mean over assistant tokens only
        return logits, loss

    def forward_step(self, idx: torch.Tensor, past=None):  # Time: O(N*B*T*L*d)  Space: O(N*B*kv*L*hd)
        """Inference with a key/value cache. First call: the whole prefix, past=None. After that: ONE new
        token at a time plus the `past` returned by the previous call. Returns (logits, new_past)."""
        return self._run(idx, past, True)

    # ── Inspection (docs/PRINCIPLES.md #6: every computation is inspectable) ──

    def num_params(self) -> int:  # Time: O(#tensors)  Space: O(1)
        return sum(p.numel() for p in self.parameters())

    def parameter_table(self) -> list[tuple[str, tuple[int, ...], int]]:  # Time: O(#tensors)  Space: O(#tensors)
        return [(name, tuple(p.shape), p.numel()) for name, p in self.named_parameters()]

    # ── Generation ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(
        self,
        prefix_ids: list[int],
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 40,
        greedy: bool = False,
        stop_id: int | None = EOS,
        banned_ids: tuple[int, ...] = DEFAULT_BANNED_IDS,
    ) -> list[int]:  # Time: O(T*N*L*d + n*N*L*d)  Space: O(N*kv*L*hd)
        """Continue `prefix_ids` one token at a time. Returns ONLY the new ids (stop token excluded).
        Uses a key/value cache. When prefix + reply outgrow max_seq_len the window slides: the oldest
        tokens are dropped and the cache is rebuilt (the model only ever sees max_seq_len tokens)."""
        if not prefix_ids:
            raise ValueError("TeoGPT.generate: prefix_ids is empty. Example: [START] + tokenizer.encode(text) + [SEP]")
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        limit = self.cfg.max_seq_len
        window = list(prefix_ids)[-limit:]
        logits, past = self.forward_step(torch.tensor([window], dtype=torch.long, device=device))
        new_ids: list[int] = []
        for _ in range(max_new_tokens):
            step_logits = logits[0, -1, :].clone()
            for banned in banned_ids:
                if banned < step_logits.numel():
                    step_logits[banned] = float("-inf")
            if greedy:
                nxt = int(torch.argmax(step_logits))
            else:
                step_logits = step_logits / max(temperature, 1e-6)
                if top_k and top_k < step_logits.numel():
                    cutoff = torch.topk(step_logits, top_k).values[-1]
                    step_logits = step_logits.masked_fill(step_logits < cutoff, float("-inf"))
                nxt = int(torch.multinomial(F.softmax(step_logits, dim=-1), 1))
            if stop_id is not None and nxt == stop_id:
                break
            new_ids.append(nxt)
            window.append(nxt)
            if len(window) > limit:                              # slide the window, rebuild the cache
                window = window[-limit:]
                logits, past = self.forward_step(torch.tensor([window], dtype=torch.long, device=device))
            else:
                logits, past = self.forward_step(torch.tensor([[nxt]], dtype=torch.long, device=device), past)
        self.train(was_training)
        return new_ids
