"""
teo_engine.py
-------------
The ONE file the app touches to talk to Teo's brain.
Everything upstream (routes/chat.py) only ever calls engine.get_response().
Everything downstream (tokenizer, LSTM, future Transformer) changes freely
without anything in app/ ever needing to change.

Why a class and not a function (Phase 1 was a bare function — flagged in
review: "teo_engine.py Is Stateless"):
A real model needs to load weights and a tokenizer ONCE, keep them in
memory, and optionally see conversation history. A pure function can't
hold that state between calls. A singleton instance can.

Current status: two brains can be plugged in, tried in this order:
  1. Toy Teo — the transformer in ai/transformer/, trained by
     ai/training/train_transformer.py, saved in checkpoints/transformer/.
  2. The legacy NumPy LSTM (checkpoints/best_weights.npz).
If neither exists (or loading fails), the engine runs in placeholder mode and
says so honestly rather than pretending to be smarter than it is. A checkpoint
that EXISTS but cannot be loaded is reported with the reason, never hidden.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent.parent
MODEL_DIR = ROOT / "ai" / "training" / "checkpoints"
TOKENIZER_PATH = ROOT / "datasets" / "tokenizer" / "vocab.json"
TRANSFORMER_DIR = MODEL_DIR / "transformer"
CARD_PATH = MODEL_DIR / "model_card.json"
WEIGHTS_PATH = MODEL_DIR / "best_weights.npz"
START, EOS, SEP = 2, 3, 4


class TeoEngine:
    """
    Singleton-style engine. Instantiated once at import time (see `engine`
    at the bottom of this file) so weights/tokenizer load only once per
    process, not once per request.
    """

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        # model_dir defaults to ai/training/checkpoints. Tests point it at a temporary folder so they
        # never depend on (or get fooled by) whatever happens to be trained in the real one.
        self.model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
        self.transformer_dir = self.model_dir / "transformer"
        self.card_path = self.model_dir / "model_card.json"
        self.weights_path = self.model_dir / "best_weights.npz"
        self.tokenizer = None
        self.lstm = None
        self.dense = None
        self.gpt = None              # TeoGPT (Toy Teo)
        self.gpt_tokenizer = None    # the tokenizer that model was trained with (BPE or char)
        self.load_error: Optional[str] = None
        self.last_error: Optional[str] = None      # last failure while GENERATING (the model itself loaded fine)
        self._load_attempted = False
        self._try_load()

    def _try_load_transformer(self) -> None:
        """Load Toy Teo if a trained checkpoint exists. Needs torch + safetensors; absent -> placeholder mode."""
        if not (self.transformer_dir / "best_weights.safetensors").exists():
            return
        try:
            sys.path.insert(0, str(ROOT / "ai" / "training"))
            from checkpoint_io import load_trained_model, load_tokenizer_for
            self.gpt, card = load_trained_model(self.transformer_dir)
            self.gpt_tokenizer = load_tokenizer_for(card, self.transformer_dir)
        except Exception as exc:
            self.gpt = None
            self.gpt_tokenizer = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def _try_load(self) -> None:
        """Attempt to load a trained model + tokenizer. Safe no-op if absent."""
        self._load_attempted = True

        self._try_load_transformer()
        if self.gpt is not None:
            return

        if TOKENIZER_PATH.exists():
            sys.path.insert(0, str(ROOT / "ai" / "tokenizer"))
            from tokenizer import CharTokenizer
            self.tokenizer = CharTokenizer.load(str(TOKENIZER_PATH))

        if self.card_path.exists() and self.weights_path.exists():
            try:
                sys.path.insert(0, str(ROOT / "ai" / "nanonet"))
                from nanonet.layers.lstm import LSTM
                from nanonet.layers.dense import Dense
                from nanonet.utils.io import load_weights

                with open(self.card_path, encoding="utf-8") as f:
                    card = json.load(f)

                arch = card["architecture"]
                if "embed_dim" in arch:
                    # The checkpoint was trained WITH an Embedding layer (train_language_model.py);
                    # the LSTM path below feeds one-hot vectors, so the shapes can never match, and
                    # load_weights() does not check them. Say so instead of "loading" a model that can't speak.
                    self.load_error = (
                        f"legacy checkpoint {arch.get('type')} uses an Embedding layer, which this engine's "
                        f"one-hot LSTM path cannot run. Train Toy Teo instead: python ai/training/train_transformer.py"
                    )
                    return
                self.lstm = LSTM(
                    input_size=arch["vocab_size"],
                    hidden_size=arch["hidden_size"],
                    return_sequences=True,
                )
                self.dense = Dense(arch["hidden_size"], arch["vocab_size"])
                load_weights([self.lstm, self.dense], str(self.weights_path))
                self.lstm.eval()
                self.dense.eval()
            except Exception:
                self.lstm = None
                self.dense = None

    def is_model_loaded(self) -> bool:
        return self.gpt is not None or (self.lstm is not None and self.dense is not None)

    def status(self) -> dict:
        """Which brain is actually answering. Anything that claims 'a trained model is loaded' should
        check this, not just that a reply came back: placeholder text is also a non-empty string."""
        if self.gpt is not None:
            return {"loaded": True, "kind": "transformer", "parameters": self.gpt.num_params(), "reason": None,
                    "last_error": self.last_error}
        if self.lstm is not None and self.dense is not None:
            return {"loaded": True, "kind": "legacy_lstm", "parameters": None, "reason": None}
        return {"loaded": False, "kind": None, "parameters": None, "reason": self.load_error}

    def _generate_transformer(self, user_message: str, max_tokens: int, temperature: float) -> str:
        tok = self.gpt_tokenizer
        room = self.gpt.cfg.max_seq_len - 8          # always leave a few positions for the answer
        prefix_ids = [START] + tok.encode(user_message)[:room] + [SEP]
        new_ids = self.gpt.generate(prefix_ids, max_new_tokens=max_tokens, temperature=temperature, top_k=40)
        return tok.decode(new_ids).strip()

    def _one_hot_sequence(self, ids: list[int], vocab_size: int):
        import numpy as np
        out = np.zeros((1, len(ids), vocab_size), dtype=np.float32)
        for t, idx in enumerate(ids):
            out[0, t, idx] = 1.0
        return out

    def _sample_token(self, logits, temperature: float = 0.8, greedy: bool = False) -> int:
        import numpy as np
        if greedy:
            return int(np.argmax(logits))
        scaled = logits / max(temperature, 1e-6)
        shifted = scaled - scaled.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        return int(np.random.choice(len(probs), p=probs))

    def _generate(self, user_message: str, max_tokens: int = 300, temperature: float = 0.8) -> str:
        if self.gpt is not None:
            return self._generate_transformer(user_message, max_tokens, temperature)

        import numpy as np
        if self.tokenizer is None or self.lstm is None or self.dense is None:
            raise RuntimeError("Model is not usable")

        V = self.tokenizer.vocab_size
        prefix_ids = [START] + self.tokenizer.encode_chars(user_message) + [SEP]
        generated_ids: list[int] = []

        try:
            for _ in range(max_tokens):
                current_ids = prefix_ids + generated_ids
                x = self._one_hot_sequence(current_ids, V)
                lstm_out = self.lstm.forward(x)
                last_hidden = lstm_out[0, -1, :][np.newaxis, :]
                logits = self.dense.forward(last_hidden)[0]
                next_id = self._sample_token(logits, temperature=temperature)

                if next_id == EOS:
                    break
                if next_id == 0:  # PAD
                    continue
                generated_ids.append(next_id)

            return self.tokenizer.decode(generated_ids)
        except Exception as exc:
            raise RuntimeError("Generation failed") from exc

    def get_response(self, user_message: str, history: Optional[list] = None) -> str:
        """
        history: list of {"role": "user"|"teo", "content": str}, most recent last.
        Ignored until Phase 2 (Memory Layer) actually uses it — accepted now
        so the contract doesn't change later (see architecture.md Phase 2).
        """
        if self.is_model_loaded():
            try:
                reply = self._generate(user_message)
                self.last_error = None
                return reply
            except Exception as exc:
                # A loaded model that fails while generating is a BUG, not an untrained model. Say so, and keep
                # the real cause (status()["last_error"] + the server log) instead of hiding it behind placeholder text.
                self.last_error = f"{type(exc).__name__}: {exc}"
                logging.getLogger(__name__).exception("Teo failed to generate a reply")
                return (
                    "A trained model is loaded, but generating a reply failed "
                    f"({self.last_error}). This is an inference error, not an untrained brain — "
                    "see the server log for the traceback."
                )

        if self.load_error is not None:
            return f"A trained checkpoint exists but could not be used — {self.load_error}"

        if self.card_path.exists() and not self.weights_path.exists():
            return (
                "Model card found but weights are missing. "
                "Run: python ai/training/train_language_model.py"
            )

        return (
            "Accepted. Brain's not trained yet — you're talking to placeholder Teo. "
            "Tokenizer + language-model training loop are in ai/training/. "
            "Run that, drop a checkpoint in ai/training/checkpoints/, and I wake up."
        )


# Single shared instance — import this, not the class, from routes/chat.py
engine = TeoEngine()


def get_response(user_message: str, history: Optional[list] = None) -> str:
    """Thin backward-compatible wrapper so existing imports don't break."""
    return engine.get_response(user_message, history)
