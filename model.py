from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


class Predictor:
    """Inference-only predictor for the final name generator model (block_size=5)."""

    REQUIRED_KEYS = ("C", "W1", "b1", "W2", "b2", "stoi", "itos", "block_size")

    def __init__(self, weights_path: str = "weights.pt", device: str = "cpu") -> None:
        self.weights_path = Path(weights_path)
        self.device = torch.device(device)

        self._loaded = False
        self.C: torch.Tensor | None = None
        self.W1: torch.Tensor | None = None
        self.b1: torch.Tensor | None = None
        self.W2: torch.Tensor | None = None
        self.b2: torch.Tensor | None = None
        self.stoi: dict[str, int] | None = None
        self.itos: dict[int, str] | None = None
        self.block_size: int | None = None
        self.vocab_size: int | None = None

    def _load_weights(self) -> None:
        if self._loaded:
            return

        if not self.weights_path.exists():
            raise FileNotFoundError(f"weights file not found: {self.weights_path.resolve()}")

        checkpoint = torch.load(self.weights_path, map_location=self.device)
        if not isinstance(checkpoint, dict):
            raise ValueError("weights checkpoint must be a dict")

        missing = [k for k in self.REQUIRED_KEYS if k not in checkpoint]
        if missing:
            raise ValueError(f"missing required checkpoint keys: {missing}")

        self.C = checkpoint["C"].to(self.device)
        self.W1 = checkpoint["W1"].to(self.device)
        self.b1 = checkpoint["b1"].to(self.device)
        self.W2 = checkpoint["W2"].to(self.device)
        self.b2 = checkpoint["b2"].to(self.device)

        raw_stoi = checkpoint["stoi"]
        raw_itos = checkpoint["itos"]

        if not isinstance(raw_stoi, dict) or not isinstance(raw_itos, dict):
            raise ValueError("checkpoint 'stoi' and 'itos' must be dict objects")

        self.stoi = {str(k): int(v) for k, v in raw_stoi.items()}
        self.itos = {int(k): str(v) for k, v in raw_itos.items()}

        self.block_size = int(checkpoint["block_size"])
        if self.block_size != 5:
            raise ValueError(f"unsupported block_size={self.block_size}; expected 5")

        self._validate_shapes()
        self._loaded = True

    def _validate_shapes(self) -> None:
        assert self.C is not None
        assert self.W1 is not None
        assert self.b1 is not None
        assert self.W2 is not None
        assert self.b2 is not None
        assert self.stoi is not None
        assert self.itos is not None
        assert self.block_size is not None

        if self.C.ndim != 2:
            raise ValueError(f"C must be 2D, got shape={tuple(self.C.shape)}")

        vocab_size, embedding_size = self.C.shape

        expected_w1_in = self.block_size * embedding_size
        if self.W1.ndim != 2 or self.W1.shape[0] != expected_w1_in:
            raise ValueError(
                "W1 shape mismatch: "
                f"got {tuple(self.W1.shape)}, expected ({expected_w1_in}, hidden_size)"
            )

        hidden_size = self.W1.shape[1]

        if self.b1.ndim != 1 or self.b1.shape[0] != hidden_size:
            raise ValueError(
                "b1 shape mismatch: "
                f"got {tuple(self.b1.shape)}, expected ({hidden_size},)"
            )

        if self.W2.ndim != 2 or self.W2.shape != (hidden_size, vocab_size):
            raise ValueError(
                "W2 shape mismatch: "
                f"got {tuple(self.W2.shape)}, expected ({hidden_size}, {vocab_size})"
            )

        if self.b2.ndim != 1 or self.b2.shape[0] != vocab_size:
            raise ValueError(
                "b2 shape mismatch: "
                f"got {tuple(self.b2.shape)}, expected ({vocab_size},)"
            )

        if self.stoi.get(".") != 0:
            raise ValueError("stoi must map '.' to index 0")

        if self.itos.get(0) != ".":
            raise ValueError("itos must map index 0 to '.'")

        if len(self.stoi) != vocab_size or len(self.itos) != vocab_size:
            raise ValueError(
                "vocab mismatch between mappings and C: "
                f"len(stoi)={len(self.stoi)}, len(itos)={len(self.itos)}, C rows={vocab_size}"
            )

        self.vocab_size = vocab_size

    def _forward(self, context_tensor: torch.Tensor) -> torch.Tensor:
        assert self.C is not None
        assert self.W1 is not None
        assert self.b1 is not None
        assert self.W2 is not None
        assert self.b2 is not None

        emb = self.C[context_tensor]
        h = torch.tanh(emb.view(context_tensor.shape[0], -1) @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        return logits

    def _sample_one(self, generator: torch.Generator | None, max_len: int) -> str:
        assert self.block_size is not None
        assert self.itos is not None

        context = [0] * self.block_size
        out: list[int] = []

        for _ in range(max_len):
            context_tensor = torch.tensor([context], device=self.device)
            logits = self._forward(context_tensor)
            probs = F.softmax(logits, dim=1)

            ix = torch.multinomial(probs, num_samples=1, generator=generator).item()
            context = context[1:] + [ix]

            if ix == 0:
                break
            out.append(ix)

        return "".join(self.itos[i] for i in out)

    def predict(self, data: dict[str, Any]) -> list[str]:
        if not isinstance(data, dict):
            raise TypeError("data must be a dict")

        self._load_weights()

        num_samples = int(data.get("num_samples", 20))
        seed = data.get("seed", None)
        max_len = int(data.get("max_len", 32))

        if num_samples < 0:
            raise ValueError("num_samples must be >= 0")
        if max_len <= 0:
            raise ValueError("max_len must be > 0")
        if seed is not None and not isinstance(seed, int):
            raise TypeError("seed must be int or None")

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device.type)
            generator.manual_seed(seed)

        return [self._sample_one(generator, max_len=max_len) for _ in range(num_samples)]

    def predict_most_probable_name(
        self,
        first_letter: str,
        length: int,
        beam_width: int = 128,
        branch_factor: int = 10,
    ) -> str:
        """
        Build the most probable name with fixed first letter and fixed length.
        Beam search is used to keep runtime stable for larger lengths.
        """
        self._load_weights()

        if not isinstance(first_letter, str):
            raise TypeError("first_letter must be a string")
        first_letter = first_letter.strip().lower()
        if len(first_letter) != 1:
            raise ValueError("first_letter must contain exactly one character")
        if first_letter == ".":
            raise ValueError("first_letter cannot be '.'")
        assert self.stoi is not None
        assert self.itos is not None
        assert self.block_size is not None
        if first_letter not in self.stoi:
            raise ValueError(f"unsupported first_letter '{first_letter}'")

        if length <= 0:
            raise ValueError("length must be > 0")
        if beam_width <= 0:
            raise ValueError("beam_width must be > 0")
        if branch_factor <= 0:
            raise ValueError("branch_factor must be > 0")

        first_ix = self.stoi[first_letter]
        if first_ix == 0:
            raise ValueError("first_letter cannot map to terminal token")

        with torch.no_grad():
            start_context = [0] * self.block_size
            start_tensor = torch.tensor([start_context], device=self.device)
            first_logits = self._forward(start_tensor)
            first_log_probs = F.log_softmax(first_logits, dim=1)[0]
            first_score = float(first_log_probs[first_ix].item())

            context_after_first = start_context[1:] + [first_ix]
            beams: list[tuple[float, list[int], list[int]]] = [
                (first_score, context_after_first, [first_ix])
            ]

            vocab_size = len(self.stoi)
            per_node_topk = min(branch_factor, vocab_size - 1)

            for _ in range(1, length):
                next_beams: list[tuple[float, list[int], list[int]]] = []
                for score, context, seq in beams:
                    context_tensor = torch.tensor([context], device=self.device)
                    logits = self._forward(context_tensor)
                    log_probs = F.log_softmax(logits, dim=1)[0]

                    letter_log_probs = log_probs[1:]
                    top_vals, top_idx = torch.topk(letter_log_probs, k=per_node_topk)

                    for lp, idx_shifted in zip(top_vals.tolist(), top_idx.tolist()):
                        next_ix = idx_shifted + 1
                        new_context = context[1:] + [next_ix]
                        next_beams.append((score + float(lp), new_context, seq + [next_ix]))

                next_beams.sort(key=lambda x: x[0], reverse=True)
                beams = next_beams[:beam_width]

            if not beams:
                raise RuntimeError("failed to build candidates for fixed-length generation")

            scored_candidates: list[tuple[float, list[int]]] = []
            for score, context, seq in beams:
                context_tensor = torch.tensor([context], device=self.device)
                logits = self._forward(context_tensor)
                end_log_prob = F.log_softmax(logits, dim=1)[0, 0].item()
                scored_candidates.append((score + float(end_log_prob), seq))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            best_seq = scored_candidates[0][1]
            return "".join(self.itos[ix] for ix in best_seq)
