"""Offline text tower for the separate VISIONE CLIP ViT-H/14 V3C1+2 pilot."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FINGERPRINT = "visione-8188570-clip-laion-H14-1c2b8495b2"
# Official HF checkpoint or its text tensors only (same FP32 weights).
WEIGHTS = {
    "036e6e2bd49697511f4f8b8cb5ee465f93025f7a69a145eadeb9a881ace9b18d",
    "54bea8e8a2c64e7b4ceb47396cd03b317770b8ba27d044a39d8129a3c221de09",
}


class VisioneTextEncoder:
    """Load only the text projection on first use. Never mix this space with SigLIP2."""

    fingerprint = FINGERPRINT

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        for filename, hashes in (
            ("config.json", {"50150597fccadc90f3198d1c2caf2c41d88a40908c38fb428ea56c249b501d85"}),
            (
                "tokenizer.json",
                {"b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842"},
            ),
            ("model.safetensors", WEIGHTS),
        ):
            with (self.folder / filename).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() not in hashes:
                    raise ValueError(f"unexpected VISIONE text checkpoint file: {filename}")
        import torch
        from safetensors import safe_open
        from tokenizers import Tokenizer
        from transformers import CLIPTextConfig, CLIPTextModelWithProjection

        cfg = CLIPTextConfig.from_pretrained(self.folder, local_files_only=True)
        tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        # Memory-map the checkpoint without allocating a second, initialized copy.
        with torch.device("meta"):
            model = CLIPTextModelWithProjection(cfg)
        with safe_open(self.folder / "model.safetensors", framework="pt", device="cpu") as weights:
            model.load_state_dict(
                {k: weights.get_tensor(k) for k in model.state_dict()}, strict=True, assign=True
            )
        # Non-persistent buffers are not included in state_dict.
        model.text_model.embeddings.position_ids = torch.arange(
            cfg.max_position_embeddings
        ).unsqueeze(0)
        self._tokenizer = tokenizer
        self._model = model.eval()

    def encode_text_with_diagnostics(self, text: str) -> tuple[np.ndarray, None]:
        """Encode each 75-token content chunk with CLIP's own start and end tokens."""
        if self._model is None:
            self._load()
        import torch

        tokens = self._tokenizer.encode(text, add_special_tokens=False).ids
        if not tokens:
            raise ValueError("empty CLIP query")
        chunks = [[49406, *tokens[i : i + 75], 49407] for i in range(0, len(tokens), 75)]
        with torch.inference_mode():
            vectors = [self._model(input_ids=torch.tensor([c])).text_embeds for c in chunks]
            result = torch.nn.functional.normalize(torch.cat(vectors), dim=-1).cpu().numpy()
        return result, None
