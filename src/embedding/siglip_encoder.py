"""Primary SigLIP2 encoder for the laptop and accelerated profiles."""

from __future__ import annotations

import gc
import hashlib
import threading
from collections import OrderedDict
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.contracts import TextEncodingDiagnostics
from src.embedding.clip_encoder import _normalize
from src.embedding.cuda_health import CUDAEncoderRestartRequired, is_fatal_cuda_error
from src.embedding.siglip_graph import TextGraphReplay
from src.embedding.text_chunks import TextChunks, chunk_text
from src.utils.offline import enforce_huggingface_offline

_EncodedQuery = tuple[np.ndarray, TextEncodingDiagnostics]
_QUERY_CACHE_BYTES = 8 * 1024 * 1024


class SigLIP2Encoder:
    """Lazy Transformers adapter with CUDA-OOM batch backoff.

    ``local_files_only`` defaults to true so competition-day code never starts
    an implicit network download.  Model acquisition is a separate, explicit
    preparation step.
    """

    def __init__(
        self,
        model_name: str = "google/siglip2-base-patch16-224",
        *,
        revision: str | None = None,
        device: str = "cuda",
        batch_size: int = 8,
        max_batch_size: int = 32,
        text_max_length: int = 64,
        cache_dir: str | Path = "models/huggingface",
        local_files_only: bool = True,
        text_max_chunks: int = 4,
        text_chunk_overlap: int = 8,
        vbs_query_cache_entries: int = 0,
        vbs_query_batch_size: int = 1,
        vbs_query_cuda_graph: bool = False,
    ) -> None:
        if batch_size < 1 or max_batch_size < batch_size:
            raise ValueError("invalid encoder batch sizes")
        if text_max_length < 1:
            raise ValueError("text_max_length must be positive")
        if text_max_chunks < 1 or text_chunk_overlap < 0:
            raise ValueError("invalid text chunking limits")
        if type(vbs_query_cache_entries) is not int or not 0 <= vbs_query_cache_entries <= 512:
            raise ValueError("vbs_query_cache_entries must be between 0 and 512")
        if type(vbs_query_batch_size) is not int or not 1 <= vbs_query_batch_size <= 32:
            raise ValueError("vbs_query_batch_size must be between 1 and 32")
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.batch_size = batch_size
        self.max_batch_size = max_batch_size
        self.text_max_length = text_max_length
        self.cache_dir = Path(cache_dir)
        self.local_files_only = local_files_only
        self.text_max_chunks = int(text_max_chunks)
        self.text_chunk_overlap = int(text_chunk_overlap)
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._embedding_dim: int | None = None
        self._lifecycle_lock = threading.RLock()
        self._cuda_circuit_open = False
        self.vbs_query_batch_size = min(vbs_query_batch_size, max_batch_size)
        self.vbs_query_cache_entries = vbs_query_cache_entries
        self.vbs_query_cuda_graph = (
            vbs_query_cuda_graph is True and device.startswith("cuda") and self.vbs_query_batch_size == 1
        )
        self._text_graph: TextGraphReplay | None = None
        self._query_cache: OrderedDict[tuple[Any, ...], tuple[_EncodedQuery, ...]] = OrderedDict()
        self._query_cache_bytes = 0

    @property
    def vbs_query_enabled(self) -> bool:
        """Only the automatic VBS visual channel opts in to the query-only path."""
        return self.vbs_query_cache_entries > 0 or self.vbs_query_batch_size > 1 or self.vbs_query_cuda_graph

    @property
    def cuda_restart_required(self) -> bool:
        return self._cuda_circuit_open

    def _ensure_cuda_healthy(self) -> None:
        if self._cuda_circuit_open:
            raise CUDAEncoderRestartRequired()

    def _guard_cuda_error(self, error: RuntimeError) -> None:
        if self.device.startswith("cuda") and is_fatal_cuda_error(error):
            self._cuda_circuit_open = True
            raise CUDAEncoderRestartRequired() from None
        raise error

    @property
    def fingerprint(self) -> str:
        value = (
            f"transformers|{self.model_name}|{self.revision or 'unversioned'}|"
            f"224|processor=slow|padding=max_length|text_max_length={self.text_max_length}"
        )
        return hashlib.sha256(value.encode()).hexdigest()[:16]

    @property
    def embedding_dim(self) -> int | None:
        return self._embedding_dim

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if self.local_files_only:
            enforce_huggingface_offline()
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except ImportError as error:
            raise RuntimeError(
                "SigLIP2 requires the optional PyTorch/Transformers competition profile"
            ) from error
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for SigLIP2 but is not available")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        common = {
            "cache_dir": str(self.cache_dir),
            "local_files_only": self.local_files_only,
        }
        if self.revision is not None:
            common["revision"] = self.revision
        processor = AutoProcessor.from_pretrained(self.model_name, use_fast=False, **common)
        model = AutoModel.from_pretrained(self.model_name, torch_dtype=dtype, **common)
        model_text_limit = int(model.config.text_config.max_position_embeddings)
        if self.text_max_length > model_text_limit:
            raise ValueError(
                f"text_max_length={self.text_max_length} exceeds the model limit "
                f"of {model_text_limit}"
            )
        self._processor = processor
        self._model = model.to(self.device).eval()
        self._torch = torch
        projection_dim = getattr(model.config, "projection_dim", None)
        if projection_dim is not None:
            self._embedding_dim = int(projection_dim)

    def _is_oom(self, error: RuntimeError) -> bool:
        return "out of memory" in str(error).casefold() and self.device.startswith("cuda")

    def _encode_image_batch(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self._processor(images=images, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with self._torch.inference_mode():
            output = self._model.get_image_features(**inputs)
        return output.float().cpu().numpy()

    @staticmethod
    def _open_image(source: str | Path | bytes | Image.Image) -> Image.Image:
        """Return an owned RGB image for a path, byte payload, or PIL image."""

        if isinstance(source, Image.Image):
            return source.convert("RGB").copy()
        if isinstance(source, bytes):
            with Image.open(BytesIO(source)) as image:
                return image.convert("RGB").copy()
        with Image.open(source) as image:
            return image.convert("RGB").copy()

    def encode_images(
        self, image_paths: list[str | Path | bytes | Image.Image]
    ) -> np.ndarray:
        """Serialize model loading and inference across warm-up and queries."""

        with self._lifecycle_lock:
            self._ensure_cuda_healthy()
            try:
                return self._encode_images_unlocked(image_paths)
            except RuntimeError as error:
                self._guard_cuda_error(error)

    def _encode_images_unlocked(
        self, image_paths: list[str | Path | bytes | Image.Image]
    ) -> np.ndarray:
        """Encode bounded image inputs with automatic CUDA-OOM batch backoff."""

        if not image_paths:
            return np.empty((0, self.embedding_dim or 0), dtype=np.float32)
        self._load_model()
        rows: list[np.ndarray] = []
        position = 0
        live_batch = self.batch_size
        successes = 0
        while position < len(image_paths):
            paths = image_paths[position : position + live_batch]
            images: list[Image.Image] = []
            try:
                for path in paths:
                    images.append(self._open_image(path))
                encoded = self._encode_image_batch(images)
            except RuntimeError as error:
                if not self._is_oom(error) or live_batch == 1:
                    raise
                self._torch.cuda.empty_cache()
                live_batch = max(1, live_batch // 2)
                successes = 0
                continue
            finally:
                for image in images:
                    image.close()
            rows.append(encoded)
            position += len(paths)
            successes += 1
            if successes >= 4 and live_batch < self.max_batch_size:
                live_batch = min(self.max_batch_size, live_batch * 2)
                successes = 0
        output = _normalize(np.concatenate(rows, axis=0))
        self._embedding_dim = int(output.shape[1])
        return output

    def encode_rgb_224_uint8(self, batch_chw_uint8: np.ndarray) -> np.ndarray:
        """Encode pre-resized ``(N, 3, 224, 224)`` uint8 RGB tensors for SigLIP2.

        Matches ``SiglipImageProcessor`` (``size=224``, ``resample=BILINEAR``,
        ``rescale_factor=1/255``, ``mean=0.5``, ``std=0.5``) while offloading
        image decode/resize to worker threads and normalization to the GPU.
        """

        with self._lifecycle_lock:
            self._ensure_cuda_healthy()
            try:
                return self._encode_rgb_224_uint8_unlocked(batch_chw_uint8)
            except RuntimeError as error:
                self._guard_cuda_error(error)

    def _encode_rgb_224_uint8_unlocked(self, batch_chw_uint8: np.ndarray) -> np.ndarray:
        array = np.asarray(batch_chw_uint8, dtype=np.uint8)
        if array.ndim != 4 or array.shape[1:] != (3, 224, 224):
            raise ValueError(
                f"batch_chw_uint8 must have shape (N, 3, 224, 224); received {array.shape}"
            )
        if array.shape[0] == 0:
            return np.empty((0, self.embedding_dim or 0), dtype=np.float32)
        self._load_model()
        rows: list[np.ndarray] = []
        position = 0
        live_batch = self.max_batch_size
        model_dtype = next(self._model.parameters()).dtype
        rescale = float(np.float32(1.0 / 255.0))
        while position < array.shape[0]:
            sub = np.ascontiguousarray(array[position : position + live_batch])
            try:
                with self._torch.inference_mode():
                    tensor = self._torch.from_numpy(sub).to(self.device, non_blocking=True)
                    pixel_values = ((tensor.float() * rescale) - 0.5) / 0.5
                    features = self._model.get_image_features(
                        pixel_values=pixel_values.to(dtype=model_dtype)
                    )
                    encoded = features.float().cpu().numpy()
            except RuntimeError as error:
                if not self._is_oom(error) or live_batch == 1:
                    raise
                self._torch.cuda.empty_cache()
                live_batch = max(1, live_batch // 2)
                continue
            rows.append(encoded)
            position += int(sub.shape[0])
        output = _normalize(np.concatenate(rows, axis=0))
        self._embedding_dim = int(output.shape[1])
        return output

    def encode_text(self, text: str | list[str]) -> np.ndarray:
        """Serialize model loading and inference across warm-up and queries."""

        with self._lifecycle_lock:
            self._ensure_cuda_healthy()
            try:
                return self._encode_text_unlocked(text)
            except RuntimeError as error:
                self._guard_cuda_error(error)

    def _encode_text_unlocked(
        self, text: str | list[str], *, replay: bool = False
    ) -> np.ndarray:
        """Encode multilingual text with the matching SigLIP2 text tower."""

        values = [text] if isinstance(text, str) else list(text)
        if not values or any(not value.strip() for value in values):
            raise ValueError("text must contain at least one non-empty string")
        self._load_model()
        inputs = self._processor(
            text=values,
            padding="max_length",
            truncation=True,
            max_length=self.text_max_length,
            return_tensors="pt",
        )
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        with self._torch.inference_mode():
            if replay:
                if self._text_graph is None:
                    self._text_graph = TextGraphReplay()
                output = self._text_graph.run(self._torch, self._model.get_text_features, inputs)
            else:
                output = self._model.get_text_features(**inputs)
        normalized = _normalize(output.float().cpu().numpy())
        self._embedding_dim = int(normalized.shape[1])
        return normalized

    def _query_chunks(self, text: str) -> TextChunks:
        tokenizer = self._processor.tokenizer
        special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
        content_limit = max(1, self.text_max_length - special_tokens)
        return chunk_text(
            tokenizer,
            text,
            context_limit=self.text_max_length,
            content_limit=content_limit,
            max_chunks=self.text_max_chunks,
            overlap=min(self.text_chunk_overlap, content_limit - 1),
        )

    def encode_text_with_diagnostics(
        self,
        text: str,
    ) -> tuple[np.ndarray, TextEncodingDiagnostics]:
        """Encode actual-token chunks and return explicit truncation diagnostics."""

        with self._lifecycle_lock:
            self._ensure_cuda_healthy()
            try:
                self._load_model()
                chunks = self._query_chunks(text)
                return self._encode_text_unlocked(list(chunks.texts)), chunks.diagnostics
            except RuntimeError as error:
                self._guard_cuda_error(error)

    def _encode_query_group(self, texts: tuple[str, ...]) -> tuple[_EncodedQuery, ...]:
        if self.vbs_query_batch_size == 1:
            # Keep the exact historical forward shape, even for multi-chunk text.
            if self.vbs_query_cuda_graph:
                chunks = self._query_chunks(texts[0])
                rows = self._encode_text_unlocked(list(chunks.texts), replay=True)
                return ((rows, chunks.diagnostics),)
            return (self.encode_text_with_diagnostics(texts[0]),)
        chunks = [self._query_chunks(text) for text in texts]
        rows = [row for group in chunks for row in group.texts]
        limit = self.vbs_query_batch_size
        matrices = [
            self._encode_text_unlocked(rows[offset : offset + limit])
            for offset in range(0, len(rows), limit)
        ]
        encoded = np.concatenate(matrices, axis=0)
        if encoded.ndim != 2 or len(encoded) != len(rows):
            raise ValueError("SigLIP2 text output does not match token chunks")
        result = []
        offset = 0
        for group in chunks:
            end = offset + len(group.texts)
            result.append((encoded[offset:end], group.diagnostics))
            offset = end
        return tuple(result)

    def _cache_query_group(self, key: tuple[Any, ...], group: tuple[_EncodedQuery, ...]) -> None:
        if any(matrix.ndim != 2 or len(matrix) != diag.chunk_count for matrix, diag in group):
            raise ValueError("SigLIP2 text output does not match token chunks")
        size = sum(matrix.nbytes for matrix, _ in group)
        if size > _QUERY_CACHE_BYTES:
            return
        while self._query_cache and (
            len(self._query_cache) >= self.vbs_query_cache_entries
            or self._query_cache_bytes + size > _QUERY_CACHE_BYTES
        ):
            _, evicted = self._query_cache.popitem(last=False)
            self._query_cache_bytes -= sum(matrix.nbytes for matrix, _ in evicted)
        self._query_cache[key] = tuple((matrix.copy(), diag) for matrix, diag in group)
        self._query_cache_bytes += size

    def encode_query_variants(self, texts: Sequence[str]) -> tuple[_EncodedQuery, ...]:
        """Encode ordered VBS variants without sharing mutable arrays or retaining query text.

        Batch arithmetic may depend on the other rows. Cache the exact ordered group
        together so previous queries cannot change the shape of an uncached forward.
        """
        if (
            isinstance(texts, str)
            or not texts
            or any(not isinstance(text, str) or not text.strip() for text in texts)
        ):
            raise ValueError("expected a non-empty sequence of query variants")
        with self._lifecycle_lock:
            self._ensure_cuda_healthy()
            try:
                self._load_model()
                width = self.vbs_query_batch_size
                scope = (
                    id(self._model),
                    id(self._processor),
                    id(self._processor.tokenizer),
                    self.fingerprint,
                    self.device,
                    self.text_max_chunks,
                    self.text_chunk_overlap,
                    width,
                )
                results: list[_EncodedQuery] = []
                for offset in range(0, len(texts), width):
                    values = tuple(texts[offset : offset + width])
                    key = (*scope, tuple(hashlib.sha256(t.encode()).digest() for t in values))
                    if self.vbs_query_cache_entries and key in self._query_cache:
                        self._query_cache.move_to_end(key)
                        results.extend((m.copy(), d) for m, d in self._query_cache[key])
                        continue
                    try:
                        group = self._encode_query_group(values)
                    except RuntimeError as error:
                        if width == 1 or not self._is_oom(error) or is_fatal_cuda_error(error):
                            raise
                    else:
                        if self.vbs_query_cache_entries:
                            self._cache_query_group(key, group)
                        results.extend(group)
                        continue
                    # Release the OOM traceback first. Never save a scalar fallback as batched.
                    self._torch.cuda.empty_cache()
                    results.extend(self.encode_text_with_diagnostics(t) for t in values)
                return tuple(results)
            except RuntimeError as error:
                self._guard_cuda_error(error)

    def unload(self) -> None:
        """Serialize model release against warm-up and inference."""

        with self._lifecycle_lock:
            self._unload_unlocked()

    def _unload_unlocked(self) -> None:
        """Release loaded model state and any cached CUDA allocations.

        The adapter remains reusable: the next encode call loads the same
        pinned model again.  Native ingestion calls this before handing the
        laptop GPU from visual indexing to ASR.
        """

        self._query_cache.clear()
        self._query_cache_bytes = 0
        self._text_graph = None
        torch = self._torch
        self._model = None
        self._processor = None
        self._torch = None
        gc.collect()
        if torch is not None and self.device.startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except (AttributeError, RuntimeError):
                pass
