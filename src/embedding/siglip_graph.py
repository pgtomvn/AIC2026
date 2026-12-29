"""Optional CUDA graph replay for the fixed-shape SigLIP2 VBS text tower."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.embedding.cuda_health import is_fatal_cuda_error


@dataclass
class _Capture:
    graph: Any
    buffers: dict[str, Any]
    output: Any
    verified: bool = False


class TextGraphReplay:
    """Owned by one model, called under its encoder lock and inference mode.

    The caller copies output to CPU before releasing the lock. No input/output
    buffers may be shared between model instances or survive an unload.
    """

    def __init__(self) -> None:
        self._captures: dict[tuple[Any, ...], _Capture] = {}
        self._disabled = False

    @staticmethod
    def _capture(torch: Any, forward: Callable[..., Any], inputs: dict[str, Any]) -> _Capture:
        device = next(iter(inputs.values())).device
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                buffers = {k: t.clone() for k, t in inputs.items()}
                for _ in range(3):
                    forward(**buffers)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
                    output = forward(**buffers)
                graph.replay()
        finally:
            current.wait_stream(side)
        return _Capture(graph, buffers, output)

    def run(self, torch: Any, forward: Callable[..., Any], inputs: dict[str, Any]) -> Any:
        """Compare against eager inference at capture and again after changing inputs."""
        if self._disabled:
            return forward(**inputs)
        key = tuple((k, tuple(t.shape), t.dtype, t.device) for k, t in inputs.items())
        entry = self._captures.get(key)
        if entry is None and len(self._captures) >= 2:
            return forward(**inputs)

        gold = None if entry and entry.verified else forward(**inputs)
        try:
            if entry is None:
                entry = self._capture(torch, forward, inputs)
                self._captures[key] = entry
                changed = False
            else:
                changed = not entry.verified and any(
                    not torch.equal(entry.buffers[k], t) for k, t in inputs.items()
                )
                for k, t in inputs.items():
                    entry.buffers[k].copy_(t)
                entry.graph.replay()
            if entry.verified:
                return entry.output
            if torch.equal(gold, entry.output):
                entry.verified = changed
                return gold
        except (RuntimeError, AttributeError, NotImplementedError, TypeError) as exc:
            if is_fatal_cuda_error(exc):
                raise
        # An unsupported graph, allocation failure or mismatch must not cost a
        # retrieval channel. Stop replaying until the model is reloaded.
        self._disabled = True
        self._captures.clear()
        del entry
        return gold if gold is not None else forward(**inputs)
