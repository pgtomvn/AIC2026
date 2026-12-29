"""Exercise text graph capture, verification and fallback without a CUDA runtime."""

from contextlib import contextmanager, nullcontext

import pytest

from src.embedding.siglip_graph import TextGraphReplay


class _Tensor:
    shape = (1, 64)
    device = "cuda:1"
    dtype = "long"

    def __init__(self, value):
        self.value = value

    def clone(self):
        return _Tensor(self.value)

    def copy_(self, other):
        self.value = other.value
        return self


class _Torch:
    """Capture references to the static tensors, then replay without calling forward."""

    def __init__(self):
        self.cuda = self
        self.calls = self.captures = self.replays = 0
        self.capturing = self.corrupt = False
        self.capture_error = self.replay_error = None

    @staticmethod
    def equal(a, b):
        return a.value == b.value

    def current_stream(self, device):
        assert device == _Tensor.device
        return self

    Stream = current_stream

    def wait_stream(self, other):
        pass

    def stream(self, stream):
        return nullcontext()

    def CUDAGraph(self):
        return self

    @contextmanager
    def graph(self, graph, *, stream, capture_error_mode):
        self.captures += 1
        if self.capture_error:
            raise RuntimeError(self.capture_error)
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False

    def forward(self, *, input_ids):
        self.calls += 1
        output = _Tensor(input_ids.value * 2)
        if self.capturing:
            self.source, self.output = input_ids, output
        return output

    def replay(self):
        self.replays += 1
        if self.replay_error:
            raise RuntimeError(self.replay_error)
        self.output.value = self.source.value * 2 + int(self.corrupt)

    def encode(self, graph, value):
        return graph.run(self, self.forward, {"input_ids": _Tensor(value)}).value


def test_replay_verifies_changed_input_then_reuses_static_buffers():
    torch, graph = _Torch(), TextGraphReplay()
    assert torch.encode(graph, 3) == 6
    assert torch.encode(graph, 3) == 6  # Same input cannot verify a changed buffer.
    initial = torch.calls
    assert torch.encode(graph, 5) == 10
    assert torch.calls == initial + 1
    assert torch.encode(graph, 7) == 14
    assert torch.calls == initial + 1
    assert torch.captures == 1 and torch.replays == 4


@pytest.mark.parametrize("failure", ["capture", "first_check", "second_check"])
def test_recoverable_failure_returns_eager_and_disables_graph(failure):
    torch, graph = _Torch(), TextGraphReplay()
    if failure == "second_check":
        assert torch.encode(graph, 2) == 4
    if failure == "capture":
        torch.capture_error = "capture unsupported"
    else:
        torch.corrupt = True
    assert torch.encode(graph, 4) == 8
    assert torch.captures == 1
    calls, replays = torch.calls, torch.replays
    torch.capture_error, torch.corrupt = None, False
    assert torch.encode(graph, 6) == 12
    assert (torch.calls, torch.captures, torch.replays) == (calls + 1, 1, replays)


def test_fatal_capture_error_reaches_encoder_circuit_breaker():
    torch, graph = _Torch(), TextGraphReplay()
    torch.capture_error = "CUDA error: an illegal memory access was encountered"
    with pytest.raises(RuntimeError, match="illegal memory access"):
        torch.encode(graph, 3)


def test_verified_replay_error_recomputes_current_input():
    torch, graph = _Torch(), TextGraphReplay()
    assert torch.encode(graph, 2) == 4
    assert torch.encode(graph, 3) == 6
    calls = torch.calls
    torch.replay_error = "replay unsupported"
    assert torch.encode(graph, 9) == 18
    assert torch.calls == calls + 1
