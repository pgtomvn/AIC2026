"""CPU-only tests for the explicit runtime warm-up state machine."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from src.warmup import WarmupService, safe_resource_snapshot


class _Store:
    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.calls = 0

    def is_available(self, _filters=None) -> bool:
        self.calls += 1
        return self.available


class _Encoder:
    def __init__(
        self,
        *,
        started: threading.Event | None = None,
        release: threading.Event | None = None,
    ) -> None:
        self.calls = 0
        self.started = started
        self.release = release

    def encode_text(self, _text: str):
        self.calls += 1
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            assert self.release.wait(timeout=5)
        return [[1.0, 0.0]]


class _Pipeline:
    def __init__(self, dense=(), lexical=()) -> None:
        self.dense_channels = list(dense)
        self.lexical_channels = list(lexical)
        self.raw_refiner = None

    @staticmethod
    def _batch_filters(_request):
        return {"batch_id": ["batch-1"]}, "batch_id = 'batch-1'"


class _Readiness:
    def __init__(self, states: dict[str, str], required: tuple[str, ...]) -> None:
        self.states = states
        self.required = required

    def check(self, _batch_id: str, mode: str = "app"):
        assert mode == "app"
        return SimpleNamespace(
            kis=SimpleNamespace(required_channels=self.required),
            channels=tuple(
                SimpleNamespace(name=name, state=state)
                for name, state in self.states.items()
            ),
        )


def _service(pipeline: _Pipeline, readiness: _Readiness) -> WarmupService:
    return WarmupService(
        pipeline=pipeline,
        readiness_service=readiness,
        batch_id="batch-1",
        profile="laptop",
        resource_snapshot=lambda: {"process_rss_bytes": 1},
    )


def test_b02_warmup_never_builds_legacy_object_or_trajectory_cache():
    def forbidden(*args):
        raise AssertionError("unreleased B02 cache path")
    pipeline = _Pipeline()
    pipeline.advanced_reranker = SimpleNamespace(object_archive=SimpleNamespace(warmup=forbidden))
    pipeline.raw_refiner = SimpleNamespace(encoder=SimpleNamespace(encode_text=forbidden))
    class DisabledReadiness(_Readiness):
        def check(self, *args, **kwargs):
            report = super().check(*args, **kwargs)
            report.trake = SimpleNamespace(state="blocked", required_channels=("organizer_clip",),
                unavailable_channels=("batch_temporal_contract_unavailable",))
            return report
    service = WarmupService(pipeline=pipeline, readiness_service=DisabledReadiness({}, ()),
        batch_id="aic26-b2", profile="laptop",
        artifact_repository=SimpleNamespace(has_refinable_frames=forbidden),
        trake_pipeline=SimpleNamespace(channel_for_batch=lambda batch: "organizer_clip", warm=forbidden),
        resource_snapshot=lambda: {})
    service.start()
    snapshot = service.wait(5)
    assert all(row["name"] not in {"object_evidence", "raw_refiner", "trake_organizer_clip_trajectory"}
               for row in snapshot["channels"])
    assert snapshot["workflows"]["trake"]["reason_code"] == "batch_temporal_contract_unavailable"


@pytest.mark.parametrize("status", ["ready", "blocked_dependency"])
def test_vbs_visual_warms_available_translator_without_organizer_clip(status: str) -> None:
    calls = []
    visual = SimpleNamespace(name="visual", store=_Store(), encoder=_Encoder())
    pipeline = _Pipeline(dense=[visual])
    pipeline.query_adapter = SimpleNamespace(
        translator=SimpleNamespace(warm=lambda: calls.append("warm"))
    )

    class VisualReadiness(_Readiness):
        def check(self, *args, **kwargs):
            report = super().check(*args, **kwargs)
            report.checks = [SimpleNamespace(name="query_translation", state=status)]
            return report

    service = WarmupService(
        pipeline=pipeline, readiness_service=VisualReadiness({"visual": "ready"}, ("visual",)),
        batch_id="vbs-v3c", profile="laptop", resource_snapshot=lambda: {},
    )
    service.start()
    snapshot = service.wait(5)
    assert calls == (["warm"] if status == "ready" else [])
    assert visual.encoder.calls == 1
    assert snapshot["workflows"]["kis"]["usable"]


def test_only_the_matching_batch_warms_a_shared_object_archive() -> None:
    calls = []

    def warm():
        calls.append(1)
        return {"archive_state": "ready"}

    pipeline = _Pipeline()
    pipeline.advanced_reranker = SimpleNamespace(
        object_archive=SimpleNamespace(batch_id="vbs-mvk1", warmup=warm)
    )
    for batch in ("vbs-v3c", "vbs-mvk1", "vbs-mvk2"):
        service = WarmupService(
            pipeline=pipeline, readiness_service=_Readiness({}, ()),
            batch_id=batch, profile="laptop", resource_snapshot=lambda: {},
        )
        service.start()
        channels = service.wait(5)["channels"]
        assert [row["state"] for row in channels if row["name"] == "object_evidence"] == (
            ["ready"] if batch == "vbs-mvk1" else []
        )
    assert calls == [1]


def test_resource_snapshot_reports_process_memory_without_optional_psutil() -> None:
    resources = safe_resource_snapshot()

    assert isinstance(resources["process_rss_bytes"], int)
    assert resources["process_rss_bytes"] > 0


def test_visual_graph_warms_the_same_query_path_used_by_search() -> None:
    groups = []
    encoder = SimpleNamespace(vbs_query_cuda_graph=True, encode_query_variants=groups.append)
    channel = SimpleNamespace(name="visual", encoder=encoder, store=_Store())
    service = _service(
        _Pipeline(dense=(channel,)),
        _Readiness({"visual": "ready"}, ("visual",)),
    )
    service.start()
    assert service.wait(5)["search_usable"] is True
    assert groups == [[service.warm_query]]


def test_warmup_is_single_flight_and_becomes_ready() -> None:
    started = threading.Event()
    release = threading.Event()
    encoder = _Encoder(started=started, release=release)
    channel = SimpleNamespace(name="visual", encoder=encoder, store=_Store())
    service = _service(
        _Pipeline(dense=(channel,)),
        _Readiness({"visual": "ready"}, ("visual",)),
    )

    assert service.start() is True
    assert started.wait(timeout=5)
    assert service.start() is False
    assert service.snapshot()["state"] == "warming"
    release.set()
    snapshot = service.wait(5)

    assert snapshot["state"] == "ready"
    assert snapshot["schema_version"] == 2
    assert snapshot["search_usable"] is True
    assert snapshot["workflows"]["kis"]["usable"] is True
    assert encoder.calls == 1
    assert service.readiness_report() is not None
    assert service.readiness_report().kis.required_channels == ("visual",)
    assert service.start() is False


@pytest.mark.parametrize(
    ("reason", "budget", "ready_after", "delays", "expected"),
    [
        ("collection_optimizing", 90, 2, [1, 2], "ready"),
        ("collection_optimizing", 90, 99, [1, 2, 4, 5, 6], "failed"),
        ("collection_optimizing", 2, 99, [1], "failed"),
        ("collection_not_green", 90, 1, [], "failed"),
    ],
)
def test_visual_warmup_rechecks_transient_optimization_only(
    monkeypatch, reason, budget, ready_after, delays, expected
) -> None:
    sleeps: list[int] = []
    calls: list[bool] = []
    monkeypatch.setattr("src.warmup.time.sleep", sleeps.append)

    class Optimizing(_Readiness):
        def check(self, _batch_id: str, mode: str = "app", *, force: bool = False):
            calls.append(force)
            report = super().check(_batch_id, mode)
            if len(calls) <= ready_after:
                report.channels[0].state = "incompatible_index"
                report.channels[0].reason_code = reason
            return report

    encoder = _Encoder()
    channel = SimpleNamespace(name="visual", encoder=encoder, store=_Store())
    service = WarmupService(
        pipeline=_Pipeline(dense=(channel,)),
        readiness_service=Optimizing({"visual": "ready"}, ("visual",)),
        batch_id="vbs-v3c", profile="laptop", startup_budget_seconds=budget,
        monotonic=lambda: float(sum(sleeps)), resource_snapshot=lambda: {},
    )
    assert service.start()
    assert service.wait(5)["state"] == expected
    assert sleeps == delays
    assert calls == [False] + [True] * len(delays)
    assert encoder.calls == int(expected == "ready")


def test_unprovisioned_dense_encoder_is_skipped_but_lexical_path_is_usable() -> None:
    encoder = _Encoder()
    visual = SimpleNamespace(name="visual", encoder=encoder, store=_Store(False))
    metadata_store = _Store(True)
    metadata = SimpleNamespace(name="metadata", store=metadata_store)
    service = _service(
        _Pipeline(dense=(visual,), lexical=(metadata,)),
        _Readiness(
            {"visual": "not_provisioned", "metadata": "ready"},
            ("visual",),
        ),
    )

    service.start()
    snapshot = service.wait(5)

    assert snapshot["state"] == "degraded"
    assert snapshot["search_usable"] is True
    assert encoder.calls == 0
    assert metadata_store.calls == 1
    assert {item["name"]: item["state"] for item in snapshot["channels"]} == {
        "visual": "not_provisioned",
        "metadata": "ready",
    }


def test_warmup_failure_is_sanitized_and_ready_state_can_be_evicted() -> None:
    class _BrokenEncoder(_Encoder):
        def encode_text(self, _text: str):
            raise RuntimeError("secret provider path")

    channel = SimpleNamespace(name="visual", encoder=_BrokenEncoder(), store=_Store())
    failed = _service(
        _Pipeline(dense=(channel,)),
        _Readiness({"visual": "ready"}, ("visual",)),
    )
    failed.start()
    snapshot = failed.wait(5)
    assert snapshot["state"] == "failed"
    assert snapshot["channels"][0]["reason_code"] == "warmup_runtime_failure"
    assert "secret" not in str(snapshot)

    encoder = _Encoder()
    ready_channel = SimpleNamespace(name="visual", encoder=encoder, store=_Store())
    ready = _service(
        _Pipeline(dense=(ready_channel,)),
        _Readiness({"visual": "ready"}, ("visual",)),
    )
    ready.start()
    assert ready.wait(5)["state"] == "ready"
    ready.mark_evicted()
    assert ready.snapshot()["state"] == "evicted"
    assert ready.snapshot()["search_usable"] is False
    assert ready.snapshot()["workflows"]["kis"]["state"] == "evicted"


def test_eligible_raw_refiner_uses_real_rgb_processor_input() -> None:
    calls: list[object] = []

    class _RefinerEncoder:
        @staticmethod
        def encode_text(text: str) -> list[list[float]]:
            calls.append(("text", text))
            return [[1.0, 0.0]]

        @staticmethod
        def encode_images(images: list[Image.Image]) -> list[list[float]]:
            assert len(images) == 1
            image = images[0]
            calls.append(("image", image.mode, image.size))
            return [[1.0, 0.0]]

    pipeline = _Pipeline()
    pipeline.raw_refiner = SimpleNamespace(encoder=_RefinerEncoder())
    repository = SimpleNamespace(has_refinable_frames=lambda _batch_id: True)
    service = WarmupService(
        pipeline=pipeline,
        readiness_service=_Readiness({}, ()),
        batch_id="batch-1",
        profile="laptop",
        artifact_repository=repository,
        resource_snapshot=lambda: {"process_rss_bytes": 1},
    )

    service.start()
    snapshot = service.wait(5)

    assert snapshot["state"] == "ready"
    assert snapshot["channels"] == [
        {
            "name": "raw_refiner",
            "state": "ready",
            "reason_code": "warmup_completed",
            "duration_ms": snapshot["channels"][0]["duration_ms"],
        }
    ]
    assert calls == [
        ("text", service.warm_query),
        ("image", "RGB", (224, 224)),
    ]


def test_warmup_loads_only_selected_provisioned_trake_trajectory() -> None:
    class _TrakeRouter:
        def __init__(self) -> None:
            self.calls: list[str] = []

        @staticmethod
        def channel_for_batch(_batch_id: str) -> str:
            return "organizer_clip"

        def warm(self, batch_id: str) -> dict[str, str]:
            self.calls.append(batch_id)
            return {"state": "ready"}

    metadata = SimpleNamespace(name="metadata", store=_Store())
    router = _TrakeRouter()
    service = WarmupService(
        pipeline=_Pipeline(lexical=(metadata,)),
        readiness_service=_Readiness(
            {
                "metadata": "ready",
                "organizer_clip": "ready",
                "visual": "ready",
            },
            ("metadata",),
        ),
        batch_id="batch-1",
        profile="laptop",
        trake_pipeline=router,
        resource_snapshot=lambda: {"process_rss_bytes": 1},
    )

    service.start()
    snapshot = service.wait(5)

    assert snapshot["state"] == "ready"
    assert router.calls == ["batch-1"]
    assert [item["name"] for item in snapshot["channels"]] == [
        "trake_organizer_clip_trajectory",
        "metadata",
    ]


def test_warmup_skips_unprovisioned_trake_trajectory() -> None:
    class _TrakeRouter:
        calls = 0

        @staticmethod
        def channel_for_batch(_batch_id: str) -> str:
            return "visual"

        @classmethod
        def warm(cls, _batch_id: str) -> None:
            cls.calls += 1

    metadata = SimpleNamespace(name="metadata", store=_Store())
    router = _TrakeRouter()
    service = WarmupService(
        pipeline=_Pipeline(lexical=(metadata,)),
        readiness_service=_Readiness(
            {"metadata": "ready", "visual": "not_provisioned"},
            ("metadata",),
        ),
        batch_id="batch-1",
        profile="laptop",
        trake_pipeline=router,
        resource_snapshot=lambda: {"process_rss_bytes": 1},
    )

    service.start()
    snapshot = service.wait(5)

    assert snapshot["state"] == "degraded"
    assert router.calls == 0
    assert all(not item["name"].startswith("trake_") for item in snapshot["channels"])


@pytest.mark.parametrize(
    "reason", ["collection_optimizing", "service_unavailable", "collection_not_green"]
)
def test_retry_failed_vbs_on_demand_after_cooldown(reason):
    from fastapi import HTTPException

    from src.api import _require_search_usable
    from src.batch_warmup import BatchWarmup

    clock = [0.0]
    calls = []

    class Recovering(_Readiness):
        def check(self, batch_id, mode="app", *, force=False):
            calls.append(force)
            report = super().check(batch_id, mode)
            if len(calls) == 1:
                report.channels[0].state = (
                    "service_unavailable"
                    if reason == "service_unavailable"
                    else "incompatible_index"
                )
                report.channels[0].reason_code = (
                    "qdrant_unavailable" if reason == "service_unavailable" else reason
                )
            return report

    batch = "vbs-v3c"
    child = WarmupService(
        pipeline=_Pipeline(
            dense=[SimpleNamespace(name="visual", store=_Store(), encoder=_Encoder())],
            lexical=[SimpleNamespace(name="metadata", store=_Store())],
        ),
        readiness_service=Recovering({"visual": "ready", "metadata": "ready"}, ("visual",)),
        batch_id=batch,
        profile="laptop",
        monotonic=lambda: clock[0],
        startup_budget_seconds=1,
        resource_snapshot=lambda: {},
    )
    service = BatchWarmup({batch: child}, primary=batch)
    context = SimpleNamespace(warmup=service, config={})
    assert service.start()
    failed = service.wait(2)
    assert failed["state"] == "failed"
    assert failed["workflows"]["kis"]["reason_code"] == reason
    assert failed["reason_code"] == reason
    clock[0] = 29.99
    with pytest.raises(HTTPException):
        _require_search_usable(context)
    assert not service.start()
    assert calls == [False]
    clock[0] = 30
    try:
        _require_search_usable(context)
    except HTTPException as exc:
        assert exc.status_code == 503
    expected = reason != "collection_not_green"
    assert service.wait(2)["search_usable"] is expected
    assert calls == ([False, True] if expected else [False])


def test_failed_start_endpoint_can_retry_while_other_batch_is_building(tmp_path):
    from src.api import create_app
    from src.batch_warmup import BatchWarmup

    now = [0]
    blocked, release = threading.Event(), threading.Event()
    calls = []

    class Probe(_Readiness):
        def check(self, batch_id, mode="app", *, force=False):
            report = super().check(batch_id, mode)
            report.qa = report.kis
            calls.append((batch_id, force))
            if batch_id == "vbs-mvk2" and not force:
                report.channels[0].state = "incompatible_index"
                report.channels[0].reason_code = "collection_optimizing"
            return report

    def warm(batch):
        blocked.set()
        assert release.wait(5)
        return {"state": "ready"}

    services = {
        b: WarmupService(
            pipeline=_Pipeline(
                dense=[SimpleNamespace(name="visual", encoder=_Encoder(), store=_Store())]
            ),
            readiness_service=Probe({"visual": "ready"}, ("visual",)),
            batch_id=b,
            profile="laptop",
            resource_snapshot=lambda: {},
            startup_budget_seconds=1,
            monotonic=lambda: now[0],
            trake_pipeline=SimpleNamespace(channel_for_batch=lambda _: "visual", warm=warm),
        )
        for b in ("vbs-v3c", "vbs-mvk1", "vbs-mvk2")
    }
    service = BatchWarmup(services, primary="vbs-v3c")
    ctx = SimpleNamespace(
        config={"competition": {"output_dir": str(tmp_path)}}, pipeline=_Pipeline(), warmup=service
    )
    start = next(
        r.endpoint
        for r in create_app(ctx).routes
        if getattr(r, "path", "") == "/v1/runtime/warmup/start"
    )
    assert service.start()
    try:
        assert blocked.wait(2)
        now[0] = 29
        start()
        assert len(calls) == 3
        now[0] = 30
        start()
        assert service.wait(1, workflow="kis")["search_usable"]
        assert service.wait(1, workflow="qa")["workflows"]["qa"]["usable"]
        assert calls[-1] == ("vbs-mvk2", True)
        assert len(calls) == 4
    finally:
        release.set()
        service.wait(2)


def test_four_kis_are_usable_before_first_trajectory_finishes():
    from src.batch_warmup import BatchWarmup

    blocked, release = threading.Event(), threading.Event()
    batches = ("vbs-v3c", "vbs-mvk1", "vbs-mvk2", "vbs-lhe")
    order = []

    def warm(batch):
        order.append(batch)
        blocked.set()
        assert release.wait(5)
        return {"state": "ready"}

    services = {
        b: WarmupService(
            pipeline=_Pipeline(
                dense=[SimpleNamespace(name="visual", encoder=_Encoder(), store=_Store())]
            ),
            readiness_service=_Readiness({"visual": "ready"}, ("visual",)),
            batch_id=b,
            profile="laptop",
            resource_snapshot=lambda: {},
            trake_pipeline=SimpleNamespace(channel_for_batch=lambda _: "visual", warm=warm),
        )
        for b in batches
    }
    service = BatchWarmup(services, primary=batches[0])
    assert service.start()
    try:
        assert blocked.wait(2)
        assert service.snapshot()["workflows"]["kis"]["usable"]
        assert not service.snapshot()["workflows"]["trake"]["usable"]
        assert not service.start()
    finally:
        release.set()
        final = service.wait(3)
    assert order == list(batches)
    assert final["fully_ready"]


def test_kis_unlocks_before_trajectory_warmup_finishes() -> None:
    trake_started = threading.Event()
    release_trake = threading.Event()

    class _TrakeRouter:
        @staticmethod
        def channel_for_batch(_batch_id: str) -> str:
            return "organizer_clip"

        @staticmethod
        def warm(_batch_id: str) -> dict[str, object]:
            trake_started.set()
            assert release_trake.wait(timeout=5)
            return {
                "state": "ready",
                "reason_code": "snapshot_hit",
                "source": "disk",
                "frame_count": 2,
            }

    metadata = SimpleNamespace(name="metadata", store=_Store())
    service = WarmupService(
        pipeline=_Pipeline(lexical=(metadata,)),
        readiness_service=_Readiness(
            {"metadata": "ready", "organizer_clip": "ready"},
            ("metadata",),
        ),
        batch_id="batch-1",
        profile="laptop",
        trake_pipeline=_TrakeRouter(),
        resource_snapshot=lambda: {"process_rss_bytes": 1},
    )

    service.start()
    assert trake_started.wait(timeout=5)
    partial = service.wait(0.1, workflow="kis")

    assert partial["search_usable"] is True
    assert partial["fully_ready"] is False
    assert partial["state"] == "degraded"
    assert partial["workflows"]["kis"]["state"] == "ready"
    assert partial["workflows"]["trake"]["state"] == "warming"

    release_trake.set()
    complete = service.wait(5)
    assert complete["workflows"]["trake"]["usable"] is True
    assert complete["channels"][0]["source"] == "disk"
