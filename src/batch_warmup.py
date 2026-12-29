"""Sequential multi-batch warm-up sharing encoders, not trajectory state."""
from __future__ import annotations

import threading
import time
from typing import Any

from src.warmup import WarmupService


def scoped_snapshot(snapshot: dict[str, Any], batches: tuple[str, ...]) -> dict[str, Any]:
    """Exclude unavailable siblings outside the selected search scope."""
    children = snapshot.get("batches", {})
    if len(batches) == 1 and batches[0] in children:
        return dict(children[batches[0]])
    if batches and set(batches) < set(children):
        return BatchWarmup.combine(
            {batch: children[batch] for batch in batches},
            primary=batches[0],
            warming=snapshot.get("state") == "warming",
        )
    return snapshot


class BatchWarmup:
    """Do not announce combined readiness before every selected batch is usable."""

    def __init__(self, services: dict[str, WarmupService], *, primary: str) -> None:
        self.services = services
        self.primary = primary
        self.trake_pipeline = getattr(services[primary], "trake_pipeline", None)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._done = threading.Event()
        self._done.set()
        self._kis_complete = threading.Event()
        self._pending: list[tuple[WarmupService, threading.Event]] = []

    def start(self) -> bool:
        with self._lock:
            if not self._done.is_set():
                if not self._kis_complete.is_set():
                    return False
                # Retry failed indexes without waiting for a sibling's trajectory build.
                # Their trajectory work still runs serially behind the current build.
                started = False
                for service in self.services.values():
                    gate = threading.Event()
                    if service.can_start() and service.start(before_trake=gate):
                        self._pending.append((service, gate))
                        started = True
                return started
            if not any(service.can_start() for service in self.services.values()):
                return False
            self._done.clear()
            self._kis_complete.clear()
            self._thread = threading.Thread(target=self._run, name="aic-batch-warmup", daemon=True)
            self._thread.start()
            return True

    def _run(self) -> None:
        try:
            for service in self.services.values():
                gate = threading.Event()
                if service.start(after_kis=self._kis_complete, before_trake=gate):
                    if service.wait(workflow="kis")["state"] != "failed":
                        self._pending.append((service, gate))
            self._kis_complete.set()
            while True:
                with self._lock:
                    if not self._pending:
                        self._done.set()
                        return
                    service, gate = self._pending.pop(0)
                gate.set()
                service.wait()
        except Exception:
            with self._lock:
                self._kis_complete.set()
                for _, gate in self._pending:
                    gate.set()
                self._pending.clear()
                self._done.set()
            raise

    def snapshot(self) -> dict[str, Any]:
        snapshots = {batch: service.snapshot() for batch, service in self.services.items()}
        return self.combine(snapshots, primary=self.primary, warming=not self._done.is_set())

    @staticmethod
    def combine(
        snapshots: dict[str, dict[str, Any]], *, primary: str, warming: bool
    ) -> dict[str, Any]:
        """Build a readiness summary for exactly the supplied batches."""
        result = dict(snapshots[primary])
        workflows = {}
        for name in ("kis", "qa", "trake"):
            values = [item["workflows"][name] for item in snapshots.values()]
            usable = all(item.get("usable", False) for item in values)
            failed = next((item for item in values if item.get("state") == "failed"), None)
            workflows[name] = {
                "usable": usable, "state": "ready" if usable else "failed" if failed else "warming" if warming else "unavailable",
                "reason_code": "all_batches_ready" if usable else (failed or {}).get("reason_code", "batch_not_ready"),
                "required_channels": [],
                "unavailable_channels": [batch for batch, item in snapshots.items()
                                         if not item["workflows"][name].get("usable", False)],
            }
        result.update(batches=snapshots, workflows=workflows,
                      search_usable=workflows["kis"]["usable"],
                      fully_ready=all(item["fully_ready"] for item in snapshots.values()),
                      state="warming" if warming else (
                          "ready" if all(item["fully_ready"] for item in snapshots.values()) else "degraded"))
        if all(item["state"] == "idle" for item in snapshots.values()):
            result["state"] = "idle"
        if workflows["kis"]["state"] == "failed":
            result["state"] = "failed"
            result["reason_code"] = workflows["kis"]["reason_code"]
        if any(item["state"] == "evicted" for item in snapshots.values()) and not warming:
            result["state"] = "evicted"
        if result["state"] in {"idle", "evicted"}:
            for item in result["workflows"].values():
                item["state"] = result["state"]
        return result

    def workflow_snapshot(self, workflow: str) -> dict[str, Any]:
        return self.snapshot()["workflows"][workflow]

    def wait(self, timeout: float | None = None, *, workflow: str | None = None) -> dict[str, Any]:
        if workflow is None:
            self._done.wait(timeout)
            return self.snapshot()
        if workflow not in {"kis", "qa", "trake"}:
            raise ValueError("unknown workflow")
        started = time.monotonic()
        while not self.workflow_snapshot(workflow)["usable"] and not self._done.is_set():
            remaining = None if timeout is None else max(0, timeout - (time.monotonic() - started))
            if remaining == 0:
                break
            self._done.wait(0.05 if remaining is None else min(0.05, remaining))
        return self.snapshot()

    def readiness_report(self) -> Any:
        return self.services[self.primary].readiness_report()

    def mark_evicted(self) -> None:
        for service in self.services.values():
            service.mark_evicted()
