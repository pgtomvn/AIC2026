"""Competition KIS must never request extra VBS frames, even for a local video URI."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.contracts import QueryRequest
from src.retrieval.batch_scope import B01, VBS_BATCHES, VBS_LHE, VBS_MVK1, VBS_MVK2, VBS_V3C
from src.retrieval.textual_kis import DenseChannel, TextualKISPipeline
from src.runtime import build_pipeline
from src.utils.io_helpers import load_config

_VIDEOS = {
    VBS_V3C: "00006",
    VBS_MVK1: "Reef_0001",
    VBS_MVK2: "Island_0002",
    VBS_LHE: "LHE01",
    B01: "L21_V001",
}


def _search(batches):
    # Use eligible raw anchors so reference-only media cannot mask a missed scope check.
    anchors = [
        dict(
            batch_id=batch,
            video_id=_VIDEOS[batch],
            video_uri=f"{_VIDEOS[batch]}.mp4",
            source_frame_idx=100,
            timestamp_ms=4000,
            pts=4000,
            time_base="1/1000",
            score=0.9,
        )
        for batch in batches
    ]
    encoder = SimpleNamespace(encode_text=lambda _: np.array([1, 0], dtype=np.float32))
    store = SimpleNamespace(search=Mock(return_value=anchors))

    def refine(_plan, candidates, *, query_texts=()):
        return [dict(hit, source_frame_idx=101, timestamp_ms=4040, pts=4040) for hit in candidates]

    refiner = Mock(side_effect=refine, last_diagnostics={})
    pipeline = TextualKISPipeline(
        dense_channels=(DenseChannel("visual", encoder, store),),
        temporal_windows_ms=(),
        raw_refiner=refiner,
    )
    query = QueryRequest("fixed", "a diver", batch_filters=batches, refine_raw=True)
    hits = pipeline.search(query, refine_raw=True)
    assert not pipeline.last_channel_errors
    assert len(hits) == len(batches)
    return refiner, {
        (hit["batch_id"], hit["video_id"], hit["source_frame_idx"], hit["timestamp_ms"])
        for hit in hits
    }


@pytest.mark.parametrize(
    "batches", [(b,) for b in VBS_BATCHES] + [(VBS_MVK1, VBS_MVK2), VBS_BATCHES]
)
def test_vbs_keeps_only_existing_frames_when_raw_refinement_is_requested(batches):
    refiner, hits = _search(batches)
    refiner.assert_not_called()
    assert hits == {(batch, _VIDEOS[batch], 100, 4000) for batch in batches}


def test_b01_still_refines_the_original_anchor():
    refiner, hits = _search((B01,))
    refiner.assert_called_once()
    assert hits == {(B01, _VIDEOS[B01], 101, 4040)}


@pytest.mark.parametrize(
    "batch,enabled,expected",
    [(VBS_V3C, False, "off"), (VBS_LHE, True, "shadow"), (B01, False, "shadow")],
)
def test_shadow_diagnostics_can_be_enabled_independently_for_vbs(batch, enabled, expected):
    config = load_config()
    config["runtime"]["default_batch_id"] = batch
    rescue = config["retrieval"]["candidate_rescue"]
    assert rescue["vbs_shadow_reads"] is False
    rescue["vbs_shadow_reads"] = enabled
    assert build_pipeline(config).candidate_rescue.mode == expected
    assert rescue["mode"] == "shadow"
