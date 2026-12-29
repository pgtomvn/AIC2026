"""VBS query acceleration must stay scoped to the selected runtime."""

from src.retrieval.batch_scope import B01
from src.runtime import build_pipeline, build_runtime
from src.utils.io_helpers import load_config


def test_visual_query_cache_is_configurable_and_scoped_to_vbs() -> None:
    config = load_config()

    def policy(batch: str) -> tuple[int, int]:
        config["runtime"]["default_batch_id"] = batch
        visual = next(ch.encoder for ch in build_pipeline(config).dense_channels if ch.name == "visual")
        return visual.vbs_query_cache_entries, visual.vbs_query_batch_size

    assert policy("vbs-v3c") == (64, 1)
    visual = config["models"]["visual"]
    visual.update(vbs_query_cache_entries=3, vbs_query_batch_size=2)
    assert policy("vbs-lhe") == (3, 2)
    assert policy(B01) == (0, 1)
    del visual["vbs_query_cache_entries"], visual["vbs_query_batch_size"]
    assert policy("vbs-v3c") == (0, 1)


def test_vbs_graph_and_v3c_verification_overrides() -> None:
    config = load_config()
    config["models"]["visual"].update(device="cuda", vbs_query_cuda_graph=True)
    config["retrieval"]["advanced_kis"].update(verification_budget_ms=17, v3c_verification_budget_ms=61)

    def policy(batch: str) -> tuple[bool, float]:
        config["runtime"]["default_batch_id"] = batch
        pipeline = build_runtime(config).pipeline
        visual = next(ch.encoder for ch in pipeline.dense_channels if ch.name == "visual")
        return visual.vbs_query_cuda_graph, pipeline.advanced_reranker.verification_budget_ms

    assert policy("vbs-v3c") == (True, 61)
    assert policy("vbs-mvk1") == (True, 17)
    assert policy(B01) == (False, 17)
    config["models"]["visual"]["device"] = "cpu"
    del config["retrieval"]["advanced_kis"]["v3c_verification_budget_ms"]
    assert policy("vbs-v3c") == (False, 17)
