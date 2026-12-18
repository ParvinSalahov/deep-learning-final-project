from types import SimpleNamespace

import httpx
import pytest

import benchmark_production_latency as bench


def test_one_cycle_uses_worker_and_pairs_timings():
    counts = iter([1, 0, 1])
    function = SimpleNamespace(get_current_stats=lambda: SimpleNamespace(
        num_total_runners=next(counts), num_running_inputs=0, backlog=0))
    seen = []

    def respond(request):
        assert str(request.url).startswith(bench.WORKER + "/api/")
        assert "X-API-Key" not in request.headers
        persona = request.url.params["persona"]
        seen.append(persona)
        body = {"model_version": "future-version"}
        if request.url.path == "/api/compare":
            body.update(route="shopper_tower", fallback=False, candidate_count=200,
                        retrieval={"latency_ms": 2}, reranked={"latency_ms": 2.25})
        else:
            body.update(method="trending" if persona == "Guest" else "reranked",
                        product_ids=list(range(12)))
        return httpx.Response(200, json=body)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench.time, "sleep", lambda seconds: None)
        with httpx.Client(base_url=bench.WORKER + "/api/", transport=httpx.MockTransport(respond)) as client:
            sample = bench.measure(client, function, None)
    assert seen[0] == "Classic neutrals"
    assert set(seen) == set(bench.PERSONAS.values())
    data = bench.report([dict(sample, cold_ms=1000), dict(sample, cold_ms=2000)])
    assert data["cold_start"]["p95_ms"] == 1950
    assert data["model_version"] == "future-version"
    assert data["reranking_overhead"]["additional"]["p95_ms"] == 0.25
    assert data["warm_requests"]["history"]["n_requests"] == 4


@pytest.mark.parametrize("change", [{"model_version":"other"}, {"runners_before":1}, {"runners_after":0}])
def test_invalid_cold_samples_rejected(change):
    sample = dict(model_version="one", runners_before=0, runners_after=1)
    with pytest.raises(ValueError):
        bench.report([sample, {**sample, **change}])


def test_duplicate_stage_timing_rejected():
    with pytest.raises(ValueError):
        bench.paired_timings(dict(route="shopper_tower", fallback=False, candidate_count=200,
                                  retrieval={"latency_ms": 2}, reranked={"latency_ms": 2}))
