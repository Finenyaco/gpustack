"""Unit tests for the engine soak analysis.

The verdict is what an overnight run is read by, so every condition it
claims to catch is checked to fail it, and everything that is not a
finding is checked not to: failures inside the warmup, invalid requests
answered with 4xx, client aborts, and canary prompts the model already
misses in the baseline.

Run with ``uv run pytest e2e/utils/tests`` (no server needed).
"""

import copy
import math
import random

import pytest

from e2e.utils.client import GPUStackClientError
from e2e.utils.config import parse_duration
from e2e.utils.coverage import FULL_RANGE, fetch_history, parse_exporter
from e2e.utils.load import CANARY_PROMPTS, SHORT_PROMPTS, answer_matches, build_prompt
from e2e.utils.observe import InstanceObserver, run_containers, to_mib
from e2e.utils.soak_report import (
    build_summary,
    coverage_summary,
    cumulative_exposure,
    engine_metrics,
    exposure_summary,
    failure_kind,
    hourly_buckets,
    percentile,
    render_verdict,
)

T0 = 1_700_000_000.0
STEADY = T0 + 100
END = T0 + 420
SAMPLE_TIMES = [T0 + 10 + 30 * k for k in range(14)]


def _request(started_at, **overrides) -> dict:
    record = {
        "started_at": started_at,
        "worker": 0,
        "kind": "short",
        "stream": True,
        "aborted": False,
        "expected_client_error": False,
        "status": 200,
        "error": "",
        "ttft_ms": 40.0,
        "latency_ms": 300.0,
        "completion_tokens": 40,
    }
    record.update(overrides)
    return record


def _requests():
    return [_request(T0 + 2 * i) for i in range(200)]


def _samples(restart=lambda k: 0, probe=lambda k: True, state="running", engine=None):
    """Replica samples for one replica, two per minute, plus host rows.
    ``engine`` maps a sample index to the replica's engine reading."""
    rows = []
    for k, ts in enumerate(SAMPLE_TIMES):
        instance = {
            "id": 1,
            "name": "a",
            "state": state if ts >= STEADY else "running",
            "restart_count": restart(k),
            "probe_ok": probe(k),
            "probe_correct": True,
        }
        if engine is not None:
            instance["engine"] = engine(k)
        rows.append({"ts": ts, "type": "instances", "instances": [instance]})
        if k % 2 == 0:
            rows.append(
                {
                    "ts": ts,
                    "type": "host",
                    "containers": {"a-run-0": 2000.0},
                    "gpus": {"0": {"memory_used_mib": 5000.0}},
                }
            )
    return rows


def _canary(misses=lambda index, ts: False):
    records = []
    for k in range(12):
        for index, (kind, _prompt, expected) in enumerate(CANARY_PROMPTS):
            missed = misses(index, T0 + 5 + 35 * k)
            records.append(
                {
                    "started_at": T0 + 5 + 35 * k,
                    "prompt_index": index,
                    "kind": kind,
                    "expected": expected,
                    "actual": "nope" if missed else expected,
                    "ok": not missed,
                }
            )
    return records


def _summary(**overrides) -> dict:
    """Judge a clean default run with the given inputs replaced."""
    arguments = {
        "requests": _requests(),
        "samples": _samples(),
        "canary": _canary(),
        "incidents": [],
        "started_at": T0,
        "steady_start": STEADY,
        "ended_at": END,
        "replica_count": 1,
    }
    arguments.update(overrides)
    return build_summary(**arguments)


def _judge(**overrides):
    summary = _summary(**overrides)
    failed = [c["name"] for c in summary["criteria"] if not c["passed"]]
    return summary["verdict"], failed


def test_clean_run_passes():
    assert _judge() == ("PASS", [])


@pytest.mark.parametrize(
    "restart",
    [
        pytest.param(lambda k: 1 if k >= 8 else 0, id="restart-persists"),
        # A count that returns to its first value means the replica's
        # workload was recreated; comparing only the first and last sample
        # would miss it.
        pytest.param(lambda k: 1 if k in (8, 9) else 0, id="count-rises-then-drops"),
        pytest.param(lambda k: 1 if k >= 1 else 0, id="restart-during-warmup"),
    ],
)
def test_restart_fails_the_run(restart):
    assert _judge(samples=_samples(restart=restart)) == (
        "FAIL",
        ["restart_count_unchanged"],
    )


def test_probe_failure_in_steady_state_fails():
    verdict, failed = _judge(samples=_samples(probe=lambda k: k < 4))
    assert (verdict, failed) == ("FAIL", ["direct_probe_succeeds"])


def test_probe_failure_inside_warmup_passes():
    assert _judge(samples=_samples(probe=lambda k: k >= 3)) == ("PASS", [])


@pytest.mark.parametrize(
    "error, status",
    [("http_5xx", 503), ("timeout", 0), ("transport_error", 0), ("http_4xx", 400)],
)
def test_request_failure_in_steady_state_fails(error, status):
    failing = _request(T0 + 300, error=error, status=status)
    verdict, failed = _judge(requests=_requests() + [failing])
    assert (verdict, failed) == ("FAIL", ["no_unexpected_request_failures"])


def test_failures_inside_warmup_pass():
    warmup = [
        _request(T0 + 50, error="http_4xx", status=400),
        _request(T0 + 60, error="http_5xx", status=500),
    ]
    assert _judge(requests=_requests() + warmup) == ("PASS", [])


def test_no_steady_traffic_fails():
    requests = [r for r in _requests() if r["started_at"] < STEADY]
    verdict, failed = _judge(requests=requests)
    assert (verdict, failed) == ("FAIL", ["no_unexpected_request_failures"])


def test_canary_miss_in_steady_state_fails():
    misses = lambda index, ts: ts > STEADY  # noqa: E731
    verdict, failed = _judge(canary=_canary(misses))
    assert (verdict, failed) == ("FAIL", ["answers_stay_correct"])


def test_prompt_missed_in_baseline_is_not_judged():
    # The model gets this prompt wrong from the start: a later miss says
    # nothing about the serving path.
    assert _judge(canary=_canary(lambda index, ts: index == 0)) == ("PASS", [])


@pytest.mark.parametrize("kept", ["none", "warmup-only"])
def test_missing_steady_canary_fails(kept):
    records = _canary()
    if kept == "none":
        records = []
    elif kept == "warmup-only":
        records = [r for r in records if r["started_at"] < STEADY]
    verdict, failed = _judge(canary=records)
    assert (verdict, failed) == ("FAIL", ["answers_stay_correct"])


def test_non_running_state_in_steady_state_fails():
    verdict, failed = _judge(samples=_samples(state="error"))
    assert (verdict, failed) == ("FAIL", ["replicas_stay_running"])


def test_missing_samples_fail():
    verdict, failed = _judge(samples=[])
    assert verdict == "FAIL"
    assert set(failed) == {"restart_count_unchanged", "direct_probe_succeeds"}


def test_summary_keeps_input_records_untouched():
    samples = _samples()
    original = copy.deepcopy(samples)
    build_summary(
        requests=_requests(),
        samples=samples,
        canary=_canary(),
        incidents=[],
        started_at=T0,
        steady_start=STEADY,
        ended_at=END,
        replica_count=1,
    )
    assert samples == original


@pytest.mark.parametrize(
    "error, expected_client_error, kind",
    [
        ("", False, None),
        ("aborted", False, None),
        ("http_4xx", True, None),
        ("http_4xx", False, "unexpected_4xx"),
        ("http_5xx", False, "http_5xx"),
        ("stream_broken", False, "stream_broken"),
    ],
)
def test_failure_kind(error, expected_client_error, kind):
    assert (
        failure_kind({"error": error, "expected_client_error": expected_client_error})
        == kind
    )


def test_hourly_buckets_exclude_warmup_and_split_failures():
    requests = _requests()[:100] + [_request(T0 + 500, error="http_5xx", status=502)]
    # The first 50 records fall inside the warmup (T0 .. T0+98).
    buckets = hourly_buckets(requests, STEADY)
    assert [b["index"] for b in buckets] == [0]
    assert buckets[0]["requests"] == 51
    assert buckets[0]["failure_kinds"] == {"http_5xx": 1}


def test_percentile_is_nearest_rank():
    assert percentile([], 99) is None
    assert percentile([1, 2, 3, 4], 50) == 2
    assert percentile([1, 2, 3, 4], 99) == 4


@pytest.mark.parametrize(
    "text, mib",
    [
        ("396", 396.0),
        ("512MiB", 512.0),
        ("1.2GiB", 1228.8),
        ("2048KiB", 2.0),
        ("x", None),
    ],
)
def test_to_mib(text, mib):
    assert to_mib(text) == mib


def test_parse_host_sample():
    output = (
        "a-run-0\t1.234GiB / 62.1GiB\n"
        "---GPU\n0, 396, 12, 38, 25.1\n"
        "---MEM\nMem: 62600 3000 53000 0 6000 59000\n"
        "---DISK\n/dev/x 1900000M 1400000M 339000M 81% /\n"
        "---LOAD\n0.05 0.13 0.20 1/1234 5678\n"
    )
    row = InstanceObserver._parse_host(output)
    assert row["containers"] == {"a-run-0": 1263.6}
    assert row["gpus"]["0"]["memory_used_mib"] == 396.0
    # available is the last column, not buff/cache
    assert row["mem_available_mib"] == 59000
    assert row["disk_avail_mib"] == 339000.0
    assert row["load1"] == 0.05


@pytest.mark.parametrize(
    "text, seconds",
    [("90s", 90), ("20m", 1200), ("10h", 36000), ("1h30m", 5400), (" 2H ", 7200)],
)
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "10", "10x", "h", "1d"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize(
    "kind, actual, expected, ok",
    [
        ("copy", '"falcon 4177 quartz."', "falcon 4177 quartz", True),
        ("copy", "Falcon 4178 quartz", "falcon 4177 quartz", False),
        ("arithmetic", "17 + 26 = 43", "43", True),
        (
            "arithmetic",
            "84 divided by 4 is 21.  \n\nSo, the answer is **21**.",
            "21",
            True,
        ),
        ("arithmetic", "The answer is 1,000.", "1000", True),
        ("arithmetic", "17 + 26 = 44", "43", False),
        ("arithmetic", "I cannot answer that.", "43", False),
    ],
)
def test_answer_matches(kind, actual, expected, ok):
    assert answer_matches(kind, actual, expected) is ok


def test_long_output_prompts_do_not_draw_short_questions():
    rng = random.Random(3)
    prompts = {build_prompt(rng, 64, "long_output") for _ in range(40)}
    assert prompts
    assert not prompts & set(SHORT_PROMPTS)


# Coverage targets for one replica: KV 85 percent full, one preemption, two
# requests in flight
TARGETS = {"kv_usage_peak": 85, "preemptions": 1, "inflight": 2}


def _engine(
    kv=0.0, running=0, waiting=0, preemptions=0, requests=0, prompt=0, generation=0
) -> dict:
    """One reading of a replica's engine metrics."""
    return {
        "kv_cache_usage_ratio": kv,
        "num_requests_running": running,
        "num_requests_waiting": waiting,
        "request_preemptions_total": preemptions,
        "request_success_total": requests,
        "prompt_tokens_total": prompt,
        "generation_tokens_total": generation,
    }


def _pressured(k: int) -> dict:
    """A reading of a replica under the load the targets describe; the
    counters grow with the sample index."""
    return _engine(
        kv=0.9,
        running=2,
        preemptions=k,
        requests=10 * k,
        prompt=100 * k,
        generation=50 * k,
    )


def _with_second_replica(samples, name: str, engine) -> list:
    """The samples with a second replica added to every replica sample,
    its engine reading taken from ``engine(replica sample index)``; with
    ``engine`` None the second replica has no reading."""
    rows = copy.deepcopy(samples)
    for k, sample in enumerate(s for s in rows if s.get("type") == "instances"):
        second = dict(sample["instances"][0], id=2, name=name)
        second.pop("engine", None)
        if engine is not None:
            second["engine"] = engine(k)
        sample["instances"].append(second)
    return rows


def test_coverage_reached_passes():
    assert _judge(samples=_samples(engine=_pressured), coverage_targets=TARGETS) == (
        "PASS",
        [],
    )


def test_unreached_targets_are_named_and_make_the_run_inconclusive():
    summary = _summary(
        samples=_samples(engine=lambda k: _engine(kv=0.4, running=5, preemptions=0)),
        coverage_targets=TARGETS,
    )
    checks = summary["coverage"]["checks"]
    assert (summary["verdict"], summary["coverage"]["status"]) == (
        "INCONCLUSIVE",
        "missed",
    )
    assert checks["kv_usage_peak"]["status"] == "missed"
    assert checks["kv_usage_peak"]["worst"] == 40.0
    assert checks["preemptions"]["status"] == "missed"
    assert checks["inflight_peak"]["status"] == "met"


@pytest.mark.parametrize(
    "engine, target",
    [
        pytest.param(
            lambda k: _engine(kv=0.9, running=5, preemptions=0), "preemptions"
        ),
        pytest.param(
            lambda k: _engine(kv=0.9, running=1, preemptions=k), "inflight_peak"
        ),
    ],
)
def test_one_target_short_of_its_value_is_missed(engine, target):
    summary = _summary(samples=_samples(engine=engine), coverage_targets=TARGETS)
    assert summary["verdict"] == "INCONCLUSIVE"
    assert summary["coverage"]["checks"][target]["status"] == "missed"
    assert [
        name
        for name, check in summary["coverage"]["checks"].items()
        if check["status"] != "met"
    ] == [target]


def test_targets_not_read_are_unknown_not_met():
    summary = _summary(coverage_targets=TARGETS)
    assert (summary["verdict"], summary["coverage"]["status"]) == (
        "INCONCLUSIVE",
        "unknown",
    )
    assert {c["status"] for c in summary["coverage"]["checks"].values()} == {"unknown"}


def test_hard_failure_outranks_inconclusive():
    restarted = _samples(restart=lambda k: 1 if k >= 8 else 0)
    assert _judge(samples=restarted, coverage_targets=TARGETS) == (
        "FAIL",
        ["restart_count_unchanged"],
    )


def test_targets_switched_off_pass_without_readings():
    off = {"kv_usage_peak": 0, "preemptions": 0, "inflight": 0}
    summary = _summary(coverage_targets=off)
    assert (summary["verdict"], summary["coverage"]["status"]) == ("PASS", "off")


def test_history_stands_over_the_observer_reading():
    history = {
        "source": "model_metrics_api",
        "step": 15,
        "series": {"kv_usage": {"a": [[T0, 95.0]]}},
        "status": {},
    }
    summary = _summary(
        samples=_samples(engine=lambda k: _engine(kv=0.4, running=5, preemptions=k)),
        coverage_targets=TARGETS,
        history=history,
    )
    check = summary["coverage"]["checks"]["kv_usage_peak"]
    assert (check["status"], check["worst"], check["source"]) == (
        "met",
        95.0,
        "model_metrics_api",
    )


def test_replica_read_nowhere_leaves_its_target_unknown():
    history = {"series": {"kv_usage": {"a": [[T0, 95.0]]}}}
    samples = _with_second_replica(
        _samples(engine=lambda k: _engine(kv=0.9, running=2, preemptions=k)),
        "b",
        engine=None,
    )
    summary = _summary(samples=samples, coverage_targets=TARGETS, history=history)
    kv = summary["coverage"]["checks"]["kv_usage_peak"]
    assert (kv["status"], kv["per_replica"]) == (
        "unknown",
        {"a": 95.0, "b": None},
    )


def test_inflight_peak_sums_every_replica_at_one_time():
    history = {
        "series": {
            "running_requests": {
                "a": [[T0, 3.0], [T0 + 15, 1.0]],
                "b": [[T0, 2.0], [T0 + 15, 4.0]],
            },
            "waiting_requests": {
                "a": [[T0, 0.0], [T0 + 15, 1.0]],
                "b": [[T0, 1.0], [T0 + 15, 0.0]],
            },
        }
    }
    instances = {1: {"id": 1, "name": "a"}, 2: {"id": 2, "name": "b"}}
    check = coverage_summary(
        targets={"inflight": 5},
        history=history,
        engine={"replicas": {}, "inflight": []},
        instances=instances,
    )["checks"]["inflight_peak"]
    assert (check["peak"], check["status"], check["source"]) == (
        6.0,
        "met",
        "model_metrics_api",
    )


def test_engine_counters_grow_and_gauges_peak_over_the_steady_state():
    metrics = engine_metrics(_samples(engine=_pressured), STEADY)["replicas"][1]
    assert metrics["counters"] == {
        "request_preemptions_total": 10,
        "request_success_total": 100,
        "prompt_tokens_total": 1000,
        "generation_tokens_total": 500,
    }
    assert metrics["peak"] == {
        "kv_cache_usage_ratio": 0.9,
        "num_requests_running": 2,
        "num_requests_waiting": 0,
    }


def test_counter_reset_by_a_restart_is_no_growth():
    def engine(k):
        return _engine(requests=5 if k < 8 else 1)

    counters = engine_metrics(_samples(engine=engine), STEADY)["replicas"][1][
        "counters"
    ]
    assert counters["request_success_total"] is None


def test_inflight_counts_only_samples_on_which_every_replica_reported():
    samples = _with_second_replica(
        _samples(engine=lambda k: _engine(running=2)),
        "b",
        engine=lambda k: _engine(running=3) if k % 2 else None,
    )
    # The steady state starts at sample 3; on its even samples replica b
    # has no reading, so the sum over the replicas would not be the load
    inflight = engine_metrics(samples, STEADY)["inflight"]
    assert [value for _, value in inflight] == [5] * 6


def test_exposure_counts_replica_hours_and_bounds_the_crash_rate():
    counters = {
        "request_success_total": 100,
        "prompt_tokens_total": 1000,
        "generation_tokens_total": 500,
    }
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0]}},
        engine={"replicas": {1: {"counters": counters}}},
        steady_start=STEADY,
        ended_at=END,
    )
    hours = (END - STEADY) / 3600
    assert exposure["replica_hours"] == round(hours, 2)
    assert exposure["crash_rate_upper_95"]["per_replica_hour"] == round(
        100 * math.log(20) / hours, 1
    )
    assert exposure["engine_served"] == counters


def test_exposure_bounds_nothing_once_a_replica_restarted():
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0, 1]}},
        engine={"replicas": {}, "inflight": []},
        steady_start=STEADY,
        ended_at=END,
    )
    assert (exposure["restart_events"], exposure["crash_rate_upper_95"]) == (1, None)


def test_restarts_are_listed_with_the_servers_restart_time():
    samples = _samples(restart=lambda k: 1 if k >= 8 else 0)
    for sample in samples:
        for row in sample.get("instances", []):
            if row.get("restart_count"):
                row["last_restart_time"] = "2026-12-01T03:35:49Z"
    exposure = _summary(samples=samples)["exposure"]
    # The server's record of the restart, not the sample at which it was
    # first seen
    assert exposure["restarts"] == [
        {
            "replica": "a",
            "restart_count": 1,
            "last_restart_time": "2026-12-01T03:35:49Z",
        }
    ]
    assert "a (1, 2026-12-01T03:35:49Z)" in render_verdict(_summary(samples=samples))


def test_engine_served_is_read_only_from_every_replica():
    engine = {"replicas": {1: {"counters": {"request_success_total": 100}}}}
    exposure = exposure_summary(
        requests=_requests(),
        instances={1: {"restart_count_values": [0]}, 2: {"restart_count_values": [0]}},
        engine=engine,
        steady_start=STEADY,
        ended_at=END,
    )
    assert set(exposure["engine_served"].values()) == {None}


def test_cumulative_exposure_adds_the_restart_free_runs_of_the_scenario():
    scenario = {"replicas": 9}

    def run(replica_hours, events, verdict="PASS", settings=scenario):
        return {
            "scenario": settings,
            "verdict": verdict,
            "exposure": {"replica_hours": replica_hours, "restart_events": events},
        }

    cumulative = cumulative_exposure(
        [
            run(85.5, 0),
            run(2.0, 0, verdict="INCONCLUSIVE"),
            run(10.0, 1),
            run(50.0, 0, settings={"replicas": 1}),
            run(3.0, 0, verdict="FAIL"),
        ],
        scenario,
    )
    assert (cumulative["runs"], cumulative["replica_hours"]) == (2, 87.5)
    assert cumulative["runs_with_restarts"] == 1
    assert cumulative["crash_rate_upper_95"]["per_replica_hour"] == round(
        100 * math.log(20) / 87.5, 1
    )


def test_zero_event_bound_of_one_clean_night():
    # Nine replicas for 9.5 hours without a restart: ln(20) / 85.54 per
    # replica-hour, and what that makes of ten replica-hours
    summary = {
        "verdict": "PASS",
        "exposure": {"replica_hours": 85.54, "restart_events": 0},
    }
    bound = cumulative_exposure([summary], None)["crash_rate_upper_95"]
    assert (bound["per_replica_hour"], bound["per_10_replica_hours"]) == (3.5, 29.5)


def test_verdict_renders_coverage_and_exposure():
    clean = render_verdict(
        _summary(samples=_samples(engine=_pressured), coverage_targets=TARGETS)
    )
    short = render_verdict(_summary(coverage_targets=TARGETS))
    assert "# Engine soak: PASS" in clean
    assert "KV cache usage of at least 85% on every replica | met" in clean
    assert "Replicas x steady time: 1 x 0.09 h = 0.09 replica-hours" in clean
    assert "# Engine soak: INCONCLUSIVE" in short
    assert "| UNKNOWN |" in short and "The run is INCONCLUSIVE" in short


def test_parse_exporter_sums_series_per_replica():
    page = "\n".join(
        [
            "# HELP gpustack:request_success_total finished requests",
            'gpustack:request_success_total{finished_reason="stop",'
            'model_instance_name="a"} 3.0',
            'gpustack:request_success_total{finished_reason="length",'
            'model_instance_name="a"} 2.0',
            'gpustack:kv_cache_usage_ratio{model_instance_name="b",restart_count="0"} 0.25',
            "gpustack:kv_cache_usage_ratio{model_instance_name=\"a\"} 0.5 1700000000000",
            "gpustack:num_requests_running{worker_id=\"1\"} 7.0",
            'gpustack:other_total{model_instance_name="a"} 99.0',
            "gpustack:request_preemptions_total{model_instance_name=\"c\"} NaN",
        ]
    )
    assert parse_exporter(page) == {
        "a": {"request_success_total": 5.0, "kv_cache_usage_ratio": 0.5},
        "b": {"kv_cache_usage_ratio": 0.25},
    }


class _MetricsClient:
    """Stands in for the management API: records the ranges asked and
    answers what it is told to."""

    def __init__(self, answer=None):
        self.ranges = []
        self._answer = answer or (
            lambda params: _metrics_body({"a": [[params["start"], 1.0]]})
        )

    def get_model_metrics(self, model_id, **params):
        self.ranges.append((params["start"], params["end"]))
        result = self._answer(params)
        if isinstance(result, Exception):
            raise result
        return result


def _metrics_body(points_by_replica) -> dict:
    entry = {
        "status": "available",
        "series": [
            {"dimensions": {"model_instance_name": name}, "points": points}
            for name, points in points_by_replica.items()
        ],
    }
    return {
        "step": 15,
        "metrics": {
            metric: entry
            for metric in ("kv_usage", "running_requests", "waiting_requests")
        },
    }


def test_history_is_asked_in_ranges_no_longer_than_half_an_hour():
    client = _MetricsClient()
    history = fetch_history(client, 1, T0, T0 + 4000)
    # Three equal ranges, none longer than the finest resolution covers
    assert [end - start for start, end in client.ranges] == [1333, 1333, 1334]
    assert history["gaps"] == [] and history["step"] == 15
    assert history["series"]["kv_usage"]["a"]


def test_history_keeps_a_range_the_api_did_not_answer_as_a_gap():
    def answer(params):
        if params["start"] == T0 + 1333:
            raise GPUStackClientError("Request failed: 500", status_code=500)
        return _metrics_body({"a": [[params["start"], 1.0]]})

    history = fetch_history(_MetricsClient(answer), 1, T0, T0 + 4000)
    assert history["gaps"] == [[T0 + 1333, T0 + 2666]]
    assert [ts for ts, _ in history["series"]["kv_usage"]["a"]] == [T0, T0 + 2666]


def test_history_is_none_when_the_api_answers_nothing():
    client = _MetricsClient(
        lambda params: GPUStackClientError("Request failed: 404", status_code=404)
    )
    assert fetch_history(client, 1, T0, T0 + 4000) is None
    assert len(client.ranges) == 3


def test_history_point_shared_by_two_ranges_is_kept_once():
    def answer(params):
        return _metrics_body({"a": [[params["start"], 1.0], [params["end"], 2.0]]})

    history = fetch_history(_MetricsClient(answer), 1, T0, T0 + 4000)
    assert [ts for ts, _ in history["series"]["kv_usage"]["a"]] == [
        T0,
        T0 + 1333,
        T0 + 2666,
        T0 + 4000,
    ]
    assert FULL_RANGE == 1800


def test_run_containers_skip_the_pause_container():
    listed = "a-run-0\tUp\na-pause\tUp\nab-run-0\tUp\nother-run-0\tUp"
    assert run_containers(listed, "a") == ["a-run-0"]
