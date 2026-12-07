"""Analysis of an engine soak run: per-hour statistics and the verdict.

Everything here works on the records the scenario wrote to disk, so the
analysis of a finished run can be rerun, and is unit-tested, without a
server.
"""

import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from e2e.utils.coverage import COUNTERS, GAUGES

HOUR = 3600

# With no crash over T replica-hours, the crash rate per replica-hour is
# below ln(20)/T at 95 percent confidence (the zero-event bound of a Poisson
# rate). A bound is also given per this many replica-hours, which is one
# replica for one default-length night.
NIGHT_HOURS = 10


def load_jsonl(path) -> List[dict]:
    """Read the JSON lines a run wrote; a file that was never written is an
    empty run."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# A 4xx on a request that was made invalid on purpose is the answer the
# service owes; on any other request it counts against the service.
UNEXPECTED_4XX = "unexpected_4xx"

# Soft thresholds. They compare the run against itself (an hour against
# the other hours, the end against the beginning), so they need no
# per-model calibration.
DRIFT_RATIO = 1.5
RSS_GROWTH_PCT = 20.0
VRAM_GROWTH_MIB = 2048.0
# Samples averaged at each end of the window when a trend is measured
TREND_EDGE = 5


def failure_kind(record: dict) -> Optional[str]:
    """The failure class of a request record.

    Returns:
        None when the request succeeded, or failed as it was drawn to (an
        invalid request answered with 4xx, a stream the client aborted);
        otherwise the class of the failure.
    """
    error = record.get("error") or ""
    if not error or error == "aborted":
        return None
    if error == "http_4xx":
        return None if record.get("expected_client_error") else UNEXPECTED_4XX
    return error


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile of a series; None when the series is empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return round(ordered[rank - 1], 1)


def _rounded(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


def hourly_buckets(
    records: Sequence[dict], steady_start: float, bucket_seconds: float = HOUR
) -> List[dict]:
    """Group the steady-state requests into equal time buckets.

    Args:
        records: Request records with ``started_at`` in epoch seconds.
        steady_start: Records before this epoch second are excluded.
        bucket_seconds: Bucket length (an hour by default).

    Returns:
        One entry per bucket that saw traffic, ordered by time, with the
        request count, failures by class, success rate, TTFT and latency
        percentiles and the output volume.
    """
    buckets: Dict[int, dict] = {}
    for record in records:
        started_at = record["started_at"]
        if started_at < steady_start:
            continue
        index = int((started_at - steady_start) // bucket_seconds)
        bucket = buckets.setdefault(
            index,
            {
                "index": index,
                "start_offset_s": index * bucket_seconds,
                "requests": 0,
                "failures": 0,
                "failure_kinds": Counter(),
                "latency_ms": [],
                "ttft_ms": [],
                "output_tokens": 0,
                "first_at": started_at,
                "last_at": started_at,
            },
        )
        bucket["requests"] += 1
        bucket["last_at"] = max(bucket["last_at"], started_at)
        failure = failure_kind(record)
        if failure:
            bucket["failures"] += 1
            bucket["failure_kinds"][failure] += 1
            continue
        bucket["latency_ms"].append(record["latency_ms"])
        if record.get("ttft_ms") is not None:
            bucket["ttft_ms"].append(record["ttft_ms"])
        bucket["output_tokens"] += record.get("completion_tokens") or 0

    summary = []
    for index in sorted(buckets):
        bucket = buckets[index]
        span = max(1.0, min(bucket_seconds, bucket["last_at"] - bucket["first_at"]))
        summary.append(
            {
                "index": index,
                "start_offset_s": bucket["start_offset_s"],
                "requests": bucket["requests"],
                "failures": bucket["failures"],
                "failure_kinds": dict(bucket["failure_kinds"]),
                "success_rate": _rounded(
                    100
                    * (bucket["requests"] - bucket["failures"])
                    / bucket["requests"],
                    3,
                ),
                "p50_latency_ms": percentile(bucket["latency_ms"], 50),
                "p99_latency_ms": percentile(bucket["latency_ms"], 99),
                "p50_ttft_ms": percentile(bucket["ttft_ms"], 50),
                "p99_ttft_ms": percentile(bucket["ttft_ms"], 99),
                "output_tokens": bucket["output_tokens"],
                "output_tokens_per_s": _rounded(bucket["output_tokens"] / span),
            }
        )
    return summary


def _instance_samples(samples: Sequence[dict], since: Optional[float]) -> List[dict]:
    """Flatten the per-sample replica rows, optionally only those at or
    after ``since``."""
    rows = []
    for sample in samples:
        if sample.get("type") != "instances":
            continue
        if since is not None and sample["ts"] < since:
            continue
        rows.extend(sample.get("instances", []))
    return rows


def aggregate_instances(
    samples: Sequence[dict], steady_start: float
) -> Dict[int, dict]:
    """Per-replica state, restart and probe statistics.

    Restart counts are collected over the whole run, because a restart that
    happened during warmup is still a restart. States and probes are judged
    on the steady state only.

    Returns:
        Replica id -> statistics, for every replica the observer saw.
        ``restart_count_values`` lists every restart count the replica
        showed: a count that rises means the engine process was restarted,
        and one that drops means the replica's workload was recreated.
    """
    stats: Dict[int, dict] = {}
    for since, field in ((None, "restarts"), (steady_start, "steady")):
        for row in _instance_samples(samples, since):
            entry = stats.setdefault(
                row["id"],
                {
                    "id": row["id"],
                    "name": row.get("name"),
                    "restart_count_values": set(),
                    "last_restart_time": None,
                    "states": Counter(),
                    "state_samples": 0,
                    "probe_samples": 0,
                    "probe_failures": 0,
                    "probe_incorrect": 0,
                    "probe_baseline_correct": None,
                },
            )
            if field == "restarts":
                entry["restart_count_values"].add(row.get("restart_count") or 0)
                entry["last_restart_time"] = (
                    row.get("last_restart_time") or entry["last_restart_time"]
                )
                continue
            entry["states"][row.get("state")] += 1
            entry["state_samples"] += 1
            if row.get("probe_ok"):
                if entry["probe_baseline_correct"] is None:
                    entry["probe_baseline_correct"] = bool(row.get("probe_correct"))
                if not row.get("probe_correct"):
                    entry["probe_incorrect"] += 1
            else:
                entry["probe_failures"] += 1
            entry["probe_samples"] += 1
    for entry in stats.values():
        entry["states"] = dict(entry["states"])
        entry["restart_count_values"] = sorted(entry["restart_count_values"])
    return stats


def memory_trend(samples: Sequence[dict], steady_start: float) -> Dict[str, dict]:
    """First and last reading of every container and GPU in the steady
    state, each averaged over a few samples so one spike does not become a
    trend."""
    containers: Dict[str, List[float]] = {}
    gpus: Dict[str, List[float]] = {}
    for sample in samples:
        if sample.get("type") != "host" or sample["ts"] < steady_start:
            continue
        for name, rss in (sample.get("containers") or {}).items():
            if rss is not None:
                containers.setdefault(name, []).append(rss)
        for index, gpu in (sample.get("gpus") or {}).items():
            if gpu.get("memory_used_mib") is not None:
                gpus.setdefault(index, []).append(gpu["memory_used_mib"])

    def first_last(series: Dict[str, List[float]], unit: str) -> Dict[str, dict]:
        trend = {}
        for key, values in series.items():
            head = values[:TREND_EDGE]
            tail = values[-TREND_EDGE:]
            first = sum(head) / len(head)
            last = sum(tail) / len(tail)
            trend[key] = {
                "samples": len(values),
                "first": round(first, 1),
                "last": round(last, 1),
                "growth": round(last - first, 1),
                "growth_pct": _rounded(100 * (last - first) / first if first else None),
                "unit": unit,
            }
        return trend

    return {
        "containers": first_last(containers, "MiB"),
        "gpus": first_last(gpus, "MiB"),
    }


def canary_summary(canary: Sequence[dict], steady_start: float) -> dict:
    """Canary results split into the baseline and the steady state.

    A prompt is stable when the model answered it right throughout the
    baseline (the rounds before the warmup ended). A stable prompt missed
    later is a correctness finding; a prompt already missed in the baseline
    is reported but not judged.
    """
    baseline_misses = set()
    for record in canary:
        if record["started_at"] < steady_start and not record["ok"]:
            baseline_misses.add(record["prompt_index"])
    all_prompts = {record["prompt_index"] for record in canary}
    stable = sorted(all_prompts - baseline_misses)

    steady = [record for record in canary if record["started_at"] >= steady_start]
    misses = [
        {
            "started_at": record["started_at"],
            "prompt_index": record["prompt_index"],
            "expected": record.get("expected"),
            "actual": (record.get("actual") or "")[:200],
            "error": record.get("error") or "",
            "status": record.get("status"),
        }
        for record in steady
        if not record["ok"]
    ]
    return {
        "stable_prompts": stable,
        "unstable_prompts": sorted(baseline_misses),
        "baseline_rounds": _rounds(canary, lambda r: r["started_at"] < steady_start),
        "steady_rounds": _rounds(canary, lambda r: r["started_at"] >= steady_start),
        "steady_prompts": len(steady),
        "stable_misses": [m for m in misses if m["prompt_index"] in stable],
        "unstable_misses": len([m for m in misses if m["prompt_index"] not in stable]),
    }


def _rounds(records: Sequence[dict], keep) -> int:
    """Number of complete passes over the prompt set among the records."""
    sent = Counter(r["prompt_index"] for r in records if keep(r))
    return min(sent.values()) if sent else 0


def _criterion(name: str, passed: bool, value, detail: str) -> dict:
    return {
        "name": name,
        "severity": "hard",
        "passed": bool(passed),
        "value": value,
        "detail": detail,
    }


def _finding(name: str, passed: bool, value, threshold, detail: str) -> dict:
    return {
        "name": name,
        "severity": "soft",
        "passed": bool(passed),
        "value": value,
        "threshold": threshold,
        "detail": detail,
    }


def _drift(series: Sequence[Optional[float]]) -> Optional[float]:
    """Ratio of the worst bucket to the median bucket of a series."""
    values = sorted(v for v in series if v is not None)
    if len(values) < 3:
        return None
    median = values[len(values) // 2]
    return _rounded(values[-1] / median, 2) if median > 0 else None


def _failures(requests: Sequence[dict], steady_start: float) -> tuple:
    """Request failures by class, over the steady state and over the run."""
    steady_failures: Counter = Counter()
    all_failures: Counter = Counter()
    for record in requests:
        failure = failure_kind(record)
        if failure:
            all_failures[failure] += 1
            if record["started_at"] >= steady_start:
                steady_failures[failure] += 1
    return steady_failures, all_failures


def _replica_findings(instances: Dict[int, dict]) -> dict:
    """What the replica statistics show: restarts, states outside running
    and failed or wrong direct probes, per replica and only where there
    are any."""
    restart_changes = {
        entry["name"]: entry["restart_count_values"]
        for entry in instances.values()
        if len(entry["restart_count_values"]) > 1
    }
    non_running = {
        entry["name"]: {
            state: count
            for state, count in entry["states"].items()
            if state != "running"
        }
        for entry in instances.values()
        if entry["state_samples"]
    }
    return {
        "restart_changes": restart_changes,
        "non_running": {name: s for name, s in non_running.items() if s},
        "probe_failures": {
            entry["name"]: entry["probe_failures"]
            for entry in instances.values()
            if entry["probe_failures"]
        },
        "probe_total": sum(entry["probe_samples"] for entry in instances.values()),
        "probe_incorrect": {
            entry["name"]: entry["probe_incorrect"]
            for entry in instances.values()
            if entry["probe_incorrect"] and entry["probe_baseline_correct"]
        },
    }


def _hard_criteria(
    instances: Dict[int, dict],
    steady_requests: int,
    steady_failures: Counter,
    canary_stats: dict,
) -> List[dict]:
    """The conditions a run fails on."""
    found = _replica_findings(instances)
    return [
        _criterion(
            "restart_count_unchanged",
            bool(instances) and not found["restart_changes"],
            found["restart_changes"] or {"replicas_sampled": len(instances)},
            (
                "restart counts seen per replica (more than one = restarted)"
                if instances
                else "no replica was sampled"
            ),
        ),
        _criterion(
            "replicas_stay_running",
            not found["non_running"],
            found["non_running"],
            "steady-state samples outside running, per replica and state",
        ),
        _criterion(
            "direct_probe_succeeds",
            found["probe_total"] > 0 and not found["probe_failures"],
            {
                "failures": found["probe_failures"],
                "samples": found["probe_total"],
            },
            (
                "failed direct probes per replica"
                if found["probe_total"]
                else "no direct probe was taken"
            ),
        ),
        _criterion(
            "no_unexpected_request_failures",
            steady_requests > 0 and not steady_failures,
            {"requests": steady_requests, "failures": dict(steady_failures)},
            (
                "steady-state request failures by class"
                if steady_requests
                else "no steady-state request was made"
            ),
        ),
        _criterion(
            "answers_stay_correct",
            canary_stats["steady_rounds"] >= 1
            and not canary_stats["stable_misses"]
            and not found["probe_incorrect"],
            {
                "canary_rounds": canary_stats["steady_rounds"],
                "canary_misses": len(canary_stats["stable_misses"]),
                "probe_incorrect": found["probe_incorrect"],
            },
            (
                "steady-state misses on canary prompts the model gets right "
                "in the baseline, and wrong direct-probe answers per replica"
                if canary_stats["steady_rounds"]
                else "no steady-state canary round completed"
            ),
        ),
    ]


def _soft_findings(hours: Sequence[dict], memory: Dict[str, dict]) -> List[dict]:
    """The trends a run is reported on but does not fail on."""
    rss_growth = {
        name: trend["growth_pct"]
        for name, trend in memory["containers"].items()
        if trend["growth_pct"] is not None
    }
    vram_growth = {index: trend["growth"] for index, trend in memory["gpus"].items()}
    return [
        _finding(
            "p99_ttft_drift",
            (_drift([h["p99_ttft_ms"] for h in hours]) or 0) <= DRIFT_RATIO,
            _drift([h["p99_ttft_ms"] for h in hours]),
            DRIFT_RATIO,
            "worst hourly p99 TTFT over the median hourly p99 TTFT",
        ),
        _finding(
            "p99_latency_drift",
            (_drift([h["p99_latency_ms"] for h in hours]) or 0) <= DRIFT_RATIO,
            _drift([h["p99_latency_ms"] for h in hours]),
            DRIFT_RATIO,
            "worst hourly p99 latency over the median hourly p99 latency",
        ),
        _finding(
            "container_rss_growth",
            all(v <= RSS_GROWTH_PCT for v in rss_growth.values()),
            rss_growth,
            RSS_GROWTH_PCT,
            "replica container RSS growth over the steady state, percent",
        ),
        _finding(
            "gpu_memory_growth",
            all(v <= VRAM_GROWTH_MIB for v in vram_growth.values()),
            vram_growth,
            VRAM_GROWTH_MIB,
            "per-GPU used memory growth over the steady state, MiB",
        ),
    ]


def _engine_entry(row: dict) -> dict:
    return {
        "id": row["id"],
        "name": row.get("name"),
        "samples": 0,
        "first": {},
        "last": {},
        "peak": {},
    }


def _read_engine(entry: dict, metrics: dict) -> None:
    """Fold one reading of a replica's engine metrics into its statistics."""
    entry["samples"] += 1
    for metric, value in metrics.items():
        if metric in COUNTERS:
            entry["first"].setdefault(metric, value)
            entry["last"][metric] = value
        elif metric in GAUGES:
            entry["peak"][metric] = max(entry["peak"].get(metric, value), value)


def _finish_engine(stats: Dict[int, dict]) -> None:
    """Turn the first and last counter readings into growth over the run.

    A counter that went backwards was reset by a restart; its growth is
    then not known.
    """
    for entry in stats.values():
        entry["counters"] = {
            metric: (
                None
                if entry["last"][metric] < entry["first"][metric]
                else int(entry["last"][metric] - entry["first"][metric])
            )
            for metric in entry["last"]
        }
        del entry["first"], entry["last"]


def engine_metrics(samples: Sequence[dict], steady_start: float) -> dict:
    """The engine metrics the observer read over the steady state.

    Args:
        samples: Observer samples whose replica rows may carry an
            ``engine`` reading.
        steady_start: First epoch second of the steady state.

    Returns:
        ``replicas`` (replica id -> statistics: counter growth, gauge
        peaks and the number of readings) and ``inflight``, the requests
        running or waiting on all replicas together at each sample on which
        every replica reported, as [timestamp, requests] points.
    """
    stats: Dict[int, dict] = {}
    inflight: List[list] = []
    for sample in samples:
        if sample.get("type") != "instances" or sample["ts"] < steady_start:
            continue
        rows = sample.get("instances", [])
        readings = [row.get("engine") for row in rows]
        # A sum over some of the replicas is not the load in flight, so
        # only samples on which every replica reported count.
        if rows and all(readings):
            inflight.append(
                [
                    sample["ts"],
                    sum(
                        m.get("num_requests_running", 0)
                        + m.get("num_requests_waiting", 0)
                        for m in readings
                    ),
                ]
            )
        for row in rows:
            if row.get("engine"):
                _read_engine(
                    stats.setdefault(row["id"], _engine_entry(row)), row["engine"]
                )
    _finish_engine(stats)
    return {"replicas": stats, "inflight": inflight}


def _history_peak(history: Optional[dict], metric: str, name: str) -> Optional[float]:
    """Highest value of one replica in one metric of the model metrics API."""
    points = ((history or {}).get("series") or {}).get(metric, {}).get(name) or []
    values = [value for _, value in points if value is not None]
    return max(values) if values else None


def _points_by_time(points: Optional[list]) -> dict:
    return {ts: value for ts, value in points or [] if value is not None}


def _history_inflight_peak(
    history: Optional[dict], names: Sequence[str]
) -> Optional[float]:
    """Highest number of requests running or waiting on all the replicas at
    once, over the model metrics API series; None when they have none."""
    series = (history or {}).get("series") or {}
    running, waiting = (
        series.get("running_requests") or {},
        series.get("waiting_requests") or {},
    )
    if not (running or waiting):
        return None
    running = {name: _points_by_time(running.get(name)) for name in names}
    waiting = {name: _points_by_time(waiting.get(name)) for name in names}
    times = set()
    for name in names:
        times.update(running[name])
        times.update(waiting[name])
    totals = [
        sum(running[name][ts] + waiting[name][ts] for name in names)
        for ts in times
        if all(ts in running[name] and ts in waiting[name] for name in names)
    ]
    return max(totals) if totals else None


def _lowest(values) -> Optional[float]:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _every_status(target, values) -> str:
    """Status of a target every replica has to reach."""
    values = list(values)
    if not target:
        return "off"
    if not values or any(value is None for value in values):
        return "unknown"
    return "met" if all(value >= target for value in values) else "missed"


def _one_status(target, value) -> str:
    """Status of a target with one achieved value."""
    return _every_status(target, [value])


def _has_history(history: Optional[dict], metric: str) -> bool:
    return bool(history and any(history.get("series", {}).get(metric, {}).values()))


def _kv_check(target, names, history, by_name) -> dict:
    """Peak KV cache usage of every replica, in percent."""
    values = {name: _history_peak(history, "kv_usage", name) for name in names}
    for name, value in values.items():
        # Without a history point for a replica, the observer's readings
        # stand in
        if value is None and name in by_name:
            ratio = by_name[name]["peak"].get("kv_cache_usage_ratio")
            values[name] = None if ratio is None else round(100 * ratio, 1)
    source = "worker_exporter" if any(v is not None for v in values.values()) else None
    return {
        "target": target,
        "unit": "percent",
        "scope": "every replica",
        "per_replica": values,
        "worst": _lowest(values.values()),
        "source": "model_metrics_api" if _has_history(history, "kv_usage") else source,
        "status": _every_status(target, values.values()),
    }


def _preemption_check(target, names, by_name) -> dict:
    """Requests every replica had preempted, from the engine counter."""
    values = {
        name: by_name.get(name, {}).get("counters", {}).get("request_preemptions_total")
        for name in names
    }
    counted = [value for value in values.values() if value is not None]
    return {
        "target": target,
        "unit": "requests",
        "scope": "every replica",
        "per_replica": values,
        "worst": _lowest(counted),
        "total": sum(counted),
        "source": "worker_exporter" if counted else None,
        "status": _every_status(target, values.values()),
    }


def _inflight_check(target, names, history, engine) -> dict:
    """Highest number of requests in flight on all the replicas at once."""
    peak = _history_inflight_peak(history, names)
    source = "model_metrics_api" if peak is not None else None
    if peak is None:
        peak = max((value for _, value in engine["inflight"]), default=None)
        source = "worker_exporter" if peak is not None else None
    return {
        "target": target,
        "unit": "requests",
        "scope": "all replicas at once",
        "peak": peak,
        "source": source,
        "status": _one_status(target, peak),
    }


def coverage_summary(
    *,
    targets: dict,
    history: Optional[dict],
    engine: dict,
    instances: Dict[int, dict],
) -> dict:
    """Whether the load reached the engine states a clean run is read for.

    Args:
        targets: ``kv_usage_peak`` (percent, on every replica),
            ``preemptions`` (requests, on every replica) and ``inflight``
            (requests, on all replicas at once) the load has to reach; a
            target of zero is off.
        history: Per-replica series from the model metrics API, as
            ``coverage.fetch_history`` returns them, or None.
        engine: Engine metrics the observer read, as ``engine_metrics``
            returns them.
        instances: Replica statistics of the run, as
            ``aggregate_instances`` returns them.

    Returns:
        ``checks`` (one entry per target with what was achieved, where it
        was read from and its status: ``met``, ``missed``, ``unknown`` when
        it could not be read for every replica, or ``off``) and the
        ``status`` of the whole, which is ``met`` only when no target is
        missed or unknown.
    """
    names = sorted(entry["name"] for entry in instances.values() if entry.get("name"))
    by_name = {entry["name"]: entry for entry in engine["replicas"].values()}
    checks = {
        "kv_usage_peak": _kv_check(
            targets.get("kv_usage_peak", 0), names, history, by_name
        ),
        "preemptions": _preemption_check(targets.get("preemptions", 0), names, by_name),
        "inflight_peak": _inflight_check(
            targets.get("inflight", 0), names, history, engine
        ),
    }
    statuses = {check["status"] for check in checks.values()}
    if statuses == {"off"}:
        status = "off"
    elif "missed" in statuses:
        status = "missed"
    elif "unknown" in statuses:
        status = "unknown"
    else:
        status = "met"
    return {"targets": targets, "checks": checks, "status": status}


def _crash_bound(replica_hours: float) -> Optional[dict]:
    """Upper bound on the crash rate given no crash over some replica-hours."""
    if replica_hours <= 0:
        return None
    rate = math.log(20) / replica_hours
    return {
        "per_replica_hour": _rounded(100 * rate),
        f"per_{NIGHT_HOURS}_replica_hours": _rounded(
            100 * (1 - math.exp(-NIGHT_HOURS * rate))
        ),
    }


def _restarts(instances: Dict[int, dict]) -> List[dict]:
    """The replicas that restarted, with the restart count and the time of
    the last restart the server records for them, earliest first.

    Whether the replicas went down together or one after another is the
    first thing to tell about a night of restarts, and the server's own
    record of it is exact to the second where sampling is not.
    """
    restarts = [
        {
            "replica": entry.get("name"),
            "restart_count": max(entry["restart_count_values"]),
            "last_restart_time": entry.get("last_restart_time"),
        }
        for entry in instances.values()
        if len(entry["restart_count_values"]) > 1
    ]
    return sorted(restarts, key=lambda restart: restart["last_restart_time"] or "")


def exposure_summary(
    *,
    requests: Sequence[dict],
    instances: Dict[int, dict],
    engine: dict,
    steady_start: float,
    ended_at: float,
) -> dict:
    """How much restart-free time and traffic a run put behind its result.

    A run is one sample per replica-hour as far as crashes go, so the
    replica-hours say what a clean run rules out: a night of nine replicas
    says much less than nine nights of them. The engine's own counters give
    the requests and tokens served; the load driver's records stand in when
    they could not be read.

    Args:
        requests: Load request records.
        instances: Replica statistics of the run.
        engine: Engine metrics the observer read.
        steady_start: First epoch second of the steady state.
        ended_at: Load end, in epoch seconds.

    Returns:
        Replicas and hours (``replica_hours`` is their product over the
        steady state), the restarts seen, the requests and tokens of the
        steady state, and, for a run without a restart, the ``crash_rate_upper_95``
        that puts on the crash rate.
    """
    hours = max(0.0, ended_at - steady_start) / HOUR
    replicas = len(instances)
    events = sum(len(entry["restart_count_values"]) > 1 for entry in instances.values())
    steady = [r for r in requests if r["started_at"] >= steady_start]
    served = [r for r in steady if not failure_kind(r)]
    replica_hours = round(replicas * hours, 2)
    return {
        "replicas": replicas,
        "hours_per_replica": round(hours, 2),
        "replica_hours": replica_hours,
        "restart_events": events,
        "restarts": _restarts(instances),
        "requests_steady": len(steady),
        "prompt_tokens_steady": sum(r.get("prompt_tokens") or 0 for r in served),
        "completion_tokens_steady": sum(
            r.get("completion_tokens") or 0 for r in served
        ),
        "engine_served": _engine_served(engine, replicas),
        # Bound on the unrounded hours: a short run's replica-hours are a
        # small number, where rounding to two digits is a large change
        "crash_rate_upper_95": _crash_bound(replicas * hours) if events == 0 else None,
    }


def _engine_served(engine: dict, replicas: int) -> dict:
    """Requests and tokens the engines counted over the steady state; None
    for a counter that not every replica reported."""
    served = {}
    for counter in (
        "request_success_total",
        "prompt_tokens_total",
        "generation_tokens_total",
    ):
        growth = [
            entry["counters"].get(counter) for entry in engine["replicas"].values()
        ]
        complete = replicas > 0 and len(growth) == replicas and None not in growth
        served[counter] = int(sum(growth)) if complete else None
    return served


def cumulative_exposure(summaries: Sequence[dict], scenario: Optional[dict]) -> dict:
    """Restart-free replica-hours of the runs judged with one scenario.

    Args:
        summaries: Summaries of the runs to add up, the current one among
            them.
        scenario: Settings the current run was judged with; runs judged
            with others are left out.

    Returns:
        How many such runs had no restart and how many replica-hours they
        add up to, the bound that puts on the crash rate, and how many runs
        of the scenario did see a restart.
    """
    same = [s for s in summaries if scenario is None or s.get("scenario") == scenario]
    clean = [
        s
        for s in same
        if s.get("verdict") in ("PASS", "INCONCLUSIVE")
        and (s.get("exposure") or {}).get("restart_events") == 0
    ]
    hours = sum((s.get("exposure") or {}).get("replica_hours") or 0 for s in clean)
    return {
        "runs": len(clean),
        "replica_hours": _rounded(hours, 2),
        "crash_rate_upper_95": _crash_bound(hours),
        "runs_with_restarts": sum(
            (s.get("exposure") or {}).get("restart_events", 0) > 0 for s in same
        ),
    }


def build_summary(
    *,
    requests: Sequence[dict],
    samples: Sequence[dict],
    canary: Sequence[dict],
    incidents: Sequence[dict],
    started_at: float,
    steady_start: float,
    ended_at: float,
    replica_count: int,
    coverage_targets: Optional[dict] = None,
    history: Optional[dict] = None,
    scenario: Optional[dict] = None,
    prior_summaries: Sequence[dict] = (),
) -> dict:
    """Judge a soak run.

    Args:
        requests: Load request records.
        samples: Observer samples (replica rows, host rows, API errors).
        canary: Canary records.
        incidents: Incident records written by the observer.
        started_at: Load start, in epoch seconds.
        steady_start: First epoch second of the steady state.
        ended_at: Load end, in epoch seconds.
        replica_count: Replicas the scenario asked to deploy.
        coverage_targets: Engine states the load has to reach (see
            ``coverage_summary``); None judges without them.
        history: Per-replica series from the model metrics API, or None.
        scenario: Settings the run was judged with, kept with the summary
            so earlier runs with the same settings can be added up.
        prior_summaries: Summaries of earlier runs.

    Returns:
        Run statistics, the hard criteria, the soft findings, the coverage
        and the exposure, and the verdict: FAIL when a hard criterion
        fails; INCONCLUSIVE when none does but the load did not reach, or
        could not be shown to reach, a coverage target; PASS otherwise.
    """
    instances = aggregate_instances(samples, steady_start)
    hours = hourly_buckets(requests, steady_start)
    canary_stats = canary_summary(canary, steady_start)
    steady_failures, all_failures = _failures(requests, steady_start)
    steady_requests = sum(hour["requests"] for hour in hours)
    criteria = _hard_criteria(instances, steady_requests, steady_failures, canary_stats)
    engine = engine_metrics(samples, steady_start)
    memory = memory_trend(samples, steady_start)
    coverage = (
        coverage_summary(
            targets=coverage_targets,
            history=history,
            engine=engine,
            instances=instances,
        )
        if coverage_targets is not None
        else None
    )
    exposure = exposure_summary(
        requests=requests,
        instances=instances,
        engine=engine,
        steady_start=steady_start,
        ended_at=ended_at,
    )
    failed = any(not criterion["passed"] for criterion in criteria)
    covered = coverage is None or coverage["status"] in ("met", "off")
    verdict = "FAIL" if failed else ("PASS" if covered else "INCONCLUSIVE")

    reasons = Counter(incident.get("reason") for incident in incidents)
    return {
        "verdict": verdict,
        "started_at": _iso(started_at),
        "steady_start": _iso(steady_start),
        "ended_at": _iso(ended_at),
        "duration_s": round(ended_at - started_at),
        "warmup_s": round(steady_start - started_at),
        "steady_s": round(max(0.0, ended_at - steady_start)),
        "replicas_requested": replica_count,
        "replicas_seen": len(instances),
        "scenario": scenario,
        "requests": {
            "total": len(requests),
            "steady": steady_requests,
            "failures_all": dict(all_failures),
            "failures_steady": dict(steady_failures),
        },
        "criteria": criteria,
        "soft_findings": _soft_findings(hours, memory),
        "coverage": coverage,
        "exposure": exposure,
        "cumulative": cumulative_exposure(
            [
                *prior_summaries,
                {
                    "scenario": scenario,
                    "verdict": verdict,
                    "exposure": exposure,
                },
            ],
            scenario,
        ),
        "canary": canary_stats,
        "instances": {
            entry["name"]: {k: v for k, v in entry.items() if k not in ("id", "name")}
            for entry in sorted(instances.values(), key=lambda e: e["name"] or "")
        },
        "memory": memory,
        "hourly": hours,
        "incidents": dict(reasons),
    }


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")


def _format_duration(seconds: float) -> str:
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _format_offset(offset_s: float) -> str:
    hours, rem = divmod(int(offset_s), 3600)
    return f"{hours}h{rem // 60:02d}m"


_COVERAGE_TARGETS = {
    "kv_usage_peak": "KV cache usage of at least {target}% on every replica",
    "preemptions": "at least {target} preempted request on every replica",
    "inflight_peak": "at least {target} requests in flight on all replicas at once",
}
_CHECK_RESULT = {"met": "met", "missed": "MISSED", "unknown": "UNKNOWN", "off": "off"}
_CHECK_SOURCE = {
    "model_metrics_api": "model metrics API",
    "worker_exporter": "worker metrics exporter",
}


def _number(value) -> str:
    """A reading for the verdict: one decimal at most, and no trailing
    ``.0`` on a whole number."""
    return f"{round(value, 1):g}" if isinstance(value, float) else str(value)


def _range(values) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return "not read"
    low, high = min(present), max(present)
    low, high = _number(low), _number(high)
    return low if low == high else f"{low}–{high}"


def _achieved(check: dict) -> str:
    if "peak" in check:
        return (
            f"peak {_number(check['peak'])} requests"
            if check["peak"] is not None
            else "not read"
        )
    values = list(check["per_replica"].values())
    if check["unit"] == "percent":
        return f"lowest replica peak {_range([check['worst']])}%, replicas {_range(values)}%"
    reached = sum(value is not None and value > 0 for value in values)
    return f"{reached} of {len(values)} replicas, {check['total']} preempted in all"


def _coverage_lines(coverage: dict) -> List[str]:
    if not coverage:
        return []
    lines = [
        "",
        "## Coverage",
        "",
        "| Target | Result | Achieved | Read from |",
        "|---|---|---|---|",
    ]
    for name, check in coverage["checks"].items():
        lines.append(
            f"| {_COVERAGE_TARGETS[name].format(target=_number(check['target']))} "
            f"| {_CHECK_RESULT[check['status']]} | {_achieved(check)} "
            f"| {_CHECK_SOURCE.get(check.get('source'), 'nothing')} |"
        )
    open_ = [
        name for name, check in coverage["checks"].items() if check["status"] != "met"
    ]
    if coverage["status"] in ("missed", "unknown"):
        lines += [
            "",
            "No hard criterion failed, but the result covers only what the load "
            "reached: "
            + "; ".join(
                f"{name} {_CHECK_RESULT[coverage['checks'][name]['status']].lower()}"
                for name in open_
                if coverage["checks"][name]["status"] in ("missed", "unknown")
            )
            + ". The run is INCONCLUSIVE until these are met.",
        ]
    return lines


def _exposure_lines(summary: dict) -> List[str]:
    exposure = summary["exposure"]
    bound = exposure["crash_rate_upper_95"]
    served = exposure["engine_served"]
    lines = [
        "",
        "## Exposure",
        "",
        f"- Replicas x steady time: {exposure['replicas']} x "
        f"{exposure['hours_per_replica']} h = {exposure['replica_hours']} replica-hours",
        f"- Restarts seen: {exposure['restart_events']}"
        + (
            f"; with none, the crash rate per replica-hour is below "
            f"{bound['per_replica_hour']}% at 95% confidence "
            f"({bound[f'per_{NIGHT_HOURS}_replica_hours']}% per {NIGHT_HOURS} "
            "replica-hours)"
            if bound
            else "; no crash rate is ruled out by a run with a restart"
        ),
        *(
            [
                "- Restarted replicas (count, last restart by the server's "
                "record): "
                + ", ".join(
                    f"{r['replica']} ({r['restart_count']}, {r['last_restart_time']})"
                    for r in exposure["restarts"]
                )
            ]
            if exposure["restarts"]
            else []
        ),
        f"- Steady-state requests: {exposure['requests_steady']} by the load driver, "
        + (
            f"{served['request_success_total']} finished by the engines; tokens in/out "
            f"by the engines: {served['prompt_tokens_total']} / "
            f"{served['generation_tokens_total']}"
            if served["request_success_total"] is not None
            else "not counted by the engines"
        ),
    ]
    cumulative = summary["cumulative"]
    if cumulative["runs"] > 1:
        bound = cumulative["crash_rate_upper_95"]
        lines.append(
            f"- Runs of this scenario without a restart, this one included: "
            f"{cumulative['runs']}, {cumulative['replica_hours']} replica-hours; "
            f"crash rate per replica-hour below {bound['per_replica_hour']}% at 95% "
            f"confidence ({bound[f'per_{NIGHT_HOURS}_replica_hours']}% per "
            f"{NIGHT_HOURS} replica-hours); runs with a restart: "
            f"{cumulative['runs_with_restarts']}"
        )
    return lines


def render_verdict(summary: dict) -> str:
    """Render a summary as the markdown verdict attached to the report."""
    lines = [
        f"# Engine soak: {summary['verdict']}",
        "",
        f"- Run: {summary['started_at']} to {summary['ended_at']} "
        f"({_format_duration(summary['duration_s'])}, warmup "
        f"{_format_duration(summary['warmup_s'])})",
        f"- Replicas: {summary['replicas_seen']} seen of "
        f"{summary['replicas_requested']} requested",
        f"- Steady-state requests: {summary['requests']['steady']}, "
        f"failures: {summary['requests']['failures_steady'] or 'none'}",
        "",
        "## Hard criteria",
        "",
        "| Criterion | Result | Value |",
        "|---|---|---|",
    ]
    for criterion in summary["criteria"]:
        lines.append(
            f"| {criterion['name']} | {'pass' if criterion['passed'] else 'FAIL'} "
            f"| {criterion['detail']}: {_short(criterion['value'])} |"
        )
    lines += _coverage_lines(summary.get("coverage"))
    lines += _exposure_lines(summary)
    lines += [
        "",
        "## Soft findings",
        "",
        "| Finding | Result | Value (threshold) |",
        "|---|---|---|",
    ]
    for finding in summary["soft_findings"]:
        lines.append(
            f"| {finding['name']} | {'ok' if finding['passed'] else 'LOOK'} "
            f"| {_short(finding['value'])} ({finding['threshold']}) |"
        )
    lines += [
        "",
        "## Hourly (steady state)",
        "",
        "| Hour | Requests | Success % | p50 TTFT ms | p99 TTFT ms "
        "| p50 latency ms | p99 latency ms | out tok/s | Failures |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for hour in summary["hourly"]:
        lines.append(
            f"| {_format_offset(hour['start_offset_s'])} | {hour['requests']} "
            f"| {hour['success_rate']} | {hour['p50_ttft_ms']} | {hour['p99_ttft_ms']} "
            f"| {hour['p50_latency_ms']} | {hour['p99_latency_ms']} "
            f"| {hour['output_tokens_per_s']} | {hour['failure_kinds'] or ''} |"
        )
    if summary["incidents"]:
        lines += ["", "## Incidents by reason", ""]
        lines += [
            f"- {reason}: {count}" for reason, count in summary["incidents"].items()
        ]
    lines.append("")
    return "\n".join(lines)


def _short(value) -> str:
    text = str(value)
    return text if len(text) <= 160 else text[:157] + "..."
