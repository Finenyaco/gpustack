"""Engine soak: replicas under sustained mixed load for hours.

Test Case 27: keep replicas of a configured model under a mixed load for
hours, judging every replica and the service the whole time
    -> TestEngineSoak.test_replicas_survive_sustained_load

The scenario holds the GPUs for as long as ``soak.duration``, so it is
deselected unless ``-m soak`` selects it. A managed deployment and the API
key are left in place when ``--skip-cleanup`` is given; an existing model
is never removed by the scenario.

Before a managed load starts, the detectors are shown to report an
injected hang and crash (see ``detector_check``). A run with no finding is
PASS only when the load also reached the coverage targets; otherwise it is
INCONCLUSIVE, and the verdict names what was not reached.
"""

import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence

import allure
import pytest

from e2e.utils.backends import resolve_backend_version
from e2e.utils.client import GPUStackClient, GPUStackClientError
from e2e.utils.config import E2EConfig, SoakConfig, parse_duration
from e2e.utils.coverage import EngineMetrics, fetch_history
from e2e.utils.docker import SHARED_SERVER_ROLE, DockerManager
from e2e.utils.detector_check import run_detector_check
from e2e.utils.load import CanaryRunner, JsonlWriter, LoadDriver
from e2e.utils.models import ModelHelper, model_name
from e2e.utils.observe import (
    EvidenceCollector,
    InstanceObserver,
    direct_probe_reachable,
)
from e2e.utils.soak_deployment import (
    SoakTarget,
    prepare_target,
    resolved_repo_id,
    scenario_for_target,
)
from e2e.utils.soak_report import build_summary, load_jsonl, render_verdict
from e2e.utils.wait import check_model_instances_health, wait_for_model_serving

logger = logging.getLogger(__name__)

LOAD_SEED = 20261130
# Seconds between progress lines in the log, and between rewrites of the
# partial verdict. A partial verdict re-reads every request so far, which
# is over a million records towards the end of a night, so it is hourly.
PROGRESS_INTERVAL = 300
CHECKPOINT_INTERVAL = 3600
# Evidence reasons whose captured engine logs are attached to the report
LOG_REASONS = ("restart_count", "probe_failed", "state_error")
ATTACHED_LOG_LINES = 150


def _attach(name: str, content, kind=None) -> None:
    if not isinstance(content, str):
        content = json.dumps(content, indent=2, default=str)
    allure.attach(
        content, name=name, attachment_type=kind or allure.attachment_type.JSON
    )


def _run_dir(soak: SoakConfig, version: Optional[str]) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    path = Path(soak.report_dir) / f"{stamp}-engine-soak-vLLM-{version or 'default'}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _environment(
    client: GPUStackClient, docker: Optional[DockerManager], soak: SoakConfig
) -> dict:
    """Server version, deployment image, host hardware and the scenario
    settings."""
    environment = {
        "server": client.get_version(),
        "gpustack_image": docker.image if docker else None,
        "settings": {
            "duration": soak.duration,
            "warmup": soak.warmup,
            "deployment_mode": soak.deployment.mode,
            "replicas": soak.replicas,
            "gpu_memory_utilization": soak.gpu_memory_utilization,
            "concurrency": soak.concurrency,
            "stream_ratio": soak.stream_ratio,
            "abort_ratio": soak.abort_ratio,
            "invalid_ratio": soak.invalid_ratio,
            "canary_interval": soak.canary_interval,
            "sample_interval": soak.sample_interval,
            "load_seed": LOAD_SEED,
            "coverage": {
                "kv_usage_peak": soak.coverage.kv_usage_peak,
                "preemptions": soak.coverage.preemptions,
                "inflight_ratio": soak.coverage.inflight_ratio,
            },
        },
    }
    if docker:
        result = docker.executor.run(
            [
                "sh",
                "-c",
                "hostname; uptime; echo ---GPU; nvidia-smi --query-gpu=index,name,"
                "memory.total,memory.used,driver_version --format=csv,noheader; "
                "echo ---MEM; free -m | sed -n 2p; echo ---DISK; df -h / | tail -1",
            ],
            check=False,
            sudo=docker.use_sudo,
        )
        environment["host"] = (result.stdout or result.stderr).strip()
    return environment


def _wait_key_accepted(client: GPUStackClient, model: str, timeout: float) -> None:
    """Wait until the gateway authenticates a freshly created API key.

    The gateway learns a new key on its next reconciliation, so inference
    with it answers 401/403 for a short while after creation.
    """
    deadline = time.time() + timeout
    while True:
        try:
            client.chat_completion(
                model=model,
                messages=[{"role": "user", "content": "Hello"}],
                max_tokens=8,
            )
            return
        except GPUStackClientError as e:
            if e.status_code not in (401, 403) or time.time() > deadline:
                raise
            logger.info(f"API key not accepted by the gateway yet ({e.status_code})")
            time.sleep(5)


def _progress(elapsed: float, duration: float, counts: dict) -> str:
    """One log line: how far in, how many requests, and only the outcomes
    that count against the service."""
    total = sum(counts.values()) or 1
    by_design = ("ok", "aborted", "expected_4xx")
    failures = {k: v for k, v in counts.items() if k not in by_design}
    return (
        f"soak progress {elapsed / 60:.0f}/{duration / 60:.0f} min: "
        f"requests={total} ok={100 * counts.get('ok', 0) / total:.2f}% "
        f"failures={failures or 'none'}"
    )


def _stop_quietly(name: str, stop) -> None:
    """Stop one of the background parts, logging instead of raising."""
    try:
        stop()
    except Exception:
        logger.exception(f"Stopping the {name} failed")


def _coverage_targets(soak: SoakConfig) -> dict:
    """The coverage targets as the report takes them."""
    return {
        "kv_usage_peak": soak.coverage.kv_usage_peak,
        "preemptions": soak.coverage.preemptions,
        "inflight": math.ceil(soak.concurrency * soak.coverage.inflight_ratio),
    }


def _scenario(
    e2e_config: E2EConfig,
    soak: SoakConfig,
    version: Optional[str],
    target: SoakTarget,
) -> dict:
    """The settings a run is judged with, under which earlier runs are
    added up to its exposure."""
    return scenario_for_target(e2e_config, soak, version, target)


def _prior_summaries(out_dir: Path, version: Optional[str]) -> Sequence[dict]:
    """Summaries of the earlier runs of the same backend version."""
    summaries = []
    for path in sorted(
        out_dir.parent.glob(f"*-engine-soak-vLLM-{version or 'default'}/summary.json")
    ):
        if path.parent == out_dir:
            continue
        try:
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            logger.warning(f"Earlier summary {path} not readable: {e}")
    return summaries


def _summary_of(
    out_dir: Path,
    started_at: float,
    steady_start: float,
    ended_at: float,
    soak: SoakConfig,
    version: Optional[str],
    e2e_config: E2EConfig,
    client: GPUStackClient,
    target: SoakTarget,
    refresh_history: bool = False,
) -> dict:
    """Judge the records written so far.

    The per-replica metric history of the steady state is read from the
    model metrics API and kept in the report directory when
    ``refresh_history`` is set, and read back from there otherwise: the
    API serves the history of the current replicas only, so a replica
    replaced after the run takes its past with it.
    """
    path = out_dir / "coverage_history.json"
    if refresh_history:
        history = fetch_history(client, target.model["id"], steady_start, ended_at)
        if history:
            path.write_text(json.dumps(history, default=str), encoding="utf-8")
    else:
        history = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        )
    return build_summary(
        requests=load_jsonl(out_dir / "requests.jsonl"),
        samples=load_jsonl(out_dir / "samples.jsonl"),
        canary=load_jsonl(out_dir / "canary.jsonl"),
        incidents=load_jsonl(out_dir / "incidents.jsonl"),
        started_at=started_at,
        steady_start=steady_start,
        ended_at=ended_at,
        replica_count=target.replica_count,
        coverage_targets=_coverage_targets(soak),
        history=history,
        scenario=_scenario(e2e_config, soak, version, target),
        prior_summaries=_prior_summaries(out_dir, version),
    )


def _write_partial(out_dir: Path, summary: dict) -> None:
    """Keep the verdict on the run so far next to the records, so that a
    night cut short still has a verdict to read."""
    (out_dir / "summary-partial.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "verdict-partial.md").write_text(
        render_verdict(summary), encoding="utf-8"
    )


def _attach_captured_logs(out_dir: Path) -> None:
    """Attach the engine logs captured for the reasons that mean a replica
    died or stopped answering."""
    for folder in sorted((out_dir / "evidence").glob("*")):
        if not any(folder.name.endswith(reason) for reason in LOG_REASONS):
            continue
        for path in sorted(folder.glob("instance_logs_api*.txt")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            _attach(
                f"{folder.name}/{path.name} (last {ATTACHED_LOG_LINES} lines)",
                "\n".join(lines[-ATTACHED_LOG_LINES:]),
                allure.attachment_type.TEXT,
            )


def _detector_check(
    client: GPUStackClient,
    model_helper: ModelHelper,
    e2e_config: E2EConfig,
    soak: SoakConfig,
    docker: Optional[DockerManager],
    version: Optional[str],
    out_dir: Path,
) -> dict:
    """Run the detector check before the load; a detector that reports
    neither an injected hang nor an injected crash would report nothing
    all night either."""
    if soak.deployment.mode == "existing":
        return {"skipped": "existing deployments are not fault-injected"}
    if docker is None:
        return {"skipped": "no Docker on the host under test"}
    check_dir = out_dir / "detector-check"
    check_dir.mkdir(parents=True, exist_ok=True)
    report = run_detector_check(
        client,
        model_helper,
        e2e_config,
        soak,
        docker,
        version,
        model_name(e2e_config, "e2e-detector-check"),
        check_dir,
    )
    logger.info(
        f"Detectors reported the injected hang in "
        f"{report['hang']['reported_after_s']}s and the crash in "
        f"{report['crash']['reported_after_s']}s"
    )
    return report


@pytest.mark.stability
@pytest.mark.soak
@pytest.mark.slow
@pytest.mark.nvidia
@pytest.mark.vllm
@allure.feature("Stability")
@allure.story("Engine soak")
class TestEngineSoak:
    """Sustained-load scenarios for an integrated inference engine."""

    @allure.title("Replicas survive hours of sustained mixed load")
    @allure.severity(allure.severity_level.CRITICAL)
    def test_replicas_survive_sustained_load(
        self,
        gpustack_client: GPUStackClient,
        model_helper: ModelHelper,
        e2e_config: E2EConfig,
        soak_docker: Optional[DockerManager],
        cleanup_models,
        cleanup_api_keys,
    ):
        """No replica restarts, stops answering or answers wrongly while a
        mixed load runs, the service fails no request, and the load
        reaches the engine states the scenario names."""
        soak = e2e_config.soak
        duration = parse_duration(soak.duration)
        # A short run still needs a warmup it can leave out of the verdict,
        # but not one that is most of the run.
        warmup = min(parse_duration(soak.warmup), duration // 4)
        version = resolve_backend_version(e2e_config, "vLLM")
        name = model_name(e2e_config, "e2e-soak-vllm")
        out_dir = _run_dir(soak, version)
        logger.info(f"Soak report directory: {out_dir}")

        with allure.step("Record the environment"):
            _attach("Environment", _environment(gpustack_client, soak_docker, soak))

        if soak.deployment.mode == "managed":
            with allure.step("Stop other running models to free GPU resources"):
                stopped = model_helper.stop_running_models()
                _attach(
                    "Stopped models",
                    "\n".join(stopped) if stopped else "none",
                    allure.attachment_type.TEXT,
                )

        with allure.step("Verify the detectors catch an injected hang and crash"):
            _attach(
                "Detector check",
                _detector_check(
                    gpustack_client,
                    model_helper,
                    e2e_config,
                    soak,
                    soak_docker,
                    version,
                    out_dir,
                ),
            )

        deployment_label = (
            soak.deployment.name
            if soak.deployment.mode == "existing"
            else resolved_repo_id(e2e_config)
        )
        with allure.step(
            f"Prepare {deployment_label} with vLLM "
            f"{version or 'default'} in {soak.deployment.mode} mode"
        ):
            target = prepare_target(
                gpustack_client, model_helper, e2e_config, soak, name, version
            )
            model = target.model
            name = target.name
            startup = target.startup
            if target.managed:
                cleanup_models.append(model["id"])
            instances = model_helper.get_model_instances(model["id"])
            _attach(
                "Replica layout",
                {
                    "model_id": model["id"],
                    "startup": startup,
                    "instances": [
                        {
                            key: instance.get(key)
                            for key in (
                                "id",
                                "name",
                                "state",
                                "restart_count",
                                "worker_ip",
                                "ports",
                            )
                        }
                        for instance in instances
                    ],
                },
            )
            logger.info(
                f"Soak replicas ready in {startup['elapsed_s']}s, restarts "
                f"at readiness: {startup['restart_counts']}"
            )
            assert (
                len(instances) == target.replica_count
            ), f"Expected {target.replica_count} replicas, found {len(instances)}"

        with allure.step("Create an API key for the load"):
            api_key = gpustack_client.create_api_key(
                name=f"e2e-soak-load-{datetime.now().strftime('%H%M%S')}",
                description="Engine soak load",
            )
            cleanup_api_keys.append(api_key["id"])
            key_client = GPUStackClient(
                base_url=e2e_config.server.url, api_key=api_key["value"]
            )
            with key_client:
                _wait_key_accepted(key_client, name, timeout=180)

        with allure.step("Verify every replica serves directly and the gateway"):
            unhealthy = check_model_instances_health(gpustack_client, model["id"])
            assert not unhealthy, f"Replicas not serving /health: {unhealthy}"
            wait_for_model_serving(gpustack_client, name)

        request_writer = JsonlWriter(out_dir / "requests.jsonl")
        canary_writer = JsonlWriter(out_dir / "canary.jsonl")
        driver = LoadDriver(
            e2e_config.server.url,
            api_key["value"],
            name,
            soak.concurrency,
            soak.stream_ratio,
            soak.abort_ratio,
            soak.invalid_ratio,
            LOAD_SEED,
            request_writer,
        )
        evidence = EvidenceCollector(
            gpustack_client,
            soak_docker,
            server_container=(
                soak_docker._get_container_name(SHARED_SERVER_ROLE)
                if soak_docker
                else None
            ),
            model_id=model["id"],
            out_dir=out_dir,
        )
        observer = InstanceObserver(
            gpustack_client,
            soak_docker,
            evidence.server_container,
            model["id"],
            name,
            out_dir,
            soak.sample_interval,
            evidence,
            driver,
            # A replica's port is not routable from every test machine;
            # the Docker host can always reach it.
            probe_via_ssh=(
                soak_docker is not None and not direct_probe_reachable(instances)
            ),
            # The preemption counter and the engine's request totals are
            # read from the workers' exporters with every sample
            engine_metrics=EngineMetrics(gpustack_client, model["id"]),
        )
        canary = CanaryRunner(
            e2e_config.server.url,
            api_key["value"],
            name,
            soak.canary_interval,
            canary_writer,
        )

        with allure.step(f"Run sustained load for {soak.duration} (warmup {warmup}s)"):
            started_at = time.time()
            steady_start = started_at + warmup
            deadline = started_at + duration
            next_progress = time.time() + PROGRESS_INTERVAL
            next_checkpoint = time.time() + CHECKPOINT_INTERVAL
            observer.start()
            driver.start()
            canary.start()
            try:
                while time.time() < deadline:
                    time.sleep(min(15, max(1.0, deadline - time.time())))
                    now = time.time()
                    if now >= next_progress:
                        logger.info(
                            _progress(now - started_at, duration, driver.snapshot())
                        )
                        next_progress += PROGRESS_INTERVAL
                    if now >= next_checkpoint:
                        # A partial verdict keeps an interrupted run
                        # readable, and keeps the metric history on disk.
                        _write_partial(
                            out_dir,
                            _summary_of(
                                out_dir,
                                started_at,
                                steady_start,
                                now,
                                soak,
                                version,
                                e2e_config,
                                gpustack_client,
                                target,
                                refresh_history=True,
                            ),
                        )
                        next_checkpoint += CHECKPOINT_INTERVAL
            finally:
                # Each part is stopped on its own so that a failure in one
                # does not skip the others, the capture or the verdict.
                _stop_quietly("load driver", driver.stop)
                _stop_quietly("canary", canary.stop)
                _stop_quietly("observer", observer.stop)
            ended_at = time.time()
            request_writer.close()
            canary_writer.close()

        with allure.step("Capture the final state of every replica"):
            for instance in model_helper.get_model_instances(model["id"]):
                evidence.submit(instance, "run_end", force=True)
            evidence.drain()
            _attach("Evidence index", evidence.manifest())
            _attach_captured_logs(out_dir)

        with allure.step("Judge the run"):
            summary = _summary_of(
                out_dir,
                started_at,
                steady_start,
                ended_at,
                soak,
                version,
                e2e_config,
                gpustack_client,
                target,
                refresh_history=True,
            )
            (out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2, default=str), encoding="utf-8"
            )
            verdict = render_verdict(summary)
            (out_dir / "verdict.md").write_text(verdict, encoding="utf-8")
            _attach("Verdict", verdict, allure.attachment_type.TEXT)
            _attach("Summary", summary)
            logger.info(f"Soak verdict: {summary['verdict']} (report: {out_dir})")

        failed = [c for c in summary["criteria"] if not c["passed"]]
        assert not failed, "Soak failed hard criteria:\n" + "\n".join(
            f"- {c['name']}: {c['detail']} = {c['value']}" for c in failed
        )
        # A clean run that did not reach a target did not test what it
        # was meant to; it is not allowed to pass as if it had
        unmet = {
            name: check["status"]
            for name, check in summary["coverage"]["checks"].items()
            if check["status"] != "met"
        }
        assert summary["verdict"] == "PASS", (
            "Soak inconclusive: no hard criterion failed, but the load did not "
            "reach, or could not be shown to reach, the coverage targets "
            f"{unmet} (raise the pressure, or lower the targets with "
            "--soak-coverage-*)"
        )
