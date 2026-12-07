"""Unit tests for declarative release-case selection."""

from pathlib import Path

import pytest

from e2e.utils.backends import backend_supported
from e2e.utils.release_matrix import (
    UNSUPPORTED,
    base_nodeid,
    build_selection_plan,
    load_release_matrix,
)
from e2e.utils.targets import EngineTarget

FP8_NODEID = (
    "tests/model/test_model_deploy.py::TestVLLMDeploy::"
    "test_vllm_deploy_fp8_quantized_model"
)
DENSE_NODEID = (
    "tests/model/test_model_deploy.py::TestVLLMDeploy::"
    "test_vllm_model_deploy_and_inference"
)


def _target(accelerator="cuda") -> EngineTarget:
    return EngineTarget(
        engine="vLLM",
        engine_version="0.32.0",
        accelerator=accelerator,
        accelerator_version="12.9" if accelerator == "cuda" else "9.1",
        platform="linux/amd64",
    )


def test_builtin_matrix_has_unique_release_cases():
    matrix = load_release_matrix()

    assert len(matrix.cases) == 34
    assert len(matrix.by_nodeid()) == 34


def test_supported_rules_match_backend_platform_capabilities():
    engine_names = {"vllm": "vLLM", "sglang": "SGLang", "mindie": "MindIE"}

    for case in load_release_matrix().cases:
        for rule in case.rules:
            if rule.status != "supported":
                continue
            for accelerator in rule.match.get("accelerator", []):
                assert backend_supported(engine_names[case.engine], accelerator), (
                    case.case_id,
                    accelerator,
                )


@pytest.mark.parametrize(
    "accelerator, expected_min_gpus, expected_per_worker",
    [("cuda", 1, 1), ("rocm", 2, 2)],
)
def test_fp8_generates_supported_targets_with_hardware_requirements(
    accelerator, expected_min_gpus, expected_per_worker
):
    plan = build_selection_plan(
        load_release_matrix(), _target(accelerator), [FP8_NODEID + "[nvidia]"]
    )

    assert len(plan.targets) == 1
    assert plan.targets[0].case_id == "vllm-fp8-quantized"
    assert plan.targets[0].hardware.min_gpus == expected_min_gpus
    assert plan.targets[0].hardware.min_gpus_per_worker == expected_per_worker
    assert not plan.excluded
    assert not plan.problems


def test_ascend_fp8_is_excluded_before_target_generation():
    plan = build_selection_plan(load_release_matrix(), _target("cann"), [FP8_NODEID])

    assert not plan.targets
    assert not plan.problems
    assert len(plan.excluded) == 1
    assert plan.excluded[0].status == UNSUPPORTED
    assert "not supported on Ascend" in plan.excluded[0].reason


def test_mixed_selection_keeps_supported_cases_and_records_exclusions():
    plan = build_selection_plan(
        load_release_matrix(), _target("cann"), [DENSE_NODEID, FP8_NODEID]
    )

    assert [target.nodeid for target in plan.targets] == [DENSE_NODEID]
    assert [item.nodeid for item in plan.excluded] == [FP8_NODEID]


def test_other_engines_are_out_of_scope_not_unsupported():
    plan = build_selection_plan(load_release_matrix(), _target(), [FP8_NODEID])
    sglang_fp8 = FP8_NODEID.replace("VLLM", "SGLang").replace("vllm", "sglang")

    plan = build_selection_plan(load_release_matrix(), _target(), [sglang_fp8])

    assert not plan.targets
    assert not plan.excluded
    assert not plan.problems
    assert plan.out_of_scope == [sglang_fp8]


def test_undeclared_cases_and_coordinates_are_inconclusive_problems():
    matrix = load_release_matrix()

    missing_case = build_selection_plan(
        matrix, _target(), ["tests/model/test_new.py::test_new"]
    )
    missing_rule = build_selection_plan(matrix, _target("unknown"), [DENSE_NODEID])

    assert "No release matrix case" in missing_case.problems[0].reason
    assert "No support rule matches" in missing_rule.problems[0].reason
    assert not missing_case.targets and not missing_case.excluded
    assert not missing_rule.targets and not missing_rule.excluded


def test_empty_request_has_no_targets_or_unsupported_exclusions():
    plan = build_selection_plan(load_release_matrix(), _target(), [])

    assert not plan.targets
    assert not plan.excluded
    assert not plan.problems


def test_duplicate_case_ids_are_rejected(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text(
        "schema_version: 1\n"
        "cases:\n"
        "  - id: same\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_a\n"
        "    rules: [{match: {accelerator: cuda}, status: supported}]\n"
        "  - id: same\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_b\n"
        "    rules: [{match: {accelerator: cuda}, status: supported}]\n"
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_release_matrix(path)


def test_unsupported_rules_require_a_reason(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text(
        "schema_version: 1\n"
        "cases:\n"
        "  - id: fp8\n"
        "    engine: vllm\n"
        "    nodeid: tests/a.py::test_a\n"
        "    rules:\n"
        "      - {match: {accelerator: cann}, status: unsupported}\n"
    )

    with pytest.raises(ValueError, match="require a reason"):
        load_release_matrix(path)


def test_invalid_matrix_yaml_is_a_selection_error(tmp_path: Path):
    path = tmp_path / "matrix.yaml"
    path.write_text("cases: [\n")

    with pytest.raises(ValueError, match="cannot be loaded"):
        load_release_matrix(path)


def test_base_nodeid_removes_parameters_and_repository_prefix():
    assert base_nodeid("e2e/tests/a.py::test_a[param]") == "tests/a.py::test_a"
