"""Guards keeping tests/regression outside the release trust chain.

The release suites must never pick up regression cases, and the release
matrix must never declare one: the P0 scope froze e2e/tests/regression/
entirely. These assertions turn that agreement into a check that fails
when someone adds an runner_release marker or a matrix case there.
"""

import ast
from pathlib import Path

import pytest

from e2e.utils.release_matrix import base_nodeid, load_release_matrix

REPO_ROOT = Path(__file__).resolve().parents[3]
REGRESSION_DIR = REPO_ROOT / "e2e" / "tests" / "regression"


def _mark_names(source: str) -> set:
    """Names used as pytest.mark.<name> anywhere in a module's AST.

    Decorators, pytestmark assignments and call-wrapped marks all surface
    as the same attribute chain, while comments, strings and ordinary
    variables cannot appear in the tree.
    """
    names = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Attribute):
            continue
        value = node.value
        if (
            isinstance(value, ast.Attribute)
            and value.attr == "mark"
            and isinstance(value.value, ast.Name)
            and value.value.id == "pytest"
        ):
            names.add(node.attr)
    return names


def test_scanner_recognizes_every_marker_shape():
    source = (
        "import pytest\n"
        "@pytest.mark.runner_release\n"
        "class TestA:\n"
        "    @pytest.mark.runner_release(reason='pinned')\n"
        "    def test_a(self):\n"
        "        pass\n"
        "pytestmark = pytest.mark.runner_release\n"
        "pytestmark = [pytest.mark.smoke, pytest.mark.runner_release]\n"
        "pytestmark = (pytest.mark.runner_release,)\n"
    )

    assert "runner_release" in _mark_names(source)


def test_scanner_ignores_non_code_occurrences():
    source = (
        "# pytest.mark.runner_release mentioned in a comment\n"
        "text = 'pytest.mark.runner_release inside a string'\n"
        "runner_release = 'plain variable'\n"
        "self.mark.runner_release = None\n"
        "import pytest\n"
        "@pytest.mark.smoke\n"
        "def test_ok():\n"
        "    pass\n"
    )

    assert "runner_release" not in _mark_names(source)


def test_regression_suite_carries_no_release_marker():
    files = sorted(REGRESSION_DIR.rglob("*.py"))
    assert files, f"regression suite disappeared from {REGRESSION_DIR}"

    for path in files:
        source = path.read_text(encoding="utf-8")
        try:
            names = _mark_names(source)
        except SyntaxError as exc:
            pytest.fail(f"{path} cannot be parsed: {exc}")
        assert "runner_release" not in names, f"{path} opts into release validation"


def test_matrix_declares_no_regression_case():
    matrix = load_release_matrix()

    for case in matrix.cases:
        assert not base_nodeid(case.nodeid).startswith(
            "tests/regression/"
        ), f"{case.case_id} declares a regression nodeid"
