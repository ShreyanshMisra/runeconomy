from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from runeconomy.comparison import _load_evaluator
from runeconomy.evaluators import EvaluatorError, evaluate_output
from runeconomy.experiments import ExperimentManifest
from runeconomy.promptfoo_worker import resolve_assertion_file

ROOT = Path(__file__).resolve().parents[1]
ASSERTION = "def get_assert(output, context):\n    return output == 'ok'\n"


def _spec(reference: str) -> dict:
    return {"kind": "promptfoo", "assert": [{"type": "python", "value": f"file://{reference}"}]}


@pytest.fixture()
def layout(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "evaluators"
    (root / "checks").mkdir(parents=True)
    (root / "checks" / "assert_ok.py").write_text(ASSERTION, encoding="utf-8")
    (tmp_path / "outside.py").write_text(ASSERTION, encoding="utf-8")
    return root, tmp_path / "outside.py"


def test_worker_confines_files_to_the_root(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    inside = root / "checks" / "assert_ok.py"
    assert resolve_assertion_file("checks/assert_ok.py", root) == inside.resolve()
    assert resolve_assertion_file(str(inside), root) == inside.resolve()
    for reference in (str(outside), "../outside.py", "checks/../../outside.py"):
        with pytest.raises(ValueError, match="outside the evaluator root"):
            resolve_assertion_file(reference, root)


def test_worker_refuses_symlink_escapes(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    link = root / "link.py"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")
    with pytest.raises(ValueError):
        resolve_assertion_file("link.py", root)


def test_relative_assertions_resolve_against_the_evaluator_root(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    context = {"evaluator_root": str(root)}
    spec = _spec("checks/assert_ok.py")
    assert evaluate_output(spec, "ok", context, allow_exec=True).success
    assert not evaluate_output(spec, "no", context, allow_exec=True).success


def test_assertions_outside_the_root_are_unevaluable(layout: tuple[Path, Path]) -> None:
    root, outside = layout
    context = {"evaluator_root": str(root)}
    for reference in (str(outside), "../outside.py"):
        with pytest.raises(EvaluatorError):
            evaluate_output(_spec(reference), "ok", context, allow_exec=True)


def test_worker_runs_in_the_root(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    (root / "cwd_check.py").write_text(
        "from pathlib import Path\n"
        f"EXPECTED = Path({str(root)!r}).resolve()\n"
        "def get_assert(output, context):\n"
        "    return Path.cwd().resolve() == EXPECTED\n",
        encoding="utf-8",
    )
    assert evaluate_output(_spec("cwd_check.py"), "x", {"evaluator_root": str(root)}, allow_exec=True).success


def test_comparison_spec_evaluators_carry_their_directory(layout: tuple[Path, Path]) -> None:
    root, _ = layout
    path = root / "promptfoo.json"
    path.write_text(json.dumps(_spec("checks/assert_ok.py")), encoding="utf-8")
    loaded = _load_evaluator(path)
    kind, value = loaded
    assert kind == "spec" and value["kind"] == "promptfoo"
    assert loaded.root == str(root.resolve())


def test_manifest_root_is_its_directory_and_not_fingerprinted() -> None:
    path = ROOT / "examples" / "experiments" / "timestamp-placement.json"
    manifest = ExperimentManifest.from_path(path)
    assert manifest.evaluator_root == str(path.parent.resolve())
    detached = replace(manifest, evaluator_root=None)
    assert manifest == detached
    assert manifest.fingerprint() == detached.fingerprint()
    assert manifest.reproducibility_fingerprint() == detached.reproducibility_fingerprint()
