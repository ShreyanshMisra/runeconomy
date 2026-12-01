"""Freeze refuses implicit references that leave the workspace and its project."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from runeconomy.cli import main
from runeconomy.freeze import FreezeError, freeze_workspace, project_root, verify_freeze
from runeconomy.manifest_patch import PatchOperation, digest_bytes, patch_workspace
from runeconomy.workspaces import create_agent_workspace

from tests.test_comparison import AGENT, EVALUATOR
from tests.test_planning import _complete_planning


def _cli(*arguments: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(arguments))
    return code, stdout.getvalue(), stderr.getvalue()


def _inputs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "agent.py").write_text(textwrap.dedent(AGENT), encoding="utf-8")
    (folder / "evaluator.py").write_text(textwrap.dedent(EVALUATOR), encoding="utf-8")
    (folder / "tasks.json").write_text(
        json.dumps({"tasks": [{"task_id": f"t{i}", "expected": f"v{i}"} for i in range(40)]}),
        encoding="utf-8",
    )


def _ready_workspace(project: Path, inputs: Path) -> Path:
    """A ready-to-freeze workspace at ``project/experiment`` reading ``inputs``."""

    workspace = project / "experiment"
    create_agent_workspace(
        output=workspace,
        baseline_command=f"{sys.executable} {inputs / 'agent.py'}",
        candidate_command=f"{sys.executable} {inputs / 'agent.py'}",
        dataset_path=inputs / "tasks.json",
        evaluator_path=inputs / "evaluator.py",
        order="alternating",
        seed=17,
        task_success_method=None,
        max_task_success_regression=0.10,
        min_task_success_rate=0.80,
    )
    patch_workspace(workspace, [PatchOperation("set", "design.planning", _complete_planning())], reason="design")
    return workspace


class ProjectRootTests(unittest.TestCase):
    def test_git_repository_then_containing_directory(self) -> None:
        with TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            workspace = root / "repo" / "studies" / "experiment"
            workspace.mkdir(parents=True)
            self.assertEqual(project_root(workspace), workspace.parent)
            (root / "repo" / ".git").mkdir()
            self.assertEqual(project_root(workspace), root / "repo")


class FreezeBoundaryTests(unittest.TestCase):
    def test_inputs_inside_the_project_freeze_without_warnings(self) -> None:
        with TemporaryDirectory() as raw:
            project = Path(raw) / "project"
            _inputs(project)
            workspace = _ready_workspace(project, project)
            outcome = freeze_workspace(workspace, lock_files=[project / "agent.py"])
            record = json.loads((workspace / "preregistration.json").read_text(encoding="utf-8"))
            mode = stat.S_IMODE(os.stat(workspace / "preregistration.json").st_mode)
        self.assertEqual(outcome["status"], "frozen")
        self.assertNotIn("security_warnings", outcome)
        self.assertNotIn("external_paths", record)
        self.assertEqual(record["locks"]["inputs"]["dataset"]["path"], "../tasks.json")
        self.assertEqual(mode, 0o600)

    def test_dotdot_escape_is_refused(self) -> None:
        with TemporaryDirectory() as raw:
            outside = Path(raw) / "outside"
            _inputs(outside)
            project = Path(raw) / "a" / "project"
            project.mkdir(parents=True)
            workspace = _ready_workspace(project, outside)
            manifest = json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["dataset"]["path"].startswith("../../../outside"))
            with self.assertRaises(FreezeError) as caught:
                freeze_workspace(workspace)
            self.assertEqual(caught.exception.error_code, "runeconomy.workspace.invalid")
            self.assertEqual(caught.exception.public_details["field"], "dataset.path")
            self.assertIn("outside the workspace and its project root", str(caught.exception))
            self.assertFalse((workspace / "preregistration.json").exists())

    def test_absolute_external_path_is_refused_unless_explicitly_locked(self) -> None:
        with TemporaryDirectory() as raw:
            outside = Path(raw) / "outside"
            _inputs(outside)
            project = Path(raw) / "a" / "project"
            project.mkdir(parents=True)
            workspace = _ready_workspace(project, outside)
            absolute = str((outside / "tasks.json").resolve())
            evaluator = str((outside / "evaluator.py").resolve())
            patch_workspace(
                workspace,
                [PatchOperation("set", "dataset.path", absolute), PatchOperation("set", "evaluator.path", evaluator)],
            )
            code, stdout, stderr = _cli("experiment", "freeze", str(workspace), "--json")
            self.assertEqual(code, 2)
            self.assertEqual(stdout, "")
            error = json.loads(stderr)["error"]
            self.assertEqual(error["code"], "runeconomy.workspace.invalid")
            self.assertEqual(error["details"]["reference"], absolute)

            code, stdout, stderr = _cli(
                "experiment", "freeze", str(workspace),
                "--lock", absolute, "--lock", evaluator, "--json",
            )
            self.assertEqual(code, 0, stderr)
            outcome = json.loads(stdout)
            record_bytes = (workspace / "preregistration.json").read_bytes()
            record = json.loads(record_bytes)
            verification = verify_freeze(workspace)
            again = freeze_workspace(workspace)
            code, text, text_err = _cli("experiment", "freeze", str(workspace))
        self.assertEqual(outcome["status"], "frozen")
        self.assertEqual(outcome["record_sha256"], digest_bytes(record_bytes))
        warnings = outcome["security_warnings"]
        self.assertEqual({item["code"] for item in warnings}, {"runeconomy.freeze.external_path"})
        self.assertEqual(
            sorted(tuple(item["fields"]) for item in warnings),
            [("--lock", "dataset.path"), ("--lock", "evaluator.path")],
        )
        self.assertEqual([entry["path"] for entry in record["external_paths"]], [item["path"] for item in warnings])
        self.assertEqual(verification["status"], "intact")
        self.assertEqual(again["status"], "already_frozen")
        self.assertEqual(again["security_warnings"], warnings)
        self.assertEqual(code, 0)
        self.assertIn("SECURITY WARNING", text_err)

    def test_explicit_lock_outside_the_project_warns(self) -> None:
        with TemporaryDirectory() as raw:
            project = Path(raw) / "a" / "project"
            _inputs(project)
            elsewhere = Path(raw) / "elsewhere"
            _inputs(elsewhere)
            workspace = _ready_workspace(project, project)
            outcome = freeze_workspace(workspace, lock_files=[elsewhere / "agent.py", project / "agent.py"])
        self.assertEqual([item["fields"] for item in outcome["security_warnings"]], [["--lock"]])
        self.assertEqual(len(outcome["locks"]["additional_files"]), 2)

    def test_symlinked_workspace_file_cannot_escape(self) -> None:
        with TemporaryDirectory() as raw:
            project = Path(raw) / "a" / "project"
            _inputs(project)
            workspace = _ready_workspace(project, project)
            secret = Path(raw) / "secret.md"
            secret.write_text("outside\n", encoding="utf-8")
            (workspace / "intervention.md").unlink()
            (workspace / "intervention.md").symlink_to(secret)
            with self.assertRaises(FreezeError) as caught:
                freeze_workspace(workspace)
        self.assertEqual(caught.exception.public_details["field"], "intervention.md")


if __name__ == "__main__":
    unittest.main()
