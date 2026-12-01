"""The workspace lifecycle state machine and the gates that delegate to it."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from runeconomy.freeze import FreezeError, freeze_workspace
from runeconomy.manifest_patch import ManifestPatchError, PatchOperation, patch_workspace
from runeconomy.sdk import validate_path
from runeconomy.workspace_lifecycle import (
    TRANSITIONS,
    Action,
    Facet,
    WorkspaceState,
    allowed_actions,
    derive_state,
    plan_exit_code,
    require_action,
    require_freezable,
    require_locks_intact,
    require_patchable,
    require_runnable,
    validation_exit_code,
)

from tests.test_experiment_patch_freeze import _ready, _workspace
from tests.test_planning import _complete_planning

S = WorkspaceState
A = Action
EXPECTED = {
    S.UNRESOLVED: set(),
    S.INVALID: {A.PATCH},
    S.BLOCKED: {A.PATCH, A.RUN_EXPLORATORY},
    S.NEEDS_DESIGN_INPUT: {A.PATCH, A.FREEZE_INCOMPLETE, A.RUN_EXPLORATORY},
    S.READY_FOR_CALIBRATION: {A.PATCH, A.FREEZE_INCOMPLETE, A.RUN_EXPLORATORY},
    S.READY_TO_FREEZE: {A.PATCH, A.FREEZE, A.FREEZE_INCOMPLETE, A.RUN_EXPLORATORY},
    S.FROZEN_INTACT: {A.FREEZE, A.FREEZE_INCOMPLETE, A.RUN_EXPLORATORY, A.RUN_HELDOUT},
    S.FROZEN_DRIFTED: set(),
    S.FROZEN_INVALID: set(),
}


def _set_planning(workspace: Path, planning: dict) -> None:
    patch_workspace(workspace, [PatchOperation("set", "design.planning", planning)], reason="design")


def _make(root: Path, state: WorkspaceState) -> Path:
    """Build a real workspace in ``state`` through the public commands."""

    if state is S.BLOCKED:
        workspace = _workspace(root, tasks=4)
        _ready(workspace)
        return workspace
    workspace = _workspace(root)
    if state is S.UNRESOLVED:
        descriptor = json.loads((workspace / "workspace.json").read_text(encoding="utf-8"))
        descriptor["generation_status"] = "unresolved"
        (workspace / "workspace.json").write_text(json.dumps(descriptor), encoding="utf-8")
    elif state is S.INVALID:
        manifest = json.loads((workspace / "manifest.json").read_text(encoding="utf-8"))
        manifest["execution"]["order"] = "sideways"
        (workspace / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    elif state is S.READY_FOR_CALIBRATION:
        planning = _complete_planning()
        planning["heldout"] = {"artifact_sha256": "sha256:" + "b" * 64}
        _set_planning(workspace, planning)
    elif state is S.READY_TO_FREEZE:
        _ready(workspace)
    elif state in {S.FROZEN_INTACT, S.FROZEN_DRIFTED}:
        _ready(workspace)
        freeze_workspace(workspace, lock_files=[root / "agent.py"])
        if state is S.FROZEN_DRIFTED:
            (root / "agent.py").write_text("# changed\n", encoding="utf-8")
    elif state is S.FROZEN_INVALID:
        (workspace / "preregistration.json").write_text(
            json.dumps({"artifact_type": "runeconomy.preregistration_record", "schema_version": "9.9"}),
            encoding="utf-8",
        )
    return workspace


class TransitionTableTests(unittest.TestCase):
    def test_table_covers_every_state_exactly(self) -> None:
        self.assertEqual(set(TRANSITIONS), set(WorkspaceState))
        for state, expected in EXPECTED.items():
            self.assertEqual(set(allowed_actions(state)), expected, state)

    def test_heldout_runs_need_an_intact_freeze_and_frozen_designs_never_patch(self) -> None:
        for state in WorkspaceState:
            actions = allowed_actions(state)
            self.assertEqual(A.RUN_HELDOUT in actions, state is S.FROZEN_INTACT)
            if state.value.startswith("frozen_"):
                self.assertNotIn(A.PATCH, actions)

    def test_exit_codes_are_shared(self) -> None:
        self.assertEqual([validation_exit_code(s) for s in ("runnable", "invalid", "unresolved")], [0, 2, 1])
        self.assertEqual(
            [plan_exit_code(s) for s in ("blocked", "needs_design_input", "ready_for_calibration", "ready_to_freeze")],
            [2, 1, 0, 0],
        )


class DerivedStateTests(unittest.TestCase):
    """Every state is derived from real files, and each gate agrees with the table."""

    def test_every_state_is_derived_and_gated_by_the_table(self) -> None:
        for state in WorkspaceState:
            with self.subTest(state=state.value), TemporaryDirectory() as raw:
                root = Path(raw)
                workspace = _make(root, state)
                status = derive_state(workspace)
                self.assertEqual(status.state, state, status.reasons)
                self.assertEqual(status.allowed_actions(), allowed_actions(state))
                self.assertEqual(status.to_dict()["state"], state.value)
                for action in Action:
                    if action in EXPECTED[state]:
                        self.assertTrue(require_action(status, action))
                    else:
                        with self.assertRaises(Exception) as caught:
                            require_action(status, action)
                        self.assertNotIsInstance(caught.exception, RuntimeError)

    def test_partial_derivation_defers_instead_of_guessing(self) -> None:
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.NEEDS_DESIGN_INPUT)
            status = derive_state(workspace, through=Facet.LOCKS)
            self.assertIsNone(status.state)
            self.assertIn(S.UNRESOLVED, status.candidates)
            with self.assertRaises(RuntimeError):
                require_action(status, A.RUN_EXPLORATORY)
            self.assertFalse(require_action(status, A.RUN_EXPLORATORY, defer_undecided=True))
            with self.assertRaises(FreezeError) as caught:
                require_action(status, A.RUN_HELDOUT)
            self.assertEqual(caught.exception.error_code, "runeconomy.freeze.required")
            generation = derive_state(workspace, through=Facet.GENERATION)
            self.assertTrue(require_action(generation, A.PATCH))


class GateErrorTests(unittest.TestCase):
    """Gates keep the error codes and messages each command used before."""

    def test_patch_gate(self) -> None:
        with TemporaryDirectory() as raw:
            frozen = _make(Path(raw), S.FROZEN_INTACT)
            with self.assertRaises(ManifestPatchError) as caught:
                require_patchable(frozen)
            self.assertEqual(caught.exception.error_code, "runeconomy.workspace.frozen")
            self.assertIn("is frozen (preregistration.json exists)", str(caught.exception))
        with TemporaryDirectory() as raw:
            unresolved = _make(Path(raw), S.UNRESOLVED)
            with self.assertRaises(ManifestPatchError) as caught:
                patch_workspace(unresolved, [PatchOperation("set", "execution.seed", 1)])
            self.assertEqual(caught.exception.error_code, "runeconomy.workspace.unresolved")
        with TemporaryDirectory() as raw:
            invalid = _make(Path(raw), S.INVALID)
            self.assertIsNone(require_patchable(invalid).state)  # patch is how it gets fixed
            patch_workspace(invalid, [PatchOperation("set", "execution.order", "alternating")])
            self.assertEqual(derive_state(invalid).state, S.NEEDS_DESIGN_INPUT)

    def test_freeze_gate(self) -> None:
        cases = {
            S.UNRESOLVED: "runeconomy.workspace.unresolved",
            S.INVALID: "runeconomy.freeze.not_ready",
            S.BLOCKED: "runeconomy.freeze.not_ready",
            S.NEEDS_DESIGN_INPUT: "runeconomy.freeze.not_ready",
            S.FROZEN_DRIFTED: "runeconomy.freeze.drift",
            S.FROZEN_INVALID: "runeconomy.workspace.unsupported_schema",
        }
        for state, code in cases.items():
            with self.subTest(state=state.value), TemporaryDirectory() as raw:
                with self.assertRaises(FreezeError) as caught:
                    require_freezable(_make(Path(raw), state))
                self.assertEqual(caught.exception.error_code, code)
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.BLOCKED)
            with self.assertRaises(FreezeError) as caught:
                require_freezable(workspace, allow_incomplete_design=True)
            self.assertIn("patch the design, and retry", str(caught.exception))
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.READY_FOR_CALIBRATION)
            with self.assertRaises(FreezeError) as caught:
                require_freezable(workspace)
            self.assertIn("--allow-incomplete-design", str(caught.exception))
            self.assertEqual(require_freezable(workspace, allow_incomplete_design=True).state, S.READY_FOR_CALIBRATION)

    def test_run_gate(self) -> None:
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.READY_TO_FREEZE)
            self.assertEqual(require_runnable(workspace).status, "not_frozen")
            with self.assertRaises(FreezeError) as caught:
                require_runnable(workspace, require_frozen=True)
            self.assertEqual(caught.exception.error_code, "runeconomy.freeze.required")
            self.assertIn("has no preregistration record", str(caught.exception))
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.FROZEN_INTACT)
            locks = require_runnable(workspace, require_frozen=True)
            self.assertEqual(locks.status, "intact")
            self.assertRegex(locks.record_sha256, r"^sha256:[0-9a-f]{64}$")
        with TemporaryDirectory() as raw:
            workspace = _make(Path(raw), S.FROZEN_DRIFTED)
            for required in (False, True):
                with self.assertRaises(FreezeError) as caught:
                    require_runnable(workspace, require_frozen=required)
                self.assertEqual(caught.exception.error_code, "runeconomy.freeze.drift")
                self.assertEqual(caught.exception.public_details["mismatched_locks"], ["additional_files[0]"])
                self.assertIn("drifted from its preregistration record (additional_files[0])", str(caught.exception))

    def test_validate_gate_and_sdk_distinguish_invalid_record_from_drift(self) -> None:
        with TemporaryDirectory() as raw:
            drifted = _make(Path(raw), S.FROZEN_DRIFTED)
            with self.assertRaises(FreezeError):
                require_locks_intact(drifted)
            report = validate_path(drifted)
            self.assertEqual(report["status"], "invalid")
            self.assertEqual(report["freeze"]["status"], "drifted")
            self.assertRegex(report["freeze"]["record_sha256"], r"^sha256:")
        with TemporaryDirectory() as raw:
            broken = _make(Path(raw), S.FROZEN_INVALID)
            report = validate_path(broken)
            self.assertEqual(report["status"], "invalid")
            self.assertEqual(report["issues"][0]["code"], "runeconomy.workspace.unsupported_schema")
            self.assertEqual(
                report["freeze"],
                {"status": "invalid", "record_sha256": None, "error_code": "runeconomy.workspace.unsupported_schema"},
            )
        with TemporaryDirectory() as raw:
            garbage = _make(Path(raw), S.READY_TO_FREEZE)
            (garbage / "preregistration.json").write_text("{not json", encoding="utf-8")
            self.assertEqual(derive_state(garbage).state, S.FROZEN_INVALID)
            self.assertEqual(validate_path(garbage)["freeze"]["status"], "invalid")
        with TemporaryDirectory() as raw:
            intact = _make(Path(raw), S.FROZEN_INTACT)
            self.assertEqual(validate_path(intact)["freeze"]["status"], "intact")
            self.assertEqual(require_locks_intact(intact).status, "intact")


if __name__ == "__main__":
    unittest.main()
