"""One state machine for experiment workspaces and every gate that reads it.

``validate``, ``plan``, ``patch``, ``freeze`` and ``run`` (CLI, SDK and MCP)
used to re-derive a workspace's state independently. This module is now the
single place that derives the state and decides which actions it allows.
The state is never stored; it is recomputed from the files on every call.

States
------

The audit proposed UNRESOLVED, INVALID, NEEDS_DESIGN_INPUT,
READY_FOR_CALIBRATION, READY_TO_FREEZE, FROZEN_INTACT, FROZEN_DRIFTED and
EXECUTED. The code has a slightly different set, so the list is adapted:

``unresolved``
    The workspace descriptor's ``generation_status`` is not ``runnable`` (or
    the path is an unresolved experiment skeleton). Only ``experiment init``
    with more evidence can fix it; patching cannot.
``invalid``
    The execution validator rejects the workspace (unreadable files, a
    malformed manifest, a digest mismatch on an input, ...).
``blocked`` *(added)*
    The validator accepts it but the planner reports ``blocked``. This state
    exists in the planner and freeze treats it differently from an incomplete
    design: ``--allow-incomplete-design`` cannot force it.
``needs_design_input``, ``ready_for_calibration``, ``ready_to_freeze``
    The remaining planner states, unchanged.
``frozen_intact`` / ``frozen_drifted``
    ``preregistration.json`` exists and every locked digest matches, or at
    least one does not.
``frozen_invalid`` *(added)*
    ``preregistration.json`` exists but cannot be read, is not a
    preregistration record, or uses an unsupported schema version. Nothing
    can be verified against it. The SDK used to report this as ``drifted``.

There is **no EXECUTED state**. ``heldout_executed`` in a record is always
``false``: the record is immutable once written (its digest is cited by the
provenance chain and by every result), so execution can never be recorded in
the workspace. Execution facts live in result artifacts, which cite the
record's ``record_sha256``. The planner's ``heldout_status`` is something
else: the operator's declaration about whether the workload was seen before.
It is a design input that the planner turns into issues, not a workspace
state.

Transition table
----------------

``allowed_actions(state)`` (``TRANSITIONS``):

======================  =====  ======  =================  ===============  ===========
state                   patch  freeze  freeze_incomplete  run_exploratory  run_heldout
======================  =====  ======  =================  ===============  ===========
unresolved              no     no      no                 no               no
invalid                 yes    no      no                 no               no
blocked                 yes    no      no                 yes              no
needs_design_input      yes    no      yes                yes              no
ready_for_calibration   yes    no      yes                yes              no
ready_to_freeze         yes    yes     yes                yes              no
frozen_intact           no     yes*    yes*               yes              yes
frozen_drifted          no     no      no                 no               no
frozen_invalid          no     no      no                 no               no
======================  =====  ======  =================  ===============  ===========

``*`` freezing an intact workspace again is idempotent and returns the
existing record (``already_frozen``). ``freeze_incomplete`` is ``experiment
freeze --allow-incomplete-design``; ``run_heldout`` is ``experiment run
--require-frozen`` (the MCP default); ``run_exploratory`` is a run without it.

Resulting states: ``patch`` re-derives to any unfrozen state, ``freeze``
moves to ``frozen_intact``, and runs never change the state.

Derivation is staged by facet (locks, generation, validation, design) and a
gate stops at the first facet that decides its action. ``patch`` needs only
the locks and the generation facet; ``run`` needs only the locks: for an
unfrozen workspace its exploratory run is refused for ``unresolved`` and
``invalid`` by the executor's own manifest resolution, which uses the same
validator functions and keeps the run-stage error codes and messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any, Mapping

from .experiments import ExperimentValidationError
from .freeze import FreezeError, READY_STATE, read_record, verify_record
from .manifest_patch import PREREGISTRATION_FILE, ManifestPatchError


class WorkspaceState(str, Enum):
    UNRESOLVED = "unresolved"
    INVALID = "invalid"
    BLOCKED = "blocked"
    NEEDS_DESIGN_INPUT = "needs_design_input"
    READY_FOR_CALIBRATION = "ready_for_calibration"
    READY_TO_FREEZE = "ready_to_freeze"
    FROZEN_INTACT = "frozen_intact"
    FROZEN_DRIFTED = "frozen_drifted"
    FROZEN_INVALID = "frozen_invalid"


class Action(str, Enum):
    PATCH = "patch"
    FREEZE = "freeze"
    FREEZE_INCOMPLETE = "freeze_incomplete"
    RUN_EXPLORATORY = "run_exploratory"
    RUN_HELDOUT = "run_heldout"


class Facet(IntEnum):
    """How far a derivation looks; each facet reads more of the workspace."""

    LOCKS = 1
    GENERATION = 2
    VALIDATION = 3
    DESIGN = 4


_DESIGN_TO_RUN = frozenset({Action.PATCH, Action.RUN_EXPLORATORY})
TRANSITIONS: dict[WorkspaceState, frozenset[Action]] = {
    WorkspaceState.UNRESOLVED: frozenset(),
    WorkspaceState.INVALID: frozenset({Action.PATCH}),
    WorkspaceState.BLOCKED: _DESIGN_TO_RUN,
    WorkspaceState.NEEDS_DESIGN_INPUT: _DESIGN_TO_RUN | {Action.FREEZE_INCOMPLETE},
    WorkspaceState.READY_FOR_CALIBRATION: _DESIGN_TO_RUN | {Action.FREEZE_INCOMPLETE},
    WorkspaceState.READY_TO_FREEZE: _DESIGN_TO_RUN | {Action.FREEZE, Action.FREEZE_INCOMPLETE},
    WorkspaceState.FROZEN_INTACT: frozenset(
        {Action.FREEZE, Action.FREEZE_INCOMPLETE, Action.RUN_EXPLORATORY, Action.RUN_HELDOUT}
    ),
    WorkspaceState.FROZEN_DRIFTED: frozenset(),
    WorkspaceState.FROZEN_INVALID: frozenset(),
}

FROZEN_STATES = frozenset(
    {WorkspaceState.FROZEN_INTACT, WorkspaceState.FROZEN_DRIFTED, WorkspaceState.FROZEN_INVALID}
)
UNFROZEN_STATES = frozenset(WorkspaceState) - FROZEN_STATES
DESIGN_STATES = frozenset(
    {
        WorkspaceState.BLOCKED,
        WorkspaceState.NEEDS_DESIGN_INPUT,
        WorkspaceState.READY_FOR_CALIBRATION,
        WorkspaceState.READY_TO_FREEZE,
    }
)
_LOCK_STATES = {
    "intact": WorkspaceState.FROZEN_INTACT,
    "drifted": WorkspaceState.FROZEN_DRIFTED,
    "invalid": WorkspaceState.FROZEN_INVALID,
}


def allowed_actions(state: WorkspaceState) -> frozenset[Action]:
    return TRANSITIONS[WorkspaceState(state)]


# -- the lock facet ----------------------------------------------------------


@dataclass(frozen=True)
class LockStatus:
    """What the preregistration record says about the workspace right now.

    ``status`` is ``not_frozen``, ``intact``, ``drifted`` (a locked digest
    no longer matches) or ``invalid`` (a record exists but cannot be read or
    verified; ``error`` holds the original refusal).
    """

    status: str
    record_sha256: str | None = None
    verification: Mapping[str, Any] | None = None
    record: Mapping[str, Any] | None = None
    error: FreezeError | None = None

    @property
    def frozen(self) -> bool:
        return self.status != "not_frozen"

    def summary(self) -> dict[str, Any]:
        """The ``freeze`` object of ``experiment validate`` and the MCP estimate."""

        value: dict[str, Any] = {"status": self.status, "record_sha256": self.record_sha256}
        if self.error is not None:
            value["error_code"] = self.error.error_code
        return value

    def as_dict(self) -> dict[str, Any]:
        """The full verification (``verify_freeze`` shape) when a record was
        verified, otherwise the summary. Runs cite it; MCP approvals bind to it."""

        if self.verification is not None:
            return dict(self.verification)
        return self.summary()


def _not_frozen() -> LockStatus:
    return LockStatus("not_frozen", verification={"status": "not_frozen", "record_sha256": None, "mismatches": []})


def lock_status(path: Path) -> LockStatus:
    """The lock facet: read and verify ``preregistration.json`` if present."""

    if not path.is_dir() or not (path / PREREGISTRATION_FILE).exists():
        return _not_frozen()
    try:
        loaded = read_record(path)
    except FreezeError as exc:
        return LockStatus("invalid", error=exc)
    if loaded is None:  # removed between the two checks
        return _not_frozen()
    record, digest = loaded
    verification = verify_record(path, record, digest)
    return LockStatus(
        str(verification["status"]),
        record_sha256=digest,
        verification=verification,
        record=record,
    )


# -- full derivation -----------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceStatus:
    """A derived state plus the facts that support it.

    ``state`` is ``None`` only when the derivation stopped (``through``)
    before a facet could tell the candidate states apart; ``candidates`` then
    lists them. Gates only act on decisions every candidate agrees on.
    """

    path: Path
    state: WorkspaceState | None
    candidates: frozenset[WorkspaceState]
    locks: LockStatus
    reasons: tuple[str, ...] = ()
    descriptor: Mapping[str, Any] | None = None
    validation: Mapping[str, Any] | None = None
    plan: Mapping[str, Any] | None = None
    facet: Facet = Facet.DESIGN
    error: Exception | None = field(default=None, compare=False)

    def allowed_actions(self) -> frozenset[Action]:
        allowed = frozenset(Action)
        for state in self.candidates:
            allowed &= TRANSITIONS[state]
        return allowed

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": None if self.state is None else self.state.value,
            "candidates": sorted(state.value for state in self.candidates),
            "allowed_actions": sorted(action.value for action in self.allowed_actions()),
            "reasons": list(self.reasons),
            "freeze": self.locks.summary(),
            "heldout_executed": (self.locks.record or {}).get("heldout_executed"),
            "validation_status": None if self.validation is None else self.validation.get("status"),
            "planner_state": None if self.plan is None else self.plan.get("state"),
        }


def _decided(path: Path, state: WorkspaceState, locks: LockStatus, facet: Facet, **facts: Any) -> WorkspaceStatus:
    return WorkspaceStatus(path, state, frozenset({state}), locks, facet=facet, **facts)


def derive_state(path: Path, *, through: Facet = Facet.DESIGN) -> WorkspaceStatus:
    """Derive the workspace state, reading no further than ``through``.

    The derivation never executes, networks or writes. Planner errors
    propagate exactly as ``experiment plan`` and ``experiment freeze``
    raised them before.
    """

    locks = lock_status(path)
    if locks.frozen:
        state = _LOCK_STATES[locks.status]
        if state is WorkspaceState.FROZEN_DRIFTED:
            reasons = tuple(f"locked digest changed: {item['lock']}" for item in locks.verification["mismatches"])
        elif state is WorkspaceState.FROZEN_INVALID:
            reasons = (str(locks.error),)
        else:
            reasons = ()
        return _decided(path, state, locks, Facet.LOCKS, reasons=reasons, error=locks.error)
    if through <= Facet.LOCKS:
        return WorkspaceStatus(path, None, UNFROZEN_STATES, locks, facet=Facet.LOCKS)

    from .workspaces import load_workspace, validate_experiment_artifact

    descriptor: Mapping[str, Any] | None = None
    unresolved = False
    if path.is_dir():
        try:
            descriptor, _ = load_workspace(path)
        except ExperimentValidationError as exc:
            if through <= Facet.GENERATION:
                return _decided(
                    path, WorkspaceState.INVALID, locks, Facet.GENERATION, reasons=(str(exc),), error=exc
                )
            # The validator reports the same error as an issue below.
        unresolved = descriptor is not None and descriptor.get("generation_status") != "runnable"
        if unresolved and through <= Facet.GENERATION:
            return _decided(
                path,
                WorkspaceState.UNRESOLVED,
                locks,
                Facet.GENERATION,
                reasons=("the workspace descriptor is unresolved",),
                descriptor=descriptor,
            )
    if through <= Facet.GENERATION:
        candidates = UNFROZEN_STATES - {WorkspaceState.UNRESOLVED} if descriptor is not None else UNFROZEN_STATES
        return WorkspaceStatus(path, None, candidates, locks, descriptor=descriptor, facet=Facet.GENERATION)

    validation = validate_experiment_artifact(path)
    reasons = tuple(str(issue.get("reason")) for issue in validation.get("issues", []))
    if unresolved or validation.get("status") == "unresolved":
        return _decided(
            path, WorkspaceState.UNRESOLVED, locks, Facet.VALIDATION,
            reasons=reasons, descriptor=descriptor, validation=validation,
        )
    if not validation.get("runnable"):
        return _decided(
            path, WorkspaceState.INVALID, locks, Facet.VALIDATION,
            reasons=reasons, descriptor=descriptor, validation=validation,
        )
    if through <= Facet.VALIDATION:
        return WorkspaceStatus(
            path, None, DESIGN_STATES, locks, descriptor=descriptor, validation=validation, facet=Facet.VALIDATION
        )

    from .planning import plan_experiment

    plan = plan_experiment(path)
    state = WorkspaceState(str(plan.get("state")))
    if state not in DESIGN_STATES:  # pragma: no cover - the planner only emits design states
        raise ExperimentValidationError(f"unknown planner state {state!r}")
    return _decided(
        path,
        state,
        locks,
        Facet.DESIGN,
        reasons=tuple(str(issue.get("code")) for issue in plan.get("issues", [])),
        descriptor=descriptor,
        validation=validation,
        plan=plan,
    )


# -- gates ---------------------------------------------------------------------


def _drift_error(status: WorkspaceStatus) -> FreezeError:
    mismatches = status.locks.verification["mismatches"]
    names = ", ".join(item["lock"] for item in mismatches)
    return FreezeError(
        f"frozen workspace {status.path} drifted from its preregistration record ({names}); "
        "restore the locked files or create and freeze a new workspace",
        error_code="runeconomy.freeze.drift",
        details={"mismatched_locks": [item["lock"] for item in mismatches]},
    )


def _freeze_refusal(status: WorkspaceStatus, action: Action) -> FreezeError:
    state = status.state
    path = status.path
    if state in {WorkspaceState.UNRESOLVED, WorkspaceState.INVALID}:
        validation = status.validation or {}
        validation_status = "unresolved" if state is WorkspaceState.UNRESOLVED else validation.get("status", "invalid")
        codes = sorted({str(issue.get("code")) for issue in validation.get("issues", [])})
        joined = ", ".join(codes)
        return FreezeError(
            f"cannot freeze a workspace whose validation status is {validation_status} ({joined}); "
            f"run `runeconomy experiment validate {path}`",
            error_code=(
                "runeconomy.workspace.unresolved"
                if validation_status == "unresolved"
                else "runeconomy.freeze.not_ready"
            ),
            details={"validation_status": validation_status, "issue_codes": codes},
        )
    plan = status.plan or {}
    planner_state = str(plan.get("state", state.value if state else "unknown"))
    codes = sorted({str(issue.get("code")) for issue in plan.get("issues", [])})
    return FreezeError(
        f"the planner state is {planner_state}, not {READY_STATE}"
        + (f" (issues: {', '.join(codes)})" if codes else "")
        + f"; review `runeconomy experiment plan {path}`, patch the design, "
        + (
            "and retry"
            if state is WorkspaceState.BLOCKED
            else "or pass --allow-incomplete-design to record an incomplete preregistration"
        ),
        error_code="runeconomy.freeze.not_ready",
        details={"planner_state": planner_state, "issue_codes": codes},
    )


def _refusal(status: WorkspaceStatus, action: Action) -> Exception:
    """The error an action raises in a state that does not allow it.

    The messages and error codes are the ones each command raised before
    this module existed; JSON error contracts and exit codes are unchanged.
    """

    state = status.state
    path = status.path
    if action is Action.PATCH:
        if state in FROZEN_STATES:
            return ManifestPatchError(
                f"{path} is frozen ({PREREGISTRATION_FILE} exists); a frozen contract "
                "cannot change. Create a new workspace for a new design.",
                error_code="runeconomy.workspace.frozen",
            )
        return ManifestPatchError(
            f"{path} is unresolved; supply the missing evidence-backed values in the "
            "source evidence and run `runeconomy experiment init` again. Patching cannot "
            "make an unresolved workspace runnable.",
            error_code="runeconomy.workspace.unresolved",
        )
    if state is WorkspaceState.FROZEN_DRIFTED:
        return _drift_error(status)
    if state is WorkspaceState.FROZEN_INVALID and status.locks.error is not None:
        return status.locks.error
    if action is Action.RUN_HELDOUT and (state is None or state in UNFROZEN_STATES):
        return FreezeError(
            f"{path} has no preregistration record; run `runeconomy experiment freeze {path}` first",
            error_code="runeconomy.freeze.required",
        )
    if action in {Action.FREEZE, Action.FREEZE_INCOMPLETE}:
        return _freeze_refusal(status, action)
    return ExperimentValidationError(
        f"{path} is {state.value if state else 'not runnable'}; run `runeconomy experiment validate {path}`"
    )


def require_action(status: WorkspaceStatus, action: Action, *, defer_undecided: bool = False) -> bool:
    """Raise the established error unless ``status`` allows ``action``.

    Returns ``True`` when the decision was made here. When the derivation
    stopped before the candidate states agree, it raises ``RuntimeError``
    (a caller bug) unless ``defer_undecided`` is set, in which case it
    returns ``False`` and the caller's next facet decides.
    """

    action = Action(action)
    allowing = {state for state in status.candidates if action in TRANSITIONS[state]}
    if allowing == set(status.candidates):
        return True
    if not allowing:
        raise _refusal(status, action)
    if defer_undecided:
        return False
    raise RuntimeError(
        f"the {status.facet.name.lower()} facet cannot decide {action.value}; derive the state further"
    )


def require_patchable(workspace: Path) -> WorkspaceStatus:
    """Gate for ``experiment patch``: refuse frozen and unresolved workspaces."""

    status = derive_state(workspace, through=Facet.GENERATION)
    require_action(status, Action.PATCH)
    return status


def require_freezable(workspace: Path, *, allow_incomplete_design: bool = False) -> WorkspaceStatus:
    """Gate for ``experiment freeze``; returns the fully derived status."""

    status = derive_state(workspace)
    require_action(status, Action.FREEZE_INCOMPLETE if allow_incomplete_design else Action.FREEZE)
    return status


def require_runnable(path: Path, *, require_frozen: bool = False) -> LockStatus:
    """Gate for ``experiment run``: drift always refuses; ``--require-frozen``
    additionally refuses an unfrozen workspace. Returns the lock facet the run
    result cites."""

    status = derive_state(path, through=Facet.LOCKS)
    require_action(
        status,
        Action.RUN_HELDOUT if require_frozen else Action.RUN_EXPLORATORY,
        defer_undecided=True,
    )
    return status.locks


def require_locks_intact(path: Path) -> LockStatus:
    """Gate for ``experiment validate``: a frozen workspace whose locks do not
    verify is invalid even when its drifted manifest would otherwise parse."""

    locks = lock_status(path)
    state = _LOCK_STATES.get(locks.status)
    if state is not None and state is not WorkspaceState.FROZEN_INTACT:
        raise _refusal(_decided(path, state, locks, Facet.LOCKS), Action.RUN_EXPLORATORY)
    return locks


# -- exit codes shared by the CLI and the MCP server -----------------------------


def validation_exit_code(status: str) -> int:
    """``experiment validate``: 0 runnable, 2 invalid, 1 otherwise."""

    return 0 if status == "runnable" else 2 if status == "invalid" else 1


def plan_exit_code(state: str) -> int:
    """``experiment plan``: 2 blocked, 1 needs_design_input, 0 otherwise."""

    return 2 if state == "blocked" else 1 if state == "needs_design_input" else 0
