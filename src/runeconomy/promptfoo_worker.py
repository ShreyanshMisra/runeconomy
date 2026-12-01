"""Run one operator-approved Promptfoo Python assertion in a fresh interpreter.

``file://`` assertions are confined to ``root``: the evaluator spec's
directory (or the caller's working directory when that is unknown). Relative
paths resolve against ``root``; absolute paths and ``..`` escapes that land
outside it are refused.
"""

import contextlib
import importlib.util
import json
import sys
from pathlib import Path


def _split_reference(reference):
    """Split ``path[:function]`` without mistaking a drive letter for a function."""

    path, separator, name = reference.rpartition(":")
    if separator and path and name.isidentifier():
        return path, name
    return reference, ""


def resolve_assertion_file(reference, root):
    base = Path(root).resolve()
    path = Path(reference)
    path = (path if path.is_absolute() else base / path).resolve()
    if not path.is_relative_to(base):
        raise ValueError("assertion file is outside the evaluator root")
    if not path.is_file():
        raise ValueError("assertion file does not exist")
    return path


def evaluate(assertion, output, context, root=None):
    if not assertion.startswith("file://"):
        return eval(assertion, {"output": output, "context": context})  # noqa: S307
    reference, name = _split_reference(assertion.removeprefix("file://"))
    path = resolve_assertion_file(reference, root or Path.cwd())
    spec = importlib.util.spec_from_file_location("promptfoo_assertion", path)
    if spec is None or spec.loader is None:
        raise ValueError("invalid Python assertion module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name or "get_assert")(output, context)


if __name__ == "__main__":
    request = json.load(sys.stdin)
    with contextlib.redirect_stdout(sys.stderr):
        result = evaluate(**request)
    json.dump(result, sys.stdout)
