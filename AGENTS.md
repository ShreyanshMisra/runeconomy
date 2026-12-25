# RunEconomy

Python CLI in `src/runeconomy/`, docs site in `site/`, Rust gateway in `gateway/`.

## Checks

- `uv run ruff check .`, and `uv run pytest -q <file>` for what you changed.
- Full suite, once at the end: `uv run pytest -q -n 4 --dist worksteal`. Several tests time real subprocesses. If one fails while the machine is busy, rerun it alone before treating it as a bug.
- After changing `docs/` or `site/`: `cd site && npm run build && npm run check`.

## What the code doesn't show

- `deploy/modal_public_proof.py` and `examples/reliable_proof/agent.py` are hash-pinned by the frozen public proof. Keep them byte-identical, unused imports included.
- Modal runs cost money. Ask first, with an estimate. See `docs/development.md`.
- `artifacts/`, `reports/`, `docs/internal/`, `docs/drafts/`, `plan.md` and `human.md` are private and ignored by git. This repository is public, so don't copy from them into tracked files.
- `skills/runeconomy/SKILL.md` is for people who use RunEconomy, not for work on this repository.
