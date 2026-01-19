# Repository Guidelines

## Project Structure & Module Organization
This repository is minimal and currently centered on a single entry point:
- `main.py` — console entry point with the `main()` function.
- `pyproject.toml` — project metadata and dependency declarations.
- `README.md` — currently empty; use for high-level docs if expanded later.

If new modules are added, keep them in the repository root or introduce a
`src/` package with clear, single-purpose modules (e.g., `src/muzero/`).

## Build, Test, and Development Commands
There are no build scripts yet. Typical commands for local development:
- `python main.py` — runs the current entry point and prints a greeting.
- `python -m venv .venv && source .venv/bin/activate` — optional local venv.
- `pip install -e .` — editable install once dependencies are added.

## Coding Style & Naming Conventions
- Use 4-space indentation (PEP 8).
- Prefer explicit, descriptive names (`main()`, `run_episode()`).
- Keep modules small and focused; avoid global side effects on import.
- If formatting is introduced, standardize on one tool (e.g., `ruff format`).

## Testing Guidelines
No test framework is configured yet. If tests are added:
- Use `pytest` by default.
- Place tests under `tests/` (e.g., `tests/test_main.py`).
- Run with `pytest` and keep unit tests fast and deterministic.

## Commit & Pull Request Guidelines
No established commit conventions are visible in this repository. Until defined:
- Use clear, imperative commit messages (e.g., "Add training loop stub").
- PRs should include a short summary, testing notes, and linked issues if any.

## Configuration & Security Notes
If you add config files, avoid hard-coding secrets. Prefer `.env` or
environment variables and document required settings in `README.md`.

## Active Technologies
- Python 3.11 + Ray, NumPy, PyTorch (001-connect4-muzero)
- Local filesystem (checkpoints, metrics logs) (001-connect4-muzero)
- Python 3.11 + Ray, NumPy, PyTorch, PyYAML (001-connect4-muzero)
- Local filesystem (checkpoints, metrics logs, configs) (001-connect4-muzero)

## Recent Changes
- 001-connect4-muzero: Added Python 3.11 + Ray, NumPy, PyTorch
