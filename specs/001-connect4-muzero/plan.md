# Implementation Plan: 7x7 Connect Four MuZero Training (Full MCTS)

**Branch**: `001-connect4-muzero` | **Date**: 2026-01-16 | **Spec**: /home/smokingmouse/python/ai/MuZero/specs/001-connect4-muzero/spec.md
**Input**: Feature specification from `/specs/001-connect4-muzero/spec.md`

**Note**: This template is filled in by the `/speckit.plan` command. See `.specify/templates/commands/plan.md` for the execution workflow.

## Summary

Implement full MuZero for 7x7 connect four, including representation,
dynamics, and prediction networks with MCTS search for self-play and
evaluation, plus reproducible training, checkpointing, and baselines.

## Technical Context

**Language/Version**: Python 3.11  
**Primary Dependencies**: Ray, NumPy, PyTorch, PyYAML  
**Storage**: Local filesystem (checkpoints, metrics logs, configs)  
**Testing**: pytest  
**Target Platform**: Single-machine Linux/macOS  
**Project Type**: single  
**Performance Goals**: 100 self-play games with 100 MCTS sims/move in under 10 minutes  
**Constraints**: Single-machine, no GUI, deterministic seeds, minimal deps  
**Scale/Scope**: 7x7 board, 2 players, configurable simulations per move

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- [x] Python-only implementation with minimal dependencies and clear justification
- [x] All parallelism handled via Ray tasks/actors; any non-Ray concurrency justified
- [x] Reproducibility plan: explicit config, seeded RNGs, checkpoints, metrics logs
- [x] Scope fits single-machine, no-GUI constraint unless spec requires otherwise
- [x] Fast validation path defined (pytest smoke test or deterministic mini-run)

## Project Structure

### Documentation (this feature)

```text
specs/001-connect4-muzero/
├── plan.md              # This file (/speckit.plan command output)
├── research.md          # Phase 0 output (/speckit.plan command)
├── data-model.md        # Phase 1 output (/speckit.plan command)
├── quickstart.md        # Phase 1 output (/speckit.plan command)
├── contracts/           # Phase 1 output (/speckit.plan command)
└── tasks.md             # Phase 2 output (/speckit.tasks command - NOT created by /speckit.plan)
```

### Source Code (repository root)

```text
src/
└── muzero/
    ├── cli/
    │   └── main.py
    ├── games/
    │   └── connect4.py
    ├── orchestration/
    │   ├── ray_workers.py
    │   └── run_manager.py
    ├── storage/
    │   ├── checkpoints.py
    │   └── metrics.py
    ├── config.py
    ├── evaluation.py
    ├── mcts.py
    ├── network.py
    ├── seed.py
    ├── self_play.py
    └── trainer.py

tests/
├── unit/
│   ├── test_connect4_rules.py
│   ├── test_mcts.py
│   └── test_reproducibility.py
└── integration/
    └── test_training_smoke.py
```

**Structure Decision**: Single project with a `src/muzero/` package that keeps
MCTS, networks, orchestration, storage, and CLI separated. Tests cover rules,
MCTS behavior, and a deterministic training smoke path.

## Constitution Check (Post-Design)

- [x] Python-only implementation with minimal dependencies and clear justification
- [x] All parallelism handled via Ray tasks/actors; any non-Ray concurrency justified
- [x] Reproducibility plan: explicit config, seeded RNGs, checkpoints, metrics logs
- [x] Scope fits single-machine, no-GUI constraint unless spec requires otherwise
- [x] Fast validation path defined (pytest smoke test or deterministic mini-run)

## Complexity Tracking

> **Fill ONLY if Constitution Check has violations that must be justified**

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
