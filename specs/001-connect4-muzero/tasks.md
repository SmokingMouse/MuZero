---

description: "Task list for 7x7 Connect Four MuZero Training (Full MCTS)"
---

# Tasks: 7x7 Connect Four MuZero Training (Full MCTS)

**Input**: Design documents from `/specs/001-connect4-muzero/`  
**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/  

**Tests**: Not requested; no test tasks included.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., US1, US2, US3)
- Include exact file paths in descriptions

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Project initialization and basic structure

- [X] T001 Create package scaffold in `src/muzero/__init__.py`
- [X] T002 Create CLI entry scaffold in `src/muzero/cli/main.py`
- [X] T003 [P] Add base training config in `configs/train.yaml`
- [X] T004 [P] Add smoke config for deterministic mini-run in `configs/smoke.yaml`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that MUST be complete before ANY user story can be implemented

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T005 [P] Implement 7x7 connect four rules in `src/muzero/games/connect4.py`
- [X] T006 [P] Define config models and defaults in `src/muzero/config.py`
- [X] T007 [P] Implement deterministic seeding utilities in `src/muzero/seed.py`
- [X] T008 [P] Implement MCTS core structures and PUCT logic in `src/muzero/mcts.py`
- [X] T009 [P] Implement representation/dynamics/prediction networks in `src/muzero/network.py`
- [X] T010 [P] Implement checkpoint read/write helpers in `src/muzero/storage/checkpoints.py`
- [X] T011 [P] Implement metrics logging and summary writer in `src/muzero/storage/metrics.py`
- [X] T012 [P] Implement replay buffer and episode storage in `src/muzero/storage/replay_buffer.py`
- [X] T013 Implement Ray worker scaffolding for self-play/eval in `src/muzero/orchestration/ray_workers.py`
- [X] T014 Implement run lifecycle orchestration skeleton in `src/muzero/orchestration/run_manager.py`

**Checkpoint**: Foundation ready - user story implementation can now begin in parallel

---

## Phase 3: User Story 1 - Train a MuZero agent (Priority: P1) 🎯 MVP

**Goal**: Training run produces self-play data, checkpoints, and metrics while iterating self-play → train → update model.

**Independent Test**: Start a short training run and verify a checkpoint plus metrics summary are created.

### Implementation for User Story 1

- [X] T015 [US1] Implement MCTS-driven self-play that outputs Episode records in `src/muzero/self_play.py`
- [X] T016 [US1] Persist self-play episodes to the replay buffer in `src/muzero/storage/replay_buffer.py`
- [X] T017 [US1] Implement training step consuming replay buffer batches in `src/muzero/trainer.py`
- [X] T018 [US1] Implement iterative loop (self-play → train → refresh latest model) in `src/muzero/orchestration/run_manager.py`
- [X] T019 [US1] Wire Ray self-play workers to collect games per iteration in `src/muzero/orchestration/ray_workers.py`
- [X] T020 [US1] Write checkpoints on interval in `src/muzero/storage/checkpoints.py`
- [X] T021 [US1] Emit run-level metrics summaries per iteration in `src/muzero/storage/metrics.py`
- [X] T022 [US1] Add train command wiring to run manager in `src/muzero/cli/main.py`
- [X] T023 [US1] Add run status query to satisfy `/runs/{run_id}` in `src/muzero/orchestration/run_manager.py`
- [X] T024 [US1] Surface status command in `src/muzero/cli/main.py`
- [X] T025 [US1] Extend training config for self-play iterations and MCTS sims in `configs/train.yaml`

**Checkpoint**: At this point, User Story 1 should be fully functional and testable independently

---

## Phase 4: User Story 2 - Evaluate a trained agent (Priority: P2)

**Goal**: Evaluate a checkpoint against random and greedy baselines and report win/draw/loss summary.

**Independent Test**: Run evaluation for a fixed number of games and verify a summary is produced.

### Implementation for User Story 2

- [X] T026 [P] [US2] Implement random and greedy baseline policies in `src/muzero/evaluation.py`
- [X] T027 [US2] Implement evaluation loop with configurable games and baselines in `src/muzero/evaluation.py`
- [X] T028 [US2] Persist evaluation summaries to metrics storage in `src/muzero/storage/metrics.py`
- [X] T029 [US2] Add evaluate command wiring to run manager in `src/muzero/cli/main.py`
- [X] T030 [US2] Add evaluate orchestration matching `/runs/{run_id}/evaluate` in `src/muzero/orchestration/run_manager.py`

**Checkpoint**: At this point, User Stories 1 AND 2 should both work independently

---

## Phase 5: User Story 3 - Resume and reproduce training runs (Priority: P3)

**Goal**: Resume training from checkpoints and reproduce runs with the same config/seed.

**Independent Test**: Resume from a checkpoint and verify new metrics and checkpoints continue from prior history.

### Implementation for User Story 3

- [X] T031 [US3] Add resume-from-checkpoint flow in `src/muzero/orchestration/run_manager.py`
- [X] T032 [US3] Add resume command wiring to run manager in `src/muzero/cli/main.py`
- [X] T033 [US3] Implement stop run control matching `/runs/{run_id}/stop` in `src/muzero/orchestration/run_manager.py`
- [X] T034 [US3] Add stop command wiring in `src/muzero/cli/main.py`
- [X] T035 [US3] Persist and reload RNG seed on resume in `src/muzero/seed.py`

**Checkpoint**: All user stories should now be independently functional

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Improvements that affect multiple user stories

- [X] T036 [P] Document training loop (self-play → train → refresh) in `specs/001-connect4-muzero/quickstart.md`
- [X] T037 [P] Document run artifacts and layout in `specs/001-connect4-muzero/README.md`
- [ ] T038 [P] Validate quickstart commands in `specs/001-connect4-muzero/quickstart.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies - can start immediately
- **Foundational (Phase 2)**: Depends on Setup completion - BLOCKS all user stories
- **User Stories (Phase 3+)**: All depend on Foundational phase completion
- **Polish (Final Phase)**: Depends on all desired user stories being complete

### User Story Dependencies

- **User Story 1 (P1)**: Can start after Foundational (Phase 2) - No dependencies on other stories
- **User Story 2 (P2)**: Can start after Foundational (Phase 2) - Independent of US1 outputs except checkpoints
- **User Story 3 (P3)**: Can start after Foundational (Phase 2) - Depends on checkpoint format from US1

### Parallel Opportunities

- T003 and T004 can run in parallel after T002
- T005, T006, T007, T008, T009, T010, T011, and T012 can run in parallel in Phase 2
- T015, T016, T017, T019, T020, and T021 can run in parallel after T014
- T026 can run in parallel with other US2 tasks after Phase 2 completion

---

## Parallel Example: User Story 1

```bash
# After run_manager skeleton exists:
Task: "Implement MCTS-driven self-play that outputs Episode records in src/muzero/self_play.py"
Task: "Implement training step consuming replay buffer batches in src/muzero/trainer.py"
Task: "Write checkpoints on interval in src/muzero/storage/checkpoints.py"
```

---

## Parallel Example: User Story 2

```bash
# Baseline policy work can happen independently:
Task: "Implement random and greedy baseline policies in src/muzero/evaluation.py"
```

---

## Parallel Example: User Story 3

```bash
# Resume and stop flows can be implemented in parallel:
Task: "Add resume-from-checkpoint flow in src/muzero/orchestration/run_manager.py"
Task: "Implement stop run control matching /runs/{run_id}/stop in src/muzero/orchestration/run_manager.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup
2. Complete Phase 2: Foundational (CRITICAL - blocks all stories)
3. Complete Phase 3: User Story 1
4. **STOP and VALIDATE**: Verify self-play → train → update loop produces checkpoints and metrics

### Incremental Delivery

1. Complete Setup + Foundational → Foundation ready
2. Add User Story 1 → Test independently → MVP
3. Add User Story 2 → Test independently → Release evaluation
4. Add User Story 3 → Test independently → Enable resume/repro
5. Add Polish tasks as needed
