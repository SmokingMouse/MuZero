# Feature Specification: 7x7 Connect Four MuZero Training

**Feature Branch**: `001-connect4-muzero`  
**Created**: 2026-01-16  
**Status**: Draft  
**Input**: User description: "实现一个 7 * 7 四子棋，使用 MuZero 进行训练"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Train a MuZero agent (Priority: P1)

A learner starts a training run for 7x7 connect four and obtains checkpoints
and training metrics that show progress over time.

**Why this priority**: Training is the core goal and enables all follow-on
usage like evaluation and iteration.

**Independent Test**: Start a training run with a small number of self-play
games and verify that at least one checkpoint and a metrics summary are
produced.

**Acceptance Scenarios**:

1. **Given** a valid training configuration, **When** the user starts a run,
   **Then** the system produces self-play data and writes a checkpoint plus
   metrics summary.
2. **Given** a completed run, **When** the user lists outputs, **Then** all
   expected artifacts are present for that run.

---

### User Story 2 - Evaluate a trained agent (Priority: P2)

A learner evaluates a trained agent against a baseline and receives a clear
win/draw/loss summary.

**Why this priority**: Evaluation confirms whether training is effective and
provides a clear success signal.

**Independent Test**: Run a fixed number of evaluation games and verify a
summary is produced with win/draw/loss rates.

**Acceptance Scenarios**:

1. **Given** a saved checkpoint, **When** the user runs evaluation,
   **Then** the system plays the requested number of games and reports results.

---

### User Story 3 - Resume and reproduce training runs (Priority: P3)

A learner resumes training from a prior checkpoint or replays a run using the
same configuration and seed.

**Why this priority**: Iteration requires continuity and repeatable results.

**Independent Test**: Resume from a checkpoint and verify that new metrics and
checkpoints continue from the previous run history.

**Acceptance Scenarios**:

1. **Given** a prior checkpoint and run configuration, **When** the user
   resumes training, **Then** training continues and outputs new artifacts.

---

### Edge Cases

- What happens when a player tries to place a piece in a full column?
- How does the system handle a draw when the board is full?
- What happens when a run is interrupted before completion?

## Clarifications

### Session 2026-01-16

- Q: What MuZero variant is required? → A: Full MuZero with representation, dynamics, prediction networks and MCTS search.
- Q: How should MCTS search budget be specified? → A: Configurable simulations per move with defaults.
- Q: Which evaluation baselines are required? → A: Random legal-move and greedy network baselines.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST implement 7x7 connect four rules, including legal
  moves, turn order, win detection, and draw detection.
- **FR-002**: System MUST generate self-play games for training data.
- **FR-003**: System MUST train a MuZero agent using the generated games.
- **FR-004**: System MUST save checkpoints that can be used to resume training.
- **FR-005**: System MUST produce run-level metrics summaries for training.
- **FR-006**: System MUST evaluate a trained agent against baseline policies.
- **FR-014**: Evaluation MUST support random legal-move and greedy network
  baselines.
- **FR-007**: Users MUST be able to start, stop, and resume training runs.
- **FR-011**: Self-play and evaluation MUST use MCTS guided by the prediction
  network at each move.
- **FR-012**: The model MUST include representation, dynamics, and prediction
  networks as defined by MuZero.
- **FR-013**: MCTS simulations per move MUST be configurable and defaulted in
  the training configuration.

### Experiment Reproducibility *(mandatory for ML features)*

- **FR-008**: Training runs MUST be driven by explicit configuration.
- **FR-009**: All random number generators MUST be seeded and the seed logged.
- **FR-010**: Checkpoints and metrics MUST be written to disk for each run.

### Key Entities *(include if feature involves data)*

- **GameState**: Board state, current player, legal moves, terminal status.
- **Move**: Column selection and resulting placement for a turn.
- **Episode**: Sequence of moves and outcomes for a self-play game.
- **TrainingRun**: Configuration, seed, metrics summaries, and run status.
- **Checkpoint**: Persisted model state tied to a training run and step.
- **SearchNode**: MCTS node with visit count, value estimate, and prior.
- **MCTSConfig**: Search parameters (simulations per move, exploration terms).

## Assumptions

- The baseline policy for evaluation is a simple random legal-move agent.
- Evaluation uses a fixed number of games per run for comparability.
- Training and evaluation run on a single machine without a GUI.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Users can complete a training run that generates at least
  100 self-play games and produces at least one checkpoint and metrics summary.
- **SC-002**: Evaluation produces win/draw/loss rates over at least 50 games.
- **SC-003**: Two runs with the same configuration and seed produce identical
  outcomes for the first 10 self-play games.
- **SC-004**: Resuming from a checkpoint results in new metrics entries and a
  new checkpoint within one training cycle.
