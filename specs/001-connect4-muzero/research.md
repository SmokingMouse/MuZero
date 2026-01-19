# Research: 7x7 Connect Four MuZero Training (Full MCTS)

## Decision: Full MuZero with representation, dynamics, prediction networks
- Rationale: Matches user requirement and canonical MuZero formulation.
- Alternatives considered: policy-only network without dynamics (insufficient).

## Decision: MCTS with PUCT exploration
- Rationale: Standard MuZero search uses PUCT for balancing priors and value.
- Alternatives considered: UCT (no prior integration), random rollout.

## Decision: Configurable simulations per move
- Rationale: Allows scaling to hardware limits and repeatability for experiments.
- Alternatives considered: fixed constant, time-based budget.

## Decision: Ray actors/tasks for self-play and evaluation
- Rationale: Aligns with constitution and simplifies parallel data collection.
- Alternatives considered: multiprocessing (excluded by constitution).

## Decision: File-based storage for checkpoints and metrics
- Rationale: Minimal setup, easy to inspect artifacts for learners.
- Alternatives considered: SQLite (extra dependency, schema overhead).

## Decision: Metrics format as JSON Lines + summary CSV
- Rationale: JSONL supports streaming logs; CSV gives quick summaries.
- Alternatives considered: binary formats (less accessible).

## Decision: Fast validation path via deterministic mini-run
- Rationale: Verifies full pipeline quickly including MCTS.
- Alternatives considered: unit tests only (misses integration).
