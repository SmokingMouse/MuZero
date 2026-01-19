# Data Model: 7x7 Connect Four MuZero Training (Full MCTS)

## Entity: GameState
- Fields:
  - board: 7x7 grid of empty/players
  - current_player: identifier for active player
  - legal_moves: list of available columns
  - move_count: total moves played
  - terminal: boolean
  - winner: player identifier or draw
- Validation rules:
  - board must be 7x7
  - legal_moves contains only non-full columns
  - terminal implies winner is set or draw state
- State transitions:
  - apply Move -> new GameState with updated board, player switch, and terminal
    check

## Entity: Move
- Fields:
  - column: integer 0-6
  - row: derived placement row
  - player: identifier
- Validation rules:
  - column is within bounds and not full
  - row derived from lowest empty slot

## Entity: Episode
- Fields:
  - moves: ordered list of Move
  - outcome: win/loss/draw
  - policy_targets: per-step action distributions
  - value_targets: per-step value targets
- Relationships:
  - Episode belongs to a TrainingRun

## Entity: TrainingRun
- Fields:
  - run_id: unique identifier
  - config: training configuration
  - seed: random seed
  - status: running/stopped/completed
  - metrics_summary: aggregate metrics
- Relationships:
  - TrainingRun has many Episodes
  - TrainingRun has many Checkpoints

## Entity: Checkpoint
- Fields:
  - checkpoint_id: unique identifier
  - run_id: associated TrainingRun
  - step: training step
  - created_at: timestamp
  - artifact_path: filesystem path
- Validation rules:
  - artifact_path exists after checkpoint write

## Entity: SearchNode
- Fields:
  - prior: policy prior for action
  - visit_count: number of visits
  - value_sum: total value
  - children: map action -> SearchNode
- Validation rules:
  - visit_count >= 0

## Entity: SearchTree
- Fields:
  - root: SearchNode
  - state: GameState for root

## Entity: MCTSConfig
- Fields:
  - simulations_per_move: integer
  - c_puct: exploration constant
  - dirichlet_alpha: noise parameter
  - dirichlet_fraction: noise mix

## Entity: NetworkState
- Fields:
  - representation: latent state tensor
  - reward: predicted reward (dynamics)
