# 7x7 Connect Four MuZero Notes

## Metrics Visualization Tips

- Training metrics live under `runs/<run_id>/metrics/events.jsonl` and `runs/<run_id>/metrics/summary.csv`.
- Per-iteration summaries are written to `runs/<run_id>/metrics/summary_iter_<n>.csv`.
- For a quick trend check, you can load JSONL into a notebook or use a short script.
- TensorBoard logs are stored in `runs/<run_id>/tensorboard`.
- Reconstruction error is logged as `loss/reconstruction` for diagnostics only; a decoder is trained separately so the main loss is unaffected.

Example (python):

```python
import json
from pathlib import Path

path = Path("runs/<run_id>/metrics/events.jsonl")
steps = []
losses = []
with path.open() as handle:
    for line in handle:
        item = json.loads(line)
        steps.append(item["step"])
        losses.append(item["loss"])

print(f"Loaded {len(steps)} steps, last loss={losses[-1]:.4f}")
```
