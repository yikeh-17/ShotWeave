# Reducing false stop alerts with temporal context

An editor looking for a stationary vehicle may want a short list for review. A missed stop can matter more than the time saved in a different workflow. ShotWeave keeps the original one-second rule and offers two additional choices in the behavior selector. All three use the same detections and background motion estimates. Changing the filter queries SQLite and runs no new inference.

| UI option | API kind | When to use it |
|---|---|---|
| Low motion · 1 s | `stable` | Short stops, especially with a slow camera |
| Low motion · wider | `wide` | Smooth noisy box positions while retaining more candidates |
| Low motion · strict | `strict` | Inspect a smaller set of candidates on moving-camera footage |

**Upgrade.** Stop the app and run `uv run python -m shotweave.reindex --refresh` to populate the new events on existing videos. This can change track IDs. The included demo GIF shows the 0.3 interface, where the original filter was called Low residual motion.

## How the decisions work

The original [camera compensation](MOBILITY.md) subtracts the predicted static shift of each bottom center from the observed displacement. Every decision labels a local window spanning at least one second. The two new modes borrow up to one second before and after that window from the same track. They truncate context at a missing transform, a track boundary or a gap longer than 0.35 seconds. They can operate with partial context at either end. Both are offline methods that can see future observations.

**Wider** applies the original decision to the extended window. Smoothing can hide a reversal. **Strict** checks the extended interval and rejects strong disagreement in the local interval. For observed displacement O and accumulated predicted camera shift C, define N(x,y) = sqrt(4x² + y²). The factor of two on horizontal displacement is a heuristic for landscape footage with coordinates normalized separately by width and height. Let H be mean normalized box height and T elapsed seconds. Accept when

```text
N(O − C) ≤ b × H × T + g × (N(O) + N(C))
```

Use (b, g) = (0.05, 0.20) for the extended interval and (0.16, 0.30) for the local veto. The tolerance accounts for both observed and predicted movement. Missing motion estimates inside the local window suppress a match. Each positive decision contributes only its local interval. The app merges overlapping or touching positive intervals. A short negative run between overlapping positives can therefore be included in playback. None of the rules establishes a real-world stop.

## Paired results

The [0.3 protocol](MOBILITY.md) defines reference windows from KITTI calibration, OXTS and 3D labels independently of the video-only predictor. The scorer verifies the original aggregate confusion counts, reuses the same associations and labels, and changes only the motion decision. We explored context length, horizontal weighting and tolerances on 00–10 before comparing the policies on 11–20. All sequences were already inspected during earlier development. This is an exploratory training-set comparison.

**Moving camera, sequences 11–20.** Among 2,704 overlapping windows, 515 qualify as stationary and 2,189 as moving. The symmetric control applies the strict extended-window formula to one second alone.

| Decision | True positives | False positives | Precision | Recall | F1 | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| One second | 383 | 718 | 34.79% | 74.37% | 47.40% | 70.78% |
| Wider | 387 | 666 | 36.75% | 75.15% | 49.36% | 72.36% |
| Symmetric control | 352 | 485 | 42.05% | 68.35% | 52.07% | 73.10% |
| Strict | 335 | 422 | 44.25% | 65.05% | 52.67% | 72.89% |

Strict removed 296 false positives in aggregate, a 41.2% reduction, at a net cost of 48 true positives. Most of the precision improvement already appeared in the symmetric control. The added context and veto favored precision over balanced accuracy. More than half of strict candidates in this subset are still false positives.

Resampling whole sequences in pairs 10,000 times with seed 42 gives 95% percentile intervals of +0.74 to +23.88 percentage points for strict minus original precision, −17.03 to −2.48 for recall and −2.18 to +15.22 for F1. The F1 interval includes zero. Wider's precision and recall intervals also include zero. These intervals reflect only the sampled recordings.

**Other camera conditions.** Over all 4,702 mobile windows the three deployed modes achieved 66.37%, 70.50% and 70.54% F1 respectively. On the 1,499 slower-camera windows from 11–20, F1 fell from 90.26% to 87.78% and 85.41%. This is why the original option remains available. These counts describe overlapping windows, not independent events or exported clips.

## Reproduction

Follow the [0.3 cache setup and dataset terms](MOBILITY.md) through `bench.cache_reid`. Run the following command to rescore the local public training cache.

```bash
uv run python -m bench.context
```

The output defaults to `$SHOTWEAVE_HOME/kitti/context.json`. An optional positional argument overrides the path. Compare against the [recorded aggregates](../bench/context.json). In that file, road is the original rule, long is wider and context is strict. The check stops if the original baseline differs from the committed 0.3 reference. The recorded run used the same Apple M5, macOS 26.5.2 and locked Python 3.12 environment as 0.3. Only aggregate measurements are published.
