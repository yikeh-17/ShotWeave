# Object retrieval and trajectory evaluation

This report describes the original 0.2 baseline. For the 0.3 evaluation of camera motion, short-gap recovery and Re-ID, see [Moving-camera experiments](MOBILITY.md).

## What question does each test answer?

The [KITTI tracking training set](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) contains 21 annotated road sequences. The 8,008 frames span about 801 seconds at the nominal 10 Hz. We evaluate every other frame from the start of each sequence, giving 4,009 probes. We use no test-set labels and train no models. These are exploratory measurements on public training sequences under our own filters. They are unsuitable for comparison with official KITTI leaderboard scores.

- **Text to track** asks which predicted tracks best answer a class prompt. Localization errors, fragmentation and misses count against this metric.
- **Appearance matching** isolates early-to-late similarity on tracks with verified endpoints. This is conditional on successful tracking.
- **Identity assignment** measures how much of each labeled trajectory a tracker maintains.
- **Behavior localization** compares image-plane rules applied to predictions with the same rules applied to reference boxes. This tests the impact of tracking errors. It cannot establish real-world behavior recognition accuracy.

## Reproduce locally

First install the models using the [quick start](../README.md). Review the [noncommercial research license and attribution](SOURCES.md) before downloading KITTI. The small application examples work without this dataset.

```bash
uv run python -m bench.kitti_data
uv run python -m bench.mot
```

The downloader reads the official labels, training prefix and final 4 MiB of the image archive using HTTP ranges, about 6.53 GB over the network. It resumes completed chunks. Allow 24 GB of free disk space during assembly. The resulting ZIP has a logical size of 15.8 GB and intentionally lacks the test image payload. Use it only through the benchmark. The script checks SHA-256 digests and opens individual training entries directly, without extracting paths. By default the evaluator writes to `$SHOTWEAVE_HOME/kitti/metrics.json`, with the home directory defaulting to `~/.shotweave`. Compare with [the recorded run](../bench/mot_results.json).

The reported measurements used an Apple M5 CPU on macOS 26.5.2, four ONNX intra-op threads per session and the committed Python 3.12 lockfile. The wall timer covers sequence processing including decoding, model inference, multiple controls, matching and scoring. Startup, checksum verification and text prompt encoding are excluded. The final run took 136.20 seconds for all controls together. An earlier run with fewer controls reproduced all shared quality metrics. The script emits aggregate results only. It bypasses the app's scene detector because each input is already a separate sequence.

## Selection and association

Use COCO car and person detections and KITTI Car and Pedestrian labels with a minimum box height of 25 pixels. Reference tracks must have at least three qualifying observations. We exclude invalid IDs and all other labels. There is no special suppression in DontCare regions. A detection on a cyclist or van can therefore count as a false positive. We do not remove partially occluded boxes. Thresholds are applied to individual observations.

YOLOX-Tiny uses a 416 × 416 padded input, a score threshold of 0.10 and class-wise NMS at 0.45 IoU. ByteTrack instances are separate for each predicted class. Strong detections start at 0.35, activation requires 0.40, and the matching IoU threshold is 0.15. Gaps over 0.6 s split a trajectory. Fragments shorter than three observations are discarded. The application additionally resets on visual cuts and supports all 80 detector classes.

## Retrieval results

One fixed description per class, `a photo of a car` or `a photo of a pedestrian`, is evaluated in every sequence with qualifying references. There are 20 car and 15 pedestrian queries. Each method ranks the same set of 868 predicted fragments unless the method explicitly filters by detected class. There are 708 qualifying reference identities.

At each rank we choose the remaining reference of the requested class with the most spatial matches. A hit needs box IoU ≥ 0.5 on at least three observations covering at least half of the predicted fragment. Each reference can count once. AP sums precision at hits and divides by all relevant reference identities. The final mAP averages the 35 query values. A short, well-aligned fragment can earn a hit. Identity assignment below additionally penalizes incomplete temporal coverage.

| Ranking | Car AP | Pedestrian AP | mAP |
|---|---:|---:|---:|
| Three padded full frames | 41.79% | 16.39% | 30.90% |
| One middle-third crop | 43.00% | 22.64% | 34.27% |
| Three track crops | 45.76% | 23.48% | 36.21% |
| Filter by class and rank by crop cosine | 45.79% | 28.75% | 38.48% |
| Filter by class and rank by mean confidence | 58.81% | 37.11% | 49.51% |

Each third of the observed points supplies one anchor maximizing confidence × normalized area to the quarter power. The square crop has 18% padding around the longer side and a black fill outside the image. The full-frame control uses the same timestamps with aspect-preserving padding. Both pool normalized embeddings and normalize the mean. At most eight views are encoded together. The index stores one 512-dimensional float32 vector per track. In the benchmark that is 2,604 crops for 14,093 observations, **81.5% fewer crop encodes** than encoding every observation. This calculation excludes detector passes, scene controls and database overhead.

The paired gain from cropping over scene context is 5.31 percentage points. The paired 95% percentile interval was +0.13 to +10.70 percentage points from 10,000 whole-sequence bootstrap resamples with seed 42. The small set and common road conditions limit how broadly to interpret this result. The categorical detector has an advantage on prompts that name its own classes. For this reason the app orders an explicit class-only filter by mean detection confidence. Adding a description ranks surviving candidates by cosine instead. This experiment does not evaluate colors, open-vocabulary categories or unconstrained captions.

## Same-class appearance control

For each track the first and last anchors must be at least one second apart and overlap the same reference identity at IoU ≥ 0.5. Prefer the longest qualifying prediction per identity. Within each sequence and reference class, keep groups with two or more identities. Each early view is a query against the late views of that group. A tie at rank one gets fractional credit. The model never receives an identity label.

| Method | Top-1 hits out of 261 | Rate |
|---|---:|---:|
| Uniform random expectation | 23 | 8.8% |
| Full frame | 42 | 16.1% |
| Object crop | 87 | 33.3% |

This is an embedding diagnostic on selected within-sequence pairs. The app's **Find similar** feature instead compares pooled vectors and removes the query track. The result is visual similarity, with no claim of cross-camera identification.

## Identity and event errors

Within each sequence, maximize the number of same-class observations at IoU ≥ 0.5 using one global Hungarian assignment of predicted IDs to reference IDs. Aggregate matched observations before computing precision, recall and their harmonic mean.

| Tracker variant | Precision | Recall | Identity F1 |
|---|---:|---:|---:|
| High-confidence detections only | 71.30% | 49.05% | 58.12% |
| Two-stage ByteTrack | 62.45% | 51.64% | 56.53% |
| Two-stage with weak ends trimmed | 66.50% | 51.06% | 57.76% |

The second stage recovered 442 more matched observations but added 2,370 predicted observations. It improved recall at a cost in precision. The app keeps the two-stage tracker to retain candidates for search. Trimming weak ends was added as an exploratory control after inspecting the first run. It discards detections before the first and after the last strong observation and drops the resulting fragments under three points.

Use the two-stage output for event evaluation. Events need the same class, temporal IoU ≥ 0.5 and mean box IoU ≥ 0.5 over shared observation timestamps. Maximum-cardinality one-to-one assignment prevents duplicate credit. A gap over 0.35 seconds ends a continuous behavior run.

| Rule | Matched / predicted / reference | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Center third for ≥ 1 s | 196 / 394 / 398 | 49.7% | 49.2% | 49.5% |
| Cross right | 32 / 39 / 55 | 82.1% | 58.2% | 68.1% |
| Cross left | 28 / 43 / 51 | 65.1% | 54.9% | 59.6% |
| Nearly still | 176 / 447 / 591 | 39.4% | 29.8% | 33.9% |

A crossing starts at the last observation outside one side of the 48–52% horizontal band and ends one sampling step after the first observation beyond the opposite edge. A complete center visit additionally requires observed entry and exit. The stillness rule uses a 0.025 radius in normalized image coordinates for at least one second. Camera motion and box jitter can split or erase such intervals. A parked car can move across the image as the camera drives past it. No metric here is a physical speed estimate or a human-annotated action score.
