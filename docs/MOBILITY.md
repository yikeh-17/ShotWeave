# What moves when the camera moves?

A parked car can sweep across the image. A car traveling with the camera may barely shift. A low pixel velocity rule can invert their labels. ShotWeave 0.3 estimates background motion from the video, tests whether each object follows that motion and indexes the evidence as **Low residual motion**. The older **Still in frame** event remains available for editing tasks.

## Evaluation design

Use all 21 [KITTI tracking training sequences](https://www.cvlibs.net/datasets/kitti/eval_tracking.php), 8,008 source frames, 4,009 probes at 5 Hz, 708 qualifying reference identities and 868 initial ByteTrack fragments. Follow the [0.2 class, sampling and box filters](TRACKING.md). All encoders are frozen. No test server or private data is involved. We use the same detections for each association comparison. Each input is a single sequence with cut detection disabled.

We developed the initial fixed-tolerance motion rule, association gates and appearance combination on sequences 00–10. Sequences 11–20 form a separate comparison group. We inspected its errors before adding adaptive tolerance and the optional mean confidence filter. Those results are exploratory. All sequences had also appeared in the earlier release. The additional leave-one-sequence-out experiment separates threshold fitting from scoring within each fold. It cannot undo prior algorithm design decisions.

### Reproduce

Review the [data and model terms](SOURCES.md) first. Complete the [model setup](../README.md). Allow 24 GB of free disk during KITTI assembly. Run in the same environment throughout.

```bash
uv run python -m bench.kitti_data
uv run python -m bench.world
uv run python -m bench.cache_motion
uv run python -m bench.cache_reid
uv run python -m bench.mobility
```

The first command verifies the training images and labels. The next fetches checksummed calibration and OXTS archives. The cache builders store detections, forward/backward feature matches and three anchor descriptors per track locally. The scorer checks anchor fingerprints and reads the inertial data only for evaluation. Changing the detector, preprocessing or models requires rebuilding the affected caches in a fresh data directory. The final command writes `$SHOTWEAVE_HOME/kitti/mobility.json` by default and accepts an output path. The default home is `~/.shotweave`. Never redistribute the caches.

The [aggregate results](../bench/mobility.json) include confusion counts, software versions, group totals and paired intervals. The recorded run used an Apple M5 CPU on macOS 26.5.2, Python 3.12, the committed lockfile, four ONNX threads for detection and CLIP, three for vehicle Re-ID and two OpenVINO threads for body Re-ID. Two feature passes on this machine produced identical arrays for all three appearance components. Different hardware, quantization and batch composition can affect near ties.

## Motion

Mask detections scoring at least 0.25. Track up to 500 background corners with pyramidal Lucas–Kanade on images at most 720 pixels wide. Reject inconsistent forward/backward tracks, large residuals and endpoints inside the next foreground mask. Fit a global affine transform with RANSAC, then a second homography on the lower image below 51% of frame height. Require spatial spread and inlier support. Apply the plane to bottom centers below mid-height when projection is plausible. Fall back to affine elsewhere. If neither fit works, emit no low-motion evidence. There were 3,629 accepted plane fits and 3,988 affine fits over 3,988 frame transitions.

For each continuous one-second window, sum observed bottom-center displacements minus the predicted static shifts. Divide the residual norm and the norm of summed predicted shifts by mean normalized box height times elapsed seconds. Call these quantities **E** and **S**. Both axes use fractions of their respective frame dimensions. The fixed rule is E ≤ 0.32. The adaptive rule is E ≤ 0.08 + 0.35 S. The second term allows more parallax error when the camera induces a larger shift. Merge overlapping positive windows. A gap over 0.35 s breaks the run. End-to-end displacement can hide a reversal.

**Independent reference.** Convert the rectified 3D bottom centers back into the IMU frame using inverse calibration, then into a common frame with OXTS roll, pitch, yaw and scaled Mercator translation. Match predicted boxes to the highest-IoU same-class reference at IoU ≥ 0.5. Require the same reference at both endpoints and at least four of six samples. Horizontal displacement ≤ 0.5 m counts as stationary and ≥ 1 m counts as moving. Discard the band between them. Camera displacement ≥ 1 m defines the mobile subset. This is a noisy geometric proxy conditional on successful tracking. GPS error, depth error and label jitter remain. The app receives no calibration, GPS or reference boxes.

**Sequences 11–20** contain 2,704 qualifying mobile windows, including 515 stationary and 2,189 moving. The positive class is stationary. Balanced accuracy averages sensitivity and specificity. Unknown projections count as no positive event. No qualifying windows required abstention in this run.

| Model | Fixed balanced accuracy | Adaptive balanced accuracy | Adaptive stationary F1 |
|---|---:|---:|---:|
| Uncompensated | 33.93% | 40.29% | 5.15% |
| Global affine | 50.26% | 54.79% | 30.71% |
| Lower plane with affine fallback | 59.66% | **70.78%** | **47.40%** |

The final rule correctly detected 383 stationary windows but also flagged 718 moving windows. Precision was 34.79% and recall was 74.37%. Review candidate clips before drawing conclusions. For the 1,499 slower-camera windows the affine method slightly led the plane method, 94.81% versus 94.38% balanced accuracy. The older image-plane event evaluation in 0.2 uses a different reference and unit.

**Separate threshold calibration.** Hold out each recording in turn. Maximize pooled mobile balanced accuracy over the other 20 recordings for each transform separately. Search intercepts {0.02, 0.04, 0.08, 0.12, 0.16, 0.24, 0.32, 0.48, 0.64, 1.0} and gains {0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65}. Pool the held-out confusion counts across 4,702 mobile windows. Uncompensated displacement reached 47.84%, affine reached 55.35% and the plane method reached **72.29%**. The raw model rarely predicted stationary objects. This diagnostic evaluates the method family with per-fold thresholds. The deployed rule uses the single fixed coefficient pair above.

## Recovering short track fragments

Extend each ByteTrack endpoint by at most three adjacent detections at confidence ≥ 0.35. Check velocity extrapolation, size ratio and occupancy. Resolve competition by prediction error. Then consider same-class, non-overlapping fragments within 1.6 s in the same shot. Reject excessive scale or velocity error. Score feasible pairs by motion, distance and gap. The appearance variant additionally requires Re-ID cosine ≥ 0.46 and fused cosine ≥ 0.72, then adds one minus Re-ID cosine to the cost. Both endpoints must select each other with a 0.05 cost margin over alternatives. Time ordering prevents cycles. Pool descriptors by fragment length and retain the longest fragment's preview. Only detector observations appear on the path. A full track may span a gap.

| Sequences 11–20 | IDF1 | Identity recall | Reference IDs with multiple fragments |
|---|---:|---:|---:|
| High detections only | 55.70% | 46.52% | 77 |
| Two-stage ByteTrack | 54.08% | 48.88% | 87 |
| + endpoint recovery | 54.46% | 50.40% | 92 |
| + geometry linking | 55.10% | 51.00% | 86 |
| + Re-ID gates and ranking | **55.78%** | **51.62%** | 86 |
| ByteTrack, mean score ≥ 0.5 | 56.59% | 45.61% | 56 |
| Recovered, mean score ≥ 0.5 | 58.00% | 47.81% | 57 |

IDF1 uses global one-to-one same-class assignment by matched observations at IoU ≥ 0.5. A reference is fragmented if two or more predicted tracks each match it at least three times. Missing an entire target can reduce this count. The small drop from 87 to 86 leaves substantial fragmentation. The optional confidence filter trades recall for precision. Keep it off to retain weak tracks.

To audit individual links, assign a fragment a reference only if a unique best same-class ID matches at least two observations and at least half the fragment. Geometry produced 8 confirmed links, 7 conflicts and 34 unverifiable pairs. Re-ID produced 12 confirmed links, 1 conflict and 14 unverifiable pairs. Unverifiable pairs may contain mistakes. The camera model is used for behavior only. The tracker still relies on image-space velocity and appearance.

## Searching for similar objects

Encode three quality-selected views per fragment. Use CLIP on padded crops, specialized Re-ID on tight crops and a square-root Lab histogram with 12 × 8 × 8 bins. Normalize each pooled component and concatenate with equal cosine weight. This adds 7,168 bytes per vehicle or 6,144 per person in float32, excluding SQLite overhead. The text path retains the separate CLIP vector. Query-by-example uses the fused vector within the same class, excluding the selected track and older entries without features. Explicit cross-class searches and legacy references use CLIP. Similarity cannot prove identity.

**Early to late.** Match the first and last selected views at least one second apart to the same reference identity. Keep the longest eligible track per identity and rank against all last views in each sequence and class with at least two candidates. Give fractional credit for exact ties. This measures appearance discrimination conditional on tracks surviving. The earlier 0.2 run batched scene and crop inputs together, yielding 87/261 CLIP hits. This comparison uses the application's crop-only batches for every method and obtained 81/261. Compare columns within the same run.

| Top-1 hits | CLIP | Lab | Re-ID | Fusion |
|---|---:|---:|---:|---:|
| Development, 131 queries | 31 | 64 | 91 | 98 |
| Comparison, 130 queries | 50 | 67 | 90 | **94** |
| All, 261 queries | 81 | 131 | 181 | **192** |

**Across broken tracks.** A harder test uses pooled vectors before recovery. For each unique verified query identity, rank every later non-overlapping prediction of the same class, including false positives. Require a correct candidate and a distractor. Among just 30 qualifying queries, CLIP found 9 targets, Re-ID found 18 and fusion found 17. On sequences 11–20 the counts were 8, 14 and 12 of 22. The small sample does not establish a consistent advantage for fusion over Re-ID. Neither test measures cross-camera identity.

**Uncertainty.** Resample the ten comparison sequences as paired units 10,000 times with seed 42. Recompute each pooled metric and report percentile bounds. Fusion minus CLIP top-1 gained 33.85 percentage points with a 95% interval of 18.44 to 46.96. Recovered IDF1 minus ByteTrack gained 1.70 points with bounds of 0.88 to 2.57. The gain over geometry alone was 0.68 points with bounds of 0.11 to 1.46. The adaptive plane method gained 15.99 points over adaptive affine with bounds of 12.50 to 23.98. These intervals describe variation across the sampled recordings. They do not account for exploratory design choices or certify performance on new domains.
