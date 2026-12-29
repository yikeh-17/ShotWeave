# Temporal localization experiment

## Questions

1. How much of the localization gain comes from placing boundaries at visual cuts? How much encoding work can we then remove?
2. Can an order constraint disambiguate the same subjects presented in reverse?

The [raw retrieval run](../bench/results.json) includes all three times per mode, per-query localization and lists of successful directed pairs. The [scale run](../bench/scale.json) uses generated vectors and measures a different part of the system.

## Inputs and labels

[Ten real clips](SOURCES.md) provide the visual content. [The edit list](../bench/reels.py) sets the order, offsets and durations before retrieval. The train starts at 6 seconds and the waterfall at 28 seconds to avoid introductory material. Other clips start at zero. The builder takes the first decoded frame at or after each target time, center-crops to 640 × 360 and encodes H.264 at 12 fps. Reel 2 reverses reel 1. Reel 3 rearranges the subjects. Durations rotate across reels with alternating one-frame offsets so that some cuts fall between 4 Hz probes. Each reel has 342 frames and lasts 28.5 s.

There are 30 source intervals. The same source occurs once per reel. Ground truth is **source membership**. It does not tell us whether a subject is visible in every individual frame. One hand-written English phrase per source is used across all modes. Retrieval sees images, queries, recording IDs and timestamps. It never receives the edit list, source filenames or source labels. The model is frozen throughout. There is no fine-tuning or separate training split.

## Controls

All four variants decode every frame. They differ in segmentation or the number of probe images sent through CLIP.

| Mode | Segment construction | Encoded probes |
|---|---|---|
| uniform | Non-overlapping 2 s windows with a final partial window | All |
| dense | Detected cuts and an 8 s cap | All |
| sparse | Same as dense | Start, then every 2 s |
| adaptive | Same as dense | Sparse rule plus change above 0.09 relative to the last encoded probe |

All use L2-normalized mean pooling. Batches hold at most eight images and flush at each boundary. The sparse mode was chosen after this comparison. The reported set is exploratory and cannot estimate out-of-sample performance.

For the order control, score an adjacent pair in both query directions and take the maximum. The directed version scores only the requested orientation. Both use the same embeddings, candidates and 70/30 weighting of weaker and stronger similarities. Ties preserve candidate order. The evaluator enumerates reels in manifest order.

## Metrics

- **Temporal IoU** is the overlap duration divided by the union duration. A different video scores zero.
- **Recall@3** greedily matches ranked results to still-unmatched references at tIoU ≥ 0.5. Each query has three positives. Report the mean of ten recall values.
- **Top-1 mean tIoU** averages the best reference overlap for each query's first result. The per-query JSON values are [first-result overlap, number of matched references in the top three].
- **Ordered hits@1** counts unique directed queries whose first result locates *both* consecutive parts in the correct recording with tIoU ≥ 0.5 for each. Matching the outer interval alone is insufficient.

## Observations

The sparse index retained 33 vectors for 30 labeled intervals, occupying 67,584 raw vector bytes. The fixed baseline stored 45 vectors or 92,160 bytes. Neither count includes SQLite pages, thumbnails or source footage. Dense and sparse shot pooling have identical final vector counts. Reducing image encodes primarily saves preprocessing and inference time.

The waterfall illustrates a failure of hard boundaries. In reel 1 its source interval lasts 4.083 seconds, but visual discontinuities split it into several index segments. The sparse query achieved only 0.383 top-1 tIoU and matched none of the three references. Five of the six missed ordered queries involve that source. The remaining failure was turtle → traffic. A retriever that joins short neighboring segments could help, at the cost of more candidates and ambiguous transitions.

The same ten clips recur across reels. Reversal is a deliberate order control, and hard cuts favor boundary-based methods. These results do not establish accuracy on unedited footage, causal action sequences or a public benchmark leaderboard. No negative queries or human relevance judgments were collected.

## Runtime and reproduction

Apple M5, macOS 26.5.2 arm64, Python 3.12.14, ONNX Runtime 1.32.0 CPU provider with four intra-op threads, PyAV 17.1.0, NumPy 2.5.5, Pillow 12.3.0 and tokenizers 0.23.3. The model revision and package versions are recorded in the JSON. CPU kernels and video codecs may produce small differences on other machines.

The [evaluator](../bench/evaluate.py) loads the model, embeds prompts and warms the visual encoder. It rotates method order over three cycles, measures all three reels together with a monotonic high-resolution timer and reports the median. Quality is recorded on the first cycle. Disk reads, decode, probes, thumbnail compression and vision inference are included. Model startup, writing a persistent database and search are excluded. Three runs give descriptive timings only.

### Scaling check

[The scaling script](../bench/scale.py) uses seed 42, normalized random 512-dimensional float32 vectors, 100 consecutive segments per video and a temporary SQLite database with empty thumbnail payloads. It times SQL materialization, vector stacking, both cosine passes, adjacency checks and top-ten ranking. It discards one warm-up per condition and records 30 iterations. It excludes text inference, network, media reads and UI rendering.

| Indexed shots | Full median | Full p95 | Single-video median |
|---:|---:|---:|---:|
| 100 | 0.616 ms | 1.362 ms | 0.581 ms |
| 1,000 | 2.047 ms | 2.214 ms | 0.513 ms |
| 10,000 | 20.984 ms | 24.050 ms | 0.522 ms |

The single-video filter always leaves 100 candidates. Full search grows with the number of vectors read and sorts the valid scores. At larger scales, a next experiment would compare a memory-mapped matrix and approximate candidate generation with exact temporal reranking. Measure pair recall, since pruning one half of a transition can remove the entire answer.
