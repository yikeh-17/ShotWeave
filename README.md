# ShotWeave

**Search video by object, behavior or scene order.** Find a white car, narrow the results to tracks that cross left, and inspect the exact interval with a bounding box and trajectory. Search for objects that move with the background, then retrieve visually similar tracks across recordings. Everything runs locally on CPU after setup.

![Browser recording of semantic object search, a center-line crossing and query by example](docs/tracking.gif)

| Search mode | Evidence | Example |
|---|---|---|
| Objects & behavior | A track, crop, trajectory and timed event list | A dark minivan crossing left |
| Find similar | Same-class Re-ID, CLIP and color when available | Find more vehicles like this one |
| Scenes | Shots or consecutive shot pairs | A fireplace followed by a white bird |

## Run locally

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root, run the following commands. The model setup fetches seven pinned files, about 186 MB total, and checks their SHA-256 digests. No account, GPU or API key is required.

```bash
uv sync --locked
uv run python -m shotweave.model
uv run python -m shotweave.detector
uv run python -m shotweave.reid
uv run python -m bench.seed
uv run uvicorn shotweave.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [the local app](http://127.0.0.1:8000). Both examples are bundled, with no benchmark download required.

1. Choose **Objects & behavior** and [street.mp4](docs/street.mp4). Type `a white car` and search. Inspect the cropped candidates or press **Play match**.
2. Change the description to `a dark minivan`, choose class **car** and **Cross left**. Select an event to inspect its interval or **Full track** to see the approach. Clear the text and compare **Low motion · 1 s**, **Low motion · wider** and **Low motion · strict** to inspect possible stops. **Find similar** uses the selected track as a visual query. The **Re-ID mix** label identifies searches using the specialized descriptors.
3. Switch to **Scenes** and [sample.mp4](docs/sample.mp4). Enter `burning logs in a fireplace`, choose **Then**, and type `a white bird with a long neck`. The sample returns 3–9 s with a cut at 6 s.
4. Use **Add video** for your own H.264 MP4. Blank queries browse indexed candidates. Filters require the entire result interval to fit inside the selected time bounds.

The app stores weights, video copies, thumbnails and SQLite data under `~/.shotweave`. Set `SHOTWEAVE_HOME` before all commands to relocate them. Run seed commands with the server stopped. The server uses local files only. Removing a video drops its index entries and local copy. The original file stays untouched.

If you already have a scene-only library, run `uv run python -m shotweave.reindex` with the server stopped after installing YOLOX. It skips indexed videos by default. Omitting the detector download keeps new uploads in scene-only mode. The Re-ID download is optional for CLIP-only similarity. To upgrade existing tracks after installing the models, stop the server and run `uv run python -m shotweave.reindex --refresh`. This rebuilds object indexes and can change track IDs. The scene index and source files stay intact.

## How the index works

```mermaid
flowchart LR
    A[H.264 MP4] --> B[Decode by presentation time]
    B --> Y[5 Hz YOLOX-Tiny]
    Y --> K[Per-class ByteTrack]
    K --> H[Three quality-selected crops]
    H --> E
    H --> P[Vehicle or body Re-ID and Lab histogram]
    P --> L[Mutual tracklet matching]
    K --> L
    Y --> G[Masked background flow]
    G --> M[Road plane or affine fallback]
    M --> I[Time-bounded behavior events]
    L --> I
    L --> F
    I --> F
    R --> O[Track matches and trajectories]
    O --> V
    B --> C[4 Hz visual probes]
    C --> D[Cut detection and bounded sampling]
    D --> E[INT8 CLIP vision encoder]
    E --> F[(SQLite shots, tracks and events)]
    Q[English phrase or pair] --> T[CLIP text encoder]
    S[Source, time and activity filters] --> F
    F --> R[Exact cosine ranking]
    T --> R
    R --> J[Optional ordered adjacency scoring]
    J --> V[Timeline and bounded playback]
    A --> X[Seek and re-encode]
    V --> X
```

**Keep the object as the search unit.** YOLOX-Tiny supplies COCO boxes, including low-confidence observations. Independent ByteTrack instances associate detections within each class. A hard cut resets all trackers. Each retained track contributes three crops, one from each third, chosen for confidence and size. The normalized pooled CLIP vector represents the track. Metadata filtering happens before cosine scoring. Cars, trucks, buses and people get a second vector for same-class similarity search. It combines the normalized CLIP, Re-ID and Lab color descriptors. Text queries always use CLIP.

**Recover short gaps.** Extend track endpoints with unclaimed detections. Reconnect fragments only within one shot when class, timing, velocity, size and appearance agree in both directions. Preserve the actual observations and expose join times in the track API. The optional mean score filter reduces false positives at a cost in recall.

**Locate observable behavior.** A center-line crossing requires the box center to pass both sides of a hysteresis band. Center occupancy and complete visits track continuous presence in the middle third. **Still in frame** measures image-plane displacement. The three **Low motion** filters subtract the predicted shift of the background at the bottom of the box using a lower-image homography with an affine fallback. The app uses video alone. The player draws the selected track and the event window. Visual similarity does not establish real-world identity.

**Spend scene inference at boundaries.** PyAV decodes frames in presentation order. Cheap 48 × 27 RGB probes track image change and histogram drift. A cut requires both mean absolute RGB change above 0.13 and histogram total variation above 0.53. A forced split every eight seconds bounds result length. The default encodes the first probe of each interval and refreshes after two seconds. This saves vision passes while still paying decode cost.

**Store one vector per shot.** Normalize each CLIP embedding, mean-pool within the shot, then normalize again. SQLite stores the 512-dimensional float32 vector, timing, preview and change score in one transaction. SQL narrows the candidates before a NumPy dot product. A full-library query materializes the matching vectors in memory. Exact search keeps ranking inspectable for small collections.

**Respect order.** For two phrases, let `a` be the cosine for the first phrase on shot i and `b` the cosine for the second on i+1. The pair score is `0.7 × min(a,b) + 0.3 × max(a,b)`. The weaker match has more weight. A linear adjacency check rejects different files, skipped positions and time gaps, including gaps introduced by filters. Both component scores and the transition time appear in the API. The score is a ranking heuristic with no probability calibration.

## Choosing a low-motion filter

On 2,704 moving-camera windows from KITTI training sequences 11–20, the strict filter reduced false positives from 718 to 422 compared with the original one-second rule. It also lost 48 true positives in aggregate. Wider uses extra context without the strict veto. All modes retain the local timestamps.

| Filter | Stationary precision | Recall | F1 |
|---|---:|---:|---:|
| One second | 34.79% | 74.37% | 47.40% |
| Wider | 36.75% | 75.15% | 49.36% |
| Strict | 44.25% | 65.05% | 52.67% |

These exploratory results measure overlapping windows. The original rule achieved higher F1 for slower cameras. Review each clip before interpreting a stop. [Method, uncertainty and reproduction](docs/CONTEXT.md) · [Paired results](bench/context.json)

## Moving-camera evaluation

A parked car can move across the image faster than a car traveling with the camera. We used KITTI calibration, navigation data and 3D annotations to build an independent reference for stationary windows. These inputs never enter the application. All models are frozen.

| Comparison | Baseline | ShotWeave 0.3 |
|---|---:|---:|
| Mobile balanced accuracy, 4,702 windows across 21 sequences, thresholds fitted on other sequences | Affine 55.35% | Plane with fallback **72.29%** |
| Early-to-late top-1, 130 same-class queries on sequences 11–20 | Crop CLIP 38.46% | Re-ID + CLIP + color **72.31%** |
| Identity F1 on sequences 11–20 | ByteTrack 54.08% | Recovery + gated linking **55.78%** |
| Identity F1 with mean detector score ≥ 0.5 on both sides | ByteTrack 56.59% | Recovered **58.00%** |

The 0.3 experiment uses the public **training split**. Sequences 00–10 guided initial design. Later motion refinements followed inspection of 11–20. These are exploratory measurements. The standard app rule achieved 70.78% balanced accuracy on the latter group's mobile windows but just 34.79% stationary precision. Use the event filter to shortlist clips for review. On a harder test with 30 actual track breaks, Re-ID alone found 18 matches, fusion found 17 and CLIP found 9.

[Experimental design, failure analysis and bootstrap intervals](docs/MOBILITY.md) · [Reproducible aggregates](bench/mobility.json) · [Model and dataset terms](docs/SOURCES.md)

## Earlier object and behavior baselines

We evaluated all **21 KITTI tracking training sequences** at 5 Hz, with 4,009 probes across 8,008 source frames. This diagnostic covers cars and pedestrians. It uses a custom protocol and no model fine-tuning.

| Experiment | Control | Result |
|---|---:|---:|
| Text retrieval over 35 class queries | Whole-frame CLIP 30.90% mAP | Three track crops **36.21% mAP** |
| Same-class appearance matching, 261 queries | Whole frames 16.1% top-1 | Object crops **33.3% top-1** |
| Identity matching | Strong detections only 58.12% F1 | Two-stage ByteTrack 56.53% F1 |
| Left / right crossing localization | Rules applied to reference boxes | 59.6% / 68.1% F1 |

**Use the category selector for known classes.** Detector confidence achieved 49.51% mAP on simple class queries. For descriptive queries, CLIP can compare visual attributes beyond the label set. Attribute accuracy was not measured here. The second association stage raised identity recall from 49.05% to 51.64% but also admitted more false matches. Weak-end trimming recovered some precision. Nearly-still events were particularly sensitive to camera motion at 33.9% F1.

[Protocol and results](docs/TRACKING.md) · [Aggregate JSON](bench/mot_results.json) · [Data terms](docs/SOURCES.md)

## Scene localization experiment

<details><summary>Watch the original scene search</summary>

![Scene and ordered-pair retrieval across three public reels](docs/demo.gif)

</details>

Ten [CC0 source videos](docs/SOURCES.md) were edited into three 28.5-second reels, including a reversed sequence. The benchmark has 30 labeled intervals, ten single-scene prompts and 27 distinct directed queries. Each mode uses the same frozen model, prompts and decoded inputs.

| Method | Vision inputs | Index time ↓ | Recall@3 ↑ | Top-1 mean tIoU ↑ | Ordered hits@1 |
|---|---:|---:|---:|---:|---:|
| Fixed 2 s windows, 4 Hz | 342 | 4.711 s | 46.7% | 0.455 | 6/27 |
| Shot boundaries, 4 Hz | 342 | 4.768 s | **90.0%** | 0.886 | 21/27 |
| **Shot start + 2 s refresh** | **57** | **2.052 s** | 86.7% | **0.889** | 21/27 |
| Shot start + refresh + visual change | 98 | 2.416 s | 86.7% | 0.884 | 21/27 |

**The largest localization gain came from segment boundaries.** At the same 342 vision inputs, switching from fixed windows to detected shots raised Recall@3 by 43.3 percentage points. With those boundaries, sparse refresh removed 83.3% of vision inputs and reduced median indexing time by 57.0% versus dense shots, losing one of 30 relevant intervals. Extra change-triggered frames added work without recovering the missed interval. The order-blind control found 14/27 pairs using the same sparse vectors, compared with 21/27 when direction mattered.

These are controlled hard-cut results on an Apple M5 CPU. Three timed runs include decode, sampling, thumbnails and embedding aggregation. They exclude model initialization, network, SQL writes and query encoding. In a separate synthetic 10,000-shot test, SQL reads plus pair ranking took 20.984 ms median with a precomputed query. See [protocol, errors and raw measurements](docs/EXPERIMENTS.md).

### Reproduce

```bash
uv run python -m bench.reels
uv run python -m bench.evaluate
uv run python -m bench.scale
uv run python -m bench.seed --reels
```

The first command downloads and checks ten source files. The scripts write to the application cache. The measured JSON files in Git remain unchanged. If Commons rate-limits requests, keep the cache and retry later. The bundled sample works independently of Commons.

## API and deployment

The [interactive API](http://127.0.0.1:8000/docs) describes filters and clip endpoints. Uploads use raw MP4 bytes. A 202 response provides a video ID. Poll the library for readiness. Upload and delete requests require the custom header shown below.

```bash
curl -H 'X-ShotWeave: 1' -H 'Content-Type: video/mp4' --data-binary @docs/sample.mp4 \
  'http://127.0.0.1:8000/api/videos?name=sample.mp4'
curl http://127.0.0.1:8000/api/videos
curl -G http://127.0.0.1:8000/api/objects --data-urlencode 'q=a dark minivan' -d 'label=car&kind=left'
curl -G http://127.0.0.1:8000/api/objects -d 'label=car&kind=strict&min_confidence=0.5'
curl -G http://127.0.0.1:8000/api/search --data-urlencode 'q=fireplace' --data-urlencode 'then=white bird'
```

For Docker, use a named volume for the cache. The first start fetches verified model files. Upload the sample from the host.

```bash
docker build -t shotweave .
docker run --rm -p 127.0.0.1:8000:8000 -v shotweave-data:/data shotweave
```

### Checks

```bash
uv run ruff check
uv run ruff format --check
uv run pytest -q
SHOTWEAVE_TEST_CLIP=1 SHOTWEAVE_TEST_OBJECTS=1 uv run pytest -q
```

The first test run uses generated H.264 clips and a deterministic color encoder. The opt-in run also exercises the bundled sample through real CLIP, YOLOX, ByteTrack, installed Re-ID models and FastAPI. CI includes a Docker build and import smoke test.

## Scope and limits

- Designed for one trusted local user, one process and one indexing job at a time. No authentication or hardened media sandbox. Keep the service on loopback and use trusted files. Interrupted jobs require a fresh upload.
- Accepts H.264 MP4 up to 512 MiB, 4K, 30 minutes and 216,000 frames. Use upright video with zero-based tracks. Rotation tags, edit lists and offset audio may affect alignment. The native player can play the source audio. Exported clips contain video only. Object exports are capped at 30 seconds and omit the browser overlay.
- The plane approximation works best with road-like scenes. Steep slopes, unusual horizons, weak texture, occlusion and camera shake can invalidate the motion estimate. Body and vehicle appearance can change with viewpoint and lighting. Use only authorized footage and protect the local library.
- English CLIP prompts describe visible content. **Then** means adjacent index segments. Track IDs are local to a video and can fragment or switch. No speech search or cross-camera identity linking. Activity measures pixel change and can reflect camera motion.
- Fast cuts, fades and related backgrounds can fool the detector. A short event between probes can disappear. Search always ranks candidates, including weak matches. Large libraries will need a different vector access path.

On macOS, PyAV and OpenCV wheels can emit duplicate AVFoundation class warnings. File-based decoding was tested. Camera capture is outside the supported scope.

The original code is under the [MIT License](LICENSE). [Source notes](docs/SOURCES.md) cover third-party media and external models.
