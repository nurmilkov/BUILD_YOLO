# BUILD_YOLO — vision perception library

ROS-free C++17 perception library (`vision/`) that wraps [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP)
to run YOLO26 instance segmentation and monocular metric depth on a single frame, then fuses both
into one `PerceptionSnapshot`. Built as a standalone dependency, modeled on how
[groundstation](https://github.com/nurmilkov/groundstation) consumes `inonitz/sttserv` — vendor it
via CMake, link a static/shared target, no ROS message bus in between.

## What it does

Given a `cv::Mat` frame, `vision::fuse()` runs segmentation + depth and returns a
`PerceptionSnapshot`: up to 16 `TargetDetection`s, each with a class label, bounding box, confidence,
and median depth in centimeters (sampled over the segmentation mask, falling back to the bbox if the
mask is empty).

## Architecture

```
vision/include/vision/
  coco_labels.hpp        constexpr COCO-80 classId -> label table
  perception_types.hpp   TargetDetection, PerceptionSnapshot (fixed-size, no heap alloc)
  yolo_seg_engine.hpp     YoloSegEngine   - wraps yolos::seg::YOLOSegDetector
  yolo_depth_engine.hpp   YoloDepthEngine - wraps yolos::depth::YOLODepthEstimator
  perception_fusion.hpp   fuse() - runs both engines, computes median depth per detection
vision/source/            .cpp implementations of the above
vision/test/perception_test.cpp   correctness asserts + fp32/int8/int4/static-384/static-480
                                  x 1/2/4-thread benchmark

scripts/
  setupvenv.py            creates scripts/venv/ and installs requirements.txt
  venv.sh / venv.ps1      setupvenv.py + activate (source them, don't execute)
  export_yolo26_onnx.py   .pt -> ONNX: fp32 dynamic, int8, int4, static 384/480
  bench_yolo26_onnx.py    Python/onnxruntime latency sweep over every export
  test_yolo26_onnx.py     quick smoke test: loads 6 dynamic-axis models at 640, times 100 runs
                          (hardcoded /root/models/vision paths, superseded by bench_ for numbers)
  dog.png, sample.jpeg    test images
```

Both engine wrappers catch YOLOs-CPP's internal exceptions and expose `bool ok()` instead — nothing
in the public API throws.

## Dependencies

- **YOLOs-CPP** (pinned commit `2b3b2f640a085c2be8e62d3566117c84d623cee0`), fetched via CPM
  `DOWNLOAD_ONLY` (header-first, no upstream CMake target) and patched in-place
  (`cmake/FetchYOLOsCPP.cmake`) to forward a `numThreads` constructor argument into ONNX Runtime's
  session thread config.
- **ONNX Runtime 1.20.1** (CPU execution provider), fetched as a prebuilt tarball, exposed as the
  `ONNXRuntime::onnxruntime` imported target.
- **OpenCV** (`opencv_core`, `opencv_imgproc`, `opencv_imgcodecs`).
- **util2** (`UTIL2::util2`) for fixed-width types (`f32`/`i32`/`u32`/`u64`).

## Build

`build.sh` (Linux) / `build.ps1` (Windows/WSL) follow the same sttserv-style positional CLI:

```
./build.sh <build_type> <library_type> <action>
```

- `build_type`: `debug`, `release`, `release_dbginfo`, `debug_perf`, `release_perf`
- `library_type`: `shared`, `static`
- `action`: `cleanbuild`, `configure`, `build`, `test`

```bash
./build.sh release static configure
./build.sh release static build           # builds target "all", including perception_test
./test.sh                                 # correctness + full variant/thread bench
./test.sh /custom/models/dir custom.png   # override models dir / test image
```

Two caveats on the CLI:

- **Use `./test.sh`, not `./build.sh <type> <link> test`.** The `test` action still exists and runs
  the binary with only a models directory, leaving the image to the binary's own `argv[2]` default
  (`dog.jpg`, relative to the build directory) — which does not exist, so the run dies on
  "could not load test image". `test.sh` passes both arguments and locates the most recently built
  binary under `build/`.
- `library_type` selects `BUILD_SHARED_LIBS` for the dependency tree, but `vision/CMakeLists.txt`
  declares the library `add_library(... STATIC)` unconditionally, so `Perception::vision` itself is
  static either way.

## Model export

`scripts/export_yolo26_onnx.py` exports `yolo26n-seg`/`yolo26n-depth` from ultralytics `.pt`
checkpoints to ONNX (dynamic `batch`/`height`/`width` axes), then produces two quantized variants
and two static-shape variants:

- **int8** — `quant_pre_process` (symbolic shape inference) then `quantize_dynamic` (`QInt8`)
- **int4** — `MatMulNBitsQuantizer` (`bits=4`, `block_size=32`, symmetric) on the preprocessed graph
- **static 384 / 480** — `YOLO.export(dynamic=False, imgsz=...)`, fp32 only, so YOLOs-CPP's letterbox
  reads a real declared shape instead of falling back to 640 (see the 2026-08-06 section below)

### Python environment

`scripts/venv.sh` (Linux) / `scripts/venv.ps1` (Windows) both just call `setupvenv.py`, which
creates `scripts/venv/`, upgrades pip, and installs `scripts/requirements.txt` (`onnx`, `onnx-ir`,
`onnxslim`, `onnxruntime`, `ultralytics`). There is no separate `pip install` step — the setup
script has already done it by the time it prints "Setup Complete".

```bash
cd scripts
source ./venv.sh             # MUST be sourced - see below
```

`source` matters: `venv.sh` activates the venv in *its own* shell, so running it as `./venv.sh`
sets up `scripts/venv/` correctly and then throws the activation away when the subshell exits.
Sourcing it leaves your shell activated. Alternatives that also work: `python3 setupvenv.py &&
source venv/bin/activate`, or just calling `./venv/bin/python <script>` directly without
activating at all. On Windows `venv.ps1` is dot-sourced the same way (`. .\venv.ps1`).

`cv2` is not in `requirements.txt` — the benchmark and test scripts import it, and it arrives
transitively as an `ultralytics` dependency.

### Running the export

```bash
cd scripts
python export_yolo26_onnx.py     # reads ./yolo26n-{seg,depth}.pt, writes into ./
```

`OUT_DIR` is `Path(".")`, so **the models land in whatever directory you run this from**, next to
the `.pt` checkpoints it reads — not in a models directory. Move them where the consumers expect
afterwards. Six files per model, twelve for the pair:

| file | what |
|---|---|
| `<stem>.onnx` | fp32, dynamic `batch`/`height`/`width` axes |
| `<stem>.int8.onnx` | `quantize_dynamic` QInt8 |
| `<stem>.int4.onnx` | `MatMulNBitsQuantizer` 4-bit |
| `<stem>-384.onnx`, `<stem>-480.onnx` | fp32, static `[1,3,N,N]` input |
| `<stem>-prep.onnx` | `quant_pre_process` intermediate, input to both quantizers — not deployable |

Ordering inside the script is load-bearing: ultralytics always writes to `<stem>.onnx` beside the
`.pt` regardless of `imgsz`, so the static exports must run *before* the dynamic one or they
overwrite it and rename it away, leaving no fp32 model at all. The script asserts `<stem>.onnx`
exists at the end of each model's pass to keep that from regressing silently.

### Where the models live

Every consumer — `bench_yolo26_onnx.py`, `test_yolo26_onnx.py`, `test.sh`, and `perception_test`'s
own `argv[1]` fallback — defaults to `/root/models/vision`. As of 2026-08-09 the actual artifacts
(both `.pt` checkpoints and all exported `.onnx`) sit in `/root/groundstation/models`, and
`/root/models/vision` is empty. Until they are moved back or the defaults are repointed, pass the
directory explicitly:

```bash
python bench_yolo26_onnx.py --models-dir /root/groundstation/models --image sample.jpeg
./test.sh /root/groundstation/models scripts/dog.png
```

Model files are deliberately kept out of git — regenerate or copy them, don't commit them.

## Benchmarks

Two harnesses over the same variant matrix — `fp32`/`int8`/`int4`/`static-384`/`static-480` x
`1`/`2`/`4` threads, both models — so the cheap one can steer before paying for a full C++ build.
Targets: seg ≤ 33ms (30Hz), depth ≤ 25ms (40Hz).

**Python** — `scripts/bench_yolo26_onnx.py`, raw `onnxruntime` `session.run()`:

```bash
cd scripts
python bench_yolo26_onnx.py                                   # /root/models/vision + sample.jpeg
python bench_yolo26_onnx.py --models-dir $PWD --image dog.png # anywhere else
```

Each model is fed at its own declared input shape; the dynamic-axis exports have no declared size,
so those run at the `RESOLUTION` constant (edit + re-run to compare input sizes). 20 iterations
after 3 warmup. `-prep.onnx` is skipped — it is a quantizer input, not a deployable model.

**C++** — `vision/test/perception_test.cpp`, the actual inference path. This is the number that
gates the plan, not the Python one:

```bash
./build.sh release static configure
./build.sh release static build
./test.sh                                        # /root/models/vision + scripts/dog.png
./test.sh /custom/models/dir custom.png
```

Correctness asserts first (detections in-bounds, depth map finite and `CV_32FC1`, fused snapshot
valid), then the sweep: 100 iterations after 20 warmup. Missing model files are skipped with a
printed path rather than failing the run, so a partial models directory still produces a table.

The two are **not** directly comparable, for three reasons: the Python harness times inference
only, while the C++ one includes letterbox blob-fill, NMS, and mask crop/resize on every call; the
iteration counts differ (20/3 vs 100/20); and the C++ harness has no resolution knob for the
dynamic-axis models, which YOLOs-CPP letterboxes to a hardcoded 640 (see the 2026-08-06 section).
Expect C++ end-to-end to land around 2x the Python number for the same model.

**Gap, not yet fixed:** `perception_test` only asserts correctness and times latency -- it never
saves a run's actual output (segmentation mask overlay, depth map) anywhere. Latency numbers say
nothing about whether the masks/depth are *accurate*, only that they're fast/slow and didn't
crash. Each run should dump its output (e.g. `./out/<model>_<variant>_seg.png`,
`..._depth.png`) next to the binary so seg/depth quality can be eyeballed per config, not just
asserted non-empty.

### Results — 2026-08-05, Python/CPU, 16-core dev container, 640x640 input

Unconstrained threads (ORT default, auto-picks all 16 cores), 100 runs each:

| model | variant | mean |
|---|---|---|
| seg | fp32 | 60.2ms |
| seg | int8 | 250.3ms |
| seg | int4 | 76.9ms |
| depth | fp32 | 164.9ms |
| depth | int8 | 424.4ms |
| depth | int4 | 167.9ms |

Capped threads (`intra_op_num_threads` = 1/2/4, simulates a smaller edge/companion-computer core
budget), 20 iters each, mean/p95 ms:

| model | variant | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| seg | fp32 | 264.5 / 269.8 | 149.0 / 162.3 | 82.9 / 92.3 |
| seg | int8 | 799.4 / 1013.7 | 441.1 / 460.8 | 268.0 / 281.6 |
| seg | int4 | 267.3 / 279.8 | 149.3 / 161.6 | 82.3 / 88.8 |
| depth | fp32 | 736.2 / 750.1 | 409.7 / 501.9 | 207.7 / 220.6 |
| depth | int8 | 1996.5 / 2008.7 | 1058.2 / 1069.4 | 575.6 / 585.3 |
| depth | int4 | 728.5 / 740.7 | 387.5 / 393.5 | 207.5 / 218.5 |

Capped threads, 384x384 input, 20 iters each, mean/p95 ms:

| model | variant | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| seg | fp32 | 94.3 / 97.6 | 53.4 / 55.4 | **30.5 / 31.2 — MEETS** |
| seg | int8 | 270.2 / 277.2 | 161.3 / 163.5 | 102.7 / 109.7 |
| seg | int4 | 95.1 / 98.0 | 53.0 / 54.6 | **30.1 / 30.6 — MEETS** |
| depth | fp32 | 259.9 / 268.6 | 139.1 / 146.3 | 74.2 / 75.5 |
| depth | int8 | 706.4 / 721.8 | 383.9 / 391.6 | 213.5 / 222.4 |
| depth | int4 | 259.8 / 268.2 | 139.8 / 145.7 | 75.5 / 80.0 |

### Findings

- **int8 dynamic quantization is consistently slower than fp32** on this CPU, both models, every
  thread count, every resolution tested. This CPU has no AVX512-VNNI, so ONNX Runtime's dynamic-quant
  path pays for `DynamicQuantizeLinear`/`DequantizeLinear` around every MatMul without the fused
  `u8s8` kernel that would offset it. Don't ship the int8 variant on non-VNNI hardware.
- **int4 (`MatMulNBitsQuantizer`) roughly matches fp32**, no meaningful win either. Both models are
  compute-bound on the conv backbone, not memory-bound, so weight quantization alone doesn't move
  the needle the way it does on transformer matmul-heavy models.
- **seg clears its 30Hz target at 384x384 + 4 threads** — 30.5ms (fp32) / 30.1ms (int4), both just
  under the 33ms bar. This is the recommended seg deployment config (fp32 is simplest; int4 buys
  nothing extra here, same file size as fp32 for this model).
- **depth still misses its 40Hz target by ~3x at 384x384 + 4 threads** (74-76ms vs 25ms target, any
  variant). Dropping resolution helped (was 6-8x over at 640) but not enough — depth is the real
  bottleneck, not a quantization or input-size problem at this point.
- Decision: integrate as-is. depth will run well under 40Hz for now — decouple it onto its own
  slower loop rather than block the seg loop on it. Ship this, observe real-world performance once
  wired into groundstation, and only then decide whether the depth backbone needs replacing. Until
  then this stays branded as YOLO26 seg + depth — no rename pending an actual swap decision.

### C++ results (the number that actually gates the plan) — 2026-08-06

`vision/test/perception_test.cpp`, Release build, 640x640 (no resolution knob in this harness yet),
`/root/models/vision`, dog.png test image (750x469 source). Correctness: 13 detections, first
`person` conf 0.942, depth range [1.58, 11.77]m, fused snapshot valid.

| model | variant | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|
| seg | fp32 | 259.2 / 286.7 | 166.3 / 192.5 | 114.7 / 126.5 |
| seg | int8 | FAILED TO LOAD | FAILED TO LOAD | FAILED TO LOAD |
| seg | int4 | 193.2 / 201.8 | 119.3 / 128.1 | 81.1 / 90.6 |
| depth | fp32 | 655.1 / 691.5 | 364.9 / 425.6 | 162.2 / 194.4 |
| depth | int8 | FAILED TO LOAD | FAILED TO LOAD | FAILED TO LOAD |
| depth | int4 | 614.9 / 658.6 | 346.8 / 359.4 | 206.8 / 250.8 |

- **int8 fails to load in the C++ engine** (both models) — Python `onnxruntime` loads and runs the
  same files fine, just slow. Engine wrappers only expose `ok()`, no exception string surfaces.
  Suspected cause: `quantize_dynamic`'s re-serialization drops the ONNX `metadata_props` the seg
  engine reads for its no-labels-file class-name fallback. Not investigated further — int8 was
  already the worst performer everywhere else, this just closes the door on it entirely.
  Cross-validates against the Python 640 numbers above (e.g. depth int4 @ 4 threads: 206.8ms C++ vs
  207.5ms Python) — same order of magnitude, same conclusion: depth is far over target regardless of
  language/harness.
- This harness has no resolution knob, so the 384x384 win that got seg under target in Python
  (30.5ms) is **not yet validated in C++** — at 640 here, even int4 seg misses by 2.5x. Adding a
  resolution parameter to `perception_test.cpp` mirroring `bench_yolo26_onnx.py`'s `RESOLUTION`
  constant would close that gap.

### Static-shape C++ results — the real answer — 2026-08-06

Root cause found: YOLOs-CPP's letterbox target (`inputShape_`) is read from the model's declared
input shape at session load. Our dynamic-axis exports report `-1` for height/width, so
`session_base.hpp` falls back to a **hardcoded 640x640**, silently ignoring whatever size frame is
actually passed to `segment()`/`estimate()` — every dynamic-axis benchmark result above, including
the "640x640" ones, was already running at that fixed canvas regardless of quantization or thread
count. Fixed by exporting genuinely static-shape ONNX variants (`export_yolo26_onnx.py`,
`ultralytics.YOLO.export(dynamic=False, imgsz=...)`) at 384 and 480 — no vendored-code patch needed,
YOLOs-CPP reads the real declared shape when it isn't `-1`.

`vision/test/perception_test.cpp`, Release build, 4 threads, dog.png (750x469), mean ms:

| model | dynamic (640 fallback) | static-480 | static-384 | target |
|---|---|---|---|---|
| seg | 107.9 | 97.7 | **69.6** | 33 |
| depth | 201.4 | 172.6 | **116.2** | 25 |

- **The letterbox-fallback bug was real and cost real performance**: static-384 is ~35% (seg) to 42%
  (depth) faster than the dynamic-axis models at any thread/quant setting tested. int4 quantization
  never beat this — resolution was the actual lever, not weight precision.
- **Still misses target even fixed**: seg misses 30Hz by 2.1x, depth misses 40Hz by 4.6x, both at
  best case (384, 4 threads). Quantization and letterbox-target were both real but secondary
  problems; the primary one is model compute cost on this CPU.
- **Pipeline overhead is roughly 2x raw inference**: static-384 C++ end-to-end (69.6ms, seg) is
  over 2x Python's raw `session.run()` number at the same nominal resolution (30.5ms, from the
  earlier Python bench). Not a bug - the C++ number includes letterbox blob-fill, NMS, and mask
  crop/resize every call; the Python number is pure inference, timed after preprocessing. This is
  the number that matters for deployment, and it says post-processing is a comparable cost to
  inference itself - worth profiling before assuming a smaller/faster model alone fixes it.
- **int8 still fails to load in the C++ engine** at every resolution (unrelated to shape - same
  metadata-loss suspicion as the dynamic-axis int8 failure). Confirmed dead end for this hardware,
  not investigated further.

### Where this leaves depth vs seg

- **seg**: 2.1x over target on raw CPU compute. Believable path to real-time via further resolution
  reduction, model pruning, or accepting a lower rate than 30Hz - not requiring a different backbone.
- **depth**: 4.6x over target even in the best config found. Resolution and quantization both helped
  but neither closes a 4.6x gap. This is the one where "will need to find a replacement" (per the
  original conditional) is now the more likely outcome rather than a tuning problem - pending the
  real-world groundstation integration test before committing to that call.
- 2026-08-07 rerun of this exact config found materially different numbers -- see the dated section
  below. Precise multiple of overhead is still approximate, can't expect much from 100 runs & 20 warmups.
- **Running the test/benchmark:** `./test.sh [models_dir] [image_path]` (repo root) -- finds the
  most recently built `perception_test` under `build/`, defaults to `/root/models/vision` and
  `scripts/dog.png`. Added because the CMake `run_perception_test` target (since removed) and the
  `build.sh ... test` action did not locate the binary or its onnxruntime shared libs correctly
  (see the 2026-08-07 section below for the actual root cause -- it wasn't just missing args,
  `CMAKE_BUILD_WITH_INSTALL_RPATH` silently made the old per-target `BUILD_RPATH` a no-op). The
  `build.sh ... test` action still exists but is still broken for the image argument -- see the
  Build section.

### Results — 2026-08-07, C++, static-384, 4 threads (rerun / variance check)

Re-ran the identical static-384 C++ config from the 2026-08-06 section above (same
`yolo26n-{seg,depth}-384.onnx`, same `dog.png`, Release build, `/root/BUILD_YOLO`) before other work
(groundstation's `ROADMAP.md`) came to depend on a specific number. Mean / p95 ms:

| model | 1 thread | 2 threads | 4 threads | target |
|---|---|---|---|---|
| seg | 109.1 / 112.5 | 68.4 / 71.5 | **49.6 / 63.2** | 33 |
| depth | 271.2 / 284.1 | 146.2 / 151.9 | **86.7 / 93.4** | 25 |

int8 still **fails to load** for both models, every thread count -- consistent with the 2026-08-06
finding (metadata-loss suspicion, unresolved).

**Open discrepancy, not yet explained:** this rerun's 4-thread numbers (seg 49.6ms, depth 86.7ms)
are noticeably *faster* than the 2026-08-06 static-384 entry above (seg 69.6ms, depth 116.2ms) for
what should be the identical config -- same model files, same resolution, same thread cap, same test
image. No code changed between the two runs. Candidate explanations, none confirmed: dev-container
CPU contention/thermal state differing between sessions, a stale vs. fresh rebuild picking up a
different ORT session-option default, or plain run-to-run variance larger than assumed on shared
hardware. **Don't treat either number as precise to better than ~30%** until a controlled
back-to-back re-run (same session, alternating configs, several repeats) pins this down. The
qualitative conclusion (both models miss target, seg by roughly 1.5-2.1x, depth by roughly 3.5-4.6x)
holds under every measurement taken so far regardless of this variance.

### Results — 2026-08-09, Python/CPU, i7-8750H (6C/12T), 32 GiB — first run on real hardware

Everything above was measured in a shared 16-core dev container. This is the first sweep on
target-class hardware: an i7-8750H laptop, `sample.jpeg`, 20 iters after 3 warmup, mean / p95 ms.
It is also the first Python run to cover the static-shape exports — until now those had only ever
been measured through the C++ harness, and the fp32 dynamic model could not be measured at all
(the exporter was destroying it every run; see the Model export section).

| model | variant | input | 1 thread | 2 threads | 4 threads |
|---|---|---|---|---|---|
| seg | fp32 | 384 | 41.19 / 41.45 | **24.14 / 24.81 — MEETS** | **15.99 / 19.59 — MEETS** |
| seg | int8 | 384 | 231.57 / 247.80 | 131.70 / 132.87 | 81.31 / 82.31 |
| seg | int4 | 384 | 45.05 / 45.40 | **26.48 / 27.07 — MEETS** | **16.88 / 20.28 — MEETS** |
| seg | fp32-384 | 384 | 51.26 / 59.01 | **27.90 / 29.42 — MEETS** | **17.00 / 17.34 — MEETS** |
| seg | fp32-480 | 480 | 76.76 / 77.81 | 44.28 / 51.40 | **28.35 / 34.88 — MEETS** |
| depth | fp32 | 384 | 149.22 / 153.77 | 77.28 / 80.34 | 44.97 / 50.39 |
| depth | int8 | 384 | 702.69 / 746.10 | 363.38 / 372.96 | 212.24 / 220.06 |
| depth | int4 | 384 | 148.93 / 149.37 | 78.30 / 79.05 | 43.19 / 48.88 |
| depth | fp32-384 | 384 | 160.84 / 166.95 | 84.31 / 84.46 | 45.63 / 46.53 |
| depth | fp32-480 | 480 | 246.53 / 253.88 | 129.15 / 137.53 | 70.43 / 71.41 |

- **seg is comfortably deployable on this hardware, not marginal.** 15.99ms at 4 threads is ~2x
  headroom under the 33ms bar, where the dev-container run had it scraping through at 30.5ms. It
  also clears the target at *2* threads (24.14ms), which the container never managed. Even 480
  clears it at 4 threads (28.35ms). The earlier "just barely meets" verdict was a property of the
  shared container, not of the model.
- **depth still misses 40Hz, by ~1.7x** (43.19ms best, int4 @ 4 threads). This is the closest it has
  ever come — the container was 3x over at the same nominal config — but the gap is not a tuning
  gap. Threads and quantization are exhausted; nothing left short of a smaller input or a different
  backbone. The replacement question from the 2026-08-06 section stays open, now better quantified.
- **int8 is not slow, it is broken as a performance choice**: 5-6x *slower* than fp32 (seg 81-232ms,
  depth 212-703ms). Same direction as every prior run, and the same story as the C++ load failures
  in 04fd474. Nothing here changes the "don't ship int8" call; this hardware has no VNNI either.
- **int4 does nothing at all on these models — new mechanism, not just a null result.** Latency is
  identical to fp32 within noise (depth 148.93 vs 149.22 at 1 thread), and the emitted file is 19
  bytes *larger* than the `-prep` graph it was built from. `MatMulNBitsQuantizer` found no `MatMul`
  nodes to quantize: these graphs are Conv-dominated. Earlier runs recorded int4 ≈ fp32 and guessed
  at compute-bound behaviour; the file size says the quantizer simply never fired. The int4 export
  step can be dropped.
- **Declaring a static input shape is free.** fp32-384 tracks the dynamic model closely (17.00 vs
  15.99ms at 4 threads); the small 1-thread gap (51.26 vs 41.19) does not survive threading. Static
  exports exist to stop the letterbox falling back to 640 (2026-08-06 section), and they cost
  nothing to keep.
- 480 costs ~1.7x over 384, slightly worse than the 1.56x pixel ratio.

Not comparable to the C++ numbers above: this is raw `session.run()`, no letterbox, NMS, or mask
resize. The 2026-08-06 finding that C++ end-to-end runs ~2x raw inference still applies, so read
seg's 16ms here as roughly 30-35ms of real pipeline — near the bar, not twice under it. A C++ rerun
on this hardware is the number that actually gates the plan and has not been taken yet.

Reproduce with `--models-dir` pointed at wherever the artifacts currently are (see "Where the
models live" above).

## Roadmap

### OpenCV-optional build (`VISION_USE_OPENCV`)

Some consumers already carry OpenCV and want `cv::Mat` in and out; others want the perception
library without dragging OpenCV into their tree at all. Make that a CMake option — `ON` by default
so nothing changes for current consumers, `OFF` producing a build that neither includes nor links
OpenCV.

What is already in our favour: **the output boundary is clean.** `PerceptionSnapshot` and
`TargetDetection` (`perception_types.hpp`) are plain `util2` scalars and a fixed `char[32]` label,
with no OpenCV in sight. A caller that only consumes `fuse()`'s result already touches no `cv::`
type.

What leaks OpenCV today, all of it in the engine layer:

| header | leak |
|---|---|
| `yolo_seg_engine.hpp` | `SegDetection{cv::Rect box; cv::Mat mask;}`, `segment(const cv::Mat&)` |
| `yolo_depth_engine.hpp` | `cv::Mat estimate(const cv::Mat&)` |
| `perception_fusion.hpp` | `fuse(..., const cv::Mat& frame, ...)` |

**The hard part is not our headers.** Vendored YOLOs-CPP is OpenCV-based throughout — its
`segmentation.hpp` includes `<opencv2/opencv.hpp>` and uses `cv::` ~44 times for letterbox, NMS,
mask crop/resize and drawing — so gating our own API does not remove the link dependency. The `OFF`
path needs one of:

1. **Keep YOLOs-CPP, replace its internals.** Hand-rolled letterbox, NMS and mask resize over raw
   buffers, patched in the same way `cmake/FetchYOLOsCPP.cmake` already patches `numThreads`. Grows
   the patch surface against an upstream we don't control.
2. **Drop YOLOs-CPP on the `OFF` path** and drive ONNX Runtime directly. More work up front, but we
   already patch the vendored code and already know the pre/post-processing we need — and the
   2026-08-06 finding that post-processing costs about as much as inference makes owning that code
   worth something on its own.

(2) is the more likely target. Either way the `OFF` API needs a non-OpenCV frame type — roughly
`vision::ImageView{ const u8* data; u32 width, height, stride; PixelFormat fmt; }` in, caller-owned
`u8` mask spans out — with the `ON` path kept as thin adapters over the same core so the two do not
fork into separate implementations.

Also note `perception_test.cpp` uses `cv::imread`; an `OFF` build needs a minimal loader (stb_image
or similar) or must exclude the test.

### Other open items

- **depth backbone decision** — 1.7x over its 40Hz target at best measured config; see "Where this
  leaves depth vs seg".
- **int8 is a dead end on this hardware** — slower than fp32 everywhere in Python, fails to load
  outright in C++. Either re-quantize static/QDQ or drop the variant from the exporter.
- **int4 can be dropped** — the quantizer never fires on these Conv-dominated graphs (2026-08-09).
- **`perception_test` saves no output** — latency only, no mask/depth image dumped for eyeballing;
  see "Gap, not yet fixed" above.
- **`perception_test`'s `argv[2]` default is `dog.jpg`**, but the repo ships `dog.png`.
- **`opencv-python` is missing from `scripts/requirements.txt`** — the scripts import `cv2` and get
  it only transitively via `ultralytics`.
- **Default models directory is stale** — everything defaults to `/root/models/vision`, which is
  currently empty; see "Where the models live".

## Provenance

Forked from [nurmilkov/BUILD_YOLO](https://github.com/nurmilkov/BUILD_YOLO) (`yolodepth-update`
branch — validated YOLO26 seg+depth via YOLOs-CPP/ONNX). `feature-vision-api` roots that history via
an `--allow-unrelated-histories -s ours` merge, keeping this scaffold's own tree while preserving the
real upstream history as an ancestor.
