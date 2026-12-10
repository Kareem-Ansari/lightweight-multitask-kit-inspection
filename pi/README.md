# Raspberry Pi programs

Programs that run on the Raspberry Pi 5 (CPU only, LiteRT with XNNPACK, four threads).

On the device all of these files sit in one folder, `~/inspect/`, together with the `.tflite`
models and the folders of captured frames. The programs find each other and their input files
by relative path, so run them from that folder. The result files they write are collected in
`../results/` in this repository.

## Inspection

| File | Purpose |
|---|---|
| `pi_inspect_mt.py` | Multi-task inspection: one model, presence for 26 slots and orientation for the six Group-1 slots |
| `pi_inspect.py` | The earlier two-model inspection (one presence model, one orientation model) |
| `pi_config.json` | Pipeline constants and the 26 slot rectangles, exported by `notebooks/01_main_pipeline.ipynb` |
| `live.py` | Live preview and inspection in resizable windows |
| `view.py` | Live view of the camera and the rectified tray with slot boxes; no model |
| `align_check.py` | Checks camera framing and slot-box alignment without a display |
| `inspect_api.py` | Lists what `pi_inspect_mt.py` exposes, so the test runner binds to the right names |

## Latency measurement

| File | Purpose |
|---|---|
| `bench.py` | Times one model on a batch of 26 slot images |
| `bench_frame.py` | Times a model on a saved frame, with no camera |
| `bench_rr.py` | Interleaved, round-robin timing of all models, which removes the effect of thermal drift |

## Acceptance testing

| File | Purpose |
|---|---|
| `generate_uat_cases.py` | Generates the frozen, seeded list of staged cases; no person chooses which slot is tested |
| `uat_cases.csv` | Case list for runs 1 and 2 (SHA-256 prefix `12daa0200cc7eb2b`) |
| `uat_cases_run3.csv` | Case list for run 3 (SHA-256 prefix `9ea94972c326f2aa`) |
| `uat_runner.py` | Walks the case list, runs all four models on every staged kit, and logs one row per inspection |
| `analyse_uat.py` | Scores the recorded results against the acceptance criteria |
| `compare_runs.py` | Puts the three runs side by side |
| `replay.py` | Replays the saved frames through any model, so models are compared on identical pixels |
| `replay_ctrl.py` | The same replay restricted to the control frames |
| `fig27.py` | Draws the annotated inspection output used for a thesis figure |

## Model names on the device

| Name in these programs | Model file | Parameters | Name in the thesis |
|---|---|---|---|
| `CFG-1` | `kit_mt_dyn.tflite` | 115,684 | Baseline |
| `CFG-2` | `best_dyn.tflite` | 57,350 | Hyper-Sep |
| `CFG-3` | `bayesian_28k_dyn.tflite` | 28,815 | Bayes-Std |
| `CFG-4` | `small_dyn.tflite` | 15,515 | Search-Min |

The captured frames (`frames/`, `frames_run2/`, `frames_run3/`) are photographs of the kits and
are not part of this repository. Neither are the model files.
