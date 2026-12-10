# Result files

Tables and logs written by the notebooks and by the Raspberry Pi programs. No images: where a
file names a frame (`frames/C001_CFG-1_a1.png`), the frame itself is not in this repository.

In these files the four models carry their working names. `CFG-1` or `kit_mt` is the Baseline,
`CFG-2` or `best` is Hyper-Sep, `CFG-3` or `bayesian_28k` is Bayes-Std, and `CFG-4` or `small`
is Search-Min.

## `acceptance/` — physical acceptance testing on the Raspberry Pi

| File | Content |
|---|---|
| `uat_results.csv`, `uat_results_run2.csv`, `uat_results_run3.csv` | One row per inspection: staged faults, the model's reported state for every slot, verdict, margins and stage times |
| `uat_report.txt`, `uat_report_run2.txt`, `uat_report_run3.txt` | Each run scored against the acceptance criteria, written by `pi/analyse_uat.py` |
| `uat_comparison.txt` | The three runs side by side, written by `pi/compare_runs.py` |
| `run3_console.txt` | Console output of the test runner during run 3 |

The case lists these runs executed are `pi/uat_cases.csv` and `pi/uat_cases_run3.csv`.

## `replay/` — saved frames replayed through each model

| File | Content |
|---|---|
| `replay_kit_mt_dyn.csv`, `replay_best_dyn.csv`, `replay_bayesian_28k_dyn.csv`, `replay_small_dyn.csv` | All 520 staged-case frames replayed through each of the four dynamic-range models |
| `replay_f32.csv` | The frames originally captured for the Baseline, replayed through its float32 model |
| `replay_ctrl_*.csv` | The 16 control frames replayed through each of the four models |

## `latency/`

| File | Content |
|---|---|
| `bench_rr.json` | Round-robin latency measurement of all models on one saved frame, with CPU temperatures, written by `pi/bench_rr.py` |

## `search/` — hyperparameter search

| File | Content |
|---|---|
| `kt_redo_trials.csv` | Replication of the three search strategies with independent seeds (11, 23, 37): one row per trial |
| `kt_thresh_trials.csv` | Random search against Bayesian optimization at 30 trials each, for the initialization-threshold experiment |

## `pi_logs/` — inspection logs from development

One row per live inspection on the device: verdict, reported faults and stage times.

## `earlier_experiments/es_width_search/`

An earlier experiment, not part of the thesis results: a (1+1) evolution strategy over the layer
widths of the single-task presence network, with its evaluations, history, Pareto frontier and
a comparison against VGG16 and the hand-designed network.
