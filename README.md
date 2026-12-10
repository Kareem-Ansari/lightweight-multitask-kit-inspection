# Lightweight Multi-Task Models for Edge AI Kit Inspection

Code for the master's thesis

> **Hyperparameter and Compression Optimization to Find Lightweight Multi-Task Models with a
> Classical Computer Vision Front End for Edge AI Defect Detection in Industrial Kit Assemblies**
> Abdul Kareem Ansari, MS Computer Science, Lawrence Technological University, 2026.
> Advisor: Dr. Chan-Jin Chung.

## What the system does

One photograph of a 26-slot industrial kit goes in. Twenty-six per-slot verdicts come out:
whether each part is present and, for six of the slots, whether it is correctly oriented.

1. **Classical computer vision front end (OpenCV, no learned parameters).** The tray is found
   by HSV color segmentation, rectified to a 448 x 448 canonical view, and cut into 26 slot
   crops at fixed rectangles. Each crop is letterboxed to 160 x 160.
2. **One multi-task CNN.** A shared convolutional trunk with two heads: presence for all 26
   slots, orientation for the six slots where orientation matters. The orientation loss is
   masked for the slots that carry no orientation label.
3. **Edge deployment.** The model is converted to LiteRT and runs on a Raspberry Pi 5 CPU
   with four threads and no accelerator.

## Main results

| | Baseline | Hyper-Sep | **Bayes-Std (selected)** | Search-Min |
|---|---|---|---|---|
| Parameters | 115,684 | 57,350 | **28,815** | 15,515 |
| File size, dynamic-range quantized | 130.1 KB | 87.6 KB | **48.1 KB** | 33.2 KB |
| Time per kit on Raspberry Pi 5 | 168 ms | 263 ms | **91 ms** | 91 ms |
| Held-out accuracy, presence / orientation | 100% / 100% | 100% / 100% | **100% / 100%** | 100% / 100% |
| Kits judged wrongly, 120 staged kits (live / replay) | 4 / 6 | 1 / 2 | **0 / 0** | 1 / 2 |

All four models score 100% on the held-out photographs. Only Bayes-Std made no error on the
120 physically staged kits.

## Repository layout

```
notebooks/
  01_main_pipeline.ipynb                 Vision front end, data collection, slot cache and split,
                                         multi-task training, hyperparameter search (Hyperband,
                                         random search, Bayesian optimization), post-training
                                         quantization, export for the Raspberry Pi, analysis
  02_multitask_baseline.ipynb            Training of the hand-designed multi-task Baseline
  03_training_time_compression.ipynb     Pruning, clustering, quantization-aware training and
                                         their collaborative combinations (thesis Section 2.7)
  04_heldout_threshold_band.ipynb        Decision-threshold band of each deployed model on the
                                         held-out slot images (thesis Section 2.9.7)
  05_thesis_figures_charts.ipynb         Charts of the thesis, drawn from the result files
  06_thesis_figures_from_frames.ipynb    Figures that are built from captured frames
  earlier_versions/
    v2_top_row_pretrained_vgg16.ipynb    Second version: six top-row slots, pretrained VGG16
                                         (pipeline, training, evaluation, live demo)
    v3_orientation_single_task.ipynb     Third version: single-task orientation network
data/                                    Collection plans and label files of the two photograph
                                         collections (no photographs)
pi/                                      Programs that run on the Raspberry Pi: inspection,
                                         latency measurement, the acceptance-test case
                                         generator, the test runner and the replay program
results/
  acceptance/                            Results and reports of the three acceptance runs
  replay/                                Saved frames replayed through each model
  latency/                               Round-robin latency measurement
  search/                                Search trials: replication seeds and threshold experiment
  pi_logs/                               Inspection logs from development
  earlier_experiments/                   An earlier evolution-strategy width search
```

`data/README.md`, `pi/README.md` and `results/README.md` describe every file in those folders.

The first cell of `01_main_pipeline.ipynb` maps each part of the notebook to the thesis section
it supports and lists the working names the code uses for the four models.

## Running the code

- The notebooks were written for Google Colab with a GPU runtime. Paths point to a Google Drive
  folder (`MyDrive/PartsData_v2/`) that holds the photographs, the cached slot arrays and the
  trained models.
- Training environment: TensorFlow 2.21.0 with Keras 3.13.2 and Keras Tuner 1.4.8. The
  training-time compression notebook uses `tf-keras` with the TensorFlow Model Optimization
  Toolkit. See `requirements.txt`.
- On the Raspberry Pi: LiteRT (`ai-edge-litert` 2.2.0) and OpenCV 4.10.
- Random seed 42 throughout. The data are split by photograph, 70 / 15 / 15, stratified by the
  number of faults in the photograph.

Cell outputs that showed photographs have been removed from every notebook. The main notebook
keeps its text outputs (training logs, tables, accuracy figures); the other notebooks are stored
without outputs.

## What is not in this repository

- **The photographs of the kits.** The kits were supplied by an industry
  partner for the purposes of the thesis only, under a non-disclosure agreement. This covers the
  raw photographs, the cached slot arrays (`.npy`, `.npz`) and the frames captured during
  acceptance testing. The label files that describe the photographs are in `data/`.
- **The thesis document**, because it contains photographs of the kits.
- **The trained model files.**

The code, the trained models, the slot dataset, the case generator and the replay program are
available from the author on request. Use of the kit photographs, or of any information about
the kits, must be requested from the company that supplied them.

## Citation

A. K. Ansari, "Hyperparameter and Compression Optimization to Find Lightweight Multi-Task Models
with a Classical Computer Vision Front End for Edge AI Defect Detection in Industrial Kit
Assemblies," M.S. thesis, Lawrence Technological University, Southfield, MI, USA, 2026.
