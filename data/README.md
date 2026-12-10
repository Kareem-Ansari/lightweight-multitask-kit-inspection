# Label files

The collection plans and the labels of the two photograph collections. The photographs
themselves are not in this repository; these files name them and record what each one shows.

Slots are numbered `p1` to `p26`. The six slots `p1` to `p6` are the top row (Group 1), the
only slots where orientation matters.

## Full-kit collection, 884 photographs: `batch_plan.csv` and `labels_full.csv`

Read by `notebooks/01_main_pipeline.ipynb` from `PartsData_v2/` on Drive.

**`batch_plan.csv`**: one row per batch, 78 batches.

| Column | Meaning |
|---|---|
| `batch_id`, `folder` | Batch number and the folder its photographs were saved in |
| `kind` | Type of configuration: all present, one slot empty, part of a group empty, a whole group empty, or mixed |
| `missing` | Slots left empty in this batch, separated by `\|` |
| `n_missing` | Number of empty slots |
| `n_photos` | Photographs taken of the configuration (10 or 12) |
| `lighting` | Lighting condition: `home_bright`, `dim` or `lab_normal` |
| `done` | 1 when the batch was collected |

**`labels_full.csv`**: one row per photograph, 884 rows.

| Column | Meaning |
|---|---|
| `filename` | Photograph file name (capture timestamp) |
| `folder`, `batch_id`, `lighting` | Copied from the batch plan |
| `count_missing` | Number of empty slots in the photograph |
| `p1` ... `p26` | 1 = part present, 0 = slot empty |

These rows give 22,984 slot images: 19,220 present and 3,764 empty. No part was photographed
upside down in this collection.

## Top-row (Group 1) collection, 310 photographs: `plan.csv` and `labels.csv`

Read by `notebooks/earlier_versions/v3_orientation_single_task.ipynb` from
`PartsData_v2/orientation/` on Drive, and merged with the full-kit collection in
`notebooks/02_multitask_baseline.ipynb`.

**`plan.csv`**: one row per batch, 31 batches of 10 photographs.

| Column | Meaning |
|---|---|
| `batch_id`, `folder` | Batch number and folder |
| `kind` | Type of configuration: all correct, one to three parts flipped, all flipped, two missing, or mixed |
| `flipped` | Slots holding a part upside down, separated by `\|` |
| `missing` | Slots left empty, separated by `\|` |
| `n_photos`, `lighting`, `done` | As in the full-kit plan |

**`labels.csv`**: one row per photograph, 310 rows.

| Column | Meaning |
|---|---|
| `filename`, `folder`, `batch_id`, `lighting` | As above |
| `p1` ... `p6` | 0 = EMPTY, 1 = CORRECT, 2 = UPSIDE_DOWN |

These rows give 1,860 slot images: 1,220 CORRECT, 460 UPSIDE_DOWN and 180 EMPTY.

## Totals over both collections

| | Count |
|---|---|
| Photographs | 1,194 |
| Slot images | 24,844 |
| Presence labels | 20,900 present, 3,944 empty |
| Orientation labels | 7,164: 5,660 CORRECT, 1,044 EMPTY, 460 UPSIDE_DOWN |

In the full-kit collection the orientation label of a Group 1 slot follows from its presence
label: a present part is CORRECT and an empty slot is EMPTY.
