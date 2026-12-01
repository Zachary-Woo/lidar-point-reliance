# When does a LiDAR detector stop relying on the object?

A stratified study of evidence dependence in 3D detection confidence.

Public KITTI checkpoints are held fixed. The measurement is how much a detector's confidence depends on the LiDAR points inside a predicted box versus the surrounding scan, and whether that dependence is stronger when the object's own evidence is weak (far, sparse, or small). Nothing is trained. The detector weights are not edited.

This is a semester research project (CAP 6908 Directed Independent Study, Fall 2026). The study is complete. The final report, in CVPR format, is [here](DIS%20Notes%20and%20Outputs/final-paper/5103450-Zachary-Wood-DIS-Final-Report.pdf).

## Contents

- [Findings](#findings)
- [The measurement](#the-measurement)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Reproducing the numbers](#reproducing-the-numbers)
- [Scripts and what they produce](#scripts-and-what-they-produce)
- [Acknowledgements](#acknowledgements)

## Findings

- **The score depends on the object's own points.** Deleting the points inside a predicted car box lowers its confidence in every range, point-count, and size bin. Deleting the same fraction from an empty same-sized patch, or from the scene around the box, leaves the score near 1.
- **That dependence is strongest where the object's evidence is already weak.** Far cars and cars with few interior points lose their score sooner as points are removed and keep the least once the box is empty. Box size does not order the effect. Both PointPillars and PV-RCNN show the same range and point-count ordering.
- **Leftover confidence is not concentrated on weak objects.** When the box is emptied, some confidence remains, as OccAM's Laser reported. That leftover is largest on near, dense cars, not on far or sparse ones. Pedestrians and cyclists keep almost none.
- **The ordering is robust to the protocol.** On PointPillars cars it holds under random, farthest-point, and voxel-wise removal, under three eligibility floors and three overlap bars, and under nearest-center association. The settings change how much confidence is retained, not which cars retain less.
- **The cars that stay confident with an empty box have more returns around them.** In every range bin they have more points in a 1 m strip just outside the box than the cars that lose their box. No edit tests whether those points supply the score, so this is descriptive.

## The measurement

Each eligible detection (score at least 0.7, at least one LiDAR point inside the box) is edited on its own, one box per forward pass. The detector is run again on the edited cloud and the new prediction is matched back to the original box.

| Edit | What is deleted | What it tests |
| --- | --- | --- |
| Interior | A fraction of the points inside the predicted box | Does the score need the object's own points? |
| Placebo | The same fraction inside a same-sized box in empty space | Does deleting any same-sized patch move the score? |
| Context | The same fraction of the points outside the box | Does the score need the surrounding scene? |

Fractions are 0, 0.25, 0.5, 0.75, and 1.

**Retained confidence** is the new score divided by the original score when a returned box still overlaps the original at 3D IoU 0.5, and 0 when none does. A miss stays in the mean. Results are broken out by three properties recorded for every box:

- sensor range: 0–20 m, 20–40 m, 40 m and farther
- interior point count: 0–19, 20–99, 100 and above
- box volume: under 8 m³, 8–12 m³, 12 m³ and larger

## Results

All numbers are on the KITTI val split (3,769 frames) and come from the summary files in [`results/`](results/).

### Checkpoints reproduce the published AP

| Detector | Checkpoint | Car moderate 3D AP@R11 | Published |
| --- | --- | --- | --- |
| PointPillars (one-stage) | `pointpillar_7728.pth` | 77.2898 | 77.28 |
| PV-RCNN (two-stage) | `pv_rcnn_8369.pth` | 83.6974 | 83.61 |

Compare the R11 numbers only. AP@R40 is a different number and does not match the published column.

### Emptying the box costs more for far and sparse cars

![Mean retained confidence against removal fraction for PointPillars cars, one panel per range bin, for the interior, placebo, and context edits](results/retention/images/retention_by_range.png)

PointPillars, Car, 11,125 eligible boxes. Interior removal lowers retained confidence in every range bin, and the drop arrives sooner for farther cars. The placebo and context edits stay near 1.

Mean retained confidence after all interior points are removed (fraction 1):

| Bin | PointPillars *n* | PointPillars | PV-RCNN *n* | PV-RCNN |
| --- | ---: | ---: | ---: | ---: |
| 0–20 m | 4,864 | 0.193 | 5,496 | 0.228 |
| 20–40 m | 4,868 | 0.149 | 7,110 | 0.103 |
| 40 m and farther | 1,393 | 0.074 | 3,669 | 0.038 |
| 0–19 points | 370 | 0.086 | 2,371 | 0.021 |
| 20–99 points | 3,419 | 0.098 | 5,668 | 0.054 |
| 100 points and above | 7,336 | 0.190 | 8,236 | 0.215 |
| Under 8 m³ | 1,299 | 0.177 | 1,360 | 0.149 |
| 8–12 m³ | 9,082 | 0.154 | 13,460 | 0.127 |
| 12 m³ and larger | 744 | 0.178 | 1,455 | 0.151 |

- Both detectors keep less confidence at longer range and on boxes with fewer interior points.
- Box volume does not order the effect for either detector.
- Each detector has its own eligible set, so the two columns are not paired box by box.

### Neither control reproduces the drop

At fraction 1, PointPillars placebo retention is between 0.999 and 1.000 in every bin, and context retention is between 1.014 and 1.059. The placebo region holds far fewer points than the car it is compared with, so it rules out deletion of an arbitrary same-sized patch. It does not rule out a deletion matched on point count.

### Pedestrian and Cyclist

PointPillars, 672 eligible pedestrians and 394 eligible cyclists. Mean retained confidence under interior removal:

| Bin | Pedestrian 0.75 | Pedestrian 1.00 | Cyclist 0.75 | Cyclist 1.00 |
| --- | ---: | ---: | ---: | ---: |
| 0–20 m | 0.740 | 0.010 | 0.497 | 0.006 |
| 20–40 m | 0.413 | 0.007 | 0.396 | 0.002 |
| 40 m and farther | – | – | 0.252 | 0.000 |

- The range ordering appears at partial removal.
- Once the box is empty almost no confidence is left, unlike Car.
- No eligible pedestrian lies beyond 40 m, and only 15 eligible cyclists do.

### Ablations

PointPillars, Car. Each row changes one setting of the reference protocol. Mean retained confidence at fraction 0.75:

| Setting | 0–20 m | 20–40 m | 40 m+ | 0–19 pts | 20–99 pts | 100+ pts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 0.929 | 0.770 | 0.618 | 0.519 | 0.667 | 0.908 |
| Farthest-point removal | 0.953 | 0.811 | 0.700 | 0.625 | 0.724 | 0.933 |
| Voxel-wise removal | 0.798 | 0.694 | 0.583 | 0.518 | 0.601 | 0.794 |
| Eligibility floor 0.5 | 0.917 | 0.709 | 0.525 | 0.409 | 0.606 | 0.900 |
| Eligibility floor 0.9 | 0.952 | 0.861 | 0.769 | 0.657 | 0.793 | 0.931 |
| Overlap bar 0.3 | 0.930 | 0.773 | 0.653 | 0.576 | 0.679 | 0.908 |
| Overlap bar 0.7 | 0.922 | 0.703 | 0.442 | 0.336 | 0.545 | 0.891 |
| Nearest-center association | 0.930 | 0.783 | 0.676 | 0.592 | 0.698 | 0.909 |

The settings change how much confidence is retained. They do not change which cars retain less: far below near and sparse below dense in every row. The two floor rows use different eligible sets (14,154 boxes at floor 0.5 and 5,883 at floor 0.9).

### Cars that keep their score with an empty box

PointPillars, Car. After all interior points are removed, 1,214 of the 11,125 eligible cars still return a box at IoU 0.5 with a score of at least 0.5. Each car is grouped by what that edit returns:

| Group | *n* | Overlaps a labeled car (IoU ≥ 0.7) | Median interior points | Median points in a 1 m strip around the box |
| --- | ---: | ---: | ---: | ---: |
| Box returned, score ≥ 0.5 | 1,214 | 0.853 | 341 | 84 |
| Box returned, score < 0.5 | 2,940 | 0.862 | 275.5 | 59 |
| No box returned | 6,971 | 0.811 | 139 | 23 |

- In every range bin the cars that keep their score have the most points in the strip just outside the box, and the cars that return no box have the fewest.
- The labeled share does not follow that order. The pooled row puts the first group ahead (0.853 against 0.811), but within 20 m and beyond 40 m the cars that return no box are labeled more often. Only the 20–40 m bin matches the pooled order.
- These counts are descriptive. No edit tests whether the strip supplies the score.
- A seeded gallery of 24 example cars is in [`results/gallery/images`](results/gallery/images). The entries were drawn by a fixed rule before any image was made.

### Limits

- One dataset (KITTI). Car on two checkpoints; Pedestrian and Cyclist on PointPillars only.
- The two checkpoints differ in training and operating point as well as architecture, so the Car comparison is not an isolated architecture effect.
- The placebo is not matched on point count.
- Ablations were run one at a time, on PointPillars cars only.
- The numbers are point estimates without intervals. The pedestrian range ordering rests on two bins, and the far and sparse cyclist bins hold 15 and 3 boxes.

## Repository layout

```text
README.md                    this file
SETUP.md                     full setup walkthrough for a new machine
OpenPCDet/                   OpenPCDet with one local fix and the measurement scripts
  tools/*.py                 the measurement scripts (see the table below)
  tools/point_reliance/      shared library the scripts import (seeds, edits, tables, I/O)
  pcdet/.../rotate_iou.py    CPU replacement for the Numba CUDA IoU used by KITTI eval
results/
  <stage>/                   summaries, tables, and figures for each stage (results of record)
```

Not in git: the KITTI data (`data/`), the checkpoints (`OpenPCDet/checkpoints/`), the large per-forward working files (`OpenPCDet/output/<stage>/`), and the single-entry gallery images (`results/gallery/images/entries/`).

## Reproducing the numbers

The full walkthrough is in [SETUP.md](SETUP.md). In short:

1. Use Ubuntu 22.04 with an NVIDIA GPU. On Windows that means WSL.
2. Download four KITTI object archives and the two public checkpoints.
3. Build the `pcdet` conda environment: Python 3.9, torch 2.1.2+cu121, spconv-cu121.
4. Build the KITTI info files and run `test.py` once per checkpoint. Check the AP against the table above before going further.
5. Run the measurement scripts in order from `OpenPCDet/tools`.

```bash
conda activate pcdet
cd "$HOME/lidar-point-reliance/OpenPCDet/tools"
python detection_table.py
python baseline.py
python harness_check.py
python pilot.py
python retention.py
python cross_detector.py --copy-dir ../../results/cross_detector
python per_class.py
python -m point_reliance.strategies
python ablations.py --part draw
python ablations.py --part probe
python ablations.py --part strategy
python ablations.py --part floor
python ablations.py --part association
python ablations.py --part report
python gallery.py --part select
python gallery.py --part describe
python gallery.py --part forward
python gallery.py --part render
python gallery.py --part report
python verify_outputs.py
```

Things to know before running:

- Every script reads saved predictions and edits clouds in memory. No script overwrites a Velodyne file or `result.pkl`.
- The long scripts (`retention.py`, `cross_detector.py`, `per_class.py`, `ablations.py`) run from tens of thousands to a few hundred thousand forward passes each. They append one row per finished cell and resume from the finished rows when rerun.
- `retention.py`, `cross_detector.py`, `per_class.py`, and the forward parts of `ablations.py` exit with code 75 when they pause for a chunked restart. Rerun the same command.
- `cross_detector.py` only refreshes `results/cross_detector` when `--copy-dir` is given, as above.
- `verify_outputs.py` and `make_figures.py` need no GPU, torch, or KITTI data. `verify_outputs.py` rebuilds every committed table that can be derived from other committed files and checks it against the copy in `results/`. `make_figures.py` redraws the committed figures that no run script draws (needs matplotlib); the detection-table raw-distributions figure also needs the full per-detection table in `OpenPCDet/output/detection_table/` and is skipped where that file is absent. It writes to `OpenPCDet/output/make_figures_scratch` unless given `--overwrite-committed`.
- The draw seed is 6908.
- The summary files in `results/` are the results of record. Read them there; do not launch a long run to inspect a number.

## Scripts and what they produce

| Script | Syllabus week | What it does | Results folder |
| --- | --- | --- | --- |
| `detection_table.py` | 3 | One row per predicted Car box: range, interior point count, box size, best IoU to ground truth | `results/detection_table` |
| `baseline.py` | 4 | AP, confidence, and calibration error by range, point count, and volume; reliability diagrams | `results/baseline` |
| `harness_check.py` | 5 | Correctness check of the edit, the forward pass, and the association on a five-target smoke set | `results/harness_check` |
| `pilot.py` | 6 | 200-detection pilot that fixed the metric definitions | `results/pilot` |
| `retention.py` | 7 | Primary run: every eligible PointPillars Car under the interior, placebo, and context edits | `results/retention` |
| `cross_detector.py` | 9 | Same protocol on PV-RCNN, and the comparison with PointPillars | `results/cross_detector` |
| `per_class.py` | 11 | Same protocol on PointPillars Pedestrian and Cyclist | `results/per_class` |
| `ablations.py` | 12 | Ablations: removal strategy, confidence thresholds, association rule | `results/ablations` |
| `gallery.py` | 13 | Qualitative gallery: seeded draw of example cars, point counts around each box, figures | `results/gallery` |
| `verify_outputs.py` | 14 | CPU-only reproducibility check of the committed tables against the committed inputs | – |
| `make_figures.py` | 14 | Redraws the committed detection-table, baseline, pilot, and retention figures that no run script draws, from committed CSVs | – |
| `point_reliance/strategies.py` | 12 | Removal strategies, association rules, and table math, with a self-test (`python -m point_reliance.strategies`, numpy only) | – |
| `point_reliance/gallery_rules.py` | 13 | Gallery selection rule, box geometry, and camera projection, with a self-test (numpy only) | – |

From `retention` on, each results folder has a summary file (`summary.txt`, `pvrcnn_summary.txt`, or `<class>_summary.txt`) with the headline numbers and a table CSV with every stratum. The locked settings are in that folder's definitions or sidecar file.

## Acknowledgements

- Detection code and pretrained checkpoints: [OpenPCDet](https://github.com/open-mmlab/OpenPCDet), Apache 2.0. Its license is at [`OpenPCDet/LICENSE`](OpenPCDet/LICENSE).
- Data: the [KITTI 3D object detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). KITTI is not redistributed here.
- The measurement is written against the occlusion result in OccAM's Laser (Schinagl et al., CVPR 2022).
