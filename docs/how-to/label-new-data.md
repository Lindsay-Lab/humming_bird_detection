# Label new data for evaluation

The pipeline's accuracy on a new camera, site or season is known only after a
person has checked its output on photos the models never saw. This guide turns
a finished run into draft labels, which you correct in Roboflow. The corrected
labels then measure how many hummingbird visits the pipeline finds and how many
of its hummingbird visits are real (`scripts/evaluate_visits.py score`).

## 1. Export draft labels

```bash
python scripts/export_prelabels.py \
    --run output/my_run \
    --images path/to/the/photos/of/that/run \
    --out data/interim/prelabels_my_run \
    --select birds --blank-sample 200 \
    --exclude-like data/raw/roboflow_v4
```

- `--select birds` exports every photo with a bird box; `all` exports every
  photo, `hummingbird` only photos with a hummingbird box.
- `--blank-sample 200` adds 200 random photos without a bird box. Check them
  too: a bird there is a bird the pipeline missed.
- `--exclude-like` drops any photo that is (almost) identical to a training
  frame, so the labels measure new data. `manifest.csv` lists what was dropped.

Boxes the classifier called `no_bird` are not exported.

## 2. Correct the boxes in Roboflow

Upload the output folder to a new Roboflow project (YOLO format; classes
`hummingbird` and `other_bird`). For every photo:

1. delete boxes that are not birds;
2. fix the class of each remaining box;
3. draw a box around every bird without one;
4. leave a photo without boxes when it shows no bird.

Label what you can see. A blurred shape you cannot identify as a bird is not a
bird box. **Box partial birds too**: a hummingbird wing at the edge of the
frame or a bird half hidden behind the feeder gets a box around its visible
part, with its class. The classifier learns partial birds only from such
boxes. Export the project as YOLOv11.

## 3. Score the run

```bash
python scripts/evaluate_visits.py score \
    --run output/my_run \
    --labels path/to/roboflow_export \
    --out reports/visit_eval_my_run
```

The score lists visit recall and precision with 95 % intervals, per camera and
for day and night photos, over a range of thresholds. To claim an error rate
below 1 % at 95 % confidence, the labels need at least 300 hummingbird visits
with no miss.
