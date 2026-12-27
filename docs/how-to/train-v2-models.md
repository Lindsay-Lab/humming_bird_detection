# Train and evaluate the v2 models (cluster)

Release v2 replaces the two-class classifier (hummingbird vs bananaquit) with
three classes: `hummingbird`, `other_bird` and `no_bird`. The v1 classifier
called 94 % of random background patches a hummingbird, because it had never
seen a crop without a bird. These steps build the data, train, and measure
visit-level accuracy on the Roboflow validation split. Run them from the
repository root on the cluster, in this order.

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Crops | `sbatch scripts/prepare_classifier_data.slurm` | ~4 h, 1 GPU | `data/processed/classifier_v2/` |
| 2. Classifier, 3 seeds | `sbatch scripts/train_classifier_v2.slurm` | ~10 min each, 1 GPU | `models/hummingbird_classifier_v2_s*_*.pt` |
| 3. Probe benchmark | `sbatch scripts/train_probe.slurm` | ~4 h each, 1 GPU | `models/probes/*/metrics.json` |
| 4. Visit evaluation | see below | ~12 h, 1 GPU | `reports/visit_eval_<tag>/` |

Step 3 can run in parallel with step 2. Both need step 1.

The scripts take the released v1 weights (`hbd_*_v1_*.pt`) when present, and
otherwise the training-run files with the same weights:
`models/YOLO/bird_detector_yolo11m_s<seed>_<stamp>.pt` and
`models/hummingbird_classifier_20260702_155236.pt`
(`scripts/slurm_models.sh`). Each job prints the files it uses.

**After step 1**, open `data/processed/classifier_v2/review_candidates.csv`.
It lists boxes a detector found with confidence ≥ 0.5 where the labels have no
bird. Most are birds the labellers missed. They are left out of training;
labelling them in Roboflow improves the next version.

**After step 2**, pick the seed with the lowest `best_val_loss` in its
`*_metadata.json` and copy it:

```bash
cp models/hummingbird_classifier_v2_s<seed>_<run>.pt models/hbd_hummingbird_classifier_v2.pt
```

**Step 4**, once for v1 and once for v2:

```bash
sbatch --export=ALL,TAG=v1,CLASSIFIER=hbd_hummingbird_classifier_v1.pt scripts/evaluate_visits.slurm
sbatch --export=ALL,TAG=v2,CLASSIFIER=hbd_hummingbird_classifier_v2.pt scripts/evaluate_visits.slurm
```

Each run links the validation frames, runs the pipeline at detection threshold
0.05, and scores visit recall and precision over a grid of thresholds. Copy
`reports/visit_eval_v1/`, `reports/visit_eval_v2/` and
`models/probes/*/metrics.json` back to the repository.

## What the numbers mean

The validation frames come from the same ten cameras as the training frames,
from motion events the models did not train on. They show whether the
three-class classifier removes the background errors. They do not show how the
pipeline does on a new camera or site; that needs the labels described in
[Label new data for evaluation](label-new-data.md). The v1 classifier's
numbers are optimistic, because its random crop split put some of these
frames into its training.
