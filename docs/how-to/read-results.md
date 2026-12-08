# Read the results

What the dashboard and the tables show, what the numbers mean, and where
they can mislead.

## Photos are not a measure of effort

The cameras fire on movement. Wind that swings the feeder, or a change in
light, produces photos without any bird. A day with many photos is therefore
not a day with more sampling, and the dashboard never divides by the number of
photos. It measures effort as **recording time**: the span from each camera's
first to its last photo, in camera-days (24 hours of recording = 1
camera-day). That assumes a camera worked over its whole span. A camera whose
battery died mid-season would appear to have fewer visits per day than it had.

## What counts as a visit

A *visit* is the first hummingbird photo of a burst: later hummingbird photos
from the same camera within the burst window (default 18 s) belong to the same
visit. Photos of other birds do not interrupt or absorb a hummingbird burst.
The camera stamps time to the minute, so with the default window this is one
visit per camera per minute in which a hummingbird was photographed. A bird
that feeds for three minutes counts three times. The count is an index of
hummingbird presence over time, not a count of individual birds.

## The dashboard, section by section

**Overview.** Hummingbird visits, visits per camera-day, camera-days of
recording and visits by other birds; below them the photo counts and the
number of photos with data issues (unreadable files, failed processing, or an
unreadable timestamp; check them if there are more than a few).

**Visits per day.** One panel per camera, all on the same scale. Red bars are
hummingbird visits, gray dashes visits by other birds. An × under the axis
marks a day inside the recording span without a single photo: the camera may
have been idle or switched off, and the photos cannot tell which.

**Time of day.** Visits in each hour divided by the number of days the cameras
were recording in that hour (visits per camera-day). For a recording period of
a few days, the partial first and last day weigh heavily.

**Temperature.** The temperature printed by the camera, against the time of
day; red dots are visits. The sensor sits in the housing, so sun on the camera
raises it. It is recorded only when the camera fires, and the same sun and
wind also trigger photos, so the gray dots are not the range of temperatures
the birds had to choose from. An independent weather record is needed to test
whether birds prefer some temperatures.

**Cameras.** Visits per camera-day for each camera, with a 95 % interval from
resampling whole days (2,000 bootstrap draws). Days are the resampling unit
because photos within a burst, and visits within a day, are not independent.
The interval needs at least 5 days of recording. Rates from less than one
camera-day are marked unreliable (hollow dot, asterisk): one visit in half a
day reads as two per day. The table adds the recording span, days without
photos, other-bird visits and photos without a bird.

**Detection quality.**
- The detector confidence distribution (left) should be concentrated near 1.
  A bump near the threshold means many marginal detections.
- The P(hummingbird) distribution (right) should have two peaks, near 0 and
  near 1. Mass in the shaded band means uncertain classifications.

**Review.** Crops to check by eye:

1. *Lowest detection confidence*: the most likely false detections. On the
   test set, every false detection appeared here.
2. *Uncertain classifications*: P(hummingbird) between 0.2 and 0.8.
3. *Confident hummingbirds*: a random sample, to spot systematic errors.

**Run details.** Software version, model files with checksums, settings and
warnings. The same information is in `run.json`.

## How accurate are the results?

On the held-out test set (163 photos, 3 cameras), per photo:

- 92 % of hummingbird photos were found;
- 96 % of the photos called "hummingbird" were correct;
- 4 of 69 blank photos were wrongly flagged as having a bird.

Details and caveats: [model card](../reference/model-card.md) and
[detector evaluation](../reference/detector-evaluation.md).

What follows for analysis:

- **Counts are slight undercounts.** Missed photos are mostly hovering,
  motion-blurred hummingbirds right under the feeder. If such frames are
  common at a camera, its counts are more affected.
- **Comparisons between cameras or periods are more robust than absolute
  numbers**, as long as the cameras and feeders are set up alike. Compare
  visits per camera-day, never photos or shares of photos.
- **Report the model release** (`run.json` → `models`) with any result.
  Numbers from different releases are not directly comparable.

## Choosing thresholds

Keep the defaults unless the review gallery shows a systematic problem:

| Problem in the review gallery | Change |
|---|---|
| Many false detections (leaves, shadows, people) with low detection confidence | raise `detector.confidence_threshold` to 0.4. On the test set (3-seed ensemble) this removed 2 of 4 false detections and lost 2 hummingbird photos. Or use `detector.num_seeds: 1`: fewer false detections, more missed birds |
| Hummingbirds labelled "other" with P around 0.3–0.5 | lower `classifier.confidence_threshold` to 0.3 |
| Other birds labelled "hummingbird" | raise `classifier.confidence_threshold`, and report the species: it is probably absent from the training data |

After changing a threshold, rerun into a new output directory and compare the
two dashboards. Do not compare thresholds on the same photos you then report.
Check them on a separate sample.

## Working with the tables

Visits per camera and day (Python/pandas). Days without any photo are
missing from this table; the dashboard adds them as zero within each camera's
recording span.

```python
import pandas as pd

photos = pd.read_csv("results/feeder_2024/photos.csv", parse_dates=["datetime"])
photos["day"] = photos["datetime"].dt.date
photos["visit"] = photos["has_hummingbird"] & ~photos["is_duplicate"]
daily = photos.groupby(["camera", "day"])["visit"].sum().rename("visits")

span = photos.groupby("camera")["datetime"].agg(["min", "max"])
camera_days = (span["max"] - span["min"]) / pd.Timedelta(days=1)
rate = photos.groupby("camera")["visit"].sum() / camera_days  # visits per camera-day
```

The same in R:

```r
library(dplyr)
photos <- read.csv("results/feeder_2024/photos.csv")
photos$datetime <- as.POSIXct(photos$datetime, format = "%Y-%m-%dT%H:%M")
photos %>%
  mutate(visit = has_hummingbird == "True" & is_duplicate == "False") %>%
  group_by(camera) %>%
  summarise(visits = sum(visit),
            camera_days = as.numeric(difftime(max(datetime), min(datetime), units = "days")),
            visits_per_camera_day = visits / camera_days)
```

These snippets count the span from the first to the last photo exactly; the
dashboard counts whole hours, so its camera-days can be slightly larger.

`classification_confidence` in `detections.csv` is P(hummingbird). It is low
for confidently identified *other* birds, so do not average it over all
birds. Use `mean_classifier_certainty` in `photos.csv` instead.
