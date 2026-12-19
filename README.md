# Junction Near-Miss Logger

## Theme and problem

Theme 02: Protecting Two-Wheeler Riders and Pedestrians.

Dangerous junctions are often fixed only after crashes. Near-misses occur earlier and more often, but are rarely recorded in a form a road authority can act on. This proof of concept logs conflicts between tracked road users and shows patterns by hour and movement pair.

## Solution

A fixed camera and edge device, such as a Raspberry Pi or laptop, track vehicles, two-wheelers and pedestrians. Calibrated ground positions are used to calculate time-to-collision, predicted minimum distance, the conflict point where two paths cross, and each road user's arrival time at that point.

An event is logged only when time-to-collision is at most 1.5 seconds, predicted minimum distance is at most 2.0 metres, and arrival-time difference is at most 1.0 second. Proximity alone is not enough. Safe crossings and parallel movement are rejected in the synthetic test.

Outputs are `outputs/near_miss_log.csv`, `outputs/near_miss_heatmap.png` and `outputs/dashboard.html`.

## Setup and run

```bash
python3 -m pip install -r requirements.txt
python3 src/make_synthetic_data.py
python3 src/near_miss.py --input data/synthetic_trajectories.csv --output-dir outputs
```

Then open `outputs/dashboard.html`.

Optional YOLO mode is in `src/yolo_video.py`. It needs user-supplied model weights and camera calibration and has not been validated on real junction footage.

## Data, components and cost

Demo data is synthetic: 155 trajectory rows, 14 tracks and 4 near-miss events. It is not field data, YOLO detection or accuracy evidence.

Rough pilot cost is ₹5,300 to ₹26,500 per junction for a camera, Raspberry Pi class device or reused laptop, mount, enclosure, power and storage. Installation and calibration labour are extra.

## Results and failure cases

The synthetic test logs a dangerous crossing, two pedestrian conflicts and a turning conflict. The dangerous crossing arrival-time difference is 0.044 seconds. Safe crossing and parallel movement are rejected.

Known limits are calibration error, occlusion, poor night or rain detection, constant-velocity assumptions and unvalidated thresholds. A field pilot must measure precision, recall, false positives and conflict-rate change after an intervention.

## Privacy and deployment

Processing stays on the edge device. Shared output is anonymised event metadata and counts, without number plates or faces. Deployment needs road-authority permission, signage, calibration and maintenance.

## Demo and pitch links

Demo video: to be added.

Pitch deck: to be added.

## Team

Adhithya Anand, solo. Concept, proof of concept, testing and submission.

AI tools assisted with drafting, code, review and presentation preparation. Synthetic results are reported as synthetic.
