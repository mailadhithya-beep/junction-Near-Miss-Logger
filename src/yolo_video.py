"""Optional YOLO video mode.

This path is not used by the synthetic demo and does not download a model.
Install ultralytics yourself and pass a local weights file. A homography
calibration file is required to convert image points to ground metres.
Without calibration, TTC values from pixels would be meaningless.

Calibration JSON format:
{"homography": [[h11, h12, h13], [h21, h22, h23], [h31, h32, h33]]}

The matrix must map image pixel coordinates to junction ground coordinates
in metres. Measure at least four known ground points at the junction and
compute the homography before field use.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


CLASS_NAMES = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def apply_homography(matrix: list[list[float]], x: float, y: float) -> tuple[float, float]:
    denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(denominator) < 1e-9:
        raise ValueError("Invalid homography denominator")
    ground_x = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
    ground_y = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
    return ground_x, ground_y


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional YOLO tracking to trajectory CSV")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--weights", required=True, help="Local YOLO weights file")
    parser.add_argument("--calibration", required=True, help="Homography JSON file")
    parser.add_argument("--output", default="data/video_trajectories.csv")
    parser.add_argument("--clock-time", default="00:00:00")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise SystemExit(
            "ultralytics is not installed. Run: pip install ultralytics"
        ) from error

    calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    matrix = calibration["homography"]
    model = YOLO(args.weights)

    previous: dict[int, tuple[float, float, float]] = {}
    rows: list[dict[str, object]] = []

    results = model.track(source=args.video, stream=True, persist=True, verbose=False)
    for frame_index, result in enumerate(results):
        if result.boxes is None or result.boxes.id is None:
            continue
        fps = 25.0
        time_s = frame_index / fps
        boxes = result.boxes.xyxy.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        classes = result.boxes.cls.cpu().numpy().astype(int)
        for box, track_id, class_id in zip(boxes, track_ids, classes):
            # Bottom centre of the box is closer to the ground contact point.
            image_x = float((box[0] + box[2]) / 2)
            image_y = float(box[3])
            ground_x, ground_y = apply_homography(matrix, image_x, image_y)
            vx = vy = 0.0
            if track_id in previous:
                prev_t, prev_x, prev_y = previous[track_id]
                dt = max(time_s - prev_t, 1e-6)
                vx = (ground_x - prev_x) / dt
                vy = (ground_y - prev_y) / dt
            previous[track_id] = (time_s, ground_x, ground_y)
            rows.append({
                "time_s": f"{time_s:.3f}",
                "clock_time": args.clock_time,
                "track_id": f"track_{track_id}",
                "road_user": CLASS_NAMES.get(int(class_id), f"class_{class_id}"),
                "x_m": f"{ground_x:.3f}",
                "y_m": f"{ground_y:.3f}",
                "vx_mps": f"{vx:.3f}",
                "vy_mps": f"{vy:.3f}",
                "movement": "unclassified",
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "time_s", "clock_time", "track_id", "road_user",
        "x_m", "y_m", "vx_mps", "vy_mps", "movement",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} trajectory rows to {output}")
    print("Next: python src/near_miss.py --input", output)


if __name__ == "__main__":
    main()
