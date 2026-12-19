"""Generate deterministic synthetic junction trajectories for the demo.

The paths are hand-designed conflicts and non-conflicts. They test the
detector and dashboard. They are not field data.
"""

from __future__ import annotations

import csv
from pathlib import Path


# Each track: id, road user, movement, clock start, start x/y in metres,
# velocity x/y in metres per second, duration seconds, scenario label.
# Scenarios: dangerous crossing, turning conflict and pedestrian conflicts
# should be logged. Safe crossing and parallel movement should be rejected.
TRACKS = [
    # Morning crossing conflict: car eastbound, two-wheeler northbound.
    ("car_01", "car", "eastbound through", "08:12:00", -18.0, 0.0, 9.0, 0.0, 4.5, "dangerous crossing"),
    ("bike_01", "two-wheeler", "northbound through", "08:12:00", 0.4, -16.0, 0.0, 8.0, 4.5, "dangerous crossing"),
    # Morning turning conflict: bus westbound, pedestrian crossing.
    ("bus_01", "bus", "westbound through", "08:47:00", 18.0, 2.5, -7.0, 0.0, 5.0, "pedestrian crossing conflict"),
    ("ped_01", "pedestrian", "pedestrian crossing", "08:47:00", 1.0, -1.0, 0.0, 1.4, 6.0, "pedestrian crossing conflict"),
    # Midday safe pair: same direction, clear gap, should not trigger.
    ("car_02", "car", "eastbound through", "12:20:00", -20.0, -4.0, 8.0, 0.0, 5.0, "parallel movement"),
    ("car_03", "car", "eastbound through", "12:20:00", -6.0, -4.0, 8.0, 0.0, 5.0, "parallel movement"),
    # Evening right-turn conflict: auto turning, two-wheeler through.
    ("auto_01", "auto-rickshaw", "right turn", "18:05:00", -14.0, 1.5, 6.5, -1.2, 5.0, "turning conflict"),
    ("bike_02", "two-wheeler", "westbound through", "18:05:00", 16.0, -0.5, -8.5, 0.0, 4.5, "turning conflict"),
    # Evening pedestrian conflict.
    ("car_04", "car", "southbound through", "18:40:00", -2.5, 18.0, 0.0, -8.0, 5.0, "pedestrian crossing conflict"),
    ("ped_02", "pedestrian", "pedestrian crossing", "18:40:00", -6.0, 0.8, 1.5, 0.0, 6.0, "pedestrian crossing conflict"),
    # Night safe crossing: paths cross, but arrival times differ by
    # about 1.25 seconds, so it should be rejected.
    # Afternoon safe crossing: paths cross at (0, 0), car arrives at
    # 2.0 seconds and two-wheeler at 4.0 seconds. Difference 2.0 seconds,
    # so it should be rejected.
    ("car_05", "car", "eastbound through", "13:10:00", -18.0, 0.0, 9.0, 0.0, 4.5, "safe crossing"),
    ("bike_04", "two-wheeler", "northbound through", "13:10:00", 0.0, -24.0, 0.0, 6.0, 5.0, "safe crossing"),
    ("truck_01", "truck", "northbound through", "21:15:00", 4.5, -20.0, 0.0, 7.5, 6.0, "safe crossing"),
    ("bike_03", "two-wheeler", "eastbound through", "21:15:00", -18.0, 3.4, 12.0, 0.0, 4.5, "safe crossing"),
]

# Separate scenario time offsets so unrelated tracks never interact.
SCENARIO_OFFSETS = {
    "08:12:00": 0.0,
    "08:47:00": 100.0,
    "12:20:00": 200.0,
    "13:10:00": 600.0,
    "18:05:00": 300.0,
    "18:40:00": 400.0,
    "21:15:00": 500.0,
}


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "data" / "synthetic_trajectories.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    step_s = 0.5
    rows = []
    for track_id, road_user, movement, clock, x0, y0, vx, vy, duration, scenario in TRACKS:
        offset = SCENARIO_OFFSETS[clock]
        steps = int(duration / step_s) + 1
        for index in range(steps):
            t = index * step_s
            rows.append({
                "time_s": f"{offset + t:.1f}",
                "clock_time": clock,
                "track_id": track_id,
                "road_user": road_user,
                "x_m": f"{x0 + vx * t:.2f}",
                "y_m": f"{y0 + vy * t:.2f}",
                "vx_mps": f"{vx:.2f}",
                "vy_mps": f"{vy:.2f}",
                "movement": movement,
                "scenario": scenario,
            })
    rows.sort(key=lambda row: (float(row["time_s"]), row["track_id"]))
    fields = [
        "time_s", "clock_time", "track_id", "road_user",
        "x_m", "y_m", "vx_mps", "vy_mps", "movement", "scenario",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
