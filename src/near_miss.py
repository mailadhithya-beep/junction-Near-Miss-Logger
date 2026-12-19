"""Junction near-miss logger proof of concept.

Demo path: CSV trajectories in metres -> pairwise conflict detection ->
near_miss_log.csv, heatmap image and HTML dashboard.

A pair is logged only when three checks agree: time-to-collision (TTC) to
closest approach is small, predicted minimum distance is small, and, where
the two straight-line paths cross, both road users are predicted to reach
the same conflict point at nearly the same time. That arrival-time
difference is reported as a post-encroachment time (PET) style measure.
Proximity alone is not enough, so safe crossings and parallel movement
are rejected. Synthetic input is not YOLO detection and not field
validation.

This module does not need a downloaded model. Video mode is separate in
yolo_video.py and needs ultralytics plus a YOLO weights file supplied by
the user.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrackPoint:
    time_s: float
    clock_time: str
    track_id: str
    road_user: str
    x_m: float
    y_m: float
    vx_mps: float
    vy_mps: float
    movement: str
    scenario: str = "unlabelled"


@dataclass
class NearMiss:
    time_s: float
    clock_time: str
    track_a: str
    track_b: str
    road_users: str
    movement_pair: str
    scenario: str
    detection_ttc_s: float
    min_ttc_s: float
    min_distance_m: float
    conflict_x_m: float | None
    conflict_y_m: float | None
    arrival_a_time_s: float | None
    arrival_b_time_s: float | None
    arrival_diff_s: float | None
    pet_s: float | None
    severity: str


def load_trajectories(path: Path) -> list[TrackPoint]:
    points: list[TrackPoint] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "time_s", "clock_time", "track_id", "road_user",
            "x_m", "y_m", "vx_mps", "vy_mps", "movement",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        for row in reader:
            points.append(TrackPoint(
                time_s=float(row["time_s"]),
                clock_time=row["clock_time"],
                track_id=row["track_id"],
                road_user=row["road_user"],
                x_m=float(row["x_m"]),
                y_m=float(row["y_m"]),
                vx_mps=float(row["vx_mps"]),
                vy_mps=float(row["vy_mps"]),
                movement=row["movement"],
                scenario=row.get("scenario") or "unlabelled",
            ))
    return points


def conflict_metrics(a: TrackPoint, b: TrackPoint) -> tuple[float, float] | None:
    """Return (TTC seconds, predicted minimum distance metres) or None.

    Constant-velocity model. TTC here is time to closest approach for a
    closing pair. It is a screening metric, not a crash prediction.
    """
    rx = b.x_m - a.x_m
    ry = b.y_m - a.y_m
    vx = b.vx_mps - a.vx_mps
    vy = b.vy_mps - a.vy_mps
    speed2 = vx * vx + vy * vy
    if speed2 < 1e-9:
        return None
    t_closest = -(rx * vx + ry * vy) / speed2
    if t_closest <= 0:
        return None
    closest_x = rx + vx * t_closest
    closest_y = ry + vy * t_closest
    min_distance = math.hypot(closest_x, closest_y)
    return t_closest, min_distance


def conflict_point(a: TrackPoint, b: TrackPoint):
    """Predicted path intersection and arrival times, or None if parallel.

    Solves a_pos + t_a * a_vel = b_pos + t_b * b_vel for the conflict point.
    Returns (x_m, y_m, t_a_s, t_b_s) where t_a_s and t_b_s are seconds from
    the current observation until each road user reaches that point.
    Negative values mean that road user has just passed the point.
    """
    det = a.vx_mps * (-b.vy_mps) - a.vy_mps * (-b.vx_mps)
    if abs(det) < 1e-9:
        return None
    dx = b.x_m - a.x_m
    dy = b.y_m - a.y_m
    t_a = (dx * (-b.vy_mps) - dy * (-b.vx_mps)) / det
    t_b = (a.vx_mps * dy - a.vy_mps * dx) / det
    return a.x_m + a.vx_mps * t_a, a.y_m + a.vy_mps * t_a, t_a, t_b


def severity(arrival_diff_s: float | None, min_distance_m: float) -> str:
    diff = arrival_diff_s if arrival_diff_s is not None else 9.9
    if diff <= 0.5 and min_distance_m <= 1.0:
        return "high"
    if diff <= 1.0 and min_distance_m <= 1.5:
        return "medium"
    return "low"


def detect_near_misses(
    points: list[TrackPoint],
    ttc_threshold_s: float = 1.5,
    distance_threshold_m: float = 2.0,
    cooldown_s: float = 3.0,
    pet_threshold_s: float = 1.0,
) -> list[NearMiss]:
    by_time: dict[float, list[TrackPoint]] = defaultdict(list)
    for point in points:
        by_time[point.time_s].append(point)

    candidates: list[NearMiss] = []

    for time_s in sorted(by_time):
        frame = sorted(by_time[time_s], key=lambda p: p.track_id)
        for i, a in enumerate(frame):
            for b in frame[i + 1:]:
                metrics = conflict_metrics(a, b)
                if metrics is None:
                    continue
                ttc_s, min_distance_m = metrics
                if ttc_s > ttc_threshold_s or min_distance_m > distance_threshold_m:
                    continue
                crossing = conflict_point(a, b)
                if crossing is None:
                    # Parallel paths never share a conflict point. Only a
                    # very close same-lane approach can still qualify.
                    if min_distance_m > 1.0:
                        continue
                    conflict_x = conflict_y = None
                    arrival_a = arrival_b = arrival_diff = None
                else:
                    conflict_x, conflict_y, t_a, t_b = crossing
                    arrival_diff = abs(t_a - t_b)
                    # Reject safe crossings: same point, different times.
                    # Reject stale geometry where either user passed the
                    # point long ago or reaches it far in the future.
                    if arrival_diff > pet_threshold_s:
                        continue
                    if not (-1.0 <= t_a <= 4.0 and -1.0 <= t_b <= 4.0):
                        continue
                    arrival_a = time_s + t_a
                    arrival_b = time_s + t_b
                candidates.append(NearMiss(
                    time_s=time_s,
                    clock_time=a.clock_time,
                    track_a=a.track_id,
                    track_b=b.track_id,
                    road_users=f"{a.road_user} + {b.road_user}",
                    movement_pair=f"{a.movement} x {b.movement}",
                    scenario=a.scenario,
                    detection_ttc_s=round(ttc_s, 3),
                    min_ttc_s=round(ttc_s, 3),
                    min_distance_m=round(min_distance_m, 3),
                    conflict_x_m=None if conflict_x is None else round(conflict_x, 2),
                    conflict_y_m=None if conflict_y is None else round(conflict_y, 2),
                    arrival_a_time_s=None if arrival_a is None else round(arrival_a, 3),
                    arrival_b_time_s=None if arrival_b is None else round(arrival_b, 3),
                    arrival_diff_s=None if arrival_diff is None else round(arrival_diff, 3),
                    pet_s=None if arrival_diff is None else round(arrival_diff, 3),
                    severity=severity(arrival_diff, min_distance_m),
                ))

    # Group repeated observations of the same pair and keep the minimum TTC
    # observation, so one conflict becomes one event with its worst moment.
    events: list[NearMiss] = []
    open_groups: dict[tuple[str, str], list[NearMiss]] = {}
    last_seen: dict[tuple[str, str], float] = {}
    for candidate in sorted(candidates, key=lambda event: event.time_s):
        pair = (candidate.track_a, candidate.track_b)
        if pair in open_groups and candidate.time_s - last_seen[pair] > cooldown_s:
            events.append(merge_group(open_groups.pop(pair)))
        open_groups.setdefault(pair, []).append(candidate)
        last_seen[pair] = candidate.time_s
    for group in open_groups.values():
        events.append(merge_group(group))
    return sorted(events, key=lambda event: event.time_s)


def merge_group(group: list[NearMiss]) -> NearMiss:
    """One event per conflict.

    Detection TTC comes from first detection. Minimum TTC is the smallest
    TTC observed in the group. Conflict point and arrival times come from
    the observation with the smallest arrival-time difference, which is
    the clearest statement of the crossing conflict.
    """
    first = min(group, key=lambda event: event.time_s)
    closest = min(group, key=lambda event: event.min_distance_m)
    clearest = min(
        group,
        key=lambda event: 9.9 if event.arrival_diff_s is None else event.arrival_diff_s,
    )
    return NearMiss(
        time_s=first.time_s,
        clock_time=first.clock_time,
        track_a=first.track_a,
        track_b=first.track_b,
        road_users=first.road_users,
        movement_pair=first.movement_pair,
        scenario=first.scenario,
        detection_ttc_s=first.detection_ttc_s,
        min_ttc_s=min(event.min_ttc_s for event in group),
        min_distance_m=closest.min_distance_m,
        conflict_x_m=clearest.conflict_x_m,
        conflict_y_m=clearest.conflict_y_m,
        arrival_a_time_s=clearest.arrival_a_time_s,
        arrival_b_time_s=clearest.arrival_b_time_s,
        arrival_diff_s=clearest.arrival_diff_s,
        pet_s=clearest.pet_s,
        severity=clearest.severity,
    )


def write_log(events: list[NearMiss], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "time_s", "clock_time", "scenario", "track_a", "track_b",
        "road_users", "movement_pair", "conflict_x_m", "conflict_y_m",
        "arrival_a_time_s", "arrival_b_time_s", "arrival_diff_s", "pet_s",
        "detection_ttc_s", "min_ttc_s", "min_distance_m", "severity",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for event in events:
            writer.writerow({field: getattr(event, field) for field in fields})


def write_heatmap(events: list[NearMiss], path: Path) -> None:
    """Heatmap by hour of day and movement pair. Needs matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    movements = sorted({event.movement_pair for event in events}) or ["none"]
    hours = list(range(24))
    grid = [[0 for _ in hours] for _ in movements]
    movement_index = {name: i for i, name in enumerate(movements)}
    for event in events:
        try:
            hour = int(event.clock_time.split(":")[0])
        except (ValueError, IndexError):
            continue
        if 0 <= hour < 24:
            grid[movement_index[event.movement_pair]][hour] += 1

    fig_height = max(3.2, 0.55 * len(movements) + 1.6)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    image = ax.imshow(grid, aspect="auto", cmap="YlOrRd", vmin=0)
    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{hour:02d}" for hour in hours], fontsize=8)
    ax.set_yticks(range(len(movements)))
    ax.set_yticklabels(movements, fontsize=8)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Movement pair")
    ax.set_title("Near-miss count by hour and movement pair (synthetic demo data)")
    for row in range(len(movements)):
        for col in range(24):
            if grid[row][col]:
                ax.text(col, row, str(grid[row][col]), ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Near-miss events")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_dashboard(events: list[NearMiss], path: Path, source_name: str) -> None:
    severity_counts = Counter(event.severity for event in events)
    movement_counts = Counter(event.movement_pair for event in events)
    road_user_counts = Counter(event.road_users for event in events)

    def count_rows(counter: Counter) -> str:
        if not counter:
            return "<tr><td colspan='2'>No events</td></tr>"
        return "".join(
            f"<tr><td>{html.escape(str(name))}</td><td>{count}</td></tr>"
            for name, count in counter.most_common()
        )

    def fmt(value, digits=2):
        return "n/a" if value is None else f"{value:.{digits}f}"

    event_rows = "".join(
        "<tr>"
        f"<td>{html.escape(event.clock_time)}</td>"
        f"<td>{html.escape(event.scenario)}</td>"
        f"<td>{html.escape(event.track_a)} + {html.escape(event.track_b)}</td>"
        f"<td>{html.escape(event.road_users)}</td>"
        f"<td>{html.escape(event.movement_pair)}</td>"
        f"<td>({fmt(event.conflict_x_m)}, {fmt(event.conflict_y_m)})</td>"
        f"<td>{fmt(event.arrival_a_time_s)}</td>"
        f"<td>{fmt(event.arrival_b_time_s)}</td>"
        f"<td>{fmt(event.arrival_diff_s)}</td>"
        f"<td>{fmt(event.pet_s)}</td>"
        f"<td>{event.min_ttc_s:.2f}</td>"
        f"<td>{event.min_distance_m:.2f}</td>"
        f"<td>{html.escape(event.severity)}</td>"
        "</tr>"
        for event in events
    ) or "<tr><td colspan='13'>No near-miss events detected</td></tr>"

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Junction near-miss logger dashboard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 2rem; color: #1c2733; }}
table {{ border-collapse: collapse; margin: 1rem 0 2rem; min-width: 420px; }}
th, td {{ border: 1px solid #c8d2dc; padding: 0.45rem 0.7rem; text-align: left; }}
th {{ background: #eef3f8; }}
.note {{ background: #fff7e6; border: 1px solid #e5c07b; padding: 0.8rem; max-width: 900px; }}
img {{ max-width: 100%; border: 1px solid #c8d2dc; }}
</style>
</head>
<body>
<h1>Junction near-miss logger</h1>
<p class="note">Demo output from {html.escape(source_name)}. Synthetic trajectories only.
Synthetic input is not YOLO detection and not field validation. These counts
are not field results and must not be presented as measured road safety outcomes.</p>
<h2>Why this is not ordinary surveillance</h2>
<p>Normal surveillance records or counts traffic. This system analyses
interactions between road users, finds where their paths conflict, and
aggregates those conflicts by movement pair and time of day so a road
authority can act on a specific movement.</p>
<h2>How a crossing conflict is decided</h2>
<p>Proximity alone is not a near-miss. The detector predicts where the two
paths cross, when each road user would reach that conflict point, and the
difference between those arrival times. A small arrival-time difference,
reported as a post-encroachment time style measure, plus small
time-to-collision and small predicted minimum distance, makes a
near-miss. A safe crossing reaches the same point at clearly different
times and is rejected. Parallel movement has no shared conflict point
and is rejected.</p>
<h2>Implemented, partial and future work</h2>
<table>
<tr><th>Status</th><th>Item</th></tr>
<tr><td>Implemented now</td><td>Synthetic trajectory input, pairwise TTC, conflict point and arrival-time difference calculation, event grouping, CSV log, heatmap and this dashboard.</td></tr>
<tr><td>Partially implemented</td><td>Optional YOLO video mode code. It needs user-supplied weights and camera calibration and has not been validated on real junction footage.</td></tr>
<tr><td>Future work</td><td>Real junction video, homography calibration, class-wise detection checks for two-wheelers and pedestrians, occlusion handling, threshold validation against manual review, and a field pilot with a road authority.</td></tr>
</table>
<h2>Validation metrics for a pilot</h2>
<ul>
<li>Verified near-miss detection rate against manual review of the same video.</li>
<li>False-positive rate, plus precision and recall of the event log.</li>
<li>Hotspot agreement between near-miss locations and available crash records.</li>
<li>Review time per hour of video and per event.</li>
<li>Conflict rate by movement before and after a junction intervention, over matched hours.</li>
</ul>
<h2>Deployment and privacy</h2>
<p>Owner: the municipal traffic engineering department or traffic police
engineering cell for the junction. The owner approves installation, the
installer mounts and calibrates the camera, the owner maintains power and
mounting, an engineer reviews the dashboard, and the same authority acts
on the findings. Processing stays local on the edge device. Raw video is
not stored unless needed for short validation, event metadata is
anonymised, and deployment needs permission and clear signage.</p>
<p><strong>Total near-miss events:</strong> {len(events)}</p>
<h2>Heatmap</h2>
<img src="near_miss_heatmap.png" alt="Near-miss heatmap by hour and movement pair">
<h2>Severity</h2>
<table><tr><th>Severity</th><th>Count</th></tr>{count_rows(severity_counts)}</table>
<h2>Movement pairs</h2>
<table><tr><th>Movement pair</th><th>Count</th></tr>{count_rows(movement_counts)}</table>
<h2>Road users involved</h2>
<table><tr><th>Road users</th><th>Count</th></tr>{count_rows(road_user_counts)}</table>
<h2>Event log</h2>
<table>
<tr><th>Clock time</th><th>Scenario</th><th>Tracks</th><th>Road users</th>
<th>Movements</th><th>Conflict point (m)</th><th>Arrival A (s)</th>
<th>Arrival B (s)</th><th>Arrival difference (s)</th><th>PET style (s)</th>
<th>Min TTC (s)</th><th>Min distance (m)</th><th>Severity</th></tr>
{event_rows}
</table>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect junction near-misses from trajectories")
    parser.add_argument("--input", default="data/synthetic_trajectories.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--ttc-threshold", type=float, default=1.5)
    parser.add_argument("--distance-threshold", type=float, default=2.0)
    parser.add_argument("--pet-threshold", type=float, default=1.0)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    points = load_trajectories(input_path)
    events = detect_near_misses(
        points,
        ttc_threshold_s=args.ttc_threshold,
        distance_threshold_m=args.distance_threshold,
        pet_threshold_s=args.pet_threshold,
    )
    write_log(events, output_dir / "near_miss_log.csv")
    write_heatmap(events, output_dir / "near_miss_heatmap.png")
    write_dashboard(events, output_dir / "dashboard.html", input_path.name)

    tracks = {point.track_id for point in points}
    print(f"Input rows: {len(points)}")
    print(f"Tracks: {len(tracks)}")
    print(f"Near-miss events: {len(events)}")
    for event in events:
        print(
            f"Event: {event.scenario} | {event.track_a} + {event.track_b} | "
            f"conflict=({event.conflict_x_m}, {event.conflict_y_m}) m | "
            f"arrival_diff={event.arrival_diff_s} s | pet={event.pet_s} s | "
            f"min_ttc={event.min_ttc_s} s"
        )
    logged = {event.scenario for event in events}
    all_scenarios = sorted({point.scenario for point in points})
    for scenario in all_scenarios:
        state = "logged" if scenario in logged else "rejected"
        print(f"Scenario {state}: {scenario}")
    print(f"Wrote: {output_dir / 'near_miss_log.csv'}")
    print(f"Wrote: {output_dir / 'near_miss_heatmap.png'}")
    print(f"Wrote: {output_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
