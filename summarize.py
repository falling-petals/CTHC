"""Recompute the main paper tables from integer per-image counts (standard library)."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = ("tp", "fp", "fn", "matched_targets", "num_targets", "false_alarm_pixels", "total_pixels")


def summarize(paths):
    totals = defaultdict(lambda: defaultdict(int))
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                group = row["cohort"], row["method"], row["seed"]
                observation = (*group, row["image_id"])
                if observation in seen:
                    raise ValueError(f"Duplicate observation: {observation}")
                seen.add(observation)
                for field in COUNTS:
                    totals[group][field] += int(row[field])
                empty = int(row["num_targets"]) == 0
                alert = empty and int(row["tp"]) + int(row["fp"]) > 0
                totals[group]["empty_alert_frames"] += int(row.get("empty_alert_frames", alert))
                totals[group]["empty_frames"] += int(row.get("empty_frames", empty))
    means = defaultdict(list)
    print("cohort,method,seed,IoU_percent,detected,targets,Fa_pixels,Fa_ppm,empty_alerts,empty_frames")
    for (cohort, method, seed), row in sorted(totals.items()):
        union = row["tp"] + row["fp"] + row["fn"]
        iou = 100 * row["tp"] / union
        fa = 1e6 * row["false_alarm_pixels"] / row["total_pixels"]
        means[cohort, method].append((iou, fa))
        print(f"{cohort},{method},{seed},{iou:.6f},{row['matched_targets']},{row['num_targets']},"
              f"{row['false_alarm_pixels']},{fa:.6f},{row['empty_alert_frames']},{row['empty_frames']}")
    print("\ncohort,method,mean_IoU_percent,mean_Fa_ppm")
    for (cohort, method), pairs in sorted(means.items()):
        print(f"{cohort},{method},{sum(x for x, _ in pairs)/len(pairs):.3f},"
              f"{sum(y for _, y in pairs)/len(pairs):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, nargs="*", default=sorted((ROOT / "results").glob("*.csv")))
    args = parser.parse_args()
    if not args.counts:
        parser.error("No count files found")
    summarize(args.counts)
