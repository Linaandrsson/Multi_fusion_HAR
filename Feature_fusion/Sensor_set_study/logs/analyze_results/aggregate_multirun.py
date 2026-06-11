"""
Usage:
  python aggregate_multirun.py
  python aggregate_multirun.py --tag clean
  python aggregate_multirun.py --tag clean_aug
  python aggregate_multirun.py --both
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

LOGS_DIR = Path(__file__).parents[1]

NUMERIC_FIELDS = [
    "val_accuracy", "val_f1_macro", "val_loss",
    "test_loss", "test_accuracy", "test_f1_macro",
    "gate_mean", "gate_std",
]

META_FIELDS = ["sensors", "ablated_sensors", "num_sensors", "fusion_mode"]


def load_all_jsonl(json_dir: Path) -> list[dict]:
    records = []
    for f in sorted(json_dir.glob("*.jsonl")):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def combo_key(record: dict) -> tuple:
    return tuple(sorted(record["sensors"]))


def aggregate(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[combo_key(r)].append(r)

    averaged = []
    for key, runs in groups.items():
        first = runs[0]
        agg = {f: first[f] for f in META_FIELDS}

        for field in NUMERIC_FIELDS:
            vals = [r[field] for r in runs if r.get(field) is not None]
            if vals:
                agg[field] = float(np.mean(vals))
                agg[f"{field}_std"] = float(np.std(vals))
                agg[f"{field}_n"] = len(vals)
            else:
                agg[field] = None
                agg[f"{field}_std"] = None
                agg[f"{field}_n"] = 0

        agg["num_seeds"] = len(runs)
        agg["seeds"] = sorted({r.get("seed") for r in runs if r.get("seed") is not None})
        averaged.append(agg)

    averaged.sort(key=lambda x: x["test_f1_macro"] or 0, reverse=True)
    return averaged


def make_txt_report(combos: list[dict], k: int, tag: str, n_seeds: int) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = []
    lines.append("=" * 70)
    lines.append("TREMOR SENSOR ABLATION STUDY RESULTS  [AVERAGED OVER SEEDS]")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Generated  : {now}")
    lines.append(f"Tag        : {tag}")
    lines.append(f"K          : {k}")
    lines.append(f"Seeds used : {n_seeds}  ({combos[0]['seeds']})")
    lines.append(f"Total combinations: {len(combos)}")
    lines.append("")


    sensor_strs  = [", ".join(c["sensors"])          for c in combos]
    ablated_strs = [", ".join(c["ablated_sensors"])   for c in combos]
    w_sensors = max(len("Sensors"),  max(len(s) for s in sensor_strs))
    w_ablated = max(len("Ablated"),  max(len(s) for s in ablated_strs))

    metrics_w = 9 + 1 + 7 + 2 + 9 + 1 + 8   # Test F1 ±std  Test Loss  Val Acc
    total_w   = 6 + 1 + w_sensors + 2 + w_ablated + 2 + metrics_w
    sep  = "=" * total_w
    dash = "-" * total_w
    hdr  = (
        f"{'Rank':<6} {('Sensors'):<{w_sensors}}  {('Ablated'):<{w_ablated}}  "
        f"{'Test F1':>9} {'±std':>7}  {'Test Loss':>9} {'Val Acc':>8}"
    )

    lines.append(sep)
    lines.append("RESULTS RANKED BY MEAN TEST F1 (MACRO)")
    lines.append(sep)
    lines.append(hdr)
    lines.append(dash)

    for rank, c, sensors_str, ablated_str in zip(range(1, len(combos)+1), combos, sensor_strs, ablated_strs):
        f1        = c["test_f1_macro"]
        f1_std    = c["test_f1_macro_std"]
        test_loss = c["test_loss"]
        val_acc   = c["val_accuracy"]

        lines.append(
            f"{rank:<6} {sensors_str:<{w_sensors}}  {ablated_str:<{w_ablated}}  "
            f"{f1:>9.4f} {f1_std:>7.4f}  {test_loss:>9.4f} {val_acc:>8.4f}"
        )

    lines.append("")
    lines.append("=" * 70)
    lines.append("BEST COMBINATION (by mean test F1)")
    lines.append("=" * 70)
    best = combos[0]
    lines.append(f"  Sensors      : {', '.join(best['sensors'])}")
    lines.append(f"  Ablated      : {', '.join(best['ablated_sensors'])}")
    lines.append(f"  Test F1      : {best['test_f1_macro']:.4f} ± {best['test_f1_macro_std']:.4f}")
    lines.append(f"  Val  F1      : {best['val_f1_macro']:.4f} ± {best['val_f1_macro_std']:.4f}")
    lines.append(f"  Test Loss    : {best['test_loss']:.4f} ± {best['test_loss_std']:.4f}")
    lines.append(f"  Val  Loss    : {best['val_loss']:.4f} ± {best['val_loss_std']:.4f}")
    lines.append(f"  Val  Acc     : {best['val_accuracy']:.4f} ± {best['val_accuracy_std']:.4f}")
    lines.append(f"  Num seeds    : {best['num_seeds']}")
    lines.append("")

    return "\n".join(lines)


def run(tag: str):
    json_dir    = LOGS_DIR / f"ablation_json_files_{tag}"
    reports_dir = LOGS_DIR / f"ablation_reports_{tag}"

    if not json_dir.exists():
        print(f"[ERROR] Directory not found: {json_dir}")
        sys.exit(1)

    reports_dir.mkdir(exist_ok=True)

    print(f"\n{'=' * 65}")
    print(f"Aggregating tag='{tag}'")
    print(f"  Source : {json_dir}")
    print(f"{'=' * 65}")

    all_records = load_all_jsonl(json_dir)
    if not all_records:
        print("[ERROR] No records found.")
        sys.exit(1)

    n_seeds_total = len({r.get("seed") for r in all_records})
    print(f"  Loaded {len(all_records)} records across {n_seeds_total} seeds")

    k_values = sorted({r["num_sensors"] for r in all_records})
    print(f"  k values found: {k_values}")

    all_averaged = []

    for k in k_values:
        k_records  = [r for r in all_records if r["num_sensors"] == k]
        k_averaged = aggregate(k_records)
        n_seeds_k  = len({r.get("seed") for r in k_records})
        all_averaged.extend(k_averaged)

        ts = datetime.now().strftime("%m%d_%H%M")
        for c in k_averaged:
            c["experiment_id"] = f"averaged_{tag}_k{k}_{ts}"

        txt = make_txt_report(k_averaged, k=k, tag=tag, n_seeds=n_seeds_k)
        txt_path = reports_dir / f"averaged_{tag}_k{k}_report.txt"
        txt_path.write_text(txt)
        print(f"  [k={k}]  {len(k_averaged)} combos, {n_seeds_k} seeds → {txt_path.name}")


    all_averaged.sort(key=lambda x: (x["num_sensors"], -(x["test_f1_macro"] or 0)))
    jsonl_path = json_dir / f"averaged_{tag}_all_k.jsonl"
    with open(jsonl_path, "w") as fh:
        for c in all_averaged:
            fh.write(json.dumps(c) + "\n")

    print(f"\n  JSONL → {jsonl_path}")
    print(f"  Done. {len(all_averaged)} total combinations written.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tag", type=str, default="mixed"
    )
    parser.add_argument(
        "--both", action="store_true"
    )
    args = parser.parse_args()

    if args.both:
        run("mixed")
        run("clean")
    else:
        run(args.tag)


if __name__ == "__main__":
    main()
