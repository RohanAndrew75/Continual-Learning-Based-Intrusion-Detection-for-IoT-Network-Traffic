#!/usr/bin/env python3
"""
NF-UQ-NIDS-V2 dataset analysis for the Phase 2 continual-learning experiment.

This script is intentionally READ-ONLY with respect to the source CSV. It is
intended to establish the dataset facts needed before modifying the GARDIAN
continual-learning pipeline.

Outputs (under --output_dir):
  - analysis_summary.json
  - attack_distribution.csv
  - binary_distribution.csv
  - dataset_source_distribution.csv   (when Dataset exists)
  - feature_summary.csv
  - rare_class_candidates.csv
  - console_report.txt

The script processes the CSV in chunks so the complete dataset does not have to
fit in RAM.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TARGETS = {"label", "attack", "dataset"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze NF-UQ-NIDS-V2 without modifying it.")
    p.add_argument("csv_path",type=Path,nargs="?",default=PROJECT_ROOT / "src" / "datasets" / "NF-UQ-NIDS-V2.csv", help="Path to NF-UQ-NIDS-V2.csv")
    p.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "dataset_analysis", help="Directory for generated analysis reports")
    p.add_argument("--chunksize", type=int, default=200_000)
    p.add_argument(
        "--main_min_samples",
        type=int,
        default=None,
        help=(
            "Optional minimum real samples required for the main CL experiment. "
            "If omitted, the script reports counts and threshold tables without "
            "making the main-vs-rare decision."
        ),
    )
    p.add_argument("--test_fraction", type=float, default=0.20, help="Estimated test fraction for split feasibility reporting.")
    p.add_argument("--validation_fraction", type=float, default=0.10, help="Estimated validation fraction of the full dataset for split feasibility reporting.")
    p.add_argument(
        "--check_duplicates",
        action="store_true",
        help="Compute exact duplicate-row count using row hashes. Can use substantial RAM.",
    )
    return p.parse_args()


def canonical_columns(columns: Iterable[str]) -> Dict[str, str]:
    """Map lowercase column names to their original spelling."""
    return {str(c).strip().lower(): c for c in columns}


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def update_numeric_stats(stats: Dict[str, dict], chunk: pd.DataFrame) -> None:
    for col in chunk.columns:
        s = pd.to_numeric(chunk[col], errors="coerce")
        count = int(s.notna().sum())
        if count == 0:
            continue
        arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        item = stats.setdefault(
            col,
            {"count": 0, "sum": 0.0, "sumsq": 0.0, "min": math.inf, "max": -math.inf},
        )
        item["count"] += int(finite.size)
        item["sum"] += float(np.sum(finite, dtype=np.float64))
        item["sumsq"] += float(np.sum(finite * finite, dtype=np.float64))
        item["min"] = min(item["min"], float(np.min(finite)))
        item["max"] = max(item["max"], float(np.max(finite)))


def finalize_numeric_stats(stats: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for col, item in stats.items():
        n = item["count"]
        mean = item["sum"] / n if n else np.nan
        var = (item["sumsq"] / n) - (mean * mean) if n else np.nan
        var = max(var, 0.0) if np.isfinite(var) else np.nan
        rows.append(
            {
                "column": col,
                "non_null": n,
                "mean": mean,
                "std_population": math.sqrt(var) if np.isfinite(var) else np.nan,
                "min": item["min"],
                "max": item["max"],
            }
        )
    return pd.DataFrame(rows).sort_values("column") if rows else pd.DataFrame()


def main() -> None:
    args = parse_args()
    csv_path = args.csv_path.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if args.chunksize <= 0:
        raise ValueError("--chunksize must be > 0")
    if args.main_min_samples is not None and args.main_min_samples <= 0:
        raise ValueError("--main_min_samples must be > 0")
    if not (0 < args.test_fraction < 1) or not (0 < args.validation_fraction < 1) or args.test_fraction + args.validation_fraction >= 1:
        raise ValueError("test_fraction and validation_fraction must be > 0 and sum to less than 1")

    start = time.time()

    # Read only the header first. This avoids loading the full CSV just to
    # discover its schema.
    header = pd.read_csv(csv_path, nrows=0)
    colmap = canonical_columns(header.columns)

    missing_required = [c for c in ("label", "attack") if c not in colmap]
    if missing_required:
        raise ValueError(
            "Required column(s) missing: " + ", ".join(missing_required)
        )

    label_col = colmap["label"]
    attack_col = colmap["attack"]
    dataset_col = colmap.get("dataset")

    # We deliberately do not use dtype coercion here. The analysis should
    # observe the dataset as supplied and report what pandas actually sees.
    total_rows = 0
    null_counts = Counter()
    binary_counts = Counter()
    attack_counts = Counter()
    dataset_counts = Counter()
    dtype_seen: Dict[str, set] = {c: set() for c in header.columns}
    numeric_stats: Dict[str, dict] = {}
    constant_candidates = []

    # For object columns, keep a bounded sample of observed values. We do not
    # attempt exact cardinality because IP/string columns can be enormous.
    sample_values: Dict[str, set] = {c: set() for c in header.columns}
    SAMPLE_LIMIT = 25

    duplicate_hashes = set() if args.check_duplicates else None
    duplicate_rows = 0

    reader = pd.read_csv(csv_path, chunksize=args.chunksize, low_memory=False)

    for chunk_no, chunk in enumerate(reader, start=1):
        n = len(chunk)
        total_rows += n

        for col in chunk.columns:
            dtype_seen[col].add(str(chunk[col].dtype))
            null_counts[col] += int(chunk[col].isna().sum())

            if len(sample_values[col]) < SAMPLE_LIMIT:
                vals = chunk[col].dropna().astype(str).unique().tolist()
                for v in vals:
                    if len(sample_values[col]) >= SAMPLE_LIMIT:
                        break
                    sample_values[col].add(v)

        # Binary target distribution. Preserve original values, but collapse
        # common spelling/case variants for the analysis summary.
        labels = chunk[label_col].astype("string").str.strip().str.lower()
        for value, count in labels.value_counts(dropna=False).items():
            key = "<NA>" if pd.isna(value) else str(value)
            binary_counts[key] += int(count)

        attacks = chunk[attack_col].astype("string").str.strip()
        for value, count in attacks.value_counts(dropna=False).items():
            key = "<NA>" if pd.isna(value) else str(value)
            attack_counts[key] += int(count)

        if dataset_col:
            sources = chunk[dataset_col].astype("string").str.strip()
            for value, count in sources.value_counts(dropna=False).items():
                key = "<NA>" if pd.isna(value) else str(value)
                dataset_counts[key] += int(count)

        # Numeric statistics for every column that can be interpreted as numeric.
        update_numeric_stats(numeric_stats, chunk)

        if duplicate_hashes is not None:
            # Hash rows rather than storing complete rows. This still requires
            # memory proportional to the number of unique rows, hence the flag.
            row_hash = pd.util.hash_pandas_object(chunk, index=False)
            for h in row_hash.to_numpy(dtype=np.uint64):
                hv = int(h)
                if hv in duplicate_hashes:
                    duplicate_rows += 1
                else:
                    duplicate_hashes.add(hv)

        if chunk_no % 10 == 0:
            print(f"Processed {total_rows:,} rows...", flush=True)

    # Feature columns follow the notebook's convention: Attack, Label and
    # Dataset are targets/metadata rather than model features.
    feature_columns = [
        c for c in header.columns if c not in {attack_col, label_col, dataset_col}
    ]

    feature_rows = []
    for col in feature_columns:
        dtype_list = sorted(dtype_seen[col])
        non_null = total_rows - null_counts[col]
        row = {
            "column": col,
            "dtype_seen": ";".join(dtype_list),
            "total_rows": total_rows,
            "missing": null_counts[col],
            "missing_pct": (100.0 * null_counts[col] / total_rows) if total_rows else np.nan,
            "non_null": non_null,
            "sample_unique_values": " | ".join(sorted(sample_values[col]))[:2000],
        }
        if col in numeric_stats:
            item = numeric_stats[col]
            n = item["count"]
            mean = item["sum"] / n if n else np.nan
            var = (item["sumsq"] / n) - (mean * mean) if n else np.nan
            var = max(var, 0.0) if np.isfinite(var) else np.nan
            row.update(
                {
                    "numeric_non_null": n,
                    "mean": mean,
                    "std_population": math.sqrt(var) if np.isfinite(var) else np.nan,
                    "min": item["min"],
                    "max": item["max"],
                    "constant_candidate": bool(
                        np.isfinite(item["min"])
                        and np.isfinite(item["max"])
                        and item["min"] == item["max"]
                    ),
                }
            )
        else:
            row.update(
                {
                    "numeric_non_null": 0,
                    "mean": np.nan,
                    "std_population": np.nan,
                    "min": np.nan,
                    "max": np.nan,
                    "constant_candidate": False,
                }
            )
        feature_rows.append(row)

    feature_summary = pd.DataFrame(feature_rows)

    # Estimated train/validation/test feasibility. These are planning numbers,
    # not an actual split: the script does not shuffle or write training data.
    split_rows = []
    train_fraction = 1.0 - args.test_fraction - args.validation_fraction
    for cls, count in sorted(attack_counts.items(), key=lambda x: (-x[1], x[0])):
        if cls == "<NA>":
            continue
        n = int(count)
        train_n = int(round(n * train_fraction))
        val_n = int(round(n * args.validation_fraction))
        test_n = n - train_n - val_n
        split_rows.append({
            "attack": cls,
            "total_samples": n,
            "estimated_train": train_n,
            "estimated_validation": val_n,
            "estimated_test": test_n,
            "all_three_partitions_nonzero": bool(train_n > 0 and val_n > 0 and test_n > 0),
        })
    split_df = pd.DataFrame(split_rows)

    # Threshold table helps us decide the main-vs-rare split without silently
    # imposing a threshold before seeing the actual dataset.
    attack_only = {
        k: v for k, v in attack_counts.items() if k not in {"<NA>", "Benign", "BENIGN", "benign"}
    }
    threshold_values = [10, 20, 50, 100, 500, 1000]
    threshold_rows = []
    for threshold in threshold_values:
        eligible = sorted([k for k, v in attack_only.items() if v >= threshold])
        rare = sorted([k for k, v in attack_only.items() if v < threshold])
        threshold_rows.append(
            {
                "minimum_real_samples": threshold,
                "eligible_attack_classes": len(eligible),
                "rare_attack_classes": len(rare),
                "eligible_classes": "; ".join(eligible),
                "rare_classes": "; ".join(rare),
            }
        )

    rare_df = pd.DataFrame(threshold_rows)

    selected_main = None
    selected_rare = None
    if args.main_min_samples is not None:
        selected_main = sorted([k for k, v in attack_only.items() if v >= args.main_min_samples])
        selected_rare = sorted([k for k, v in attack_only.items() if v < args.main_min_samples])

    # Save distributions.
    attack_df = pd.DataFrame(
        [{"attack": k, "samples": v, "percentage_of_all_rows": 100.0 * v / total_rows}
         for k, v in sorted(attack_counts.items(), key=lambda x: (-x[1], x[0]))]
    )
    binary_df = pd.DataFrame(
        [{"label": k, "samples": v, "percentage_of_all_rows": 100.0 * v / total_rows}
         for k, v in sorted(binary_counts.items(), key=lambda x: (-x[1], x[0]))]
    )
    source_df = pd.DataFrame(
        [{"dataset": k, "samples": v, "percentage_of_all_rows": 100.0 * v / total_rows}
         for k, v in sorted(dataset_counts.items(), key=lambda x: (-x[1], x[0]))]
    )

    attack_df.to_csv(out / "attack_distribution.csv", index=False)
    binary_df.to_csv(out / "binary_distribution.csv", index=False)
    if dataset_col:
        source_df.to_csv(out / "dataset_source_distribution.csv", index=False)
    feature_summary.to_csv(out / "feature_summary.csv", index=False)
    rare_df.to_csv(out / "rare_class_candidates.csv", index=False)
    split_df.to_csv(out / "split_feasibility.csv", index=False)

    summary = {
        "csv_path": str(csv_path),
        "total_rows": total_rows,
        "total_columns": len(header.columns),
        "feature_columns": len(feature_columns),
        "feature_column_names": feature_columns,
        "label_column": label_col,
        "attack_column": attack_col,
        "dataset_column": dataset_col,
        "binary_distribution": dict(binary_counts),
        "attack_distribution": dict(attack_counts),
        "dataset_source_distribution": dict(dataset_counts),
        "missing_values": dict(null_counts),
        "constant_feature_candidates": feature_summary.loc[
            feature_summary["constant_candidate"] == True, "column"
        ].tolist(),
        "exact_duplicate_rows": duplicate_rows if args.check_duplicates else None,
        "duplicate_check_performed": bool(args.check_duplicates),
        "main_min_samples": args.main_min_samples,
        "main_attack_classes": selected_main,
        "rare_attack_classes": selected_rare,
        "thresholds": threshold_rows,
        "split_fractions": {"train": train_fraction, "validation": args.validation_fraction, "test": args.test_fraction},
        "runtime_seconds": time.time() - start,
    }

    with open(out / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, indent=2)

    lines = []
    lines.append("NF-UQ-NIDS-V2 DATASET ANALYSIS")
    lines.append("=" * 80)
    lines.append(f"CSV: {csv_path}")
    lines.append(f"Rows: {total_rows:,}")
    lines.append(f"Columns: {len(header.columns)}")
    lines.append(f"Model feature candidates: {len(feature_columns)}")
    lines.append(f"Label column: {label_col}")
    lines.append(f"Attack column: {attack_col}")
    lines.append(f"Dataset column: {dataset_col}")
    lines.append("")
    lines.append("BINARY DISTRIBUTION")
    for k, v in sorted(binary_counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"  {k:20s} {v:>15,} ({100.0*v/total_rows:7.3f}%)")
    lines.append("")
    lines.append("ATTACK DISTRIBUTION")
    for k, v in sorted(attack_counts.items(), key=lambda x: (-x[1], x[0])):
        lines.append(f"  {k:25s} {v:>15,} ({100.0*v/total_rows:7.3f}%)")
    if dataset_col:
        lines.append("")
        lines.append("DATASET/SOURCE DISTRIBUTION")
        for k, v in sorted(dataset_counts.items(), key=lambda x: (-x[1], x[0])):
            lines.append(f"  {k:25s} {v:>15,} ({100.0*v/total_rows:7.3f}%)")
    lines.append("")
    lines.append("SPLIT FEASIBILITY GUIDE")
    lines.append(f"  Planning fractions: train={train_fraction:.3f}, validation={args.validation_fraction:.3f}, test={args.test_fraction:.3f}")
    impossible = split_df.loc[~split_df["all_three_partitions_nonzero"], "attack"].tolist() if not split_df.empty else []
    impossible_text = ", ".join(impossible) if impossible else "(none)"
    lines.append(f"  Classes with an estimated zero-sized partition: {impossible_text}")
    lines.append("")
    lines.append("RARE-CLASS THRESHOLD GUIDE")
    for row in threshold_rows:
        lines.append(
            f"  >= {row['minimum_real_samples']:4d}: "
            f"{row['eligible_attack_classes']:2d} eligible / "
            f"{row['rare_attack_classes']:2d} rare"
        )
        lines.append(f"      rare: {row['rare_classes'] or '(none)'}")
    if args.main_min_samples is not None:
        lines.append("")
        lines.append(f"SELECTED THRESHOLD: >= {args.main_min_samples} real samples")
        lines.append(f"  Main classes ({len(selected_main)}): {', '.join(selected_main)}")
        lines.append(f"  Rare classes ({len(selected_rare)}): {', '.join(selected_rare)}")
    else:
        lines.append("")
        lines.append("No main-vs-rare threshold was imposed by this run.")
        lines.append("Choose the threshold only after reviewing the counts and split requirements.")
    lines.append("")
    lines.append("FEATURE DIAGNOSTICS")
    lines.append(f"  Constant-feature candidates: {', '.join(summary['constant_feature_candidates']) or '(none)'}")
    if args.check_duplicates:
        lines.append(f"  Exact duplicate rows: {duplicate_rows:,}")
    else:
        lines.append("  Exact duplicate check: not requested (use --check_duplicates if needed)")
    lines.append("")
    lines.append("Outputs:")
    for p in sorted(out.iterdir()):
        lines.append(f"  {p.name}")

    report = "\n".join(lines) + "\n"
    print(report)
    (out / "console_report.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
