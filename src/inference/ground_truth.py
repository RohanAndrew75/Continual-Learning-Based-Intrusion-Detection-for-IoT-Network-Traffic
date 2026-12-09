"""Memory-safe ground-truth label extraction and synthetic sample allocation."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from .checkpoint_utils import ExperimentSpec


def extract_ground_truth_distribution(
    csv_path: str | Path,
    spec: ExperimentSpec,
    target_col: str = "Attack",
    chunksize: int = 250_000,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """
    Stream ONLY `target_col` from the NF-UQ-NIDS-v2 CSV to extract ground-truth class counts.

    Never reads or retains feature columns from the original dataset.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"NF-UQ-NIDS-v2 CSV dataset not found: {path}")

    header_df = pd.read_csv(path, nrows=0)
    if target_col not in header_df.columns:
        raise KeyError(
            f"Target column {target_col!r} not found in {path}. "
            f"Available columns: {list(header_df.columns)}"
        )

    raw_counts: Counter[str] = Counter()
    total_rows_scanned = 0
    chunk_idx = 0

    for chunk in pd.read_csv(
        path,
        usecols=[target_col],
        chunksize=int(chunksize),
        dtype={target_col: "string"},
        low_memory=True,
    ):
        chunk_idx += 1
        series = chunk[target_col].dropna().astype(str).str.strip()
        vc = series.value_counts()
        for label_name, count in vc.items():
            raw_counts[str(label_name)] += int(count)
        total_rows_scanned += int(len(chunk))
        if progress_callback is not None:
            progress_callback(chunk_idx, total_rows_scanned)

    benign_count = int(raw_counts.get(spec.benign_class, 0))
    manifest_attack_set = set(spec.attack_order)

    excluded_other_counts: Dict[str, int] = {}
    for label_name, count in sorted(raw_counts.items()):
        if label_name == spec.benign_class:
            continue
        if label_name not in manifest_attack_set:
            excluded_other_counts[label_name] = int(count)

    attack_counts: Dict[str, int] = {}
    for attack_name in spec.attack_order:
        attack_counts[attack_name] = int(raw_counts.get(attack_name, 0))

    total_attack_rows = sum(attack_counts.values())
    if total_attack_rows <= 0:
        raise ValueError(
            f"No ground-truth rows matching the 19 manifest attack classes were found in {path} "
            f"(column {target_col!r})."
        )

    attack_proportions: Dict[str, float] = {
        attack_name: float(attack_counts[attack_name] / total_attack_rows)
        for attack_name in spec.attack_order
    }

    return {
        "dataset_csv": str(path),
        "target_col": target_col,
        "total_rows_scanned": int(total_rows_scanned),
        "benign_class": spec.benign_class,
        "benign_rows_excluded": benign_count,
        "excluded_non_manifest_classes": excluded_other_counts,
        "total_manifest_attack_rows": int(total_attack_rows),
        "attack_ground_truth_counts": attack_counts,
        "attack_ground_truth_proportions": attack_proportions,
    }


def compute_synthetic_allocation(
    distribution_info: Dict[str, Any],
    spec: ExperimentSpec,
    sampling_mode: str = "proportional",
    total_samples: int = 19_000,
    samples_per_class: int = 1_000,
    min_samples_per_present_class: int = 1,
) -> Dict[str, Any]:
    """
    Determine synthetic sample counts per attack class (local IDs 1..19).

    Benign (class 0) is always allocated 0 synthetic samples in Version 1.
    """
    attack_counts: Dict[str, int] = distribution_info["attack_ground_truth_counts"]
    proportions: Dict[str, float] = distribution_info["attack_ground_truth_proportions"]

    allocation_by_attack: Dict[str, int] = {}

    if sampling_mode == "per_class":
        if samples_per_class <= 0:
            raise ValueError("--samples_per_class must be > 0 when sampling_mode='per_class'.")
        for attack_name in spec.attack_order:
            allocation_by_attack[attack_name] = int(samples_per_class) if attack_counts[attack_name] > 0 else 0

    elif sampling_mode == "proportional":
        if total_samples <= 0:
            raise ValueError("--total_samples must be > 0 when sampling_mode='proportional'.")

        present_attacks = [a for a in spec.attack_order if attack_counts[a] > 0]
        if not present_attacks:
            raise ValueError("No attack classes with positive ground-truth count found.")

        floor_each = max(0, int(min_samples_per_present_class))
        if floor_each * len(present_attacks) > total_samples:
            raise ValueError(
                f"total_samples={total_samples} is smaller than "
                f"min_samples_per_present_class ({floor_each}) * present_classes ({len(present_attacks)})."
            )

        base = {
            a: (floor_each if attack_counts[a] > 0 else 0)
            for a in spec.attack_order
        }
        remaining = int(total_samples - sum(base.values()))

        exact = np.array([proportions[a] * remaining for a in spec.attack_order], dtype=np.float64)
        floors = np.floor(exact).astype(int)
        remainders = exact - floors

        leftover = int(remaining - int(np.sum(floors)))
        if leftover > 0:
            order = np.argsort(-remainders)
            for idx in order[:leftover]:
                floors[idx] += 1

        for idx, attack_name in enumerate(spec.attack_order):
            allocation_by_attack[attack_name] = int(base[attack_name] + floors[idx])
    else:
        raise ValueError(
            f"Unsupported sampling_mode={sampling_mode!r}. Expected 'proportional' or 'per_class'."
        )

    plan_rows = []
    for stage_num in range(1, spec.num_stages + 1):
        attack_name = spec.stage_to_attack[stage_num]
        local_id = spec.stage_to_local_id[stage_num]
        n_synth = int(allocation_by_attack[attack_name])
        plan_rows.append({
            "stage": stage_num,
            "attack_name": attack_name,
            "local_class_id": local_id,
            "ground_truth_count": int(attack_counts[attack_name]),
            "ground_truth_proportion": float(proportions[attack_name]),
            "synthetic_samples_requested": n_synth,
        })

    return {
        "sampling_mode": sampling_mode,
        "benign_class": spec.benign_class,
        "benign_local_class_id": spec.name_to_local_id[spec.benign_class],
        "benign_synthetic_samples": 0,
        "total_synthetic_samples": int(sum(allocation_by_attack.values())),
        "allocation_by_attack": allocation_by_attack,
        "stage_plan": plan_rows,
    }