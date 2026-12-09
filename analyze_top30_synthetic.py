#!/usr/bin/env python3
"""Memory-conscious real-vs-synthetic diagnostics integrated with main2.py and tabular_transforms.py.

Supports both:
  1. Pre-generated NPZ datasets (--npz)
  2. Direct Phase-2 run directories (--run-dir) using saved cgan_stage_XX.pt
     checkpoints and labels.json from main2.py.

Uses safe_pearson_correlation() from tabular_transforms.py so zero-variance features
never trigger RuntimeWarnings, undefined correlation pairs stay NaN (never coerced
to 0.0), invalid pairs are excluded from aggregate metrics, heatmap cells are masked,
and excluded features are explicitly reported.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE / "src", _HERE.parent / "src"):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

try:
    from main2 import (
        detect_files,
        detect_pre_dir,
        load_label_dict,
    )
    HAVE_MAIN2 = True
except ImportError:
    HAVE_MAIN2 = False

try:
    from models.tabular_transforms import safe_pearson_correlation
except ImportError:
    from tabular_transforms import safe_pearson_correlation  # type: ignore[no-redef]

try:
    from scipy.spatial.distance import cdist
    from scipy.stats import wasserstein_distance
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


DEFAULT_CLASSES = ("xss", "ransomware", "Shellcode", "Analysis")
Q_LEVELS = np.array([0.00, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.00])


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def canonical(name: str) -> str:
    return str(name).strip().casefold()


def resolve_name(name: str, choices: Iterable[str]) -> str:
    by_key = {canonical(x): x for x in choices}
    if canonical(name) not in by_key:
        raise ValueError(f"Class {name!r} not found. Available: {sorted(choices)}")
    return by_key[canonical(name)]


def resolve_label_ids(label_map_path: Optional[str], data_root: Optional[str]) -> Dict[str, int]:
    """Return real dataset numeric IDs matching main2.py's load_label_dict() order."""
    if label_map_path:
        raw = read_json(label_map_path)
        if not isinstance(raw, dict):
            raise ValueError("--label-map must be a JSON object")
        if raw and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw.values()):
            return {str(k): int(v) for k, v in raw.items()}
        return {str(name): i for i, name in enumerate(raw.keys())}

    if data_root:
        if HAVE_MAIN2:
            return load_label_dict(detect_pre_dir(data_root))
        fallback_path = os.path.join(data_root, "preprocessed", "label_dict.json")
        if not os.path.isfile(fallback_path):
            raise FileNotFoundError(f"Missing label_dict.json at {fallback_path}")
        raw = read_json(fallback_path)
        return {str(name): i for i, name in enumerate(raw.keys())}

    raise ValueError("Provide either --label-map or --data-root to resolve numeric labels safely.")


def resolve_data_paths(
    train_arg: Optional[str],
    test_arg: Optional[str],
    data_root: Optional[str],
) -> Tuple[str, str, bool]:
    """Resolve train/test paths and format flag (is_parquet) via CLI args or main2.py."""
    if train_arg and test_arg:
        is_parquet = train_arg.lower().endswith(".parquet") and test_arg.lower().endswith(".parquet")
        return train_arg, test_arg, is_parquet

    if data_root:
        if HAVE_MAIN2:
            return detect_files(detect_pre_dir(data_root))
        pre_dir = os.path.join(data_root, "preprocessed")
        pq_train = os.path.join(pre_dir, "train_df.parquet")
        pq_test = os.path.join(pre_dir, "test_df.parquet")
        if os.path.exists(pq_train) and os.path.exists(pq_test):
            return pq_train, pq_test, True
        csv_train = os.path.join(pre_dir, "train_df.csv")
        csv_test = os.path.join(pre_dir, "test_df.csv")
        if os.path.exists(csv_train) and os.path.exists(csv_test):
            return csv_train, csv_test, False

    raise ValueError("Provide both --train and --test, or supply --data-root containing 'preprocessed/'.")


def feature_order(embedded: Sequence[str], feature_json: Optional[str]) -> List[str]:
    embedded_list = [str(x) for x in embedded]
    if feature_json is None:
        return embedded_list
    doc = read_json(feature_json)
    chosen = doc["feature_columns"] if isinstance(doc, dict) and "feature_columns" in doc else doc
    if not isinstance(chosen, list) or not all(isinstance(x, str) for x in chosen):
        raise ValueError("Feature JSON must be a list of feature names (or {feature_columns: [...]})")
    if chosen != embedded_list:
        raise ValueError("Feature order differs from synthetic artifact feature_columns. Refusing invalid comparison.")
    return chosen


def reservoir_append(
    reservoir: np.ndarray,
    filled: int,
    seen: int,
    batch: np.ndarray,
    cap: int,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """In-place Algorithm R sampling with O(cap * n_features) memory."""
    if len(batch) == 0:
        return filled, seen

    if filled < cap:
        take = min(len(batch), cap - filled)
        reservoir[filled : filled + take] = batch[:take]
        filled += take
        seen += take
        batch = batch[take:]

    for row in batch:
        seen += 1
        slot = int(rng.integers(seen))
        if slot < cap:
            reservoir[slot] = row

    return filled, seen


def sample_real_split(
    path: str,
    is_parquet: bool,
    features: Sequence[str],
    label_id: int,
    cap: int,
    batch_rows: int,
    seed: int,
) -> Tuple[np.ndarray, int]:
    """Stream-sample up to `cap` finite rows for `label_id` from Parquet or CSV."""
    rng = np.random.default_rng(seed)
    reservoir = np.empty((cap, len(features)), dtype=np.float32)
    filled = 0
    seen = 0

    if is_parquet:
        import pyarrow.dataset as ds

        dataset = ds.dataset(path, format="parquet")
        names = set(dataset.schema.names)
        missing = [x for x in [*features, "label"] if x not in names]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")

        scanner = dataset.scanner(
            columns=list(features),
            filter=ds.field("label") == label_id,
            batch_size=batch_rows,
            use_threads=True,
        )
        for record_batch in scanner.to_batches():
            frame = record_batch.to_pandas(types_mapper=None)
            values = frame.to_numpy(dtype=np.float32, copy=True)
            valid = np.isfinite(values).all(axis=1)
            filled, seen = reservoir_append(reservoir, filled, seen, values[valid], cap, rng)
    else:
        usecols = ["label", *features]
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=batch_rows, low_memory=True):
            chunk["label"] = pd.to_numeric(chunk["label"], errors="coerce")
            chunk = chunk[chunk["label"] == label_id]
            if chunk.empty:
                continue
            values = chunk[list(features)].to_numpy(dtype=np.float32, copy=True)
            valid = np.isfinite(values).all(axis=1)
            filled, seen = reservoir_append(reservoir, filled, seen, values[valid], cap, rng)

    return reservoir[:filled].copy(), seen


def _load_cgan_from_run_dir(
    run_dir: str,
    requested_classes: Optional[Sequence[str]],
    n_per_class: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Load labels.json and stage CGAN checkpoints from a main2.py run directory."""
    import torch
    from models.cgan import ConditionalGANTorch as ConditionalGAN

    run_path = Path(run_dir)
    labels_path = run_path / "labels.json"
    results_path = run_path / "continual_learning_results.json"
    ckpt_dir = run_path / "checkpoints"

    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing labels.json in run_dir: {labels_path}")

    labels_doc = read_json(labels_path)
    feature_cols = [str(c) for c in labels_doc["feature_columns"]]
    class_names = [str(c) for c in labels_doc["selected_classes"]]
    name_to_id = {str(k): int(v) for k, v in labels_doc["name_to_id"].items()}
    num_classes = int(labels_doc.get("num_classes", len(class_names)))

    stage_to_attack: Dict[int, str] = {}
    if results_path.is_file():
        res_doc = read_json(results_path)
        for st in res_doc.get("stage_results", []):
            stage_to_attack[int(st["stage"])] = str(st["new_attack"])
    else:
        for comp_file in sorted(ckpt_dir.glob("stage_*_complete.json")):
            comp = read_json(comp_file)
            stage_to_attack[int(comp["stage"])] = str(comp["new_attack"])

    if not stage_to_attack:
        raise FileNotFoundError(f"No completed stage records found under {run_path}")

    attack_to_ckpt: Dict[str, Path] = {}
    for stage_num, attack_name in stage_to_attack.items():
        cgan_file = ckpt_dir / f"cgan_stage_{stage_num:02d}.pt"
        if cgan_file.is_file():
            attack_to_ckpt[canonical(attack_name)] = cgan_file

    targets = list(requested_classes) if requested_classes else list(stage_to_attack.values())
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for idx, raw_name in enumerate(targets):
        resolved = resolve_name(raw_name, class_names)
        key = canonical(resolved)
        if key not in attack_to_ckpt:
            raise ValueError(
                f"No stage CGAN checkpoint found for class {resolved!r}. "
                f"Available stage attacks: {sorted(stage_to_attack.values())}"
            )
        ckpt_path = attack_to_ckpt[key]
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved_cfg = raw_ckpt.get("cfg", {}) if isinstance(raw_ckpt, dict) else {}
        gan = ConditionalGAN(
            x_dim=int(saved_cfg.get("x_dim", len(feature_cols))),
            num_classes=int(saved_cfg.get("num_classes", num_classes)),
            noise_dim=int(saved_cfg.get("noise_dim", 32)),
            min_units=int(saved_cfg.get("min_units", 128)),
            g_layers=int(saved_cfg.get("g_layers", 3)),
            d_layers=int(saved_cfg.get("d_layers", 3)),
            output_activation=str(saved_cfg.get("output_activation", "feature_aware")),
            n_modes=int(saved_cfg.get("n_modes", 5)),
            max_categories=int(saved_cfg.get("max_categories", 32)),
            feature_names=feature_cols,
            seed=seed + idx,
        )
        gan.load(ckpt_path, map_location="cpu")
        local_id = name_to_id[resolved]
        synth = gan.generate(np.array([local_id], dtype=np.int64), per_label=n_per_class)
        synth_arr = np.asarray(synth, dtype=np.float32)
        x_parts.append(synth_arr)
        y_parts.append(np.full(len(synth_arr), local_id, dtype=np.int64))

    return np.vstack(x_parts), np.concatenate(y_parts), feature_cols, class_names


def stats_frame(x: np.ndarray, source: str, class_name: str, features: Sequence[str]) -> pd.DataFrame:
    q = np.quantile(x, Q_LEVELS, axis=0)
    rows = []
    for j, feature in enumerate(features):
        v = x[:, j]
        rows.append({
            "source": source,
            "class": class_name,
            "feature": feature,
            "n": len(v),
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
            "unique_count": int(np.unique(v).size),
            "constant": bool(np.ptp(v) == 0),
            "near_constant": bool(np.std(v) < 1e-6),
            **{f"q{int(level * 100):02d}": float(q[i, j]) for i, level in enumerate(Q_LEVELS)},
        })
    return pd.DataFrame(rows)


def approx_wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    grid = np.linspace(0, 1, 257)
    return float(np.mean(np.abs(np.quantile(a, grid) - np.quantile(b, grid))))


def comparison_frame(
    real: np.ndarray,
    synth: np.ndarray,
    class_name: str,
    features: Sequence[str],
    near_eps: float,
) -> pd.DataFrame:
    rows = []
    for j, feature in enumerate(features):
        r, s = real[:, j], synth[:, j]
        finite_mask = np.isfinite(s)
        non_finite_frac = float(1.0 - np.mean(finite_mask))
        s_clean = s[finite_mask] if np.any(finite_mask) else np.zeros(1, dtype=np.float32)

        rstd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        sstd = float(np.std(s_clean, ddof=1)) if len(s_clean) > 1 else 0.0
        wd = float(wasserstein_distance(r, s_clean)) if HAVE_SCIPY else approx_wasserstein(r, s_clean)
        out_low = float(np.mean(s_clean < r.min()))
        out_high = float(np.mean(s_clean > r.max()))
        rows.append({
            "class": class_name,
            "feature": feature,
            "real_mean": float(r.mean()),
            "synthetic_mean": float(s_clean.mean()),
            "mean_gap": float(s_clean.mean() - r.mean()),
            "mean_gap_in_real_sd": float((s_clean.mean() - r.mean()) / max(rstd, near_eps)),
            "real_std": rstd,
            "synthetic_std": sstd,
            "std_ratio_synth_over_real": sstd / max(rstd, near_eps),
            "wasserstein": wd,
            "synthetic_non_finite_fraction": non_finite_frac,
            "synthetic_below_real_min_fraction": out_low,
            "synthetic_above_real_max_fraction": out_high,
            "synthetic_outside_real_range_fraction": out_low + out_high,
            "real_outside_expected_0_1_fraction": float(np.mean((r < 0) | (r > 1))),
            "synthetic_outside_expected_0_1_fraction": float(np.mean((s_clean < 0) | (s_clean > 1))),
            "real_constant": bool(np.ptp(r) == 0),
            "synthetic_constant": bool(np.ptp(s_clean) == 0),
            "real_near_constant": bool(rstd < near_eps),
            "synthetic_near_constant": bool(sstd < near_eps),
            "possible_diversity_loss": bool(rstd >= near_eps and sstd / rstd < 0.10),
        })
    return pd.DataFrame(rows)


def corr_diagnostics(
    real: np.ndarray,
    synth: np.ndarray,
    class_name: str,
    features: Sequence[str],
    eps: float = 1e-12,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """
    Compute zero-variance-safe Pearson correlation diagnostics without RuntimeWarnings.

    Undefined correlation pairs (involving zero-variance features in either real or
    synthetic data) remain np.nan and are excluded from aggregate correlation metrics.
    """
    rc, zero_var_real_idx = safe_pearson_correlation(real, eps=eps)
    sc, zero_var_synth_idx = safe_pearson_correlation(synth, eps=eps)
    diff = np.abs(sc - rc)  # Undefined entries stay NaN (never coerced to 0.0)

    n_feat = len(features)
    rows = []
    for i in range(n_feat):
        for j in range(i + 1, n_feat):
            is_valid = bool(np.isfinite(diff[i, j]))
            rows.append({
                "class": class_name,
                "feature_a": features[i],
                "feature_b": features[j],
                "real_correlation": float(rc[i, j]) if np.isfinite(rc[i, j]) else np.nan,
                "synthetic_correlation": float(sc[i, j]) if np.isfinite(sc[i, j]) else np.nan,
                "absolute_difference": float(diff[i, j]) if is_valid else np.nan,
                "valid_pair": is_valid,
            })

    upper_mask = np.triu(np.ones((n_feat, n_feat), dtype=bool), k=1)
    upper_diffs = diff[upper_mask]
    valid_upper = upper_diffs[np.isfinite(upper_diffs)]

    excluded_real = [features[i] for i in zero_var_real_idx]
    excluded_synth = [features[i] for i in zero_var_synth_idx]
    excluded_union = [features[i] for i in sorted(set(zero_var_real_idx) | set(zero_var_synth_idx))]

    corr_summary: Dict[str, object] = {
        "class": class_name,
        "valid_pair_count": int(valid_upper.size),
        "excluded_pair_count": int(upper_diffs.size - valid_upper.size),
        "total_pair_count": int(upper_diffs.size),
        "mean_abs_correlation_diff": float(np.mean(valid_upper)) if valid_upper.size > 0 else None,
        "median_abs_correlation_diff": float(np.median(valid_upper)) if valid_upper.size > 0 else None,
        "max_abs_correlation_diff": float(np.max(valid_upper)) if valid_upper.size > 0 else None,
        "excluded_zero_var_features_real": excluded_real,
        "excluded_zero_var_features_synth": excluded_synth,
        "excluded_zero_var_features_any": excluded_union,
    }

    return pd.DataFrame(rows), pd.DataFrame(diff, index=features, columns=features), corr_summary


def multivariate(real: np.ndarray, synth: np.ndarray, class_name: str, seed: int) -> Dict[str, object]:
    eps = 1e-6
    scale = np.maximum(real.std(axis=0, ddof=1), eps)
    zr, zs = (real - real.mean(axis=0)) / scale, (synth - real.mean(axis=0)) / scale
    cov = np.atleast_2d(np.cov(zr, rowvar=False)) + np.eye(real.shape[1]) * 1e-3
    inv = np.linalg.pinv(cov)
    d2r = np.einsum("ij,jk,ik->i", zr, inv, zr)
    d2s = np.einsum("ij,jk,ik->i", zs, inv, zs)

    rng = np.random.default_rng(seed)
    k = min(1000, len(real), len(synth))
    rr = real[rng.choice(len(real), k, replace=False)]
    ss = synth[rng.choice(len(synth), k, replace=False)]

    result: Dict[str, object] = {
        "class": class_name,
        "real_n": int(len(real)),
        "synthetic_n": int(len(synth)),
        "mahalanobis_sq_median_real": float(np.median(d2r)),
        "mahalanobis_sq_median_synthetic": float(np.median(d2s)),
        "mahalanobis_sq_p95_real": float(np.quantile(d2r, 0.95)),
        "mahalanobis_sq_p95_synthetic": float(np.quantile(d2s, 0.95)),
        "mean_vector_l2_in_real_sd_space": float(np.linalg.norm(zs.mean(axis=0))),
        "energy_distance": None,
        "energy_distance_note": "Install scipy for fast cdist energy distance.",
    }
    if HAVE_SCIPY:
        d_rs = float(np.mean(cdist(rr, ss, metric="euclidean")))
        d_rr = float(np.mean(cdist(rr, rr, metric="euclidean")))
        d_ss = float(np.mean(cdist(ss, ss, metric="euclidean")))
        result["energy_distance"] = float(2.0 * d_rs - d_rr - d_ss)
        result["energy_distance_note"] = "Sampled multivariate energy statistic (1,000 max per group; descriptive)."
    return result


def plot_class(real: np.ndarray, synth: np.ndarray, name: str, features: Sequence[str], out: Path, bins: int):
    import matplotlib.pyplot as plt

    n_feat = len(features)
    ncols = min(6, max(1, n_feat))
    nrows = math.ceil(n_feat / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 2.6 * nrows),
        constrained_layout=True,
        squeeze=False,
    )
    for j, ax in enumerate(axes.flat):
        if j >= n_feat:
            ax.axis("off")
            continue
        s_col = synth[:, j][np.isfinite(synth[:, j])]
        if len(s_col) == 0:
            ax.set_title(f"{features[j]} (non-finite)", fontsize=7)
            ax.axis("off")
            continue
        lo = min(float(real[:, j].min()), float(s_col.min()))
        hi = max(float(real[:, j].max()), float(s_col.max()))
        if lo == hi:
            lo, hi = lo - 0.02, hi + 0.02
        ax.hist(real[:, j], bins=bins, range=(lo, hi), density=True, alpha=0.55, label="real")
        ax.hist(s_col, bins=bins, range=(lo, hi), density=True, alpha=0.55, label="synthetic")
        ax.set_title(features[j], fontsize=7)
        ax.tick_params(labelsize=6)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"{name}: sampled real vs synthetic feature distributions", fontsize=14)
    fig.savefig(out / f"{name}_feature_distributions.png", dpi=160)
    plt.close(fig)


def plot_corr(
    diff: pd.DataFrame,
    name: str,
    out: Path,
    excluded_features: Sequence[str] = (),
):
    import matplotlib.pyplot as plt

    if diff.shape[0] < 2:
        return
    arr = diff.to_numpy(dtype=np.float64)
    masked = np.ma.masked_invalid(arr)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad(color="#d3d3d3")

    fig, ax = plt.subplots(figsize=(12, 10), constrained_layout=True)
    image = ax.imshow(masked, vmin=0, vmax=1, cmap=cmap)
    title = f"{name}: |synthetic correlation - real correlation|"
    if excluded_features:
        title += f"\n(Gray masked cells: {len(excluded_features)} zero-variance feature(s) excluded)"
    ax.set_title(title)
    ax.set_xticks(range(len(diff.columns)), diff.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(diff.index)), diff.index, fontsize=6)
    fig.colorbar(image, ax=ax, label="absolute correlation difference (valid pairs)")
    fig.savefig(out / f"{name}_correlation_difference.png", dpi=160)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-root", help="Project root containing 'preprocessed/' (auto-discovers train/test/label_dict)")
    p.add_argument("--train", help="Path to train_df.(parquet|csv); overrides --data-root")
    p.add_argument("--test", help="Path to test_df.(parquet|csv); overrides --data-root")
    p.add_argument("--npz", help="Path to pre-generated synthetic .npz archive")
    p.add_argument("--run-dir", help="Path to a main2.py run directory (loads cgan_stage_XX.pt & labels.json)")
    p.add_argument("--feature-json", help="Optional feature JSON list; must match artifact feature_columns order")
    p.add_argument("--label-map", help="Path to preprocessing label_dict.json; overrides --data-root")
    p.add_argument("--classes", nargs="+", default=None, help="Class names to evaluate")
    p.add_argument("--real-sample-size", type=int, default=5000, help="Maximum sampled real rows per split/class")
    p.add_argument("--synthetic-sample-size", type=int, default=5000)
    p.add_argument("--batch-rows", type=int, default=131072)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--near-constant-epsilon", type=float, default=1e-6)
    p.add_argument("--histogram-bins", type=int, default=30)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    if args.real_sample_size < 2 or args.synthetic_sample_size < 2:
        p.error("sample sizes must be at least 2")
    if bool(args.npz) == bool(args.run_dir):
        p.error("Specify exactly one synthetic source: either --npz or --run-dir")

    train_path, test_path, is_parquet = resolve_data_paths(args.train, args.test, args.data_root)
    real_ids = resolve_label_ids(args.label_map, args.data_root)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.npz:
        with np.load(args.npz, allow_pickle=False) as npz:
            required = {"X_synth", "y_conditioning", "feature_columns", "class_names"}
            missing = required - set(npz.files)
            if missing:
                raise ValueError(f"NPZ missing required arrays: {sorted(missing)}")
            features = feature_order(npz["feature_columns"], args.feature_json)
            X = np.asarray(npz["X_synth"], dtype=np.float32)
            y = np.asarray(npz["y_conditioning"]).reshape(-1)
            artifact_names = [str(x) for x in npz["class_names"]]
        if X.ndim != 2 or X.shape[1] != len(features) or len(y) != len(X):
            raise ValueError("Invalid NPZ shapes")
        requested = args.classes if args.classes is not None else list(DEFAULT_CLASSES)
        selected = [resolve_name(x, artifact_names) for x in requested]
    else:
        X, y, embedded_features, artifact_names = _load_cgan_from_run_dir(
            run_dir=args.run_dir,
            requested_classes=args.classes,
            n_per_class=args.synthetic_sample_size,
            seed=args.seed,
        )
        features = feature_order(embedded_features, args.feature_json)
        requested = args.classes if args.classes is not None else [
            artifact_names[int(cid)] for cid in sorted(np.unique(y))
        ]
        selected = [resolve_name(x, artifact_names) for x in requested]

    manifest = {
        "train": train_path,
        "test": test_path,
        "is_parquet": is_parquet,
        "npz": args.npz,
        "run_dir": args.run_dir,
        "features": features,
        "classes": selected,
        "real_label_ids": real_ids,
        "seed": args.seed,
        "real_sample_size_per_split": args.real_sample_size,
        "synthetic_sample_size": args.synthetic_sample_size,
        "scipy_available": HAVE_SCIPY,
        "interpretation": "Descriptive diagnostics only; no metric alone proves or disproves mode collapse.",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    all_stats, all_comp, all_corr, multi, corr_summaries, counts = [], [], [], [], [], []
    for index, name in enumerate(selected):
        synth_id = artifact_names.index(name)
        synth_all = X[y == synth_id]
        if len(synth_all) == 0:
            raise ValueError(f"Synthetic source has no samples conditioned on {name}")
        rng = np.random.default_rng(args.seed + index)
        take = min(len(synth_all), args.synthetic_sample_size)
        synth = synth_all[rng.choice(len(synth_all), take, replace=False)]

        real_label_name = resolve_name(name, real_ids.keys())
        real_label_id = real_ids[real_label_name]

        real_parts = []
        for split, path in (("train", train_path), ("test", test_path)):
            sample, seen = sample_real_split(
                path=path,
                is_parquet=is_parquet,
                features=features,
                label_id=real_label_id,
                cap=args.real_sample_size,
                batch_rows=args.batch_rows,
                seed=args.seed + index + (0 if split == "train" else 10_000),
            )
            if len(sample) == 0:
                raise ValueError(f"No finite real rows found for {name} (label={real_label_id}) in {path}")
            real_parts.append(sample)
            counts.append({
                "class": name,
                "source": split,
                "matching_rows_seen": seen,
                "sampled_rows": len(sample),
            })
            all_stats.append(stats_frame(sample, split, name, features))

        real = np.vstack(real_parts)
        all_stats.append(stats_frame(synth, "synthetic", name, features))
        comp = comparison_frame(real, synth, name, features, args.near_constant_epsilon)
        all_comp.append(comp)

        pairs, diff, corr_sum = corr_diagnostics(real, synth, name, features)
        all_corr.append(pairs)
        corr_summaries.append(corr_sum)
        excluded_any = corr_sum["excluded_zero_var_features_any"]
        if excluded_any:
            print(f"[{name}] Excluded {len(excluded_any)} zero-variance feature(s) from correlation metrics: {excluded_any}")

        mv = multivariate(real, synth, name, args.seed + index)
        mv["mean_abs_correlation_diff"] = corr_sum["mean_abs_correlation_diff"]
        mv["valid_correlation_pairs"] = corr_sum["valid_pair_count"]
        mv["excluded_correlation_pairs"] = corr_sum["excluded_pair_count"]
        mv["excluded_zero_var_features"] = excluded_any
        multi.append(mv)

        plot_class(real, synth, name, features, out, args.histogram_bins)
        plot_corr(diff, name, out, excluded_features=excluded_any)

    pd.concat(all_stats, ignore_index=True).to_csv(out / "feature_statistics.csv", index=False)
    pd.concat(all_comp, ignore_index=True).to_csv(out / "feature_comparison.csv", index=False)
    pd.concat(all_corr, ignore_index=True).to_csv(out / "correlation_pairs.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "sample_counts.csv", index=False)

    summary = {
        "multivariate": multi,
        "correlation_diagnostics": corr_summaries,
        "excluded_correlation_features": {
            entry["class"]: entry["excluded_zero_var_features_any"] for entry in corr_summaries
        },
        "flags": pd.concat(all_comp)
        .query("possible_diversity_loss")[["class", "feature", "std_ratio_synth_over_real"]]
        .to_dict("records"),
        "reading_results": [
            "A low synthetic/real standard-deviation ratio is a diversity warning only when real variance is non-trivial.",
            "Range excursions can be legitimate extrapolation; inspect histograms and feature semantics.",
            "Zero-variance features produce NaN correlations that are excluded from aggregate metrics and masked in heatmaps.",
            "Compare classifier performance on held-out real rows before attributing misclassification to the generator.",
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote reports and plots to: {out.resolve()}")


if __name__ == "__main__":
    main()