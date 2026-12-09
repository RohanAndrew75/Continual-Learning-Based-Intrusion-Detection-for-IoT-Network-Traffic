"""Unit tests, smoke tests, synthetic unit benchmark, and NF-UQ-NIDS-v2 real-data CGAN benchmark."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from math import perm
from pathlib import Path
import sys
import tempfile
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(SRC_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyze_top30_synthetic import corr_diagnostics, plot_corr
from main2 import detect_files, detect_pre_dir, load_label_dict
from models.cgan import ConditionalGANTorch, smoke_test
from models.tabular_transforms import (
    DEFAULT_TOP30_ORDER,
    TOP30_FEATURE_SPECS,
    TabularFeatureTransformer,
    ValidationThresholds,
    safe_pearson_correlation,
    validate_generated_samples,
    verify_top30_feature_order,
)

DEFAULT_STREAM_BATCH_ROWS = 65_536


def _synthesize_realistic_multimodal_attack(n: int = 600, seed: int = 42) -> np.ndarray:
    """Create a synthetic benchmark table mimicking skewed, multimodal, categorical & flag Top30 features."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 30), dtype=np.float32)

    for idx, fname in enumerate(DEFAULT_TOP30_ORDER):
        ftype = TOP30_FEATURE_SPECS[fname]["type"]
        if fname == "ICMP_TYPE":
            X[:, idx] = 0.0
        elif ftype == "continuous_skewed":
            raw = np.where(
                rng.random(n) < 0.35,
                0.0,
                np.where(rng.random(n) < 0.7, rng.lognormal(-4.5, 0.8, n), rng.lognormal(-1.2, 0.4, n)),
            )
            X[:, idx] = np.clip(raw, 0.0, 1.0)
        elif ftype == "discrete_count":
            modes = np.array([0.0, 0.25, 0.50, 1.0], dtype=np.float32)
            X[:, idx] = rng.choice(modes, size=n, p=[0.2, 0.45, 0.25, 0.10])
        elif ftype == "categorical":
            cats = np.array([0.023529, 0.066667, 0.003922], dtype=np.float32)
            X[:, idx] = rng.choice(cats, size=n, p=[0.80, 0.15, 0.05])
        elif ftype == "binary_flag":
            flags = np.array([0.007843, 0.070588, 0.094118, 0.078431], dtype=np.float32)
            X[:, idx] = rng.choice(flags, size=n, p=[0.30, 0.25, 0.35, 0.10])

    in_bytes_idx = DEFAULT_TOP30_ORDER.index("IN_BYTES")
    in_pkts_idx = DEFAULT_TOP30_ORDER.index("IN_PKTS")
    X[:, in_pkts_idx] = np.clip(0.85 * X[:, in_bytes_idx] + 0.15 * X[:, in_pkts_idx], 0.0, 1.0)
    return X.astype(np.float32)


def _resolve_benchmark_feature_order(feature_json: Optional[str] = None) -> List[str]:
    """Load exact Top30 feature ordering from JSON and verify 30 unique features."""
    if feature_json is not None:
        path = Path(feature_json)
    else:
        path = PROJECT_ROOT / "src" / "datasets" / "top_30_features.json"
        if not path.is_file():
            path = PROJECT_ROOT / "top_30_features.json"
    if not path.is_file():
        raise FileNotFoundError(f"Top30 feature JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    cols = raw["feature_columns"] if isinstance(raw, dict) and "feature_columns" in raw else raw
    if not isinstance(cols, list) or len(cols) != 30 or len(set(cols)) != 30:
        raise ValueError(f"Expected 30 unique features in {path}, got {len(cols) if isinstance(cols, list) else type(cols)}")
    return [str(c) for c in cols]


def _resolve_training_sources(data_root: str) -> Tuple[List[str], bool]:
    """
    Resolve only training-partition file(s) or shard(s) under `preprocessed/`.
    Never resolves or reads test_df / test shards.
    """
    pre_dir = Path(detect_pre_dir(data_root))

    pq_train = pre_dir / "train_df.parquet"
    if pq_train.is_dir():
        shards = sorted(str(p) for p in pq_train.glob("*.parquet") if p.is_file())
        if not shards:
            raise FileNotFoundError(f"No Parquet shards found inside directory {pq_train}")
        return shards, True
    if pq_train.is_file():
        return [str(pq_train)], True

    pq_shards = sorted(str(p) for p in pre_dir.glob("train_df_*.parquet") if p.is_file())
    if pq_shards:
        return pq_shards, True

    csv_train = pre_dir / "train_df.csv"
    if csv_train.is_dir():
        shards = sorted(str(p) for p in csv_train.glob("*.csv") if p.is_file())
        if not shards:
            raise FileNotFoundError(f"No CSV shards found inside directory {csv_train}")
        return shards, False
    if csv_train.is_file():
        return [str(csv_train)], False

    csv_shards = sorted(str(p) for p in pre_dir.glob("train_df_*.csv") if p.is_file())
    if csv_shards:
        return csv_shards, False

    train_path, _test_path_unused, is_parquet = detect_files(str(pre_dir))
    return [train_path], is_parquet


def _reservoir_update_batch(
    reservoir: np.ndarray,
    filled: int,
    total_seen: int,
    batch: np.ndarray,
    reservoir_cap: int,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    """
    In-place vectorized Vitter's Algorithm R update over a batch of eligible finite class-matching rows.
    Memory remains strictly bounded to O(reservoir_cap + len(batch)).
    """
    n_batch = int(len(batch))
    if n_batch == 0:
        return filled, total_seen

    if filled < reservoir_cap:
        take = min(n_batch, reservoir_cap - filled)
        reservoir[filled : filled + take] = batch[:take]
        filled += take
        total_seen += take
        batch = batch[take:]

    rem = int(len(batch))
    if rem > 0:
        highs = np.arange(total_seen + 1, total_seen + rem + 1, dtype=np.int64)
        slots = rng.integers(0, highs)
        hit_indices = np.nonzero(slots < reservoir_cap)[0]
        for idx_in_batch in hit_indices:
            reservoir[int(slots[idx_in_batch])] = batch[idx_in_batch]
        total_seen += rem

    return filled, total_seen


def reservoir_sample_class_from_training_stream(
    train_sources: Sequence[str],
    is_parquet: bool,
    feature_cols: Sequence[str],
    class_id: int,
    reservoir_cap: int,
    seed: int = 42,
    batch_rows: int = DEFAULT_STREAM_BATCH_ROWS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Stream through the entire class-filtered training dataset (all row groups / chunks /
    shards) and maintain a fixed-capacity uniform reservoir sample using Algorithm R.

    Distinguishes:
      - total_class_matching_records_scanned: every record matching `class_id`
      - finite_class_matching_records: matching records with all-finite feature values
      - reservoir_retained_count: records retained in the final bounded reservoir
    """
    if reservoir_cap < 2:
        raise ValueError(f"reservoir_cap must be >= 2, got {reservoir_cap}")
    if batch_rows < 1:
        raise ValueError(f"batch_rows must be >= 1, got {batch_rows}")
    if not train_sources:
        raise ValueError("train_sources must not be empty")

    for src in train_sources:
        if "test" in Path(src).name.casefold():
            raise ValueError(f"Refusing to sample from potential test source: {src}")

    rng = np.random.default_rng(int(seed))
    n_features = len(feature_cols)
    reservoir = np.empty((int(reservoir_cap), n_features), dtype=np.float32)
    filled = 0
    total_class_matching_records_scanned = 0
    finite_class_matching_records = 0
    scanned_files: List[str] = []

    if is_parquet:
        import pyarrow.dataset as ds

        dataset = ds.dataset(list(train_sources), format="parquet")
        schema_names = set(dataset.schema.names)
        missing = [c for c in ["label", *feature_cols] if c not in schema_names]
        if missing:
            raise ValueError(f"Parquet training dataset missing required columns: {missing}")

        scanned_files = [str(f) for f in dataset.files] if getattr(dataset, "files", None) else [str(s) for s in train_sources]
        scanner = dataset.scanner(
            columns=list(feature_cols),
            filter=ds.field("label") == int(class_id),
            batch_size=int(batch_rows),
            use_threads=True,
        )
        # Iterate over the entire scanner stream until exhaustion (no early cap break)
        for record_batch in scanner.to_batches():
            frame = record_batch.to_pandas(types_mapper=None)
            if frame.empty:
                continue
            values = frame.to_numpy(dtype=np.float32, copy=True)
            total_class_matching_records_scanned += int(len(values))
            finite_mask = np.isfinite(values).all(axis=1)
            filled, finite_class_matching_records = _reservoir_update_batch(
                reservoir=reservoir,
                filled=filled,
                total_seen=finite_class_matching_records,
                batch=values[finite_mask],
                reservoir_cap=int(reservoir_cap),
                rng=rng,
            )
    else:
        usecols = ["label", *feature_cols]
        for src in train_sources:
            scanned_files.append(str(src))
            # Read every chunk to EOF (no early cap break)
            for chunk in pd.read_csv(src, usecols=usecols, chunksize=int(batch_rows), low_memory=True):
                chunk["label"] = pd.to_numeric(chunk["label"], errors="coerce")
                chunk = chunk[chunk["label"] == int(class_id)]
                if chunk.empty:
                    continue
                values = chunk[list(feature_cols)].to_numpy(dtype=np.float32, copy=True)
                total_class_matching_records_scanned += int(len(values))
                finite_mask = np.isfinite(values).all(axis=1)
                filled, finite_class_matching_records = _reservoir_update_batch(
                    reservoir=reservoir,
                    filled=filled,
                    total_seen=finite_class_matching_records,
                    batch=values[finite_mask],
                    reservoir_cap=int(reservoir_cap),
                    rng=rng,
                )

    sampled_pool = reservoir[:filled].copy()
    diagnostics: Dict[str, Any] = {
        "class_id": int(class_id),
        "sampling_method": "reservoir_algorithm_r_full_stream",
        "sampling_seed": int(seed),
        "reservoir_capacity": int(reservoir_cap),
        "total_class_matching_records_scanned": int(total_class_matching_records_scanned),
        "finite_class_matching_records": int(finite_class_matching_records),
        "non_finite_class_matching_records_excluded": int(
            total_class_matching_records_scanned - finite_class_matching_records
        ),
        "reservoir_retained_count": int(filled),
        "complete_training_stream_scanned": True,
        "files_or_shards_scanned": int(len(scanned_files)),
        "scanned_training_files": scanned_files,
        "test_data_used": False,
    }
    return sampled_pool, diagnostics


def prepare_disjoint_train_val_splits(
    X_pool: np.ndarray,
    train_samples_per_class: int,
    val_samples_per_class: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Partition a sampled reservoir pool into training and validation subsets using a
    reproducible random permutation over reservoir row indices.

    Guarantees disjoint sampled reservoir row indices (`train_val_disjoint=True`),
    without claiming feature-value uniqueness if duplicate feature vectors exist in the
    underlying dataset.
    """
    if len(X_pool) < 4:
        raise ValueError(f"Insufficient finite training rows ({len(X_pool)}) to form disjoint train/val splits")

    needed_total = int(train_samples_per_class + val_samples_per_class)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(X_pool))

    if len(X_pool) < needed_total:
        raise ValueError(
            f"Insufficient finite training rows for the requested benchmark split: "
            f"available={len(X_pool)}, "
            f"requested_train={train_samples_per_class}, "
            f"requested_validation={val_samples_per_class}, "
            f"required_total={needed_total}. "
            f"Increase the reservoir capacity or reduce the requested sample counts."
        )
    train_idx = perm[:int(train_samples_per_class)]
    val_idx = perm[
        int(train_samples_per_class):needed_total
        ]

    overlap_indices = set(train_idx.tolist()) & set(val_idx.tolist())
    if overlap_indices:
        raise AssertionError(f"Train and validation reservoir row indices overlap: {len(overlap_indices)} shared indices")

    X_train = X_pool[train_idx].copy()
    X_val = X_pool[val_idx].copy()

    split_diagnostics: Dict[str, Any] = {
        "split_seed": int(seed),
        "requested_train_samples": int(train_samples_per_class),
        "requested_val_samples": int(val_samples_per_class),
        "train_samples": int(len(X_train)),
        "val_samples": int(len(X_val)),
        "train_val_disjoint": True,
        "disjointness_scope": "sampled_reservoir_row_indices",
        "overlap_index_count": 0,
        "disjointness_note": (
            "train_val_disjoint=True guarantees disjoint sampled reservoir row indices; "
            "duplicate feature vectors present in the underlying dataset may still appear in both subsets."
        ),
    }
    return X_train, X_val, split_diagnostics


def run_real_data_comparison_benchmark(
    data_root: str,
    classes: Sequence[str],
    output_dir: str,
    train_samples_per_class: int = 2000,
    val_samples_per_class: int = 2000,
    reservoir_size: Optional[int] = None,
    batch_rows: int = DEFAULT_STREAM_BATCH_ROWS,
    epochs: int = 8,
    batch_size: int = 128,
    noise_dim: int = 32,
    min_units: int = 128,
    g_layers: int = 3,
    d_layers: int = 3,
    lr: float = 1e-3,
    seed: int = 42,
    feature_json: Optional[str] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Compare baseline Sigmoid CGAN vs. revised Feature-Aware CGAN on actual NF-UQ-NIDS-v2
    training and held-out validation splits obtained via full-stream reservoir sampling
    over the training partition only (test_df is never accessed or trained on).

    Enforces identical:
      - real training samples
      - held-out real validation samples
      - random seed
      - generated sample count
      - feature column ordering
    """
    out_path = Path(output_dir)
    if out_path.exists() and any(out_path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_path}. "
            "Supply a fresh --output-dir or pass overwrite=True."
        )
    out_path.mkdir(parents=True, exist_ok=True)

    pre_dir = detect_pre_dir(data_root)
    train_sources, is_parquet = _resolve_training_sources(data_root)
    full_name_to_id = load_label_dict(pre_dir)
    feature_cols = _resolve_benchmark_feature_order(feature_json)

    by_casefold = {k.strip().casefold(): k for k in full_name_to_id.keys()}
    resolved_classes: List[str] = []
    for raw_cls in classes:
        key = raw_cls.strip().casefold()
        if key not in by_casefold:
            raise ValueError(f"Class {raw_cls!r} not found in label_dict.json. Available: {sorted(full_name_to_id.keys())}")
        resolved_classes.append(by_casefold[key])

    needed_total = int(train_samples_per_class + val_samples_per_class)
    effective_reservoir_cap = max(needed_total, int(reservoir_size)) if reservoir_size is not None else needed_total

    num_classes = len(full_name_to_id)
    per_class_rows: List[Dict[str, Any]] = []
    per_feature_rows: List[Dict[str, Any]] = []
    sampling_diagnostics_by_class: Dict[str, Dict[str, Any]] = {}

    for cls_offset, cls_name in enumerate(resolved_classes):
        class_id = int(full_name_to_id[cls_name])
        class_sampling_seed = int(seed + cls_offset)
        class_split_seed = int(seed + 10_000 + cls_offset)

        # Stream across the ENTIRE class-filtered training dataset (never test_df)
        X_pool, sample_diag = reservoir_sample_class_from_training_stream(
            train_sources=train_sources,
            is_parquet=is_parquet,
            feature_cols=feature_cols,
            class_id=class_id,
            reservoir_cap=effective_reservoir_cap,
            seed=class_sampling_seed,
            batch_rows=batch_rows,
        )
        X_train, X_val, split_diag = prepare_disjoint_train_val_splits(
            X_pool=X_pool,
            train_samples_per_class=train_samples_per_class,
            val_samples_per_class=val_samples_per_class,
            seed=class_split_seed,
        )

        combined_diag = {
            "class": cls_name,
            **sample_diag,
            **split_diag,
        }
        sampling_diagnostics_by_class[cls_name] = combined_diag

        y_train = np.full(len(X_train), class_id, dtype=np.int64)
        n_eval_samples = int(len(X_val))

        effective_batch = min(int(batch_size), len(X_train))
        common_kwargs = dict(
            x_dim=len(feature_cols),
            num_classes=num_classes,
            noise_dim=noise_dim,
            min_units=min_units,
            g_layers=g_layers,
            d_layers=d_layers,
            batch_size=effective_batch,
            lr=lr,
            seed=seed,
            feature_names=feature_cols,
        )

        # 1. Baseline Sigmoid CGAN
        sig_gan = ConditionalGANTorch(**common_kwargs, output_activation="sigmoid")
        sig_gan.train(X_train, y_train, epochs=epochs, verbose=False)
        torch.manual_seed(seed)
        np.random.seed(seed)
        sig_synth = sig_gan.generate(np.array([class_id], dtype=np.int64), per_label=n_eval_samples)
        sig_report = validate_generated_samples(
            X_synth=sig_synth,
            X_real_val=X_val,
            transformer=None,
            feature_names=feature_cols,
        )

        # 2. Revised Feature-Aware CGAN (identical X_train, X_val, seed, sample count, feature order)
        rev_gan = ConditionalGANTorch(**common_kwargs, output_activation="feature_aware")
        rev_gan.train(X_train, y_train, epochs=epochs, verbose=False)
        torch.manual_seed(seed)
        np.random.seed(seed)
        rev_synth = rev_gan.generate(np.array([class_id], dtype=np.int64), per_label=n_eval_samples)
        rev_report = validate_generated_samples(
            X_synth=rev_synth,
            X_real_val=X_val,
            transformer=rev_gan.transformer,
            feature_names=feature_cols,
        )

        for model_label, rep in (("sigmoid", sig_report), ("feature_aware", rev_report)):
            v = rep["valid"]
            q = rep["quality_assessment"]
            per_class_rows.append({
                "class": cls_name,
                "class_id": class_id,
                "model": model_label,
                "total_class_matching_records_scanned": combined_diag["total_class_matching_records_scanned"],
                "finite_class_matching_records": combined_diag["finite_class_matching_records"],
                "reservoir_retained_count": combined_diag["reservoir_retained_count"],
                "files_or_shards_scanned": combined_diag["files_or_shards_scanned"],
                "complete_training_stream_scanned": combined_diag["complete_training_stream_scanned"],
                "sampling_seed": combined_diag["sampling_seed"],
                "train_samples": int(len(X_train)),
                "val_samples": n_eval_samples,
                "train_val_disjoint": combined_diag["train_val_disjoint"],
                "disjointness_scope": combined_diag["disjointness_scope"],
                "generated_samples": n_eval_samples,
                "seed": int(seed),
                "structurally_valid": bool(v["is_valid"]),
                "out_of_range_count": int(v["out_of_range_count"]),
                "invalid_categorical_count": len(v["invalid_categorical_features"]),
                "invalid_flag_count": len(v["invalid_flag_features"]),
                "statistically_representative": q["statistically_representative"],
                "mean_std_ratio": q["std_ratios"]["mean"],
                "median_std_ratio": q["std_ratios"]["median"],
                "mean_wasserstein_1": q["wasserstein_distance"]["mean"],
                "max_wasserstein_1": q["wasserstein_distance"]["max"],
                "correlation_mae": q["correlation_similarity"]["correlation_mae"],
                "correlation_similarity_score": q["correlation_similarity"]["correlation_similarity_score"],
                "valid_correlation_pairs": q["correlation_similarity"]["valid_pair_count"],
                "excluded_correlation_pairs": q["correlation_similarity"]["excluded_pair_count"],
                "duplicate_rate": q["feature_diversity"]["duplicate_rate"],
                "collapsed_feature_count": len(q["feature_diversity"]["collapsed_features"]),
                "naturally_low_variance_count": len(q["feature_diversity"]["naturally_low_variance_features"]),
            })

        sig_pf = {r["feature"]: r for r in sig_report["per_feature"]}
        rev_pf = {r["feature"]: r for r in rev_report["per_feature"]}
        for fname in feature_cols:
            sf = sig_pf[fname]
            rf = rev_pf[fname]
            sig_w1 = sf["wasserstein_1"]
            rev_w1 = rf["wasserstein_1"]
            per_feature_rows.append({
                "class": cls_name,
                "feature": fname,
                "feature_type": rf["feature_type"],
                "naturally_low_variance": rf["naturally_low_variance"],
                "real_val_mean": rf["real_mean"],
                "real_val_std": rf["real_std"],
                "sigmoid_mean": sf["synth_mean"],
                "sigmoid_std": sf["synth_std"],
                "sigmoid_std_ratio": sf["std_ratio"],
                "sigmoid_wasserstein_1": sig_w1,
                "revised_mean": rf["synth_mean"],
                "revised_std": rf["synth_std"],
                "revised_std_ratio": rf["std_ratio"],
                "revised_wasserstein_1": rev_w1,
                "revised_invalid_discrete_rate": rf["invalid_discrete_rate"],
                "wasserstein_1_improvement": (
                    float(sig_w1 - rev_w1)
                    if (sig_w1 is not None and rev_w1 is not None)
                    else None
                ),
            })

    per_class_df = pd.DataFrame(per_class_rows)
    per_feature_df = pd.DataFrame(per_feature_rows)
    per_class_df.to_csv(out_path / "per_class_comparison.csv", index=False)
    per_feature_df.to_csv(out_path / "per_feature_comparison.csv", index=False)

    summary = {
        "protocol": "full_stream_reservoir_heldout_train_split__no_test_data_used",
        "data_root": str(data_root),
        "train_sources": list(train_sources),
        "complete_training_stream_scanned": True,
        "test_data_used": False,
        "seed": int(seed),
        "feature_count": len(feature_cols),
        "feature_order": feature_cols,
        "classes": resolved_classes,
        "sampling_diagnostics": sampling_diagnostics_by_class,
        "per_class_results": per_class_rows,
        "methodological_note": (
            "Reservoir sampling (Algorithm R) provides reproducible uniform coverage across "
            "all finite class-matching records in the complete training stream without loading "
            "all rows into memory. train_val_disjoint=True guarantees disjoint sampled reservoir "
            "row indices between training and validation subsets, though duplicate feature vectors "
            "present in the underlying training dataset can still occur in both subsets."
        ),
    }
    (out_path / "real_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class TestRevisedFeatureAwareCGAN(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.top30_names = _resolve_benchmark_feature_order()

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_01_top30_feature_ordering_and_roundtrip_preserved(self) -> None:
        verification = verify_top30_feature_order()
        self.assertTrue(verification["exact_match"])
        self.assertEqual(verification["count"], 30)
        self.assertEqual(verification["unique_count"], 30)
        self.assertEqual(list(DEFAULT_TOP30_ORDER), self.top30_names)

        for fname in DEFAULT_TOP30_ORDER:
            self.assertIn(fname, TOP30_FEATURE_SPECS)
            self.assertIn(
                TOP30_FEATURE_SPECS[fname]["type"],
                {"continuous_skewed", "discrete_count", "categorical", "binary_flag"},
            )

        permuted_names = list(reversed(self.top30_names))
        X_default = _synthesize_realistic_multimodal_attack(n=64, seed=17)
        X_perm = X_default[:, ::-1].copy()
        tf = TabularFeatureTransformer(x_dim=30, feature_names=permuted_names, seed=17)
        tf.fit(X_perm)
        encoded = tf.transform(X_perm)
        decoded = tf.inverse_transform(encoded)
        self.assertEqual(decoded.shape, X_perm.shape)
        self.assertEqual([spec.name for spec in tf.column_specs], permuted_names)
        icmp_perm_idx = permuted_names.index("ICMP_TYPE")
        np.testing.assert_allclose(decoded[:, icmp_perm_idx], X_perm[:, icmp_perm_idx], atol=1e-6)

    def test_02_smoke_test(self) -> None:
        smoke_test()

    def test_03_validity_separated_from_statistical_quality_and_codebooks(self) -> None:
        X = _synthesize_realistic_multimodal_attack(n=400, seed=11)
        y = np.full(len(X), 16, dtype=np.int64)

        gan = ConditionalGANTorch(
            x_dim=30,
            num_classes=20,
            noise_dim=32,
            min_units=64,
            g_layers=3,
            d_layers=3,
            batch_size=64,
            lr=1e-3,
            seed=11,
            output_activation="feature_aware",
            feature_names=self.top30_names,
        )
        gan.train(X, y, epochs=4, verbose=False)
        synth = gan.generate(np.array([16]), per_label=200)

        no_ref_report = validate_generated_samples(synth, X_real_val=None, transformer=gan.transformer)
        self.assertTrue(no_ref_report["valid"]["is_valid"])
        self.assertIsNone(no_ref_report["quality_assessment"]["statistically_representative"])

        proto_idx = DEFAULT_TOP30_ORDER.index("PROTOCOL")
        flag_idx = DEFAULT_TOP30_ORDER.index("TCP_FLAGS")
        valid_protocols = np.unique(np.round(X[:, proto_idx], 6))
        for gp in np.unique(np.round(synth[:, proto_idx], 6)):
            self.assertTrue(np.any(np.isclose(gp, valid_protocols, atol=1e-4)))
        valid_flags = np.unique(np.round(X[:, flag_idx], 6))
        for gf in np.unique(np.round(synth[:, flag_idx], 6)):
            self.assertTrue(np.any(np.isclose(gf, valid_flags, atol=1e-4)))

        val_report = gan.validate_generated_samples(np.array([16]), per_label=200, X_real_val=X)
        self.assertTrue(val_report["valid"]["is_valid"])
        self.assertTrue(val_report["quality_assessment"]["statistically_representative"])
        self.assertIn("ICMP_TYPE", val_report["quality_assessment"]["feature_diversity"]["naturally_low_variance_features"])
        self.assertEqual(val_report["quality_assessment"]["feature_diversity"]["collapsed_features"], [])

        collapsed_synth = np.full((100, 30), 0.5, dtype=np.float32)
        collapsed_synth[:, DEFAULT_TOP30_ORDER.index("ICMP_TYPE")] = 0.0
        bad_qual = validate_generated_samples(collapsed_synth, X_real_val=X, feature_names=self.top30_names)
        self.assertTrue(bad_qual["valid"]["is_valid"])
        self.assertFalse(bad_qual["quality_assessment"]["statistically_representative"])
        self.assertGreater(len(bad_qual["quality_assessment"]["feature_diversity"]["collapsed_features"]), 0)

        strict = ValidationThresholds(max_wasserstein_1=1e-5)
        strict_rep = validate_generated_samples(synth, X_real_val=X, transformer=gan.transformer, thresholds=strict)
        self.assertTrue(strict_rep["valid"]["is_valid"])
        self.assertFalse(strict_rep["quality_assessment"]["statistically_representative"])

    def test_04_save_load_and_incompatible_checkpoint_rejection(self) -> None:
        X = _synthesize_realistic_multimodal_attack(n=256, seed=21)
        y = np.full(len(X), 12, dtype=np.int64)

        gan = ConditionalGANTorch(
            x_dim=30,
            num_classes=20,
            noise_dim=32,
            min_units=64,
            batch_size=64,
            seed=21,
            output_activation="feature_aware",
            feature_names=self.top30_names,
        )
        gan.train(X, y, epochs=2, verbose=False)
        ckpt_path = self.tmp_path / "cgan_stage_12.pt"
        gan.save(ckpt_path)

        reloaded = ConditionalGANTorch(
            x_dim=30,
            num_classes=20,
            noise_dim=32,
            min_units=64,
            batch_size=64,
            seed=21,
            output_activation="feature_aware",
            feature_names=self.top30_names,
        )
        reloaded.load(ckpt_path)
        torch.manual_seed(99)
        np.random.seed(99)
        s1 = gan.generate(np.array([12]), per_label=10)
        torch.manual_seed(99)
        np.random.seed(99)
        s2 = reloaded.generate(np.array([12]), per_label=10)
        np.testing.assert_allclose(s1, s2, rtol=1e-6, atol=1e-6)

        with self.assertRaises(ValueError):
            ConditionalGANTorch(x_dim=30, num_classes=20, output_activation="sigmoid").load(ckpt_path)

        reversed_names = list(reversed(self.top30_names))
        with self.assertRaises(ValueError):
            ConditionalGANTorch(
                x_dim=30, num_classes=20, output_activation="feature_aware", feature_names=reversed_names
            ).load(ckpt_path)

        legacy_path = self.tmp_path / "legacy_v1.pt"
        legacy_gan = ConditionalGANTorch(
            x_dim=30, num_classes=20, output_activation="linear", clamp_outputs=True
        )
        torch.save({"G": legacy_gan.G.state_dict(), "D": legacy_gan.D.state_dict()}, legacy_path)
        with self.assertRaises(ValueError):
            ConditionalGANTorch(x_dim=30, num_classes=20, output_activation="linear").load(legacy_path)
        ConditionalGANTorch(x_dim=30, num_classes=20, output_activation="linear").load(
            legacy_path, allow_legacy_checkpoint=True
        )

    def test_05_zero_variance_safe_correlation_and_analyzer_masking(self) -> None:
        X_real = _synthesize_realistic_multimodal_attack(n=100, seed=5)
        X_synth = _synthesize_realistic_multimodal_attack(n=100, seed=6)
        icmp_idx = DEFAULT_TOP30_ORDER.index("ICMP_TYPE")
        in_bytes_idx = DEFAULT_TOP30_ORDER.index("IN_BYTES")
        in_pkts_idx = DEFAULT_TOP30_ORDER.index("IN_PKTS")

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            corr, zero_idx = safe_pearson_correlation(X_real)
            pairs_df, diff_df, corr_sum = corr_diagnostics(X_real, X_synth, "Shellcode", self.top30_names)
            plot_corr(diff_df, "Shellcode", self.tmp_path, excluded_features=corr_sum["excluded_zero_var_features_any"])

        self.assertIn(icmp_idx, zero_idx)
        self.assertTrue(np.isnan(corr[icmp_idx, 0]))
        self.assertTrue(np.isfinite(corr[in_bytes_idx, in_pkts_idx]))

        icmp_rows = pairs_df[(pairs_df["feature_a"] == "ICMP_TYPE") | (pairs_df["feature_b"] == "ICMP_TYPE")]
        self.assertEqual(len(icmp_rows), 29)
        self.assertTrue(icmp_rows["absolute_difference"].isna().all())
        self.assertFalse(icmp_rows["valid_pair"].any())
        self.assertEqual(corr_sum["excluded_pair_count"], 29)
        self.assertEqual(corr_sum["valid_pair_count"], 435 - 29)
        self.assertIn("ICMP_TYPE", corr_sum["excluded_zero_var_features_any"])
        self.assertTrue((self.tmp_path / "Shellcode_correlation_difference.png").is_file())

    def test_06_sigmoid_vs_revised_benchmark_same_data_and_seed(self) -> None:
        X_train = _synthesize_realistic_multimodal_attack(n=512, seed=42)
        X_val = _synthesize_realistic_multimodal_attack(n=512, seed=43)
        y_train = np.full(len(X_train), 16, dtype=np.int64)

        common_kwargs = dict(
            x_dim=30,
            num_classes=20,
            noise_dim=32,
            min_units=128,
            g_layers=3,
            d_layers=3,
            batch_size=128,
            lr=1e-3,
            seed=42,
        )

        # 1. Sigmoid CGAN training and generation
        sig_gan = ConditionalGANTorch(**common_kwargs, output_activation="sigmoid")
        sig_gan.train(X_train, y_train, epochs=4, verbose=False)
        sig_synth = sig_gan.generate(np.array([16]), per_label=512)
        self.assertEqual(sig_synth.shape, (512, 30))
        self.assertEqual(sig_synth.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(sig_synth)))
        sig_report = validate_generated_samples(sig_synth, X_real_val=X_val, feature_names=self.top30_names)

        # 2. Revised Feature-Aware CGAN training and generation
        rev_gan = ConditionalGANTorch(
            **common_kwargs,
            output_activation="feature_aware",
            feature_names=self.top30_names,
        )
        rev_gan.train(X_train, y_train, epochs=4, verbose=False)
        self.assertIsNotNone(rev_gan.transformer)
        self.assertTrue(rev_gan.transformer.fitted)
        rev_synth = rev_gan.generate(np.array([16]), per_label=512)
        self.assertEqual(rev_synth.shape, (512, 30))
        self.assertEqual(rev_synth.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(rev_synth)))
        rev_report = validate_generated_samples(
            rev_synth,
            X_real_val=X_val,
            transformer=rev_gan.transformer,
            feature_names=self.top30_names,
        )

        # Verify both reports are produced and check structural validity independently of statistical quality
        for report in (sig_report, rev_report):
            self.assertIsInstance(report, dict)
            self.assertIn("valid", report)
            self.assertIn("quality_assessment", report)
            self.assertTrue(report["valid"]["is_valid"])
            self.assertTrue(report["valid"]["finite_values"])
            self.assertTrue(report["valid"]["in_permitted_range"])
            self.assertIsInstance(report["quality_assessment"]["statistically_representative"], bool)
            w1_mean = report["quality_assessment"]["wasserstein_distance"]["mean"]
            self.assertIsNotNone(w1_mean)
            self.assertTrue(np.isfinite(w1_mean))

    def test_07_reservoir_sampling_scans_beyond_initial_rows_and_across_shards(self) -> None:
        # Construct two shards with strong temporal/session shift:
        # Shard 1 (first 400 matching rows): all feature values = 0.10
        # Shard 2 (next 1,600 matching rows): all feature values = 0.90
        # Plus non-target class rows (label=0) interleaved to verify filtering.
        shard1 = self.tmp_path / "train_df_part1.csv"
        shard2 = self.tmp_path / "train_df_part2.csv"

        early_target = np.full((400, 30), 0.10, dtype=np.float32)
        early_other = np.full((200, 30), 0.50, dtype=np.float32)
        df1 = pd.DataFrame(np.vstack([early_target, early_other]), columns=self.top30_names)
        df1.insert(0, "label", [1] * 400 + [0] * 200)
        df1.to_csv(shard1, index=False)

        late_target = np.full((1600, 30), 0.90, dtype=np.float32)
        late_other = np.full((300, 30), 0.50, dtype=np.float32)
        df2 = pd.DataFrame(np.vstack([late_target, late_other]), columns=self.top30_names)
        df2.insert(0, "label", [1] * 1600 + [0] * 300)
        df2.to_csv(shard2, index=False)

        sample, diag = reservoir_sample_class_from_training_stream(
            train_sources=[str(shard1), str(shard2)],
            is_parquet=False,
            feature_cols=self.top30_names,
            class_id=1,
            reservoir_cap=100,
            seed=42,
            batch_rows=128,
        )

        self.assertEqual(sample.shape, (100, 30))
        self.assertEqual(diag["total_class_matching_records_scanned"], 2000)
        self.assertEqual(diag["finite_class_matching_records"], 2000)
        self.assertEqual(diag["non_finite_class_matching_records_excluded"], 0)
        self.assertEqual(diag["reservoir_retained_count"], 100)
        self.assertEqual(diag["files_or_shards_scanned"], 2)
        self.assertTrue(diag["complete_training_stream_scanned"])
        self.assertFalse(diag["test_data_used"])

        late_fraction = float(np.mean(np.isclose(sample[:, 0], 0.90, atol=1e-5)))
        early_fraction = float(np.mean(np.isclose(sample[:, 0], 0.10, atol=1e-5)))
        self.assertGreater(late_fraction, 0.50)
        self.assertGreater(early_fraction, 0.0)
        self.assertFalse(np.any(np.isclose(sample[:, 0], 0.50, atol=1e-5)))

    def test_08_reservoir_sampling_bounded_capacity_and_seed_behavior(self) -> None:
        csv_path = self.tmp_path / "train_df.csv"
        n_rows = 12_000
        rng = np.random.default_rng(7)
        X_large = rng.random((n_rows, 30), dtype=np.float32)
        # Embed unique row index in column 0 to verify reservoir row-index disjointness
        X_large[:, 0] = np.arange(n_rows, dtype=np.float32) / float(n_rows)
        df = pd.DataFrame(X_large, columns=self.top30_names)
        df.insert(0, "label", 3)
        df.to_csv(csv_path, index=False)
        del X_large, df

        reservoir_cap = 64
        # Informational Python-heap allocation diagnostic only (does not capture all native NumPy/pandas buffers)
        tracemalloc.start()
        s_seed42_a, diag_a = reservoir_sample_class_from_training_stream(
            train_sources=[str(csv_path)],
            is_parquet=False,
            feature_cols=self.top30_names,
            class_id=3,
            reservoir_cap=reservoir_cap,
            seed=42,
            batch_rows=512,
        )
        _current_py_bytes, _peak_py_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Verify fixed reservoir capacity, dimensions, and complete stream coverage
        self.assertEqual(diag_a["reservoir_capacity"], reservoir_cap)
        self.assertEqual(diag_a["reservoir_retained_count"], reservoir_cap)
        self.assertEqual(s_seed42_a.shape, (reservoir_cap, 30))
        self.assertEqual(s_seed42_a.nbytes, reservoir_cap * 30 * 4)
        self.assertEqual(diag_a["total_class_matching_records_scanned"], n_rows)
        self.assertEqual(diag_a["finite_class_matching_records"], n_rows)

        # Identical seed -> identical sampled pool
        s_seed42_b, diag_b = reservoir_sample_class_from_training_stream(
            train_sources=[str(csv_path)],
            is_parquet=False,
            feature_cols=self.top30_names,
            class_id=3,
            reservoir_cap=reservoir_cap,
            seed=42,
            batch_rows=512,
        )
        np.testing.assert_array_equal(s_seed42_a, s_seed42_b)
        self.assertEqual(diag_a, diag_b)

        # Different seed -> different sampled pool
        s_seed999, _ = reservoir_sample_class_from_training_stream(
            train_sources=[str(csv_path)],
            is_parquet=False,
            feature_cols=self.top30_names,
            class_id=3,
            reservoir_cap=reservoir_cap,
            seed=999,
            batch_rows=512,
        )
        self.assertFalse(np.array_equal(s_seed42_a, s_seed999))

        # Verify sampled reservoir row-index disjointness
        X_train, X_val, split_diag = prepare_disjoint_train_val_splits(
            X_pool=s_seed42_a,
            train_samples_per_class=32,
            val_samples_per_class=32,
            seed=100,
        )
        self.assertTrue(split_diag["train_val_disjoint"])
        self.assertEqual(split_diag["disjointness_scope"], "sampled_reservoir_row_indices")
        self.assertEqual(split_diag["overlap_index_count"], 0)
        train_row_ids = set(np.round(X_train[:, 0], 7).tolist())
        val_row_ids = set(np.round(X_val[:, 0], 7).tolist())
        self.assertEqual(len(train_row_ids), 32)
        self.assertEqual(len(val_row_ids), 32)
        self.assertTrue(train_row_ids.isdisjoint(val_row_ids))

    def test_09_real_data_comparison_mode_uses_only_training_data_and_succeeds(self) -> None:
        pre_dir = self.tmp_path / "preprocessed"
        pre_dir.mkdir(parents=True, exist_ok=True)
        label_map = {"Benign": 0, "xss": 1, "Shellcode": 2}
        (pre_dir / "label_dict.json").write_text(json.dumps(label_map), encoding="utf-8")

        X_xss = _synthesize_realistic_multimodal_attack(n=300, seed=101)
        X_xss[:, 0] = np.linspace(0.0, 0.99, 300, dtype=np.float32)
        X_shc = _synthesize_realistic_multimodal_attack(n=300, seed=202)
        X_shc[:, 0] = np.linspace(0.001, 0.999, 300, dtype=np.float32)

        df_xss = pd.DataFrame(X_xss, columns=self.top30_names)
        df_xss.insert(0, "label", 1)
        df_shc = pd.DataFrame(X_shc, columns=self.top30_names)
        df_shc.insert(0, "label", 2)
        pd.concat([df_xss, df_shc], ignore_index=True).to_csv(pre_dir / "train_df.csv", index=False)

        sentinel_test = pre_dir / "test_df.csv"
        sentinel_test.write_text("CORRUPT_SENTINEL_DO_NOT_READ", encoding="utf-8")

        bench_out = self.tmp_path / "real_benchmark_out"
        real_read_csv = pd.read_csv

        def _guarded_read_csv(filepath_or_buffer, *args, **kwargs):
            if "test_df" in str(filepath_or_buffer):
                raise AssertionError(f"Benchmark attempted to read test file: {filepath_or_buffer}")
            return real_read_csv(filepath_or_buffer, *args, **kwargs)

        with patch("pandas.read_csv", side_effect=_guarded_read_csv):
            summary = run_real_data_comparison_benchmark(
                data_root=str(self.tmp_path),
                classes=["xss", "Shellcode"],
                output_dir=str(bench_out),
                train_samples_per_class=100,
                val_samples_per_class=100,
                batch_rows=64,
                epochs=2,
                batch_size=32,
                seed=42,
            )

        self.assertFalse(summary["test_data_used"])
        self.assertTrue(summary["complete_training_stream_scanned"])
        self.assertEqual(summary["feature_order"], self.top30_names)

        for cls_name in ("xss", "Shellcode"):
            diag = summary["sampling_diagnostics"][cls_name]
            self.assertEqual(diag["total_class_matching_records_scanned"], 300)
            self.assertEqual(diag["finite_class_matching_records"], 300)
            self.assertEqual(diag["reservoir_retained_count"], 200)
            self.assertEqual(diag["train_samples"], 100)
            self.assertEqual(diag["val_samples"], 100)
            self.assertTrue(diag["train_val_disjoint"])
            self.assertEqual(diag["disjointness_scope"], "sampled_reservoir_row_indices")
            self.assertTrue(diag["complete_training_stream_scanned"])
            self.assertFalse(diag["test_data_used"])

        self.assertTrue((bench_out / "per_class_comparison.csv").is_file())
        self.assertTrue((bench_out / "per_feature_comparison.csv").is_file())
        self.assertTrue((bench_out / "real_benchmark_summary.json").is_file())

        per_cls = pd.read_csv(bench_out / "per_class_comparison.csv")
        per_feat = pd.read_csv(bench_out / "per_feature_comparison.csv")
        self.assertEqual(len(per_cls), 4)
        self.assertEqual(len(per_feat), 60)
        self.assertTrue(per_cls["structurally_valid"].all())
        self.assertTrue(per_cls["train_val_disjoint"].all())
        self.assertTrue(per_cls["complete_training_stream_scanned"].all())

    def test_10_non_finite_matching_rows_counted_but_excluded_from_reservoir(self) -> None:
        # 120 finite matching rows + 30 non-finite matching rows (NaN/inf) + 50 non-matching class rows
        X_finite = _synthesize_realistic_multimodal_attack(n=120, seed=55)
        X_non_finite = _synthesize_realistic_multimodal_attack(n=30, seed=56)
        X_non_finite[:15, 0] = np.nan
        X_non_finite[15:, 3] = np.inf
        X_other = _synthesize_realistic_multimodal_attack(n=50, seed=57)

        X_all = np.vstack([X_finite, X_non_finite, X_other])
        y_all = np.array([4] * 120 + [4] * 30 + [0] * 50, dtype=np.int64)
        df = pd.DataFrame(X_all, columns=self.top30_names)
        df.insert(0, "label", y_all)

        csv_path = self.tmp_path / "train_df_mixed.csv"
        df.to_csv(csv_path, index=False)

        sample, diag = reservoir_sample_class_from_training_stream(
            train_sources=[str(csv_path)],
            is_parquet=False,
            feature_cols=self.top30_names,
            class_id=4,
            reservoir_cap=80,
            seed=42,
            batch_rows=40,
        )

        self.assertEqual(diag["total_class_matching_records_scanned"], 150)
        self.assertEqual(diag["finite_class_matching_records"], 120)
        self.assertEqual(diag["non_finite_class_matching_records_excluded"], 30)
        self.assertEqual(diag["reservoir_retained_count"], 80)
        self.assertEqual(sample.shape, (80, 30))
        self.assertTrue(np.all(np.isfinite(sample)))


def _cli_main() -> None:
    if "--real-benchmark" not in sys.argv:
        unittest.main(verbosity=2)
        return

    sys.argv.remove("--real-benchmark")
    ap = argparse.ArgumentParser(description="Real-data NF-UQ-NIDS-v2 Sigmoid vs. Feature-Aware CGAN benchmark")
    ap.add_argument("--data-root", type=str, default=".", help="Project root containing 'preprocessed/'")
    ap.add_argument("--classes", nargs="+", default=["xss", "ransomware", "Shellcode", "Analysis"])
    ap.add_argument("--train-samples", type=int, default=2000)
    ap.add_argument("--val-samples", type=int, default=2000)
    ap.add_argument("--reservoir-size", type=int, default=None)
    ap.add_argument("--batch-rows", type=int, default=DEFAULT_STREAM_BATCH_ROWS)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feature-json", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or str(Path("outputs") / f"real_cgan_benchmark_{ts}")
    summary = run_real_data_comparison_benchmark(
        data_root=args.data_root,
        classes=args.classes,
        output_dir=out_dir,
        train_samples_per_class=args.train_samples,
        val_samples_per_class=args.val_samples,
        reservoir_size=args.reservoir_size,
        batch_rows=args.batch_rows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        feature_json=args.feature_json,
        overwrite=args.overwrite,
    )
    print(f"Real-data CGAN benchmark written to: {Path(out_dir).resolve()}")
    for cls_name, diag in summary["sampling_diagnostics"].items():
        print(
            f"  [Sampling | {cls_name}] total_matching={diag['total_class_matching_records_scanned']} "
            f"finite_matching={diag['finite_class_matching_records']} "
            f"retained={diag['reservoir_retained_count']} shards={diag['files_or_shards_scanned']} "
            f"seed={diag['sampling_seed']} train={diag['train_samples']} val={diag['val_samples']} "
            f"disjoint_indices={diag['train_val_disjoint']} full_stream={diag['complete_training_stream_scanned']}"
        )
    for row in summary["per_class_results"]:
        print(
            f"  [{row['class']} | {row['model']:13s}] "
            f"valid={row['structurally_valid']}  "
            f"W1={row['mean_wasserstein_1']:.4f}  "
            f"std_ratio={row['mean_std_ratio']:.3f}  "
            f"corr_MAE={row['correlation_mae']}"
        )


if __name__ == "__main__":
    _cli_main()