"""Phase-2 manifest-driven continual-learning experiment runner."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from models.mlp_classifier import MLPClassifierTorch, MLPConfig
from models.cgan import ConditionalGANTorch as ConditionalGAN
from models.replay_buffer import ClassReplayBuffer
from experiments.cgan_diagnostics import run_cgan_diagnostics
from experiments.rl_diagnostics import run_rl_diagnostics
from experiments.reward_sensitivity import run_reward_sensitivity_experiment
from rl.envs import NIDSHybridEnvGym
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.ppo_runner import train_with_ppo


def set_global_seed(seed: Optional[int] = 42):
    if seed is None:
        return
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_dirs(base: str = "outputs") -> Tuple[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, ts)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return run_dir, ckpt_dir


def ensure_run_dirs(run_dir: str) -> Tuple[str, str]:
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return run_dir, ckpt_dir


def detect_pre_dir(root: str) -> str:
    pre = os.path.join(root, "preprocessed")
    if not os.path.isdir(pre):
        raise FileNotFoundError(f"Expected folder: {pre}")
    return pre


def detect_files(pre_dir: str) -> Tuple[str, str, bool]:
    pq_train = os.path.join(pre_dir, "train_df.parquet")
    pq_test = os.path.join(pre_dir, "test_df.parquet")
    csv_train = os.path.join(pre_dir, "train_df.csv")
    csv_test = os.path.join(pre_dir, "test_df.csv")

    if os.path.exists(pq_train) and os.path.exists(pq_test):
        return pq_train, pq_test, True
    if os.path.exists(csv_train) and os.path.exists(csv_test):
        return csv_train, csv_test, False
    raise FileNotFoundError(
        f"Could not find train/test Parquet or CSV under {pre_dir}. "
        f"Looked for train_df.(parquet|csv) and test_df.(parquet|csv)."
    )


def build_label_in_where(ids: List[int]) -> str:
    if not ids:
        raise ValueError("build_label_in_where requires at least one label id")
    joined = ",".join(str(int(i)) for i in ids)
    return f"label in [{joined}]"


def load_label_dict(pre_dir: str) -> Dict[str, int]:
    path = os.path.join(pre_dir, "label_dict.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing label_dict.json in {pre_dir}. Re-run preprocessing.")
    with open(path, "r", encoding="utf-8") as f:
        names = list(json.load(f).keys())
    return {name: i for i, name in enumerate(names)}


def get_feature_cols_parquet(train_path: str) -> list[str]:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.types as pat

    schema: pa.Schema = pq.read_schema(train_path)

    def _is_numeric(pa_type: pa.DataType) -> bool:
        return pat.is_integer(pa_type) or pat.is_floating(pa_type) or pat.is_decimal(pa_type)

    feats = []
    for field in schema:  # type: ignore[assignment]
        name = field.name
        if name == "label":
            continue
        if _is_numeric(field.type):
            feats.append(name)
    return feats


def get_feature_cols_csv(train_path: str) -> List[str]:
    sample = pd.read_csv(train_path, nrows=2000)
    numeric_cols = sample.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c != "label"]


def stream_sample_parquet(
    path: str,
    where: str,
    feature_cols: List[str],
    total_cap: int,
) -> pd.DataFrame:
    """
    Load up to total_cap rows from Parquet using a WHERE-like filter on 'label'.
    where: "all" | "label==k" | "label!=k" | "label in [1,2,3]"
    """
    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet")
    cols = ["label"] + feature_cols

    filt = ds.field("label").is_valid()
    if where != "all":
        if where.startswith("label=="):
            k = int(where.split("==")[1])
            filt = filt & (ds.field("label") == k)
        elif where.startswith("label!="):
            k = int(where.split("!=")[1])
            filt = filt & (ds.field("label") != k)
        elif where.startswith("label in"):
            inside = where.split("in", 1)[1].strip().strip("[]()")
            ids = [int(x) for x in inside.split(",") if x.strip() != ""]
            filt = filt & ds.field("label").isin(ids)
        else:
            raise ValueError(f"Unsupported where condition for parquet sampler: {where}")

    scanner = dataset.scanner(columns=cols, filter=filt)

    collected, n = [], 0
    for rb in scanner.to_batches():
        dfb = rb.to_pandas()
        collected.append(dfb)
        n += len(dfb)
        if n >= total_cap:
            break

    if not collected:
        return pd.DataFrame(columns=cols)

    out = pd.concat(collected, axis=0, ignore_index=True)

    numeric = out.select_dtypes(include=[np.number]).columns.tolist()
    keep = ["label"] + [c for c in feature_cols if c in numeric]
    out = out[keep]

    feat_kept = [c for c in out.columns if c != "label"]
    out[feat_kept] = out[feat_kept].astype(np.float32)
    out["label"] = out["label"].astype(int)

    if len(out) > total_cap:
        out = out.iloc[:total_cap].reset_index(drop=True)
    return out


def stream_sample_csv(
    path: str,
    feature_cols: List[str],
    label_filter,
    total_cap: int,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """
    Load up to total_cap rows from CSV using pandas chunks and a Python filter function on the label.
    label_filter: callable(int)->bool (keep row if True) or None
    """
    collected, n = [], 0

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=True):
        has = [c for c in chunk.columns if c == "label" or c in feature_cols]
        chunk = chunk[has]
        if "label" not in chunk.columns:
            continue

        chunk["label"] = pd.to_numeric(chunk["label"], errors="coerce")
        chunk = chunk.dropna(subset=["label"])
        chunk["label"] = chunk["label"].astype(int)

        if label_filter is not None:
            chunk = chunk[chunk["label"].apply(label_filter)]
        if chunk.empty:
            continue

        numeric = chunk.select_dtypes(include=[np.number]).columns.tolist()
        keep = ["label"] + [c for c in feature_cols if c in numeric]
        chunk = chunk[keep]

        feat_kept = [c for c in chunk.columns if c != "label"]
        if feat_kept:
            chunk[feat_kept] = chunk[feat_kept].astype(np.float32)

        collected.append(chunk)
        n += len(chunk)
        if n >= total_cap:
            break

    if not collected:
        return pd.DataFrame(columns=["label"] + feature_cols)

    out = pd.concat(collected, axis=0, ignore_index=True)
    if len(out) > total_cap:
        out = out.iloc[:total_cap].reset_index(drop=True)
    return out


def stratify_by_class(df: pd.DataFrame, per_class_cap: int, feature_cols: List[str]) -> pd.DataFrame:
    """Downsample to at most per_class_cap rows per class."""
    parts = []
    for cid, g in df.groupby("label"):
        if len(g) > per_class_cap:
            g = g.sample(n=per_class_cap, random_state=42)
        parts.append(g)
    out = pd.concat(parts, axis=0, ignore_index=True)
    if feature_cols:
        out[feature_cols] = out[feature_cols].astype(np.float32)
    out["label"] = out["label"].astype(int)
    return out


def plot_curves(run_dir: str, logs: Dict[str, np.ndarray]):
    if len(logs.get("step", [])) == 0:
        return
    plt.figure()
    plt.plot(logs["step"], logs["reward"], label="episodic return")
    plt.xlabel("env step")
    plt.ylabel("return")
    plt.title("PPO: episodic return")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "curve_return.png"), dpi=150)
    plt.close()

    plt.figure()
    if len(logs.get("acc", [])) > 0:
        plt.plot(logs["step"][: len(logs["acc"])], logs["acc"], label="accuracy")
    if len(logs.get("f1", [])) > 0:
        plt.plot(logs["step"][: len(logs["f1"])], logs["f1"], label="macro-F1")
    plt.xlabel("env step (episode end)")
    plt.ylabel("score")
    plt.title("Evaluation on held-out test set")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "curve_metrics.png"), dpi=150)
    plt.close()


# ------------------------------------------------------------
# Phase-2 CLI & Pipeline
# ------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Manifest-driven continual learning (Hybrid: CGAN + Replay)")
    ap.add_argument("--data_root", type=str, default=".", help="Project root that contains 'preprocessed/'")
    ap.add_argument("--stage_manifest", type=str, required=True,
                    help="Path to the continual-learning stage manifest JSON")
    ap.add_argument("--seen_cap_total", type=int, default=400_000,
                    help="Max rows to load for a stage's sliding-window training pool")
    ap.add_argument("--seen_cap_per_class", type=int, default=50_000,
                    help="Per-class cap inside a stage training pool")
    ap.add_argument("--unseen_cap", type=int, default=120_000,
                    help="Rows of the current stage's new-attack class to load for CGAN training")
    ap.add_argument("--test_cap_per_class", type=int, default=20_000,
                    help="Rows to keep per class in each cumulative evaluation set")
    ap.add_argument("--mlp_hidden", type=int, nargs="+", default=[256, 128])
    ap.add_argument("--mlp_dropout", type=float, default=0.1)
    ap.add_argument("--mlp_lr", type=float, default=1e-3)
    ap.add_argument("--mlp_weight_decay", type=float, default=0.0)
    ap.add_argument("--mlp_epochs", type=int, default=3)
    ap.add_argument("--mlp_batch", type=int, default=512)
    ap.add_argument("--gan_noise", type=int, default=32)
    ap.add_argument("--gan_hidden", type=int, default=128)
    ap.add_argument("--gan_glayers", type=int, default=3)
    ap.add_argument("--gan_dlayers", type=int, default=3)
    ap.add_argument("--gan_lr", type=float, default=1e-3)
    ap.add_argument("--gan_batch", type=int, default=128)
    ap.add_argument("--gan_epochs", type=int, default=8)
    ap.add_argument("--gan_output_activation", type=str, default="feature_aware",
                    choices=["feature_aware", "sigmoid", "linear"],
                    help="CGAN generator representation mode (default: feature_aware)")
    ap.add_argument("--gan_n_modes", type=int, default=5,
                    help="Number of Gaussian mixture modes per continuous/count feature (default: 5)")
    ap.add_argument("--gan_max_categories", type=int, default=32,
                    help="Max discrete codebook size for categorical/flag features (default: 32)")
    ap.add_argument("--gan_fm_weight", type=float, default=2.0,
                    help="Feature-matching loss weight for CGAN generator (default: 2.0)")
    ap.add_argument("--gan_moment_weight", type=float, default=2.0,
                    help="First/second moment (mean & std) loss weight for CGAN generator (default: 2.0)")
    ap.add_argument("--gan_corr_weight", type=float, default=1.0,
                    help="Correlation-structure loss weight for CGAN generator (default: 1.0)")
    ap.add_argument("--gan_clamp_outputs", action=argparse.BooleanOptionalAction, default=False,
                    help="Enable legacy output clamping (disabled by default).")
    ap.add_argument("--run_cgan_diagnostics", action="store_true",
                    help="Run post-training CGAN diagnostics for the current stage's new attack")
    ap.add_argument("--cgan_diag_samples", type=int, default=2000)
    ap.add_argument("--cgan_diag_pairs", type=int, default=5000)
    ap.add_argument("--cgan_diag_max_plot_samples", type=int, default=1000)
    ap.add_argument("--run_rl_diagnostics", action="store_true")
    ap.add_argument("--rl_diag_metric", type=str, default="f1")
    ap.add_argument("--rl_diag_plot", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--run_reward_sensitivity", action="store_true")
    ap.add_argument("--reward_beta", type=float, default=0.02,
                    help="Beta weight for sample efficiency penalty in reward (default: 0.02)")
    ap.add_argument("--reward_lambda_mode", type=str, default="benign_priority",
                    choices=["uniform", "attack_priority", "benign_priority"],
                    help="Class weighting mode for reward calculation (default: benign_priority)")
    ap.add_argument("--delta_acc", action=argparse.BooleanOptionalAction, default=True,
                    help="Use accuracy delta instead of weighted recall delta for progress reward (default: True)")
    ap.add_argument("--reward_fpr_weight", type=float, default=0.5,
                    help="Weight for explicit FPR delta penalty in reward calculation (default: 0.5)")
    ap.add_argument("--reward_sensitivity_seeds", type=int, nargs="+", default=[42, 7, 123])
    ap.add_argument("--replay_cap", type=int, default=20_000, help="Capacity per class")
    ap.add_argument("--seed_replay_per_class", type=int, default=2_000,
                    help="Stage samples added per class to the persistent replay buffer")
    ap.add_argument("--max_gen", type=int, default=5)
    ap.add_argument("--max_rep", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--ppo_steps", type=int, default=50_000,
                    help="PPO training steps allocated to each continual-learning stage")
    ap.add_argument("--rollout_len", type=int, default=2048)
    ap.add_argument("--ppo_epochs", type=int, default=5)
    ap.add_argument("--ppo_batch", type=int, default=512)
    ap.add_argument("--ppo_lr_actor", type=float, default=3e-4)
    ap.add_argument("--ppo_lr_critic", type=float, default=1e-3)
    ap.add_argument("--ppo_gamma", type=float, default=0.99)
    ap.add_argument("--ppo_lam", type=float, default=0.95)
    ap.add_argument("--ppo_clip", type=float, default=0.2)
    ap.add_argument("--ppo_vf_coef", type=float, default=0.5)
    ap.add_argument("--ppo_ent_coef", type=float, default=0.01)
    ap.add_argument("--ppo_grad_clip", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feature_mode", type=str, default="baseline",
                    choices=["baseline", "top30", "infilteration_topn"],
                    help="Feature set: baseline uses all Phase 2 features; "
                         "top30 uses global Mutual Information features; "
                         "infilteration_topn uses the Infilteration-specific ranking.")
    ap.add_argument("--feature_selection_file", type=str, default="top_30_features.json",
                    help="JSON file containing the selected feature names when --feature_mode top30 is used.")
    ap.add_argument("--infilteration_feature_file", type=str, default="infilteration_specific_feature_ranking.json",
                    help="JSON file containing the Infilteration-specific ranked feature names.")
    ap.add_argument("--infilteration_top_n", type=int, default=10,
                    help="Number of Infilteration-specific features to use when --feature_mode infilteration_topn is selected.")
    ap.add_argument("--run_dir", type=str, default=None,
                    help="Existing or new run directory. Supply the same directory after a restart to resume.")
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                    help="Resume from the last fully completed stage when run_state.json exists (default: enabled).")
    return ap


def _load_manifest(path: str) -> dict:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Stage manifest not found: {path}")
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("protocol") != "sliding_window_train__cumulative_evaluation":
        raise ValueError(f"Unsupported stage-manifest protocol: {manifest.get('protocol')}")
    if not manifest.get("stages") or not manifest.get("attack_order") or not manifest.get("benign_class"):
        raise ValueError("Stage manifest must contain stages, attack_order, and benign_class")
    return manifest


def _stream_labels(path: str, is_parquet: bool, ids: List[int], feature_cols: List[str], cap: int) -> pd.DataFrame:
    if is_parquet:
        return stream_sample_parquet(path, build_label_in_where(ids), feature_cols, cap)
    wanted = set(ids)
    return stream_sample_csv(path, feature_cols, lambda value: int(value) in wanted, cap)


def _evaluate_active(
    clf,
    x: np.ndarray,
    y: np.ndarray,
    active_ids: List[int],
    benign_id: int = 0
) -> Dict[str, object]:
    prediction = clf.predict(x)

    accuracy = accuracy_score(y, prediction)

    macro_precision = precision_score(
        y,
        prediction,
        labels=active_ids,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y,
        prediction,
        labels=active_ids,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y,
        prediction,
        labels=active_ids,
        average="macro",
        zero_division=0
    )

    y_binary = (y != benign_id).astype(int)
    prediction_binary = (prediction != benign_id).astype(int)

    binary_cm = confusion_matrix(
        y_binary,
        prediction_binary,
        labels=[0, 1]
    )

    tn, fp, fn, tp = binary_cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "fpr": float(fpr),
        "tpr": float(tpr),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def _stage_test_frame(stage: dict, test_path: str, is_parquet: bool, feature_cols: List[str], cap: int,
                      full_to_local: Dict[int, int]) -> pd.DataFrame:
    source_ids = [int(value) for value in stage["evaluation_ids"]]
    frame = _stream_labels(test_path, is_parquet, source_ids, feature_cols, cap * len(source_ids))
    if frame.empty:
        raise SystemExit(f"[error] stage {stage['index']} cumulative evaluation data is empty.")
    frame = stratify_by_class(frame, cap, feature_cols)
    frame["label"] = frame["label"].map(full_to_local).astype(int)
    return frame

def _resolve_json_path(candidate: str) -> str:
    if os.path.isfile(candidate):
        return candidate
    alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", os.path.basename(candidate))
    if os.path.isfile(alt):
        return alt
    return candidate

def resolve_feature_columns(
    train_path,
    is_parquet,
    feature_mode,
    feature_selection_file,
    infilteration_feature_file,
    infilteration_top_n,
):
    feature_selection_file = _resolve_json_path(feature_selection_file)
    infilteration_feature_file = _resolve_json_path(infilteration_feature_file)
    
    baseline_features = (
        get_feature_cols_parquet(train_path)
        if is_parquet
        else get_feature_cols_csv(train_path)
    )

    if not baseline_features:
        raise SystemExit("[error] no numeric model features were found.")

    if feature_mode == "baseline":
        print(f"[features] Mode: baseline")
        print(f"[features] Using {len(baseline_features)} Phase 2 features.")
        return baseline_features

    if feature_mode == "top30":
        if not os.path.isfile(feature_selection_file):
            raise FileNotFoundError(
                f"Feature-selection file not found: {feature_selection_file}"
            )

        with open(feature_selection_file, encoding="utf-8") as fh:
            selected_features = json.load(fh)

        if not isinstance(selected_features, list):
            raise ValueError(
                "Feature-selection JSON must contain a list of feature names."
            )

        if len(selected_features) != 30:
            raise ValueError(
                f"Expected exactly 30 selected features, "
                f"but found {len(selected_features)}."
            )

        missing = [
            feature for feature in selected_features
            if feature not in baseline_features
        ]

        if missing:
            raise ValueError(
                f"Selected features are not present in the Phase 2 feature set: {missing}"
            )

        print(f"[features] Mode: top30")
        print(f"[features] Using 30 Mutual Information-selected features.")
        return selected_features

    elif feature_mode == "infilteration_topn":
        if not os.path.exists(infilteration_feature_file):
            raise FileNotFoundError(
                f"Infilteration feature ranking file not found: "
                f"{infilteration_feature_file}"
            )

        with open(infilteration_feature_file, "r", encoding="utf-8") as f:
            ranking_data = json.load(f)

        if isinstance(ranking_data, dict):
            ranked_features = ranking_data.get("ranking")
        else:
            ranked_features = ranking_data

        if not isinstance(ranked_features, list):
            raise ValueError(
                "Infilteration feature ranking file must contain a list "
                "or a JSON object with a 'ranking' list."
            )

        if infilteration_top_n <= 0:
            raise ValueError("--infilteration_top_n must be greater than 0.")

        if infilteration_top_n > len(ranked_features):
            raise ValueError(
                f"--infilteration_top_n={infilteration_top_n} exceeds the "
                f"available ranking length ({len(ranked_features)})."
            )

        selected_features = ranked_features[:infilteration_top_n]

        if len(selected_features) != len(set(selected_features)):
            raise ValueError(
                "Infilteration feature ranking contains duplicate features."
            )

        invalid_features = [
            f for f in selected_features
            if f not in baseline_features
        ]

        if invalid_features:
            raise ValueError(
                "Infilteration ranking contains features not present in "
                f"the baseline feature set: {invalid_features}"
            )

        print(
            f"[FEATURE MODE] infilteration_topn | "
            f"features={len(selected_features)}"
        )

        return selected_features

    raise ValueError(f"Unsupported feature mode: {feature_mode}")


def _atomic_write_json(path: str, payload: dict) -> None:
    """Write JSON atomically so an interrupted write never looks complete."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _atomic_save(path: str, save_fn) -> None:
    """Atomically publish a model/replay checkpoint written by an existing save API."""
    root, ext = os.path.splitext(path)
    tmp_path = f"{root}.tmp{ext}"
    save_fn(tmp_path)
    os.replace(tmp_path, path)


def _matrix_to_json(matrix: np.ndarray) -> List[List[Optional[float]]]:
    """Represent unfinished evaluations as JSON null instead of non-standard NaN."""
    return [[None if np.isnan(value) else float(value) for value in row] for row in matrix]


def _resume_signature(manifest: dict, feature_cols: List[str], args) -> str:
    """Fingerprint the inputs that must not change when a run is resumed."""
    payload = {
        "manifest": manifest,
        "feature_columns": feature_cols,
        "feature_mode": args.feature_mode,
        "model": {
            "mlp_hidden": args.mlp_hidden,
            "mlp_dropout": args.mlp_dropout,
            "mlp_lr": args.mlp_lr,
            "mlp_weight_decay": args.mlp_weight_decay,
            "replay_cap": args.replay_cap,
            "max_gen": args.max_gen,
            "max_rep": args.max_rep,
        },
        "ppo": {
            "lr_actor": args.ppo_lr_actor,
            "lr_critic": args.ppo_lr_critic,
            "gamma": args.ppo_gamma,
            "lam": args.ppo_lam,
            "clip": args.ppo_clip,
            "vf_coef": args.ppo_vf_coef,
            "ent_coef": args.ppo_ent_coef,
            "grad_clip": args.ppo_grad_clip,
            "epochs": args.ppo_epochs,
            "batch": args.ppo_batch,
        },
        "cgan": {
            "noise_dim": args.gan_noise,
            "hidden": args.gan_hidden,
            "g_layers": args.gan_glayers,
            "d_layers": args.gan_dlayers,
            "learning_rate": args.gan_lr,
            "batch_size": args.gan_batch,
            "epochs": args.gan_epochs,
            "output_activation": args.gan_output_activation,
            "clamp_outputs": args.gan_clamp_outputs,
            **(
                {
                    "n_modes": args.gan_n_modes,
                    "max_categories": args.gan_max_categories,
                    "fm_weight": args.gan_fm_weight,
                    "moment_weight": args.gan_moment_weight,
                    "corr_weight": args.gan_corr_weight,
                }
                if args.gan_output_activation == "feature_aware"
                else {}
            ),
        },
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_resume_state(run_dir: str, ckpt_dir: str, signature: str, stages: List[dict]) -> Optional[dict]:
    state_path = os.path.join(run_dir, "run_state.json")
    if not os.path.isfile(state_path):
        return None
    with open(state_path, encoding="utf-8") as fh:
        state = json.load(fh)
    if state.get("schema_version") != 1:
        raise RuntimeError(f"Unsupported resume checkpoint schema in {state_path}")
    if state.get("signature") != signature:
        raise RuntimeError("Resume checkpoint does not match this manifest, feature set, or model/PPO configuration.")
    completed = int(state.get("completed_stage_offset", -1))
    if completed < 0:
        return None
    if completed >= len(stages):
        raise RuntimeError("Resume checkpoint refers to a stage outside the supplied manifest.")
    stage_number = int(stages[completed]["index"])
    required = {
        "mlp": os.path.join(ckpt_dir, f"mlp_stage_{stage_number:02d}.pt"),
        "ppo": os.path.join(ckpt_dir, f"ppo_stage_{stage_number:02d}.pt"),
        "cgan": os.path.join(ckpt_dir, f"cgan_stage_{stage_number:02d}.pt"),
        "replay": os.path.join(ckpt_dir, f"replay_buffer_stage_{stage_number:02d}.npz"),
        "completion": os.path.join(ckpt_dir, f"stage_{stage_number:02d}_complete.json"),
    }
    missing = [name for name, path in required.items() if not os.path.isfile(path)]
    if missing:
        raise RuntimeError(
            f"Resume state says stage {stage_number} completed, but required checkpoint files are missing: {missing}. "
            "Do not skip this stage; restore the files or restart this run in a new directory."
        )
    with open(required["completion"], encoding="utf-8") as fh:
        completion = json.load(fh)
    if completion.get("completed") is not True or int(completion.get("stage_offset", -1)) != completed:
        raise RuntimeError(f"Stage completion record is invalid: {required['completion']}")
    return state


def run_pipeline(args, run_dir_override: Optional[str] = None) -> Dict[str, object]:
    set_global_seed(args.seed)
    pre_dir = detect_pre_dir(args.data_root)
    train_path, test_path, is_parquet = detect_files(pre_dir)
    full_name_to_id = load_label_dict(pre_dir)
    manifest = _load_manifest(args.stage_manifest)
    stages = manifest["stages"]
    benign_class = manifest["benign_class"]
    attack_order = list(manifest["attack_order"])
    active_class_names = [benign_class] + attack_order
    if len(set(active_class_names)) != len(active_class_names):
        raise SystemExit("[error] manifest has duplicate or benign attack classes.")
    missing = [name for name in active_class_names if name not in full_name_to_id]
    if missing:
        raise SystemExit(f"[error] manifest classes missing from label_dict.json: {missing}")

    name_to_id = {name: index for index, name in enumerate(active_class_names)}
    full_to_local = {int(full_name_to_id[name]): int(name_to_id[name]) for name in active_class_names}
    num_classes = len(active_class_names)
    feature_cols = resolve_feature_columns(
        train_path=train_path,
        is_parquet=is_parquet,
        feature_mode=args.feature_mode,
        feature_selection_file=args.feature_selection_file,
        infilteration_feature_file=args.infilteration_feature_file,
        infilteration_top_n=args.infilteration_top_n,
    )

    if run_dir_override is not None:
        run_dir, ckpt_dir = ensure_run_dirs(run_dir_override)
    elif args.run_dir is not None:
        run_dir, ckpt_dir = ensure_run_dirs(args.run_dir)
    else:
        run_dir, ckpt_dir = build_run_dirs("outputs")
    resume_signature = _resume_signature(manifest, feature_cols, args)
    with open(os.path.join(run_dir, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "name_to_id": name_to_id,
            "benign_class": benign_class,
            "attack_order": attack_order,
            "selected_classes": active_class_names,
            "num_classes": num_classes,
            "feature_mode": args.feature_mode,
            "feature_selection_file": (
                args.feature_selection_file
                if args.feature_mode == "top30"
                else args.infilteration_feature_file
                if args.feature_mode == "infilteration_topn"
                else None
            ),
            "feature_count": len(feature_cols),
            "feature_columns": feature_cols,
        }, fh, indent=2)

    clf = MLPClassifierTorch(MLPConfig(
        input_dim=len(feature_cols), num_classes=num_classes,
        hidden_sizes=tuple(args.mlp_hidden), dropout=args.mlp_dropout, lr=args.mlp_lr,
        weight_decay=args.mlp_weight_decay, seed=args.seed, grad_clip=1.0, class_weight=None
    ))
    replay = ClassReplayBuffer(
        n_classes=num_classes, capacity_per_class=args.replay_cap,
        feature_dim=len(feature_cols), seed=args.seed
    )
    ppo_agent = None
    space_signature: Optional[Tuple[int, Tuple[int, ...]]] = None
    stage_results: List[dict] = []
    last_rl_diag: Dict[str, object] = {}
    r_matrix = np.full((len(stages), len(stages)), np.nan, dtype=np.float32)

    resume_state = _load_resume_state(run_dir, ckpt_dir, resume_signature, stages) if args.resume else None
    start_stage_offset = 0
    resume_ppo_path: Optional[str] = None
    if resume_state is not None:
        completed_offset = int(resume_state["completed_stage_offset"])
        completed_stage_number = int(stages[completed_offset]["index"])
        stage_results = list(resume_state.get("stage_results", []))
        if len(stage_results) != completed_offset + 1:
            raise RuntimeError("Resume checkpoint has an inconsistent number of completed stage results.")
        saved_matrix = np.asarray(resume_state.get("evaluation_matrix_R"), dtype=np.float32)
        if saved_matrix.shape != r_matrix.shape:
            raise RuntimeError("Resume checkpoint has an evaluation matrix with the wrong shape.")
        r_matrix = saved_matrix
        last_rl_diag = dict(resume_state.get("last_rl_diag", {}))
        clf.load(os.path.join(ckpt_dir, f"mlp_stage_{completed_stage_number:02d}.pt"))
        replay.load_npz(os.path.join(ckpt_dir, f"replay_buffer_stage_{completed_stage_number:02d}.npz"))
        resume_ppo_path = os.path.join(ckpt_dir, f"ppo_stage_{completed_stage_number:02d}.pt")
        start_stage_offset = completed_offset + 1
        if start_stage_offset < len(stages):
            print(f"[resume] Restored model, replay buffer, and PPO policy after stage {completed_stage_number}. "
                  f"Continuing at stage {start_stage_offset + 1}/{len(stages)}.")
        else:
            print(f"[resume] All {len(stages)} stages are already complete; rebuilding final summary only.")

    for stage_offset, stage in enumerate(stages):
        if stage_offset < start_stage_offset:
            continue
        stage_number = int(stage["index"])
        train_ids = [int(value) for value in stage["train_ids"]]
        evaluation_ids = [int(value) for value in stage["evaluation_ids"]]
        new_attack = str(stage["new_attack"])
        if new_attack not in name_to_id or int(full_name_to_id[new_attack]) not in train_ids:
            raise SystemExit(f"[error] stage {stage_number} has an invalid new_attack or train_ids.")
        active_eval_ids = [full_to_local[source_id] for source_id in evaluation_ids]
        print(f"[stage {stage_number}/{len(stages)}] New attack: {new_attack}")
        print(f"[stage {stage_number}/{len(stages)}] Training classes: {stage.get('train_classes', [])}")
        print(f"[stage {stage_number}/{len(stages)}] Evaluation classes: {stage.get('evaluation_classes', [])}")
        print("[monitor] activity=Loading stage data", flush=True)

        stage_train = _stream_labels(train_path, is_parquet, train_ids, feature_cols, args.seen_cap_total)
        if stage_train.empty:
            raise SystemExit(f"[error] stage {stage_number} training data is empty.")
        if args.seen_cap_per_class > 0:
            stage_train = stratify_by_class(stage_train, args.seen_cap_per_class, feature_cols)
        new_source_id = int(full_name_to_id[new_attack])
        new_attack_df = _stream_labels(train_path, is_parquet, [new_source_id], feature_cols, args.unseen_cap)
        if new_attack_df.empty:
            raise SystemExit(f"[error] stage {stage_number} new attack '{new_attack}' has no training samples.")
        stage_train["label"] = stage_train["label"].map(full_to_local).astype(int)
        new_attack_df["label"] = new_attack_df["label"].map(full_to_local).astype(int)
        stage_test = _stage_test_frame(stage, test_path, is_parquet, feature_cols, args.test_cap_per_class, full_to_local)
        x_train = stage_train[feature_cols].values.astype(np.float32)
        y_train = stage_train["label"].values.astype(int)
        x_new = new_attack_df[feature_cols].values.astype(np.float32)
        y_new = new_attack_df["label"].values.astype(int)
        x_test = stage_test[feature_cols].values.astype(np.float32)
        y_test = stage_test["label"].values.astype(int)

        print("[monitor] activity=Classifier training", flush=True)
        clf.fit(x_train, y_train, epochs=args.mlp_epochs, batch_size=args.mlp_batch, verbose=1)
        print("[monitor] activity=CGAN training", flush=True)
        gan = ConditionalGAN(
            x_dim=len(feature_cols),
            num_classes=num_classes,
            noise_dim=args.gan_noise,
            min_units=args.gan_hidden,
            g_layers=args.gan_glayers,
            d_layers=args.gan_dlayers,
            batch_size=args.gan_batch,
            lr=args.gan_lr,
            clamp_outputs=args.gan_clamp_outputs,
            seed=args.seed,
            output_activation=args.gan_output_activation,
            n_modes=args.gan_n_modes,
            max_categories=args.gan_max_categories,
            fm_weight=args.gan_fm_weight,
            moment_weight=args.gan_moment_weight,
            corr_weight=args.gan_corr_weight,
            feature_names=feature_cols,
        )
        gan.train(x_new, y_new, epochs=args.gan_epochs, verbose=True)

        print("[monitor] activity=Preparing replay buffer", flush=True)
        for class_id, group in stage_train.groupby("label"):
            sample = group if len(group) <= args.seed_replay_per_class else group.sample(
                n=args.seed_replay_per_class, random_state=args.seed)
            replay.add(sample[feature_cols].values.astype(np.float32), sample["label"].values.astype(int))

        stage_dir = os.path.join(run_dir, f"stage_{stage_number:02d}")
        os.makedirs(stage_dir, exist_ok=True)
        env = NIDSHybridEnvGym(
            n_labels=num_classes, test=stage_test[["label"] + feature_cols],
            train_full=stage_train[["label"] + feature_cols].iloc[:1], model=clf, cgan=gan,
            replay_buffer=replay, max_gen_per_class=args.max_gen, max_replay_per_class=args.max_rep,
            max_step_size=args.horizon, use_delta_accuracy=args.delta_acc, reward_beta=args.reward_beta,
            reward_lambda_mode=args.reward_lambda_mode, reward_fpr_weight=args.reward_fpr_weight,
            label_names=active_class_names, seed=args.seed, active_label_ids=active_eval_ids,
            gan_class_ids=[name_to_id[new_attack]]
        )
        signature = (env.observation_space.shape[0], tuple(int(value) for value in env.action_space.nvec))

        if ppo_agent is None:
            cfg = PPOConfig(
                state_dim=signature[0], nvec=env.action_space.nvec, lr_actor=args.ppo_lr_actor,
                lr_critic=args.ppo_lr_critic, gamma=args.ppo_gamma, gae_lambda=args.ppo_lam,
                clip_eps=args.ppo_clip, vf_coef=args.ppo_vf_coef, ent_coef=args.ppo_ent_coef,
                max_grad_norm=args.ppo_grad_clip, epochs=args.ppo_epochs, minibatch_size=args.ppo_batch, seed=args.seed
            )
            ppo_agent = PPOAgent(cfg)
            space_signature = signature
            if resume_ppo_path is not None:
                ppo_agent.load(resume_ppo_path)
                print(f"[resume] Restored PPO policy from {resume_ppo_path}")
        elif signature != space_signature:
            raise RuntimeError("PPO environment dimensions changed between stages")
        rl_history = [] if args.run_rl_diagnostics else None
        retrain_history = [] if args.run_rl_diagnostics else None
        timing_info = {} if args.run_rl_diagnostics else None
        print("[monitor] activity=PPO adaptation", flush=True)
        logs = train_with_ppo(
            env, ppo_agent, total_steps=args.ppo_steps, rollout_len=args.rollout_len,
            rl_history=rl_history, retrain_history=retrain_history, timing_info=timing_info, metric_name=args.rl_diag_metric
        )
        print("[monitor] activity=Evaluating stage", flush=True)
        stage_eval = _evaluate_active(
            clf,
            x_test,
            y_test,
            active_eval_ids,
            benign_id=name_to_id[benign_class]
        )
        plot_curves(stage_dir, logs)
        with open(os.path.join(stage_dir, "logs.json"), "w", encoding="utf-8") as fh:
            json.dump({key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in logs.items()}, fh, indent=2)
        if args.run_cgan_diagnostics:
            run_cgan_diagnostics(
                cgan_model=gan, real_features=x_new, real_labels=y_new,
                target_label=name_to_id[new_attack], output_dir=stage_dir,
                n_generate=args.cgan_diag_samples, batch_size=args.gan_batch, random_state=args.seed,
                device=getattr(gan, "device", None), n_pairs=args.cgan_diag_pairs,
                max_plot_samples=args.cgan_diag_max_plot_samples
            )
        if args.run_rl_diagnostics and rl_history is not None and retrain_history is not None and timing_info is not None:
            last_rl_diag = run_rl_diagnostics(
                output_dir=stage_dir, rl_history=rl_history,
                retrain_history=retrain_history, timing_info=timing_info, metric_name=args.rl_diag_metric,
                plot=args.rl_diag_plot
            )

        for eval_offset in range(stage_offset + 1):
            prior_stage = stages[eval_offset]
            prior_test = _stage_test_frame(
                prior_stage, test_path, is_parquet, feature_cols,
                args.test_cap_per_class, full_to_local
            )
            prior_active = [full_to_local[int(value)] for value in prior_stage["evaluation_ids"]]
            r_matrix[stage_offset, eval_offset] = _evaluate_active(
                clf, prior_test[feature_cols].values.astype(np.float32), prior_test["label"].values.astype(int), prior_active
            )["macro_f1"]
        print("[monitor] activity=Saving stage artifacts", flush=True)
        mlp_path = os.path.join(ckpt_dir, f"mlp_stage_{stage_number:02d}.pt")
        ppo_path = os.path.join(ckpt_dir, f"ppo_stage_{stage_number:02d}.pt")
        cgan_path = os.path.join(ckpt_dir, f"cgan_stage_{stage_number:02d}.pt")
        replay_path = os.path.join(ckpt_dir, f"replay_buffer_stage_{stage_number:02d}.npz")
        # Save trained MLP classifier
        _atomic_save(mlp_path, clf.save)
        # Save trained PPO agent
        _atomic_save(ppo_path, ppo_agent.save)
        # Save trained stage-specific CGAN
        _atomic_save(cgan_path, gan.save)
        # Save replay buffer
        _atomic_save(replay_path, replay.save_npz)
        stage_result = {
            "stage": stage_number,
            "new_attack": new_attack,
            "train_classes": stage.get("train_classes", []),
            "evaluation_classes": stage.get("evaluation_classes", []),
            "train_ids": train_ids,
            "evaluation_ids": evaluation_ids,

            "accuracy": stage_eval["accuracy"],
            "macro_precision": stage_eval["macro_precision"],
            "macro_recall": stage_eval["macro_recall"],
            "macro_f1": stage_eval["macro_f1"],

            "fpr": stage_eval["fpr"],
            "tpr": stage_eval["tpr"],

            "tp": stage_eval["tp"],
            "tn": stage_eval["tn"],
            "fp": stage_eval["fp"],
            "fn": stage_eval["fn"],
            "replay_size_per_class": replay.size_per_class()
        }
        stage_results.append(stage_result)
        completion = {
            "schema_version": 1,
            "stage_offset": stage_offset,
            "stage": stage_number,
            "new_attack": new_attack,
            "completed": True,
            "artifacts": {
                "mlp": os.path.basename(mlp_path),
                "ppo": os.path.basename(ppo_path),
                "cgan": os.path.basename(cgan_path),
                "replay": os.path.basename(replay_path),
            },
            "stage_result": stage_result,
        }
        _atomic_write_json(os.path.join(ckpt_dir, f"stage_{stage_number:02d}_complete.json"), completion)
        _atomic_write_json(os.path.join(run_dir, "run_state.json"), {
            "schema_version": 1,
            "signature": resume_signature,
            "completed_stage_offset": stage_offset,
            "completed_stage": stage_number,
            "stage_results": stage_results,
            "evaluation_matrix_R": _matrix_to_json(r_matrix),
            "last_rl_diag": last_rl_diag,
        })
        print(f"[monitor] stage_complete={stage_number}", flush=True)

    forgetting = np.zeros(len(stages), dtype=np.float32)
    for column in range(len(stages)):
        values = r_matrix[column:, column]
        values = values[~np.isnan(values)]
        if len(values):
            forgetting[column] = max(0.0, float(np.max(values)) - float(values[-1]))
    result = {
        "stage_results": stage_results,
        "evaluation_matrix_R": r_matrix.tolist(),
        "forgetting": forgetting.tolist(),
        "attack_order": attack_order,
        "benign_class": benign_class,
        "label_names": active_class_names,
    }
    with open(os.path.join(run_dir, "continual_learning_results.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return {
        "run_dir": run_dir,
        "final_accuracy": float(stage_results[-1]["accuracy"]),
        "final_macro_precision": float(stage_results[-1]["macro_precision"]),
        "final_macro_recall": float(stage_results[-1]["macro_recall"]),
        "final_macro_f1": float(stage_results[-1]["macro_f1"]),
        "final_fpr": float(stage_results[-1]["fpr"]),
        "final_tpr": float(stage_results[-1]["tpr"]),
        "mean_forgetting": float(np.mean(forgetting)),
        "label_names": active_class_names,
        "rl_diag_metrics": last_rl_diag,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.run_reward_sensitivity:
        parent_dir, _ = build_run_dirs("outputs")
        summary = run_reward_sensitivity_experiment(
            base_args=args, beta_values=[0.0, 0.005, 0.02, 0.1],
            lambda_modes=["uniform", "attack_priority", "benign_priority"], output_dir=parent_dir,
            runner_fn=run_pipeline, seeds=list(args.reward_sensitivity_seeds)
        )
        with open(os.path.join(parent_dir, "reward_sensitivity", "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return
    run_pipeline(args)


if __name__ == "__main__":
    main()