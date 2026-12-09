"""Focused Phase-2 Benign-vs-Infilteration diagnostic[cite: 6].

Place this file beside the Phase-2 runner (where ``main2_legacy.py``,
``models/`` and ``rl/`` are importable) and run it from that directory[cite: 6].
It deliberately leaves main.py and main2.py unchanged[cite: 6].

The single diagnostic stage is the Phase-2 sliding-window protocol reduced to:
    class 0: Benign
    class 1: Infilteration (the newly introduced attack)[cite: 6]

It first writes an all-baseline-feature analysis, then performs the same
MLP -> CGAN(new attack) -> replay -> NIDSHybridEnvGym -> PPO adaptation used
by main2.py[cite: 6]. It is not a conventional stand-alone binary-classifier test[cite: 6].
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from main2 import (
    build_label_in_where, build_run_dirs, detect_files, detect_pre_dir,
    ensure_run_dirs, get_feature_cols_csv, get_feature_cols_parquet,
    load_label_dict, plot_curves, set_global_seed, stratify_by_class,
    stream_sample_csv, stream_sample_parquet,
)
from models.cgan import ConditionalGANTorch as ConditionalGAN
from models.mlp_classifier import MLPClassifierTorch, MLPConfig
from models.replay_buffer import ClassReplayBuffer
from rl.envs import NIDSHybridEnvGym
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.ppo_runner import train_with_ppo


BENIGN = "Benign"
INFILTERATION = "Infilteration"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase-2 CGAN + replay + PPO Benign-vs-Infilteration diagnostic"
    )
    ap.add_argument("--data_root", default=".", help="Folder containing preprocessed/")
    ap.add_argument("--run_dir", default=None, help="Output directory (new timestamped directory by default)")
    ap.add_argument("--feature_mode", choices=["baseline", "top30", "infilteration_topn"], default="baseline",
                    help="Feature set used by the Phase-2 diagnostic stage")
    ap.add_argument("--global_top30_file", default="top_30_features.json",
                    help="Existing main2.py Top30 JSON list; used for comparison and top30 mode")
    ap.add_argument("--infilteration_top_n", type=int, default=10,
                    help="Number of features to select from the Infilteration-specific ranking (Experiment C)")
    ap.add_argument("--analysis_cap_per_class", type=int, default=100_000,
                    help="Per-class train rows used for feature statistics")
    ap.add_argument("--analysis_plot_top_k", type=int, default=12)
    ap.add_argument("--seen_cap_total", type=int, default=400_000)
    ap.add_argument("--seen_cap_per_class", type=int, default=50_000)
    ap.add_argument("--unseen_cap", type=int, default=120_000)
    ap.add_argument("--test_cap_per_class", type=int, default=20_000)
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
    ap.add_argument("--replay_cap", type=int, default=20_000)
    ap.add_argument("--seed_replay_per_class", type=int, default=2_000)
    ap.add_argument("--max_gen", type=int, default=5)
    ap.add_argument("--max_rep", type=int, default=5)
    ap.add_argument("--horizon", type=int, default=200)
    ap.add_argument("--ppo_steps", type=int, default=50_000)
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
    ap.add_argument("--reward_beta", type=float, default=0.02)
    ap.add_argument("--reward_lambda_mode", choices=["uniform", "attack_priority", "benign_priority"],
                    default="benign_priority")
    ap.add_argument("--delta_acc", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--reward_fpr_weight", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def _stream_labels(path: str, is_parquet: bool, ids: Sequence[int], features: List[str], cap: int) -> pd.DataFrame:
    if is_parquet:
        return stream_sample_parquet(path, build_label_in_where(list(ids)), features, cap)
    wanted = {int(label) for label in ids}
    return stream_sample_csv(path, features, lambda value: int(value) in wanted, cap)


def _load_global_top30(path: str, baseline_features: List[str]) -> List[str]:
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Global Top30 JSON not found: {path}. Supply main2.py's existing Top30 list."
        )
    with open(path, encoding="utf-8") as handle:
        selected = json.load(handle)
    if not isinstance(selected, list) or len(selected) != 30 or not all(isinstance(x, str) for x in selected):
        raise ValueError("Global Top30 JSON must be the 30-feature JSON list accepted by main2.py.")
    missing = [feature for feature in selected if feature not in baseline_features]
    if missing:
        raise ValueError(f"Global Top30 contains non-baseline features: {missing}")
    return selected


def _analysis_matrix(frame: pd.DataFrame, features: List[str]) -> np.ndarray:
    """Make a finite matrix solely for statistics; the Phase-2 training input is untouched[cite: 6]."""
    matrix = frame[features].to_numpy(dtype=np.float64, copy=True)
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        finite = np.isfinite(values)
        fill = float(np.median(values[finite])) if finite.any() else 0.0
        values[~finite] = fill
        matrix[:, column] = values
    return matrix


def analyse_features(frame: pd.DataFrame, features: List[str], global_top30: List[str], output_dir: str,
                     seed: int, plot_top_k: int) -> pd.DataFrame:
    """Rank all baseline features with MI, univariate AUC, KS and Cohen's d[cite: 6]."""
    y = frame["label"].to_numpy(dtype=np.int64)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Feature analysis requires both local labels 0 (Benign) and 1 (Infilteration).")
    x = _analysis_matrix(frame, features)
    mi = mutual_info_classif(x, y, random_state=seed)
    rows = []
    for index, feature in enumerate(features):
        benign = x[y == 0, index]
        infiltration = x[y == 1, index]
        raw_auc = float(roc_auc_score(y, x[:, index]))
        separation_auc = max(raw_auc, 1.0 - raw_auc)
        ks = ks_2samp(benign, infiltration, method="auto")
        b_mean, i_mean = float(np.mean(benign)), float(np.mean(infiltration))
        b_std, i_std = float(np.std(benign, ddof=1)), float(np.std(infiltration, ddof=1))
        pooled_denom = np.sqrt(((len(benign) - 1) * b_std ** 2 + (len(infiltration) - 1) * i_std ** 2) /
                               max(1, len(benign) + len(infiltration) - 2))
        effect = 0.0 if pooled_denom == 0 or not np.isfinite(pooled_denom) else (i_mean - b_mean) / pooled_denom
        rows.append({
            "feature": feature, "mutual_information": float(mi[index]),
            "raw_roc_auc_infilteration_positive": raw_auc,
            "separation_roc_auc": float(separation_auc),
            "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "cohens_d_infilteration_minus_benign": float(effect), "absolute_cohens_d": abs(float(effect)),
            "benign_mean": b_mean, "infilteration_mean": i_mean,
            "benign_median": float(np.median(benign)), "infilteration_median": float(np.median(infiltration)),
            "benign_std": b_std, "infilteration_std": i_std,
            "in_global_top30": feature in global_top30,
            "global_top30_rank": (global_top30.index(feature) + 1) if feature in global_top30 else None,
        })
    table = pd.DataFrame(rows)
    table["mi_rank"] = table["mutual_information"].rank(method="min", ascending=False).astype(int)
    table["auc_rank"] = table["separation_roc_auc"].rank(method="min", ascending=False).astype(int)
    table["ks_rank"] = table["ks_statistic"].rank(method="min", ascending=False).astype(int)
    table["effect_size_rank"] = table["absolute_cohens_d"].rank(method="min", ascending=False).astype(int)
    table["diagnostic_rank_score"] = table[["mi_rank", "auc_rank", "ks_rank", "effect_size_rank"]].mean(axis=1)
    table = table.sort_values(["diagnostic_rank_score", "mutual_information"], ascending=[True, False]).reset_index(drop=True)
    table["infilteration_specific_rank"] = np.arange(1, len(table) + 1)
    table.to_csv(os.path.join(output_dir, "feature_comparison_all_41.csv"), index=False)
    table.to_json(os.path.join(output_dir, "feature_comparison_all_41.json"), orient="records", indent=2)
    with open(os.path.join(output_dir, "infilteration_specific_feature_ranking.json"), "w", encoding="utf-8") as handle:
        json.dump(table["feature"].tolist(), handle, indent=2)
    with open(os.path.join(output_dir, "global_top30_vs_infilteration_ranking.json"), "w", encoding="utf-8") as handle:
        json.dump({"global_top30": global_top30,
                   "infilteration_specific_ranked_features": table["feature"].tolist(),
                   "global_top30_features_missing_from_infilteration_top30": [
                       name for name in global_top30 if name not in set(table.head(30)["feature"])
                   ],
                   "infilteration_top30_features_not_in_global_top30": [
                       name for name in table.head(30)["feature"] if name not in set(global_top30)
                   ]}, handle, indent=2)
    _plot_feature_ranking(table, output_dir, plot_top_k)
    _plot_feature_distributions(x, y, table, {name: index for index, name in enumerate(features)}, output_dir, plot_top_k)
    return table


def _plot_feature_ranking(table: pd.DataFrame, output_dir: str, top_k: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[feature analysis] matplotlib unavailable; CSV and JSON outputs were still written.")
        return
    top = table.head(max(1, top_k)).iloc[::-1]
    fig, axis = plt.subplots(figsize=(11, max(4, 0.42 * len(top))))
    axis.barh(top["feature"], top["separation_roc_auc"], color="#2979b9")
    axis.set_xlabel("Univariate separation ROC-AUC (orientation independent)")
    axis.set_title("Top Benign-vs-Infilteration features")
    axis.set_xlim(0.5, 1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "top_feature_separation_auc.png"), dpi=160)
    plt.close(fig)


def _plot_feature_distributions(x: np.ndarray, y: np.ndarray, table: pd.DataFrame,
                                feature_index: Dict[str, int], output_dir: str, top_k: int) -> None:
    """Write overlaid distributions for the strongest diagnostic features[cite: 6]."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out = Path(output_dir) / "feature_distributions"
    out.mkdir(exist_ok=True)
    for feature in table.head(max(1, top_k))["feature"]:
        index = feature_index[feature]
        fig, axis = plt.subplots(figsize=(8, 4.5))
        axis.hist(x[y == 0, index], bins=50, density=True, alpha=0.55, label=BENIGN)
        axis.hist(x[y == 1, index], bins=50, density=True, alpha=0.55, label=INFILTERATION)
        axis.set_title(f"Benign vs Infilteration: {feature}")
        axis.set_xlabel(feature)
        axis.set_ylabel("Density")
        axis.legend()
        fig.tight_layout()
        safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in feature)
        fig.savefig(out / f"{safe_name}.png", dpi=160)
        plt.close(fig)


def _evaluate_active(clf, x: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    prediction = clf.predict(x)
    accuracy = accuracy_score(y, prediction)
    macro_precision = precision_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)
    macro_recall = recall_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)
    macro_f1 = f1_score(y, prediction, labels=[0, 1], average="macro", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy), "macro_precision": float(macro_precision),
            "macro_recall": float(macro_recall), "macro_f1": float(macro_f1),
            "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
            "tpr": float(tp / (tp + fn)) if tp + fn else 0.0,
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}


def _prepare_binary_frame(path: str, is_parquet: bool, source_ids: List[int], features: List[str],
                          cap_per_class: int, full_to_local: Dict[int, int]) -> pd.DataFrame:
    frame = _stream_labels(path, is_parquet, source_ids, features, cap_per_class * len(source_ids))
    if frame.empty:
        raise RuntimeError("No rows were found for Benign and Infilteration.")
    frame = stratify_by_class(frame, cap_per_class, features)
    frame["label"] = frame["label"].map(full_to_local).astype(int)
    if set(frame["label"].unique()) != {0, 1}:
        raise RuntimeError("The sampled data did not contain both Benign and Infilteration.")
    return frame


def run(args) -> Dict[str, object]:
    set_global_seed(args.seed)
    pre_dir = detect_pre_dir(args.data_root)
    train_path, test_path, is_parquet = detect_files(pre_dir)
    labels = load_label_dict(pre_dir)
    for name in (BENIGN, INFILTERATION):
        if name not in labels:
            raise KeyError(f"'{name}' is absent from {os.path.join(pre_dir, 'label_dict.json')}")
    
    # 1. Baseline features always fetched for the analysis phase
    baseline_features = get_feature_cols_parquet(train_path) if is_parquet else get_feature_cols_csv(train_path)
    
    # 2. Extract global top 30 if file exists (needed for comparison/reporting in analyse_features)
    global_top30 = []
    if os.path.exists(args.global_top30_file):
        global_top30 = _load_global_top30(args.global_top30_file, baseline_features)
        
    run_dir, ckpt_dir = ensure_run_dirs(args.run_dir) if args.run_dir else build_run_dirs("outputs/benign_vs_infilteration")
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    source_ids = [int(labels[BENIGN]), int(labels[INFILTERATION])]
    full_to_local = {source_ids[0]: 0, source_ids[1]: 1}

    # 3. Perform the analysis step ALWAYS using all baseline features
    analysis_frame = _prepare_binary_frame(train_path, is_parquet, source_ids, baseline_features,
                                           args.analysis_cap_per_class, full_to_local)
    ranking = analyse_features(analysis_frame, baseline_features, global_top30, run_dir, args.seed,
                               args.analysis_plot_top_k)

    # 4. Resolve the active model_features based on experiment mode
    if args.feature_mode == "baseline":
        model_features = baseline_features
    elif args.feature_mode == "top30":
        if not global_top30:
            raise RuntimeError(f"Global Top30 file {args.global_top30_file} missing but required for top30 mode.")
        model_features = global_top30
    elif args.feature_mode == "infilteration_topn":
        infilteration_specific_topn = ranking.head(args.infilteration_top_n)["feature"].tolist()
        model_features = infilteration_specific_topn
    else:
        raise ValueError(f"Unknown feature mode: {args.feature_mode}")
        
    # Match main2.py's stage order: cap the binary sliding-window pool, then
    # stratify it; independently stream the incoming class for CGAN training.
    stage_train = _stream_labels(train_path, is_parquet, source_ids, model_features, args.seen_cap_total)
    if stage_train.empty:
        raise RuntimeError("The binary sliding-window training pool is empty.")
    if args.seen_cap_per_class > 0:
        stage_train = stratify_by_class(stage_train, args.seen_cap_per_class, model_features)
    stage_train["label"] = stage_train["label"].map(full_to_local).astype(int)
    if set(stage_train["label"].unique()) != {0, 1}:
        raise RuntimeError("The binary sliding-window training pool did not contain both classes.")
        
    stage_test = _prepare_binary_frame(test_path, is_parquet, source_ids, model_features,
                                       args.test_cap_per_class, full_to_local)
    new_attack_df = _stream_labels(train_path, is_parquet, [source_ids[1]], model_features, args.unseen_cap)
    if new_attack_df.empty:
        raise RuntimeError("No Infilteration rows were available for CGAN training.")
    new_attack_df["label"] = new_attack_df["label"].map(full_to_local).astype(int)
    
    x_train = stage_train[model_features].to_numpy(dtype=np.float32)
    y_train = stage_train["label"].to_numpy(dtype=int)
    x_new = new_attack_df[model_features].to_numpy(dtype=np.float32)
    y_new = new_attack_df["label"].to_numpy(dtype=int)
    x_test = stage_test[model_features].to_numpy(dtype=np.float32)
    y_test = stage_test["label"].to_numpy(dtype=int)

    # MLP dynamically matches len(model_features)
    clf = MLPClassifierTorch(MLPConfig(input_dim=len(model_features), num_classes=2,
        hidden_sizes=tuple(args.mlp_hidden), dropout=args.mlp_dropout, lr=args.mlp_lr,
        weight_decay=args.mlp_weight_decay, seed=args.seed, grad_clip=1.0, class_weight=None))
    clf.fit(x_train, y_train, epochs=args.mlp_epochs, batch_size=args.mlp_batch, verbose=1)
    
    # CGAN dynamically matches len(model_features)
    gan = ConditionalGAN(x_dim=len(model_features), num_classes=2, noise_dim=args.gan_noise,
        min_units=args.gan_hidden, g_layers=args.gan_glayers, d_layers=args.gan_dlayers,
        batch_size=args.gan_batch, lr=args.gan_lr, seed=args.seed)
    gan.train(x_new, y_new, epochs=args.gan_epochs, verbose=True)
    
    # Replay Buffer dynamically matches len(model_features)
    replay = ClassReplayBuffer(n_classes=2, capacity_per_class=args.replay_cap,
                               feature_dim=len(model_features), seed=args.seed)
    for _, group in stage_train.groupby("label"):
        sample = group if len(group) <= args.seed_replay_per_class else group.sample(
            n=args.seed_replay_per_class, random_state=args.seed)
        replay.add(sample[model_features].to_numpy(dtype=np.float32), sample["label"].to_numpy(dtype=int))

    # This is the same stage construction used by main2.py: CGAN is restricted to
    # the just-introduced attack and PPO decides the CGAN/replay quantities per class[cite: 6].
    env = NIDSHybridEnvGym(n_labels=2, test=stage_test[["label"] + model_features],
        train_full=stage_train[["label"] + model_features].iloc[:1], model=clf, cgan=gan,
        replay_buffer=replay, max_gen_per_class=args.max_gen, max_replay_per_class=args.max_rep,
        max_step_size=args.horizon, use_delta_accuracy=args.delta_acc, reward_beta=args.reward_beta,
        reward_lambda_mode=args.reward_lambda_mode, reward_fpr_weight=args.reward_fpr_weight,
        label_names=[BENIGN, INFILTERATION], seed=args.seed, active_label_ids=[0, 1], gan_class_ids=[1])
    cfg = PPOConfig(state_dim=env.observation_space.shape[0], nvec=env.action_space.nvec,
        lr_actor=args.ppo_lr_actor, lr_critic=args.ppo_lr_critic, gamma=args.ppo_gamma,
        gae_lambda=args.ppo_lam, clip_eps=args.ppo_clip, vf_coef=args.ppo_vf_coef,
        ent_coef=args.ppo_ent_coef, max_grad_norm=args.ppo_grad_clip, epochs=args.ppo_epochs,
        minibatch_size=args.ppo_batch, seed=args.seed)
    ppo_agent = PPOAgent(cfg)
    logs = train_with_ppo(env, ppo_agent, total_steps=args.ppo_steps, rollout_len=args.rollout_len)
    
    # Eval uses dynamic x_test
    metrics = _evaluate_active(clf, x_test, y_test)
    
    plot_curves(run_dir, logs)
    with open(os.path.join(run_dir, "ppo_logs.json"), "w", encoding="utf-8") as handle:
        json.dump({key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in logs.items()}, handle, indent=2)
    clf.save(os.path.join(ckpt_dir, "mlp_stage_01.pt"))
    gan.save(os.path.join(ckpt_dir, "cgan_infilteration_stage_01.pt"))
    ppo_agent.save(os.path.join(ckpt_dir, "ppo_stage_01.pt"))
    replay.save_npz(os.path.join(ckpt_dir, "replay_buffer_stage_01.npz"))
    
    result = {"protocol": "sliding_window_train__cumulative_evaluation", "stage": 1,
              "benign_class": BENIGN, "new_attack": INFILTERATION,
              "local_label_mapping": {BENIGN: 0, INFILTERATION: 1},
              "feature_mode": args.feature_mode, 
              "infilteration_top_n": args.infilteration_top_n if args.feature_mode == "infilteration_topn" else None,
              "feature_count": len(model_features),
              "model_features": model_features, "metrics": metrics,
              "replay_size_per_class": replay.size_per_class(),
              "feature_analysis": {"baseline_feature_count": len(baseline_features),
                                   "analysis_rows": int(len(analysis_frame)),
                                   "top10_infilteration_specific": ranking.head(10)["feature"].tolist()},
              "checkpoints": {"mlp": "checkpoints/mlp_stage_01.pt",
                              "cgan": "checkpoints/cgan_infilteration_stage_01.pt",
                              "ppo": "checkpoints/ppo_stage_01.pt",
                              "replay": "checkpoints/replay_buffer_stage_01.npz"}}
    with open(os.path.join(run_dir, "benign_infilteration_diagnostic_results.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    run(build_arg_parser().parse_args())