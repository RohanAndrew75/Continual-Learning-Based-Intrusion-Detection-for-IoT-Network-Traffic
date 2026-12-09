"""Standalone Stage 19 CGAN-based synthetic inference demonstration for Phase II NIDS."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Ensure both `src/` and project root are importable regardless of working directory
_THIS_FILE = Path(__file__).resolve()
_SRC_DIR = _THIS_FILE.parent
_PROJECT_ROOT = _SRC_DIR.parent
for _p in (str(_SRC_DIR), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference.checkpoint_utils import (
    CheckpointCompatibilityError,
    DEFAULT_CGAN_DIR,
    DEFAULT_MLP_CHECKPOINT,
    check_cgan_checkpoints_availability,
    inspect_mlp_checkpoint,
    load_experiment_spec,
    load_stage_cgans,
    load_trained_mlp,
)
from inference.evaluator import (
    SYNTHETIC_EVALUATION_DISCLAIMER,
    create_demo_output_dir,
    evaluate_and_save_report,
    run_mlp_synthetic_inference,
)
from inference.ground_truth import (
    compute_synthetic_allocation,
    extract_ground_truth_distribution,
)
from inference.synthetic_generator import generate_synthetic_dataset


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 19 CGAN-Based Synthetic Inference Demonstration (Phase II NIDS)"
    )
    parser.add_argument(
        "--mlp_checkpoint",
        type=str,
        default=str(DEFAULT_MLP_CHECKPOINT),
        help="Path to the trained Stage 19 MLP checkpoint (mlp_stage_19.pt).",
    )
    parser.add_argument(
        "--cgan_dir",
        type=str,
        default=str(DEFAULT_CGAN_DIR),
        help="Directory containing stage-specific CGAN checkpoints (cgan_stage_01.pt .. cgan_stage_19.pt).",
    )
    parser.add_argument(
        "--dataset_csv",
        type=str,
        required=True,
        help="Local path to the original NF-UQ-NIDS-v2 CSV dataset (read for target labels only).",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="Attack",
        help="Target multi-class label column in NF-UQ-NIDS-v2 CSV (default: Attack).",
    )
    parser.add_argument(
        "--stage_manifest",
        type=str,
        default="stage_manifest.json",
        help="Path to stage_manifest.json.",
    )
    parser.add_argument(
        "--feature_file",
        type=str,
        default="src/datasets/top_30_features.json",
        help="Path to top_30_features.json.",
    )
    parser.add_argument(
        "--labels_json",
        type=str,
        default=None,
        help="Optional path to the run's labels.json for additional cross-validation.",
    )
    parser.add_argument(
        "--sampling_mode",
        type=str,
        default="proportional",
        choices=["proportional", "per_class"],
        help="How synthetic sample counts are determined from ground-truth attack classes.",
    )
    parser.add_argument(
        "--total_samples",
        type=int,
        default=19_000,
        help="Total synthetic samples across the 19 attack classes when --sampling_mode proportional.",
    )
    parser.add_argument(
        "--samples_per_class",
        type=int,
        default=1_000,
        help="Synthetic samples per attack class when --sampling_mode per_class.",
    )
    parser.add_argument(
        "--min_samples_per_present_class",
        type=int,
        default=1,
        help="Minimum synthetic samples allocated to any attack class present in the dataset (proportional mode).",
    )
    parser.add_argument(
        "--csv_chunksize",
        type=int,
        default=250_000,
        help="Chunk size for streaming target labels from NF-UQ-NIDS-v2 CSV.",
    )
    parser.add_argument(
        "--gen_batch_size",
        type=int,
        default=1024,
        help="Batch size for CGAN synthetic feature generation.",
    )
    parser.add_argument(
        "--infer_batch_size",
        type=int,
        default=2048,
        help="Batch size for MLP classifier inference.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible synthetic generation.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Dedicated output directory (defaults to outputs/stage19_synthetic_demo/<timestamp>).",
    )
    parser.add_argument(
        "--save_synthetic_dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save generated synthetic feature matrix and labels as synthetic_top30_dataset.npz.",
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="Validate metadata, MLP checkpoint, CGAN availability, and CSV label distribution without generating.",
    )
    return parser


def run_synthetic_demo(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the full Stage 19 CGAN synthetic inference pipeline."""
    print("[demo] phase=Validating project metadata & feature specification", flush=True)
    mlp_preview = inspect_mlp_checkpoint(args.mlp_checkpoint)
    labels_json_path = args.labels_json or mlp_preview.get("labels_json")
    spec = load_experiment_spec(
        manifest_path=args.stage_manifest,
        feature_file_path=args.feature_file,
        labels_json_path=labels_json_path,
    )

    print("[demo] phase=Validating Stage 19 MLP classifier checkpoint", flush=True)
    clf, mlp_meta = load_trained_mlp(args.mlp_checkpoint, spec)
    print(
        f"[demo] Loaded MLP: {mlp_meta['filename']} | "
        f"input_dim={mlp_meta['input_dim']} | hidden={mlp_meta['hidden_sizes']} | "
        f"num_classes={mlp_meta['num_classes']}",
        flush=True,
    )

    print("[demo] phase=Checking CGAN checkpoint availability", flush=True)
    cgan_status = check_cgan_checkpoints_availability(args.cgan_dir, spec)
    print(
        f"[demo] CGAN checkpoints in {cgan_status['cgan_dir']}: "
        f"{cgan_status['total_present']}/{cgan_status['total_expected']} present",
        flush=True,
    )

    print("[demo] phase=Extracting ground-truth attack distribution from NF-UQ-NIDS-v2", flush=True)
    distribution_info = extract_ground_truth_distribution(
        csv_path=args.dataset_csv,
        spec=spec,
        target_col=args.target_col,
        chunksize=args.csv_chunksize,
        progress_callback=lambda chunk_idx, rows: (
            print(f"[demo] Scanned {rows:,} rows ({chunk_idx} chunks)...", flush=True)
            if chunk_idx % 20 == 0
            else None
        ),
    )
    print(
        f"[demo] Ground-truth scan complete: {distribution_info['total_rows_scanned']:,} rows scanned | "
        f"{distribution_info['total_manifest_attack_rows']:,} manifest attack rows | "
        f"{distribution_info['benign_rows_excluded']:,} Benign rows excluded",
        flush=True,
    )

    allocation_plan = compute_synthetic_allocation(
        distribution_info=distribution_info,
        spec=spec,
        sampling_mode=args.sampling_mode,
        total_samples=args.total_samples,
        samples_per_class=args.samples_per_class,
        min_samples_per_present_class=args.min_samples_per_present_class,
    )

    if args.check_only:
        summary = {
            "mode": "check_only",
            "mlp_checkpoint": mlp_meta,
            "cgan_availability": cgan_status,
            "ground_truth_distribution": distribution_info,
            "allocation_plan": allocation_plan,
        }
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    stages_needed = [
        int(row["stage"])
        for row in allocation_plan["stage_plan"]
        if int(row["synthetic_samples_requested"]) > 0
    ]

    print("[demo] phase=Loading and validating stage-specific CGAN checkpoints", flush=True)
    generators, cgan_metadata = load_stage_cgans(
        cgan_dir=args.cgan_dir,
        spec=spec,
        mlp_meta=mlp_meta,
        stages_needed=stages_needed,
    )

    print("[demo] phase=Generating synthetic Top30 features via CGANs", flush=True)
    X_synth, y_true, provenance, generation_seconds = generate_synthetic_dataset(
        generators=generators,
        cgan_metadata=cgan_metadata,
        allocation_plan=allocation_plan,
        spec=spec,
        batch_size=args.gen_batch_size,
        seed=args.seed,
        progress_callback=lambda stg, total, atk, n: print(
            f"[demo] stage={stg}/{total} | generated {n:,} synthetic samples for {atk}",
            flush=True,
        ),
    )

    print("[demo] phase=Running Stage 19 MLP inference on synthetic features", flush=True)
    y_pred, y_proba, inference_seconds = run_mlp_synthetic_inference(
        clf=clf,
        X_synth=X_synth,
        batch_size=args.infer_batch_size,
    )

    print("[demo] phase=Evaluating predictions and saving demonstration report", flush=True)
    out_dir = Path(args.output_dir) if args.output_dir else create_demo_output_dir()
    report = evaluate_and_save_report(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        X_synth=X_synth,
        spec=spec,
        mlp_meta=mlp_meta,
        cgan_metadata=cgan_metadata,
        distribution_info=distribution_info,
        allocation_plan=allocation_plan,
        provenance=provenance,
        generation_seconds=generation_seconds,
        inference_seconds=inference_seconds,
        seed=args.seed,
        output_dir=out_dir,
        save_synthetic_dataset=args.save_synthetic_dataset,
    )

    metrics = report["summary_metrics"]
    print("\n" + "=" * 72, flush=True)
    print(SYNTHETIC_EVALUATION_DISCLAIMER, flush=True)
    print("=" * 72, flush=True)
    print(f"Output directory       : {report['output_dir']}", flush=True)
    print(f"Synthetic samples      : {metrics['total_synthetic_samples']:,}", flush=True)
    print(f"Accuracy               : {metrics['accuracy']:.4f}", flush=True)
    print(f"Macro Precision (19)   : {metrics['macro_precision_19_attacks']:.4f}", flush=True)
    print(f"Macro Recall (19)      : {metrics['macro_recall_19_attacks']:.4f}", flush=True)
    print(f"Macro-F1 (19)          : {metrics['macro_f1_19_attacks']:.2%}", flush=True)
    print(f"Predicted as Benign    : {metrics['predicted_as_benign_count']:,} ({metrics['false_benign_rate_on_synthetic_attacks']:.2%})", flush=True)
    print(f"Generation time (s)    : {metrics['generation_seconds']:.3f}", flush=True)
    print(f"Inference time (s)     : {metrics['inference_seconds']:.3f}", flush=True)
    print(f"[demo] report_path={report['artifacts']['report_json']}", flush=True)
    return report


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        run_synthetic_demo(args)
    except (FileNotFoundError, KeyError, ValueError, CheckpointCompatibilityError) as exc:
        print(f"[demo][error] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
