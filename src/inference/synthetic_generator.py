"""Synthetic Top30 feature generation using trained stage-specific ConditionalGANTorch models."""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from models.cgan import ConditionalGANTorch
except ModuleNotFoundError:
    from src.models.cgan import ConditionalGANTorch

from .checkpoint_utils import ExperimentSpec


def generate_synthetic_dataset(
    generators: Dict[int, ConditionalGANTorch],
    cgan_metadata: Dict[int, Dict[str, Any]],
    allocation_plan: Dict[str, Any],
    spec: ExperimentSpec,
    batch_size: int = 1024,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, str, int], None]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], float]:
    """
    Generate synthetic Top30 feature vectors exclusively via trained stage CGANs.

    Returns:
        X_synth: float32 array of shape (N, 30) — classifier input only
        y_true:  int64 array of shape (N,) — conditioning ground-truth local IDs (1..19)
        provenance: per-stage generation metadata and traceability records
        generation_seconds: elapsed generation wall-clock time
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0.")

    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    X_blocks: List[np.ndarray] = []
    y_blocks: List[np.ndarray] = []
    provenance: List[Dict[str, Any]] = []

    start_time = time.perf_counter()
    cursor = 0

    for row in allocation_plan["stage_plan"]:
        stage_num = int(row["stage"])
        attack_name = str(row["attack_name"])
        local_id = int(row["local_class_id"])
        n_requested = int(row["synthetic_samples_requested"])

        if n_requested <= 0:
            continue

        if stage_num not in generators:
            raise RuntimeError(
                f"No loaded CGAN generator available for Stage {stage_num:02d} ({attack_name})."
            )

        gan = generators[stage_num]
        meta = cgan_metadata[stage_num]
        gan.G.eval()

        # Derive deterministic per-stage sub-seed so results are reproducible
        stage_seed = int(seed) + stage_num * 10_007
        np.random.seed(stage_seed)
        torch.manual_seed(stage_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(stage_seed)

        stage_chunks: List[np.ndarray] = []
        remaining = n_requested
        while remaining > 0:
            current_n = min(int(batch_size), remaining)
            with torch.no_grad():
                fake_batch = gan.generate(
                    labels_int=np.array([local_id], dtype=np.int64),
                    per_label=current_n,
                )
            fake_np = np.asarray(fake_batch, dtype=np.float32)
            if fake_np.shape != (current_n, spec.feature_dim):
                raise ValueError(
                    f"CGAN output shape mismatch at Stage {stage_num:02d} ({attack_name}): "
                    f"expected {(current_n, spec.feature_dim)}, got {fake_np.shape}."
                )
            if not np.all(np.isfinite(fake_np)):
                raise ValueError(
                    f"Non-finite (NaN/Inf) synthetic features generated at Stage {stage_num:02d} ({attack_name})."
                )
            stage_chunks.append(fake_np)
            remaining -= current_n

        X_stage = np.vstack(stage_chunks).astype(np.float32, copy=False)
        y_stage = np.full((n_requested,), local_id, dtype=np.int64)

        X_blocks.append(X_stage)
        y_blocks.append(y_stage)

        provenance.append({
            "stage": stage_num,
            "attack_name": attack_name,
            "local_class_id": local_id,
            "cgan_checkpoint": meta["filename"],
            "cgan_checkpoint_path": meta["path"],
            "stage_seed": stage_seed,
            "samples_generated": int(n_requested),
            "row_start": int(cursor),
            "row_end": int(cursor + n_requested),
            "feature_min": float(np.min(X_stage)),
            "feature_max": float(np.max(X_stage)),
            "feature_mean": float(np.mean(X_stage)),
            "feature_std": float(np.std(X_stage)),
        })
        cursor += n_requested

        if progress_callback is not None:
            progress_callback(stage_num, spec.num_stages, attack_name, n_requested)

    if not X_blocks:
        raise ValueError("Total synthetic samples generated is 0; check sample allocation settings.")

    X_synth = np.vstack(X_blocks).astype(np.float32, copy=False)
    y_true = np.concatenate(y_blocks).astype(np.int64, copy=False)

    # Final integrity validation before returning
    if X_synth.ndim != 2 or X_synth.shape[1] != spec.feature_dim:
        raise ValueError(
            f"Combined synthetic matrix has invalid shape {X_synth.shape}; expected (*, {spec.feature_dim})."
        )
    if X_synth.shape[0] != y_true.shape[0]:
        raise ValueError("Mismatch between synthetic feature row count and conditioning label count.")
    if not np.all(np.isfinite(X_synth)):
        raise ValueError("Combined synthetic feature matrix contains NaN or Inf values.")

    generation_seconds = float(time.perf_counter() - start_time)
    return X_synth, y_true, provenance, generation_seconds