"""Checkpoint inspection, compatibility validation, and restoration utilities."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    from models.mlp_classifier import MLPClassifierTorch, MLPConfig
    from models.cgan import ConditionalGANTorch
except ModuleNotFoundError:
    from src.models.mlp_classifier import MLPClassifierTorch, MLPConfig
    from src.models.cgan import ConditionalGANTorch


EXPECTED_PROTOCOL = "sliding_window_train__cumulative_evaluation"
EXPECTED_FEATURE_COUNT = 30
DEFAULT_CGAN_DIR = Path("outputs") / "New Baseline Top30 19 Stage Run CGAN" / "checkpoints"
DEFAULT_MLP_CHECKPOINT = DEFAULT_CGAN_DIR / "mlp_stage_19.pt"


class CheckpointCompatibilityError(RuntimeError):
    """Raised when required checkpoints are missing or incompatible."""


@dataclass(frozen=True)
class ExperimentSpec:
    """Authoritative class and feature specification derived from project metadata."""
    benign_class: str
    attack_order: List[str]
    active_class_names: List[str]
    name_to_local_id: Dict[str, int]
    local_id_to_name: Dict[int, str]
    stage_to_attack: Dict[int, str]
    stage_to_local_id: Dict[int, int]
    feature_columns: List[str]

    @property
    def num_classes(self) -> int:
        return len(self.active_class_names)

    @property
    def num_stages(self) -> int:
        return len(self.attack_order)

    @property
    def feature_dim(self) -> int:
        return len(self.feature_columns)


def load_experiment_spec(
    manifest_path: str | Path,
    feature_file_path: str | Path,
    labels_json_path: Optional[str | Path] = None,
) -> ExperimentSpec:
    """Load and cross-validate stage_manifest.json, top_30_features.json, and optional labels.json."""
    m_path = Path(manifest_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Stage manifest not found: {m_path}")

    with m_path.open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if manifest.get("protocol") != EXPECTED_PROTOCOL:
        raise CheckpointCompatibilityError(
            f"Unsupported stage_manifest protocol: {manifest.get('protocol')!r} "
            f"(expected {EXPECTED_PROTOCOL!r})."
        )

    benign_class = manifest.get("benign_class")
    attack_order = list(manifest.get("attack_order") or [])
    stages = list(manifest.get("stages") or [])

    if not benign_class or not attack_order or not stages:
        raise CheckpointCompatibilityError(
            "stage_manifest.json must contain non-empty 'benign_class', 'attack_order', and 'stages'."
        )
    if len(stages) != len(attack_order):
        raise CheckpointCompatibilityError(
            f"Stage count ({len(stages)}) does not match attack_order length ({len(attack_order)})."
        )

    active_class_names = [benign_class] + attack_order
    if len(set(active_class_names)) != len(active_class_names):
        raise CheckpointCompatibilityError("Duplicate class names detected in stage_manifest.json.")

    name_to_local_id = {name: idx for idx, name in enumerate(active_class_names)}
    local_id_to_name = {idx: name for idx, name in enumerate(active_class_names)}

    stage_to_attack: Dict[int, str] = {}
    stage_to_local_id: Dict[int, int] = {}
    for expected_idx, stage in enumerate(stages, start=1):
        stage_idx = int(stage["index"])
        new_attack = str(stage["new_attack"])
        if stage_idx != expected_idx:
            raise CheckpointCompatibilityError(
                f"Expected sequential stage index {expected_idx}, found {stage_idx}."
            )
        if new_attack != attack_order[expected_idx - 1]:
            raise CheckpointCompatibilityError(
                f"Stage {stage_idx} new_attack={new_attack!r} does not match "
                f"attack_order[{expected_idx - 1}]={attack_order[expected_idx - 1]!r}."
            )
        stage_to_attack[stage_idx] = new_attack
        stage_to_local_id[stage_idx] = name_to_local_id[new_attack]

    f_path = Path(feature_file_path)
    if not f_path.is_file():
        raise FileNotFoundError(f"Top30 feature file not found: {f_path}")

    with f_path.open("r", encoding="utf-8") as fh:
        feature_columns = json.load(fh)

    if not isinstance(feature_columns, list) or not all(isinstance(c, str) for c in feature_columns):
        raise CheckpointCompatibilityError(
            f"Feature file {f_path} must contain a JSON list of feature-name strings."
        )
    if len(feature_columns) != EXPECTED_FEATURE_COUNT:
        raise CheckpointCompatibilityError(
            f"Expected exactly {EXPECTED_FEATURE_COUNT} features in {f_path}, found {len(feature_columns)}."
        )
    if len(set(feature_columns)) != len(feature_columns):
        raise CheckpointCompatibilityError(f"Duplicate feature names found in {f_path}.")

    if labels_json_path is not None:
        l_path = Path(labels_json_path)
        if not l_path.is_file():
            raise FileNotFoundError(f"Run labels.json not found: {l_path}")
        with l_path.open("r", encoding="utf-8") as fh:
            run_labels = json.load(fh)

        saved_name_to_id = run_labels.get("name_to_id")
        if saved_name_to_id is not None and saved_name_to_id != name_to_local_id:
            raise CheckpointCompatibilityError(
                "Class mapping in run labels.json does not match stage_manifest.json."
            )

        saved_features = run_labels.get("feature_columns")
        if saved_features is not None and list(saved_features) != feature_columns:
            raise CheckpointCompatibilityError(
                "Feature ordering in run labels.json does not match top_30_features.json."
            )

    return ExperimentSpec(
        benign_class=benign_class,
        attack_order=attack_order,
        active_class_names=active_class_names,
        name_to_local_id=name_to_local_id,
        local_id_to_name=local_id_to_name,
        stage_to_attack=stage_to_attack,
        stage_to_local_id=stage_to_local_id,
        feature_columns=feature_columns,
    )


def discover_mlp_checkpoints(search_root: str | Path = "outputs") -> List[Path]:
    """Find candidate MLP classifier checkpoints under search_root."""
    root = Path(search_root)
    if not root.exists():
        return []
    candidates = sorted(
        root.rglob("mlp_stage_*.pt"),
        key=lambda p: (0 if p.name == "mlp_stage_19.pt" else 1, str(p)),
    )
    return candidates


def inspect_mlp_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    """Read and validate metadata from an MLPClassifierTorch checkpoint without modifying it."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"MLP checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "cfg" not in ckpt:
        raise CheckpointCompatibilityError(
            f"Invalid MLP checkpoint format in {path}: expected keys 'state_dict' and 'cfg'."
        )

    raw_cfg = dict(ckpt["cfg"])
    required_keys = {"input_dim", "num_classes", "hidden_sizes"}
    missing_keys = required_keys - set(raw_cfg.keys())
    if missing_keys:
        raise CheckpointCompatibilityError(
            f"MLP checkpoint {path} is missing required config fields: {sorted(missing_keys)}"
        )

    state_dict = ckpt["state_dict"]
    weight_keys = sorted(k for k in state_dict.keys() if k.endswith(".weight"))
    if not weight_keys:
        raise CheckpointCompatibilityError(f"MLP checkpoint {path} state_dict has no layer weights.")

    first_w = state_dict[weight_keys[0]]
    last_w = state_dict[weight_keys[-1]]
    inferred_in = int(first_w.shape[1])
    inferred_out = int(last_w.shape[0])

    if int(raw_cfg["input_dim"]) != inferred_in or int(raw_cfg["num_classes"]) != inferred_out:
        raise CheckpointCompatibilityError(
            f"MLP checkpoint {path} cfg dimensions ({raw_cfg['input_dim']} -> {raw_cfg['num_classes']}) "
            f"do not match state_dict weights ({inferred_in} -> {inferred_out})."
        )

    run_dir = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    labels_candidate = run_dir / "labels.json"
    stage_complete_path = path.parent / f"stage_{path.stem.replace('mlp_stage_', '')}_complete.json"
    stage_meta: Optional[Dict[str, Any]] = None
    if stage_complete_path.is_file():
        with stage_complete_path.open("r", encoding="utf-8") as fh:
            stage_meta = json.load(fh)

    return {
        "path": str(path),
        "filename": path.name,
        "input_dim": int(raw_cfg["input_dim"]),
        "num_classes": int(raw_cfg["num_classes"]),
        "hidden_sizes": tuple(int(x) for x in raw_cfg["hidden_sizes"]),
        "dropout": float(raw_cfg.get("dropout", 0.0)),
        "lr": float(raw_cfg.get("lr", 1e-3)),
        "weight_decay": float(raw_cfg.get("weight_decay", 0.0)),
        "seed": raw_cfg.get("seed"),
        "grad_clip": raw_cfg.get("grad_clip", 1.0),
        "class_weight": raw_cfg.get("class_weight"),
        "labels_json": str(labels_candidate) if labels_candidate.is_file() else None,
        "stage_metadata": stage_meta,
    }


def load_trained_mlp(checkpoint_path: str | Path, spec: ExperimentSpec) -> Tuple[MLPClassifierTorch, Dict[str, Any]]:
    """Validate and restore MLPClassifierTorch from checkpoint_path in eval mode."""
    meta = inspect_mlp_checkpoint(checkpoint_path)
    if meta["input_dim"] != spec.feature_dim:
        raise CheckpointCompatibilityError(
            f"MLP input_dim={meta['input_dim']} does not match expected Top30 feature count ({spec.feature_dim})."
        )
    if meta["num_classes"] != spec.num_classes:
        raise CheckpointCompatibilityError(
            f"MLP num_classes={meta['num_classes']} does not match manifest class count ({spec.num_classes})."
        )

    cfg = MLPConfig(
        input_dim=meta["input_dim"],
        num_classes=meta["num_classes"],
        hidden_sizes=meta["hidden_sizes"],
        dropout=meta["dropout"],
        lr=meta["lr"],
        weight_decay=meta["weight_decay"],
        seed=meta["seed"],
        grad_clip=meta["grad_clip"],
        class_weight=meta["class_weight"],
    )
    clf = MLPClassifierTorch(cfg)
    clf.load(str(checkpoint_path))
    clf.model.eval()
    return clf, meta


def expected_cgan_filename(stage_number: int) -> str:
    return f"cgan_stage_{stage_number:02d}.pt"


def check_cgan_checkpoints_availability(
    cgan_dir: str | Path,
    spec: ExperimentSpec,
) -> Dict[str, Any]:
    """Validate each expected checkpoint's presence and saved architecture metadata.

    This is a CPU-only structural check.  Network restoration and a generation
    probe are performed by :func:`load_stage_cgans` immediately before
    inference.
    """
    base = Path(cgan_dir)
    present: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    compatible: List[Dict[str, Any]] = []
    incompatible: List[Dict[str, Any]] = []

    for stage_num in range(1, spec.num_stages + 1):
        attack_name = spec.stage_to_attack[stage_num]
        local_id = spec.stage_to_local_id[stage_num]
        fname = expected_cgan_filename(stage_num)
        fpath = base / fname
        entry = {
            "stage": stage_num,
            "attack_name": attack_name,
            "local_class_id": local_id,
            "filename": fname,
            "expected_path": str(fpath),
            "exists": fpath.is_file(),
        }
        if fpath.is_file():
            present.append(entry)
            try:
                meta = inspect_cgan_checkpoint(fpath)
                if meta["x_dim"] != spec.feature_dim:
                    raise CheckpointCompatibilityError(
                        f"x_dim={meta['x_dim']} does not match Top30 feature dimension "
                        f"({spec.feature_dim})."
                    )
                if meta["num_classes"] != spec.num_classes:
                    raise CheckpointCompatibilityError(
                        f"num_classes={meta['num_classes']} does not match manifest class count "
                        f"({spec.num_classes})."
                    )
                entry.update(status="Compatible", compatible=True, inspection=meta)
                compatible.append(entry)
            except Exception as exc:
                entry.update(status="Incompatible", compatible=False, error=str(exc))
                incompatible.append(entry)
        else:
            entry.update(status="Missing", compatible=False)
            missing.append(entry)

    return {
        "cgan_dir": str(base),
        "dir_exists": base.is_dir(),
        "total_expected": spec.num_stages,
        "total_present": len(present),
        "total_missing": len(missing),
        "all_present": len(missing) == 0,
        "total_compatible": len(compatible),
        "total_incompatible": len(incompatible),
        "all_compatible": len(missing) == 0 and len(incompatible) == 0,
        "present": present,
        "missing": missing,
        "compatible": compatible,
        "incompatible": incompatible,
    }


def inspect_cgan_checkpoint(checkpoint_path: str | Path) -> Dict[str, Any]:
    """Read and validate metadata from a ConditionalGANTorch checkpoint."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"CGAN checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict) or "G" not in ckpt or "D" not in ckpt or "cfg" not in ckpt:
        raise CheckpointCompatibilityError(
            f"Invalid CGAN checkpoint format in {path}: expected keys 'G', 'D', and 'cfg'."
        )

    raw_cfg = dict(ckpt["cfg"])
    required_keys = {"x_dim", "num_classes", "noise_dim", "min_units", "g_layers", "d_layers"}
    missing_keys = required_keys - set(raw_cfg.keys())
    if missing_keys:
        raise CheckpointCompatibilityError(
            f"CGAN checkpoint {path} is missing required config fields: {sorted(missing_keys)}"
        )

    g_state = ckpt["G"]
    if not isinstance(g_state, dict):
        raise CheckpointCompatibilityError(f"CGAN checkpoint {path} has an invalid generator state_dict.")

    metadata = ckpt.get("metadata") or {}
    architecture = metadata.get("architecture") or {}
    output_activation = architecture.get("generator_output_activation", raw_cfg.get("output_activation", "linear"))
    expected_in = int(raw_cfg["noise_dim"]) + int(raw_cfg["num_classes"])

    if output_activation == "feature_aware":
        input_key, output_key = "input_proj.0.weight", "head.weight"
        if input_key not in g_state or output_key not in g_state:
            raise CheckpointCompatibilityError(
                f"Feature-aware CGAN checkpoint {path} is missing {input_key!r} or {output_key!r}."
            )
        actual_in = int(g_state[input_key].shape[1])
        actual_out = int(g_state[output_key].shape[0])
        transform_state = metadata.get("transform_state")
        if not isinstance(transform_state, dict) or not transform_state.get("fitted"):
            raise CheckpointCompatibilityError(
                f"Feature-aware CGAN checkpoint {path} is missing fitted transform_state metadata."
            )
        encoded_dim = transform_state.get("encoded_dim")
        if encoded_dim is None or actual_out != int(encoded_dim):
            raise CheckpointCompatibilityError(
                f"Feature-aware generator encoded output dim ({actual_out}) does not match "
                f"transformer encoded_dim ({encoded_dim})."
            )
    else:
        legacy_weights = []
        for key in g_state:
            match = re.fullmatch(r"net\.(\d+)\.weight", key)
            if match:
                legacy_weights.append((int(match.group(1)), key))
        if not legacy_weights:
            raise CheckpointCompatibilityError(
                f"Legacy CGAN checkpoint {path} has no sequential generator weights."
            )
        legacy_weights.sort()
        actual_in = int(g_state[legacy_weights[0][1]].shape[1])
        actual_out = int(g_state[legacy_weights[-1][1]].shape[0])

    if actual_in != expected_in:
        raise CheckpointCompatibilityError(
            f"CGAN checkpoint {path} generator input dim ({actual_in}) != "
            f"noise_dim + num_classes ({expected_in})."
        )
    if output_activation != "feature_aware" and actual_out != int(raw_cfg["x_dim"]):
        raise CheckpointCompatibilityError(
            f"CGAN checkpoint {path} generator output dim ({actual_out}) != x_dim ({raw_cfg['x_dim']})."
        )

    return {
        "path": str(path),
        "filename": path.name,
        "cfg": raw_cfg,
        "x_dim": int(raw_cfg["x_dim"]),
        "num_classes": int(raw_cfg["num_classes"]),
        "noise_dim": int(raw_cfg["noise_dim"]),
        "min_units": int(raw_cfg["min_units"]),
        "g_layers": int(raw_cfg["g_layers"]),
        "d_layers": int(raw_cfg["d_layers"]),
        "output_activation": output_activation,
        "encoded_dim": actual_out if output_activation == "feature_aware" else None,
        "has_metadata": bool(ckpt.get("metadata")),
        "clamp_outputs": bool(raw_cfg.get("clamp_outputs", output_activation == "linear")),
    }


def load_stage_cgans(
    cgan_dir: str | Path,
    spec: ExperimentSpec,
    mlp_meta: Dict[str, Any],
    stages_needed: Optional[List[int]] = None,
) -> Tuple[Dict[int, ConditionalGANTorch], Dict[int, Dict[str, Any]]]:
    """
    Validate and restore stage-specific ConditionalGANTorch models.

    Raises CheckpointCompatibilityError with explicit missing filenames and paths
    if any required checkpoint is missing or incompatible.
    """
    availability = check_cgan_checkpoints_availability(cgan_dir, spec)
    needed_set = set(stages_needed) if stages_needed is not None else set(range(1, spec.num_stages + 1))

    missing_required = [item for item in availability["missing"] if item["stage"] in needed_set]
    if missing_required:
        missing_lines = "\n".join(
            f"  - Stage {m['stage']:02d} ({m['attack_name']}, class_id={m['local_class_id']}): "
            f"{m['filename']} -> expected at {m['expected_path']}"
            for m in missing_required
        )
        raise CheckpointCompatibilityError(
            "Stage 19 demonstration cannot complete because required CGAN checkpoints are missing.\n"
            f"Expected checkpoint directory: {availability['cgan_dir']}\n"
            f"Missing checkpoints ({len(missing_required)}):\n{missing_lines}\n"
            "Please supply the trained CGAN checkpoints after the 19-stage experiment completes."
        )

    incompatible_required = [item for item in availability["incompatible"] if item["stage"] in needed_set]
    if incompatible_required:
        details = "\n".join(
            f"  - Stage {item['stage']:02d} ({item['filename']}): {item['error']}"
            for item in incompatible_required
        )
        raise CheckpointCompatibilityError(
            "Required CGAN checkpoints failed compatibility inspection:\n" + details
        )

    generators: Dict[int, ConditionalGANTorch] = {}
    cgan_metadata: Dict[int, Dict[str, Any]] = {}

    for stage_num in sorted(needed_set):
        attack_name = spec.stage_to_attack[stage_num]
        local_id = spec.stage_to_local_id[stage_num]
        ckpt_path = Path(cgan_dir) / expected_cgan_filename(stage_num)

        meta = inspect_cgan_checkpoint(ckpt_path)
        if meta["x_dim"] != spec.feature_dim or meta["x_dim"] != mlp_meta["input_dim"]:
            raise CheckpointCompatibilityError(
                f"CGAN {ckpt_path.name} x_dim={meta['x_dim']} is incompatible with "
                f"MLP input_dim={mlp_meta['input_dim']} and Top30 features ({spec.feature_dim})."
            )
        if meta["num_classes"] != spec.num_classes or meta["num_classes"] != mlp_meta["num_classes"]:
            raise CheckpointCompatibilityError(
                f"CGAN {ckpt_path.name} num_classes={meta['num_classes']} is incompatible with "
                f"MLP num_classes={mlp_meta['num_classes']} and manifest classes ({spec.num_classes})."
            )

        raw_cfg = meta["cfg"]
        gan = ConditionalGANTorch(
            x_dim=int(raw_cfg["x_dim"]),
            num_classes=int(raw_cfg["num_classes"]),
            noise_dim=int(raw_cfg["noise_dim"]),
            min_units=int(raw_cfg["min_units"]),
            g_layers=int(raw_cfg["g_layers"]),
            d_layers=int(raw_cfg["d_layers"]),
            batch_size=int(raw_cfg.get("batch_size", 128)),
            lr=float(raw_cfg.get("lr", 1e-3)),
            beta1=float(raw_cfg.get("beta1", 0.5)),
            beta2=float(raw_cfg.get("beta2", 0.999)),
            label_smooth=float(raw_cfg.get("label_smooth", 0.9)),
            clamp_outputs=bool(raw_cfg.get("clamp_outputs", meta["output_activation"] == "linear")),
            balance_sampling=bool(raw_cfg.get("balance_sampling", True)),
            seed=raw_cfg.get("seed", 42),
            output_activation=meta["output_activation"],
            n_modes=int(raw_cfg.get("n_modes", 5)),
            max_categories=int(raw_cfg.get("max_categories", 32)),
            log1p_scale=float(raw_cfg.get("log1p_scale", 1000.0)),
            gumbel_tau=float(raw_cfg.get("gumbel_tau", 0.25)),
            fm_weight=float(raw_cfg.get("fm_weight", 2.0)),
            moment_weight=float(raw_cfg.get("moment_weight", 2.0)),
            corr_weight=float(raw_cfg.get("corr_weight", 1.0)),
            min_updates_per_epoch=int(raw_cfg.get("min_updates_per_epoch", 8)),
            feature_names=raw_cfg.get("feature_names"),
        )
        gan.load(str(ckpt_path), allow_legacy_checkpoint=not meta["has_metadata"])
        gan.G.eval()
        gan.D.eval()

        # Verify conditioning forward pass produces valid (1, feature_dim) float32 output
        probe = gan.generate(labels_int=np.array([local_id], dtype=np.int64), per_label=1)
        if probe.shape != (1, spec.feature_dim) or not np.all(np.isfinite(probe)):
            raise CheckpointCompatibilityError(
                f"CGAN {ckpt_path.name} failed conditioning probe for class_id={local_id} "
                f"({attack_name}): got shape={probe.shape}."
            )

        meta["stage"] = stage_num
        meta["attack_name"] = attack_name
        meta["local_class_id"] = local_id
        generators[stage_num] = gan
        cgan_metadata[stage_num] = meta

    return generators, cgan_metadata
