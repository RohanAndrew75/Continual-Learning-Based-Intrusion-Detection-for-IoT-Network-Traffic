"""Build a reproducible Phase-1-style continual-learning stage manifest.

The manifest references the preprocessed train/test files; it deliberately
does not duplicate their rows.  Consumers stream each stage from the original
Parquet/CSV artifacts using the recorded class IDs and optional per-class caps.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Stage:
    index: int
    new_attack: str
    train_classes: List[str]
    evaluation_classes: List[str]
    train_ids: List[int]
    evaluation_ids: List[int]


def load_name_to_id(preprocessed_dir: str) -> Dict[str, int]:
    path = os.path.join(preprocessed_dir, "label_dict.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path}")
    with open(path, encoding="utf-8") as fh:
        names = list(json.load(fh).keys())
    return {name: idx for idx, name in enumerate(names)}


def build_stage_plan(benign_class: str, attack_order: List[str], name_to_id: Dict[str, int]) -> List[Stage]:
    if not attack_order:
        raise ValueError("attack_order must contain at least one attack class")
    if benign_class not in name_to_id:
        raise ValueError(f"benign_class={benign_class!r} is not in label_dict.json")
    duplicates = sorted({name for name in attack_order if attack_order.count(name) > 1})
    if duplicates:
        raise ValueError(f"attack_order contains duplicate classes: {duplicates}")
    unknown = [name for name in attack_order if name not in name_to_id]
    if unknown:
        raise ValueError(f"attack_order contains classes absent from label_dict.json: {unknown}")
    if benign_class in attack_order:
        raise ValueError("benign_class must not also be an attack stage")

    stages: List[Stage] = []
    for offset, new_attack in enumerate(attack_order):
        train = [benign_class] + ([] if offset == 0 else [attack_order[offset - 1]]) + [new_attack]
        evaluate = [benign_class] + attack_order[: offset + 1]
        stages.append(Stage(
            index=offset + 1,
            new_attack=new_attack,
            train_classes=train,
            evaluation_classes=evaluate,
            train_ids=[name_to_id[name] for name in train],
            evaluation_ids=[name_to_id[name] for name in evaluate],
        ))
    return stages


def write_stage_manifest(
    output_path: str, *, preprocessed_dir: str, benign_class: str, attack_order: List[str],
    train_cap_per_class: Optional[int], test_cap_per_class: Optional[int],
) -> dict:
    mapping = load_name_to_id(preprocessed_dir)
    stages = build_stage_plan(benign_class, attack_order, mapping)
    manifest = {
        "protocol": "sliding_window_train__cumulative_evaluation",
        "preprocessed_dir": os.path.abspath(preprocessed_dir),
        "benign_class": benign_class,
        "attack_order": attack_order,
        "train_cap_per_class": train_cap_per_class,
        "test_cap_per_class": test_cap_per_class,
        "name_to_source_label": mapping,
        "stages": [asdict(stage) for stage in stages],
    }
    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a continual-learning stage manifest from preprocessed data")
    parser.add_argument("--preprocessed_dir", required=True)
    parser.add_argument("--benign_class", required=True)
    parser.add_argument("--attack_order_json", required=True, help="JSON array or path to a JSON array")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train_cap_per_class", type=int, default=None)
    parser.add_argument("--test_cap_per_class", type=int, default=None)
    args = parser.parse_args()
    raw = args.attack_order_json
    if os.path.isfile(raw):
        with open(raw, encoding="utf-8") as fh:
            raw = fh.read()
    order = json.loads(raw)
    if not isinstance(order, list) or not all(isinstance(x, str) for x in order):
        raise SystemExit("--attack_order_json must resolve to a JSON array of class-name strings")
    manifest = write_stage_manifest(
        args.output, preprocessed_dir=args.preprocessed_dir, benign_class=args.benign_class,
        attack_order=order, train_cap_per_class=args.train_cap_per_class,
        test_cap_per_class=args.test_cap_per_class,
    )
    print(f"Wrote {len(manifest['stages'])} stages to {args.output}")


if __name__ == "__main__":
    main()
