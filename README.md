# Continual Learning-Based Intrusion Detection for IoT Network Traffic

This repository contains the Phase 2 implementation of a class-incremental network intrusion detection system for the NF-UQ-NIDS-V2 dataset. It combines an incremental MLP classifier, a conditional GAN (CGAN), a persistent class-wise replay buffer, and PPO-driven sample selection to adapt across attack stages while evaluating cumulatively on all classes seen so far.

The primary experiment is a **19-stage Top-30-feature run**. The repository also retains a separate infiltration-specific feature-ranking artifact and a synthetic-inference demonstration; neither is part of the primary training sequence.

## Repository layout

- `src/main2.py` — manifest-driven Phase 2 continual-learning runner.
- `src/data/preprocessing.py` — memory-safe, streaming CSV preprocessor.
- `src/data/dataloader.py` and `src/data/stage_builder.py` — data loading and stage construction.
- `src/models/` — MLP classifier, CGAN, replay buffer, and tabular transforms.
- `src/rl/` — PPO environment, policy, and runner.
- `stage_manifest.json` and `attack_order.json` — the supplied 19-stage continual-learning sequence.
- `top_30_features.json` and `top_30_features.csv` — ordered Top-30 feature definition used by the primary experiment.
- `infilteration_specific_feature_ranking.json` — a separate infiltration-specific feature-ranking experiment.
- `src/inference/` — Stage 19 synthetic-inference demonstration utilities.
- `dataset_analysis/`, `analysis/`, and `tests/` — supporting analysis and validation material.

## Installation

Create and activate a Python environment, then install the repository requirements.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Dataset and preprocessing

The NF-UQ-NIDS-V2 source data are not included in this repository. Obtain the CSV locally and supply its path when preprocessing. The Phase 2 multi-class label column is `Attack`.
Dataset link: https://www.kaggle.com/datasets/aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset

From the repository root, run:

```powershell
python src/data/preprocessing.py "<path-to-NF-UQ-NIDS-V2.csv>" --class_col Attack --save_dir preprocessed --parquet --chunksize 200000
```

The primary experiment expects this local structure:

```text
preprocessed/
├── train_df.parquet
├── test_df.parquet
└── label_dict.json
```

The preprocessor performs a streaming, stratified train/test split (`test_size=0.20`, `random_state=42` by default), removes non-feature label/source columns where applicable, imputes missing values, and applies global min–max scaling. Class IDs are created from the observed class names; consult the generated `preprocessed/label_dict.json` rather than assuming a fixed numeric mapping.

## Primary experiment: Top-30 continual learning

The primary Phase 2 run uses the exact ordered feature list in `top_30_features.json` through `--feature_mode top30`. It uses `stage_manifest.json`, which defines sliding-window training and cumulative evaluation:

- Stage 1 trains on Benign plus the first attack.
- Each later stage trains on Benign, the preceding attack, and the new attack.
- Evaluation accumulates Benign and every attack introduced through the current stage.

Run the primary experiment from the repository root:

```powershell
python src/main2.py --data_root . --stage_manifest stage_manifest.json --feature_mode top30 --feature_selection_file top_30_features.json
```

The manifest contains 19 attacks and Benign, for 20 active classes at the final stage. `Infilteration` is present in the dataset label mapping but deliberately excluded from this primary sequence because it is not listed in `attack_order.json` or the supplied stage manifest.

The runner defaults are suitable for the configured Phase 2 experiment, including MLP hidden sizes 256/128 with dropout 0.1, 3 MLP epochs with batch size 512, CGAN noise dimension 32 and 8 training epochs, replay capacity 20,000 per class, and PPO adaptation for 50,000 environment steps per stage. Use `python src/main2.py --help` before changing options.

### All-feature reference mode

`--feature_mode baseline` is a separate reference mode that uses all numeric Phase 2 features (41 features in this dataset configuration). It is **not** the primary experiment documented above. If it is used, record the command and generated run metadata alongside its results so it is not confused with the Top-30 run.

## Separate infiltration-specific work

`infilteration_specific_feature_ranking.json` is retained for a separate infiltration-specific feature-ranking experiment. It is not part of the 19-stage primary run and does not alter the supplied attack order. The runner exposes the separate `--feature_mode infilteration_topn` mode for this purpose; use it only with the corresponding ranking artifact and an explicitly documented experiment configuration.

## Outputs and resuming

Unless `--run_dir` is provided, each training run is written to `outputs/<timestamp>/`. The runner creates `checkpoints/` and writes run metadata such as `labels.json`, stage metrics, and final results. Stage checkpoints are named as follows:

```text
outputs/<timestamp>/
├── checkpoints/
│   ├── mlp_stage_01.pt ... mlp_stage_19.pt
│   ├── cgan_stage_01.pt ... cgan_stage_19.pt
│   ├── ppo_stage_01.pt ... ppo_stage_19.pt
│   └── replay_buffer_stage_01.npz ... replay_buffer_stage_19.npz
└── labels.json
```

With the default `--resume` setting, an existing compatible run directory can be resumed. Resume validation checks the manifest, selected features, and core model/PPO configuration.

## Inference demonstration

`src/inference/` is a demonstration module, separate from the training workflow. It uses an existing Stage 19 MLP checkpoint and the stage-specific CGAN checkpoints to generate and classify synthetic samples. It also reads the local source CSV only to obtain the attack-label distribution.

For a Top-30 run, provide checkpoint paths and the local dataset explicitly:

```powershell
python src/inference/demo_inference.py --mlp_checkpoint "<run-dir>\checkpoints\mlp_stage_19.pt" --cgan_dir "<run-dir>\checkpoints" --dataset_csv "<path-to-NF-UQ-NIDS-V2.csv>" --stage_manifest stage_manifest.json --feature_file top_30_features.json
```

The demo writes its results by default under `outputs/stage19_synthetic_demo/<timestamp>/`, including a JSON report, per-class metrics, confusion matrices, prediction alignment data, and (unless disabled) a synthetic Top-30 dataset. It is intended for demonstration and checkpoint validation, not as a replacement for the continual-learning training run.

## Data, checkpoints, and generated files

Large datasets, derived Parquet splits, model checkpoints, and generated outputs are intentionally excluded from GitHub. They are local experiment artifacts and may be substantial in size. The repository includes the code, manifests, feature-selection files, and small label metadata needed to reproduce a run after users provide the source data locally.

Do not commit:

- the original NF-UQ-NIDS-V2 CSV or other raw data;
- `preprocessed/train_df.parquet` and `preprocessed/test_df.parquet`;
- `outputs/`, checkpoints, logs, or generated synthetic data; or
- local virtual environments and caches.

Keep local backups of trained checkpoints when they are needed for inference or later analysis.

## Notes

- CUDA is used when available; the code can otherwise run on CPU.
- The stage manifest, feature-selection file, generated `label_dict.json`, and each run's `labels.json` are the authoritative record of the active classes and selected input features.
- This README documents files included in this repository and the Top-30 Phase 2 experiment. It intentionally does not describe experimental implementations that are not included here.
