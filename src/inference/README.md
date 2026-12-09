## Stage 19 CGAN-Based Synthetic Inference Demonstration (Version 1)

### 1. Required Files & Directory Structure
Run all commands from the project root (`C:\Users\user\Desktop\Phase 2\nids_continual_learning`):
- `stage_manifest.json` — Defines `Benign` (class `0`) and the 19 sequential attack stages (`1..19`).
- `src/datasets/top_30_features.json` — Exact ordered list of 30 Mutual Information-selected features.
- `src/demo_inference.py` — Standalone Stage 19 synthetic inference CLI.
- `src/inference/` — Checkpoint validation, ground-truth label extraction, CGAN generation, and evaluation modules.
- `app.py` — NIDS LAB Streamlit dashboard with integrated **Stage 19 Demo** page.
- Local NF-UQ-NIDS-v2 CSV dataset (e.g., `D:\Datasets\NF-UQ-NIDS-v2.csv`) containing the `Attack` label column.

### 2. Required Checkpoint Files
Inside your experiment checkpoints directory (default: `outputs\New Baseline Top30 19 Stage Run CGAN\checkpoints`):
- `mlp_stage_19.pt` — Final Stage 19 `MLPClassifierTorch` checkpoint (`input_dim=30`, `num_classes=20`).
- `cgan_stage_01.pt` through `cgan_stage_19.pt` — Stage-specific `ConditionalGANTorch` checkpoints (`x_dim=30`, `num_classes=20`), one per attack stage.

### 3. Dependencies
No additional third-party dependencies are required beyond your existing environment (`torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `streamlit`).

### 4. Local Validation (Windows CMD)
Run the offline validation test suite (does not require the 12.7 GB CSV or trained CGAN checkpoints):
```cmd
cd /d "C:\Users\user\Desktop\Phase 2\nids_continual_learning"
python -m unittest tests\test_stage19_demo.py