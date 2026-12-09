"""Local validation suite for Stage 19 CGAN-based synthetic inference demonstration."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for p in (str(SRC_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from models.cgan import ConditionalGANTorch
from models.mlp_classifier import MLPClassifierTorch, MLPConfig
from inference.checkpoint_utils import (
    CheckpointCompatibilityError,
    DEFAULT_CGAN_DIR,
    DEFAULT_MLP_CHECKPOINT,
    check_cgan_checkpoints_availability,
    load_experiment_spec,
    load_stage_cgans,
    load_trained_mlp,
)
from inference.evaluator import evaluate_and_save_report, run_mlp_synthetic_inference
from inference.ground_truth import compute_synthetic_allocation, extract_ground_truth_distribution
from inference.synthetic_generator import generate_synthetic_dataset


class TestStage19SyntheticDemo(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest_path = PROJECT_ROOT / "stage_manifest.json"
        self.feature_path = PROJECT_ROOT / "src" / "datasets" / "top_30_features.json"
        self.spec = load_experiment_spec(self.manifest_path, self.feature_path)
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _create_dummy_mlp_checkpoint(self, path: Path, input_dim: int = 30, num_classes: int = 20) -> Path:
        clf = MLPClassifierTorch(
            MLPConfig(
                input_dim=input_dim,
                num_classes=num_classes,
                hidden_sizes=(256, 128),
                dropout=0.1,
                seed=42,
            )
        )
        clf.save(str(path))
        return path

    def _create_dummy_cgan_checkpoint(
        self,
        path: Path,
        x_dim: int = 30,
        num_classes: int = 20,
        seed: int = 42,
    ) -> Path:
        gan = ConditionalGANTorch(
            x_dim=x_dim,
            num_classes=num_classes,
            noise_dim=32,
            min_units=128,
            g_layers=3,
            d_layers=3,
            seed=seed,
        )
        gan.save(str(path))
        return path

    def _create_mock_nids_csv(self, path: Path) -> Path:
        rows = (
            ["Benign"] * 500
            + ["Infilteration"] * 40
            + ["scanning"] * 100
            + ["Reconnaissance"] * 80
            + ["Brute Force"] * 60
            + ["password"] * 50
            + ["Bot"] * 40
            + ["DoS"] * 90
            + ["DDoS"] * 110
            + ["Fuzzers"] * 70
            + ["Exploits"] * 85
            + ["Backdoor"] * 30
            + ["injection"] * 35
            + ["xss"] * 45
            + ["Generic"] * 65
            + ["mitm"] * 25
            + ["ransomware"] * 20
            + ["Shellcode"] * 15
            + ["Analysis"] * 12
            + ["Theft"] * 10
            + ["Worms"] * 8
        )
        df = pd.DataFrame({
            "IPV4_SRC_ADDR": ["192.168.1.1"] * len(rows),
            "LONGEST_FLOW_PKT": np.linspace(0.0, 1.0, len(rows)),
            "Attack": rows,
        })
        df.to_csv(path, index=False)
        return path

    def test_01_top30_feature_ordering_and_class_mapping(self) -> None:
        self.assertEqual(self.spec.feature_dim, 30)
        self.assertEqual(self.spec.num_classes, 20)
        self.assertEqual(self.spec.benign_class, "Benign")
        self.assertEqual(self.spec.name_to_local_id["Benign"], 0)
        self.assertEqual(self.spec.name_to_local_id["scanning"], 1)
        self.assertEqual(self.spec.name_to_local_id["Worms"], 19)
        self.assertNotIn("Infilteration", self.spec.name_to_local_id)

        with self.feature_path.open("r", encoding="utf-8") as fh:
            expected_order = json.load(fh)
        self.assertEqual(self.spec.feature_columns, expected_order)

    def test_02_mlp_checkpoint_loading_and_dimension_validation(self) -> None:
        mlp_path = self._create_dummy_mlp_checkpoint(self.tmp_path / "mlp_stage_19.pt")
        clf, meta = load_trained_mlp(mlp_path, self.spec)
        self.assertEqual(meta["input_dim"], 30)
        self.assertEqual(meta["num_classes"], 20)
        self.assertFalse(clf.model.training)

        bad_mlp = self._create_dummy_mlp_checkpoint(self.tmp_path / "mlp_bad.pt", input_dim=78, num_classes=20)
        with self.assertRaises(CheckpointCompatibilityError):
            load_trained_mlp(bad_mlp, self.spec)

    def test_03_missing_cgan_checkpoints_raise_explicit_error(self) -> None:
        mlp_path = self._create_dummy_mlp_checkpoint(self.tmp_path / "mlp_stage_19.pt")
        _, mlp_meta = load_trained_mlp(mlp_path, self.spec)

        cgan_dir = self.tmp_path / "checkpoints"
        cgan_dir.mkdir()
        self._create_dummy_cgan_checkpoint(cgan_dir / "cgan_stage_01.pt")

        status = check_cgan_checkpoints_availability(cgan_dir, self.spec)
        self.assertFalse(status["all_present"])
        self.assertEqual(status["total_present"], 1)
        self.assertEqual(status["total_missing"], 18)

        with self.assertRaises(CheckpointCompatibilityError) as ctx:
            load_stage_cgans(cgan_dir, self.spec, mlp_meta)
        msg = str(ctx.exception)
        self.assertIn("cgan_stage_02.pt", msg)
        self.assertIn("cgan_stage_19.pt", msg)

    def test_04_cgan_loading_and_reproducible_synthetic_generation(self) -> None:
        mlp_path = self._create_dummy_mlp_checkpoint(self.tmp_path / "mlp_stage_19.pt")
        _, mlp_meta = load_trained_mlp(mlp_path, self.spec)

        cgan_dir = self.tmp_path / "checkpoints"
        cgan_dir.mkdir()
        for stage_num in range(1, 20):
            self._create_dummy_cgan_checkpoint(
                cgan_dir / f"cgan_stage_{stage_num:02d}.pt",
                seed=100 + stage_num,
            )

        generators, cgan_meta = load_stage_cgans(cgan_dir, self.spec, mlp_meta)
        self.assertEqual(len(generators), 19)

        csv_path = self._create_mock_nids_csv(self.tmp_path / "mock_nids.csv")
        dist = extract_ground_truth_distribution(csv_path, self.spec, target_col="Attack", chunksize=200)
        self.assertEqual(dist["benign_rows_excluded"], 500)
        self.assertEqual(dist["excluded_non_manifest_classes"], {"Infilteration": 40})

        plan = compute_synthetic_allocation(dist, self.spec, sampling_mode="per_class", samples_per_class=10)
        self.assertEqual(plan["benign_synthetic_samples"], 0)
        self.assertEqual(plan["total_synthetic_samples"], 190)

        X1, y1, prov1, _ = generate_synthetic_dataset(generators, cgan_meta, plan, self.spec, batch_size=4, seed=42)
        X2, y2, _, _ = generate_synthetic_dataset(generators, cgan_meta, plan, self.spec, batch_size=4, seed=42)

        self.assertEqual(X1.shape, (190, 30))
        self.assertEqual(X1.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(X1)))
        self.assertTrue(np.all((X1 >= 0.0) & (X1 <= 1.0)))
        self.assertNotIn(0, set(y1.tolist()))
        np.testing.assert_allclose(X1, X2, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(y1, y2)
        self.assertEqual(len(prov1), 19)

    def test_05_end_to_end_inference_label_isolation_and_reporting(self) -> None:
        mlp_path = self._create_dummy_mlp_checkpoint(self.tmp_path / "mlp_stage_19.pt")
        clf, mlp_meta = load_trained_mlp(mlp_path, self.spec)

        cgan_dir = self.tmp_path / "checkpoints"
        cgan_dir.mkdir()
        for stage_num in range(1, 20):
            self._create_dummy_cgan_checkpoint(cgan_dir / f"cgan_stage_{stage_num:02d}.pt")

        generators, cgan_meta = load_stage_cgans(cgan_dir, self.spec, mlp_meta)
        csv_path = self._create_mock_nids_csv(self.tmp_path / "mock_nids.csv")
        dist = extract_ground_truth_distribution(csv_path, self.spec, target_col="Attack", chunksize=250)
        plan = compute_synthetic_allocation(dist, self.spec, sampling_mode="proportional", total_samples=190)

        X_synth, y_true, prov, gen_sec = generate_synthetic_dataset(
            generators, cgan_meta, plan, self.spec, batch_size=16, seed=7
        )

        # Verify classifier receives ONLY X_synth (shape (190, 30)) and never y_true
        with mock.patch.object(clf, "predict_proba", wraps=clf.predict_proba) as spy_predict:
            y_pred, y_proba, infer_sec = run_mlp_synthetic_inference(clf, X_synth, batch_size=64)
            self.assertGreater(spy_predict.call_count, 0)
            for call in spy_predict.call_args_list:
                passed_arg = call.args[0]
                self.assertEqual(passed_arg.shape[1], 30)

        out_dir = self.tmp_path / "demo_output"
        report = evaluate_and_save_report(
            y_true=y_true,
            y_pred=y_pred,
            y_proba=y_proba,
            X_synth=X_synth,
            spec=self.spec,
            mlp_meta=mlp_meta,
            cgan_metadata=cgan_meta,
            distribution_info=dist,
            allocation_plan=plan,
            provenance=prov,
            generation_seconds=gen_sec,
            inference_seconds=infer_sec,
            seed=7,
            output_dir=out_dir,
            save_synthetic_dataset=True,
        )

        self.assertTrue((out_dir / "synthetic_inference_report.json").is_file())
        self.assertTrue((out_dir / "per_class_metrics.csv").is_file())
        self.assertTrue((out_dir / "confusion_matrix_20x20.csv").is_file())
        self.assertTrue((out_dir / "confusion_matrix_attacks_19x19.csv").is_file())
        self.assertTrue((out_dir / "confusion_matrix.png").is_file())
        self.assertTrue((out_dir / "classification_report.txt").is_file())
        self.assertTrue((out_dir / "predictions_alignment.csv").is_file())
        self.assertTrue((out_dir / "synthetic_top30_dataset.npz").is_file())
        self.assertEqual(report["summary_metrics"]["total_synthetic_samples"], 190)

    def test_06_local_stage19_mlp_checkpoint_if_present(self) -> None:
        local_mlp = PROJECT_ROOT / DEFAULT_MLP_CHECKPOINT
        if not local_mlp.is_file():
            self.skipTest(f"Local Stage 19 MLP checkpoint not present at {local_mlp}")
        clf, meta = load_trained_mlp(local_mlp, self.spec)
        self.assertEqual(meta["input_dim"], 30)
        self.assertEqual(meta["num_classes"], 20)
        self.assertFalse(clf.model.training)


if __name__ == "__main__":
    unittest.main(verbosity=2)