import unittest

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)

from task import compute_metrics


class ComputeMetricsTests(unittest.TestCase):
    def test_report_confusion_matrix(self):
        tn, fp, fn, tp = 416109, 2903, 4725, 80423
        y_true = np.array([0] * (tn + fp) + [1] * (fn + tp))
        y_pred = np.array([0] * tn + [1] * fp + [0] * fn + [1] * tp)
        metrics = compute_metrics(y_true, y_pred, 2)
        expected = {
            "accuracy": 0.984870,
            "precision": 0.965161,
            "recall": 0.944508,
            "f1": 0.954723,
            "macro_f1": 0.972820,
            "fpr": 0.006928,
        }
        for key, value in expected.items():
            self.assertAlmostEqual(metrics[key], value, delta=1e-6, msg=key)
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]),
                         (tn, fp, fn, tp))

    def test_predict_all_attack(self):
        y_true = np.array([0] * 419012 + [1] * 85148)
        y_pred = np.ones_like(y_true)
        metrics = compute_metrics(y_true, y_pred, 2)
        for key, value in {
            "accuracy": 0.168891,
            "precision": 0.168891,
            "recall": 1.0,
            "f1": 0.288976,
            "macro_f1": 0.144488,
            "fpr": 1.0,
        }.items():
            self.assertAlmostEqual(metrics[key], value, delta=1e-6, msg=key)

    def test_matches_sklearn_for_binary_and_multiclass(self):
        rng = np.random.default_rng(42)
        for n_classes in (2, 3):
            y_true = rng.integers(0, n_classes, size=1000)
            y_pred = rng.integers(0, n_classes, size=1000)
            actual = compute_metrics(y_true, y_pred, n_classes)
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_true, y_pred,
                labels=list(range(n_classes)),
                average="binary" if n_classes == 2 else "macro",
                zero_division=0,
            )
            macro_f1 = precision_recall_fscore_support(
                y_true, y_pred, labels=list(range(n_classes)),
                average="macro", zero_division=0,
            )[2]
            cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
            fprs = []
            total = cm.sum()
            for i in range(n_classes):
                tp = cm[i, i]
                fn = cm[i, :].sum() - tp
                fp = cm[:, i].sum() - tp
                tn = total - tp - fn - fp
                fprs.append(fp / (fp + tn))
            self.assertAlmostEqual(actual["precision"], precision, places=12)
            self.assertAlmostEqual(actual["recall"], recall, places=12)
            self.assertAlmostEqual(actual["f1"], f1, places=12)
            self.assertAlmostEqual(actual["macro_f1"], macro_f1, places=12)
            expected_fpr = fprs[1] if n_classes == 2 else np.mean(fprs)
            self.assertAlmostEqual(actual["fpr"], expected_fpr, places=12)


if __name__ == "__main__":
    unittest.main()
