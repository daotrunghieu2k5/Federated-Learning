import tempfile
import unittest
from pathlib import Path

import numpy as np

from prepare_data import load_raw_csvs_with_report
from server_app import make_fit_config_fn
from task import iid_partition


class ReproducibilityTests(unittest.TestCase):
    def test_client_selection_is_deterministic_per_seed_and_round(self):
        fn_a = make_fit_config_fn(seed=42, num_clients=10, fraction=0.5)
        fn_b = make_fit_config_fn(seed=42, num_clients=10, fraction=0.5)
        for server_round in range(1, 31):
            cfg = fn_a(server_round)
            self.assertEqual(cfg, fn_b(server_round))
            chosen = [int(x) for x in cfg["active_partitions"].split(",")]
            self.assertEqual(len(chosen), 5)
            self.assertEqual(len(set(chosen)), 5)
            self.assertTrue(all(0 <= c < 10 for c in chosen))
        rounds = {fn_a(r)["active_partitions"] for r in range(1, 31)}
        self.assertGreater(len(rounds), 1)  # mỗi vòng chọn tập khác nhau
        other = make_fit_config_fn(seed=7, num_clients=10, fraction=0.5)
        self.assertNotEqual(
            [fn_a(r)["active_partitions"] for r in range(1, 11)],
            [other(r)["active_partitions"] for r in range(1, 11)],
        )

    def test_stratified_iid_partition(self):
        labels = np.array([0] * 8300 + [1] * 1700)
        parts = iid_partition(len(labels), 10, seed=42, labels=labels)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(labels)))
        sizes = [len(p) for p in parts]
        self.assertLessEqual(max(sizes) - min(sizes), 2)
        for part in parts:
            self.assertAlmostEqual(float(labels[part].mean()), 0.17, delta=0.002)

    def test_reads_cp1252_web_attack_labels(self):
        raw = (b" Destination Port, Flow Duration, Label\n"
               b"80,100,BENIGN\n80,200,Web Attack \x96 Brute Force\n")
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "web.csv").write_bytes(raw)
            _, y, report = load_raw_csvs_with_report(Path(tmp))
        self.assertEqual(y.tolist(), ["BENIGN", "Web Attack - Brute Force"])
        self.assertEqual(report["raw_rows"], 2)


if __name__ == "__main__":
    unittest.main()