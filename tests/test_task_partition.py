import unittest

import numpy as np

from task import dirichlet_partition


class DirichletPartitionTests(unittest.TestCase):
    def test_binary_and_multiclass_all_seeds_and_alphas(self):
        cases = [
            ("binary", np.repeat(np.arange(2), 5000)),
            ("multiclass", np.repeat(np.arange(7), 1000)),
        ]
        for task_mode, labels in cases:
            for alpha in (0.5, 0.1):
                for seed in (42, 2, 7, 11):
                    with self.subTest(task_mode=task_mode, alpha=alpha, seed=seed):
                        parts = dirichlet_partition(
                            labels, num_clients=10, alpha=alpha, seed=seed,
                            min_samples_per_client=10,
                        )
                        self.assertEqual(len(parts), 10)
                        self.assertGreaterEqual(min(map(len, parts)), 10)
                        assigned = np.concatenate(parts)
                        self.assertEqual(len(assigned), len(labels))
                        np.testing.assert_array_equal(
                            np.sort(assigned), np.arange(len(labels))
                        )


if __name__ == "__main__":
    unittest.main()
