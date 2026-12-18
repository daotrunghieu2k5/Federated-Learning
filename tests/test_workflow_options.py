import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from run_baselines import partition_name
from task import MLP, train_local


class WorkflowOptionTests(unittest.TestCase):
    def test_partition_names_match_analyzer(self):
        self.assertEqual(partition_name("iid", 0.5), "iid")
        self.assertEqual(partition_name("dirichlet", 0.5), "a0.5")
        self.assertEqual(partition_name("dirichlet", 0.1), "a0.1")

    def test_fedprox_requires_global_parameters(self):
        x = torch.zeros((4, 2), dtype=torch.float32)
        y = torch.zeros(4, dtype=torch.long)
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        model = MLP(2, 2)
        with self.assertRaises(ValueError):
            train_local(model, loader, epochs=1, lr=0.01,
                        device=torch.device("cpu"), mu=0.1)


if __name__ == "__main__":
    unittest.main()
