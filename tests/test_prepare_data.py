import unittest

import numpy as np
import pandas as pd

from prepare_data import preprocess_cicids_dataframe


class PrepareDataTests(unittest.TestCase):
    def test_reported_cleaning_steps_on_small_fixture(self):
        df = pd.DataFrame({
            " Feature ": [1.0, 2.0, 2.0, np.inf, 5.0],
            "Constant": [7.0, 7.0, 7.0, 7.0, 7.0],
            "Fwd Header Length": [10.0, 20.0, 20.0, 30.0, 40.0],
            "Fwd Header Length.1": [10.0, 20.0, 20.0, 30.0, 40.0],
            "Label": [
                "BENIGN",
                "Web Attack\u00a0Brute Force",
                "Web Attack\u00a0Brute Force",
                "BENIGN",
                "BENIGN",
            ],
        })
        df.loc[4, " Feature "] = np.nan

        X, y, report = preprocess_cicids_dataframe(df)

        self.assertEqual(report["raw_rows"], 5)
        self.assertEqual(report["dropped_columns"], ["Fwd Header Length.1", "Constant"])
        self.assertEqual(report["invalid_rows_removed"], 2)
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(report["clean_rows"], 2)
        self.assertEqual(X.columns.tolist(), ["Feature", "Fwd Header Length"])
        self.assertEqual(y.tolist(), ["BENIGN", "Web Attack - Brute Force"])


if __name__ == "__main__":
    unittest.main()
