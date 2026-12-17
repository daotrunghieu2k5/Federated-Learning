"""Kiểm tra tính nhất quán của dataset đã tiền xử lý.

Mặc định chỉ kiểm tra nội tại theo metadata; không giả định dataset có kích thước
CIC-IDS2017 đầy đủ. Dùng ``--compare-report`` để đối chiếu số liệu báo cáo.
"""

import argparse
import json
from pathlib import Path

import numpy as np


REPORT_EXPECTED = {
    "raw_rows": 2_830_743,
    "invalid_rows_removed": 2_867,
    "duplicate_rows_removed": 307_078,
    "clean_rows": 2_520_798,
    "n_features": 69,
    "label_counts": {"BENIGN": 2_095_057, "ATTACK": 425_741},
    "train_rows": 2_016_638,
    "test_rows": 504_160,
    "test_label_counts": {"BENIGN": 419_012, "ATTACK": 85_148},
}


def check(label: str, actual, expected) -> bool:
    ok = actual == expected
    print(f"{'PASS' if ok else 'FAIL'} {label}: actual={actual!r}, expected={expected!r}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify processed IDS dataset consistency.")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--compare-report", action="store_true",
                        help="đối chiếu thêm các số cố định trong báo cáo CIC-IDS2017")
    args = parser.parse_args()
    data_dir = args.processed_dir
    report_path = data_dir / "preprocess_report.json"
    meta_path = data_dir / "meta.json"
    required_files = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"]

    missing = [str(path) for path in [report_path, meta_path] if not path.exists()]
    missing.extend(str(data_dir / name) for name in required_files if not (data_dir / name).exists())
    if missing:
        for path in missing:
            print(f"FAIL missing: {path}")
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    X_train = np.load(data_dir / "X_train.npy", mmap_mode="r")
    X_test = np.load(data_dir / "X_test.npy", mmap_mode="r")
    y_train = np.load(data_dir / "y_train.npy", mmap_mode="r")
    y_test = np.load(data_dir / "y_test.npy", mmap_mode="r")

    results = [
        check("train_rows", len(X_train), meta["n_train"]),
        check("test_rows", len(X_test), meta["n_test"]),
        check("clean_rows", len(X_train) + len(X_test), report["clean_rows"]),
        check("n_features", X_train.shape[1], meta["in_dim"]),
        check("test_features", X_test.shape[1], meta["in_dim"]),
        check("train_labels", len(y_train), len(X_train)),
        check("test_labels", len(y_test), len(X_test)),
        check("report_train_rows", report["train_rows"], len(X_train)),
        check("report_test_rows", report["test_rows"], len(X_test)),
    ]

    class_names = meta["class_names"]
    labels, counts = np.unique(np.concatenate([y_train, y_test]), return_counts=True)
    actual_counts = {
        class_names[int(label)]: int(count)
        for label, count in zip(labels, counts)
        if 0 <= int(label) < len(class_names)
    }
    results.append(check("label_counts", actual_counts, report["label_counts"]))

    if args.compare_report:
        print("--- So sánh số liệu báo cáo (tùy chọn) ---")
        report_checks = [
            ("raw_rows", report.get("raw_rows"), REPORT_EXPECTED["raw_rows"]),
            ("invalid_rows_removed", report.get("invalid_rows_removed"), REPORT_EXPECTED["invalid_rows_removed"]),
            ("duplicate_rows_removed", report.get("duplicate_rows_removed"), REPORT_EXPECTED["duplicate_rows_removed"]),
            ("clean_rows_report", report.get("clean_rows"), REPORT_EXPECTED["clean_rows"]),
            ("n_features_report", report.get("n_features", meta.get("in_dim")), REPORT_EXPECTED["n_features"]),
            ("label_counts_report", report.get("label_counts"), REPORT_EXPECTED["label_counts"]),
            ("train_rows_report", report.get("train_rows"), REPORT_EXPECTED["train_rows"]),
            ("test_rows_report", report.get("test_rows"), REPORT_EXPECTED["test_rows"]),
            ("test_label_counts_report", report.get("test_label_counts"), REPORT_EXPECTED["test_label_counts"]),
        ]
        results.extend(check(*item) for item in report_checks)

    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
