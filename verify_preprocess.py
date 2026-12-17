"""So sánh preprocess_report.json với các con số chuẩn trong báo cáo."""

import argparse
import json
from pathlib import Path


EXPECTED = {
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, required=True)
    args = parser.parse_args()

    report_path = args.processed_dir / "preprocess_report.json"
    meta_path = args.processed_dir / "meta.json"
    if not report_path.exists() or not meta_path.exists():
        print(f"FAIL thiếu {report_path} hoặc {meta_path}")
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    checks = [
        ("raw_rows", report.get("raw_rows"), EXPECTED["raw_rows"]),
        ("invalid_rows_removed", report.get("invalid_rows_removed"), EXPECTED["invalid_rows_removed"]),
        ("duplicate_rows_removed", report.get("duplicate_rows_removed"), EXPECTED["duplicate_rows_removed"]),
        ("clean_rows", report.get("clean_rows"), EXPECTED["clean_rows"]),
        ("n_features", report.get("n_features", meta.get("in_dim")), EXPECTED["n_features"]),
        ("label_counts", report.get("label_counts"), EXPECTED["label_counts"]),
        ("train_rows", report.get("train_rows"), EXPECTED["train_rows"]),
        ("test_rows", report.get("test_rows"), EXPECTED["test_rows"]),
        ("test_label_counts", report.get("test_label_counts"), EXPECTED["test_label_counts"]),
    ]
    results = [check(*item) for item in checks]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
