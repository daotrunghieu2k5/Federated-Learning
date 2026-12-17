"""Tiền xử lý dữ liệu CIC-IDS2017 (hoặc tạo dữ liệu mô phỏng) cho hệ thống Federated Learning."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

EXPECTED_CONSTANT_COLUMNS = {
    "Bwd PSH Flags",
    "Bwd URG Flags",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
}

SYNTHETIC_CLASSES = [
    "BENIGN",
    "DDoS",
    "DoS Hulk",
    "PortScan",
    "FTP-Patator",
    "Web Attack",
    "Bot",
]


def normalize_label(label: str) -> str:
    """Chuẩn hóa dấu phân cách lạ trong nhãn Web Attack."""
    label = str(label).strip()
    return re.sub(r"^Web Attack[ \t]*[^\x00-\x7f]+[ \t]*", "Web Attack - ", label)


def preprocess_cicids_dataframe(
    df: pd.DataFrame,
    inplace: bool = False,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Thực hiện đúng thứ tự tiền xử lý mô tả trong báo cáo mục 2.2.2.

    inplace=True cho phép giải phóng `df` đầu vào để giảm bộ nhớ đỉnh (dữ liệu thật ~2,8 triệu dòng).
    """
    if not inplace:
        df = df.copy()
    raw_rows = int(len(df))
    df.columns = [c.strip() for c in df.columns]

    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        raise ValueError("Không tìm thấy cột 'Label' trong dữ liệu.")

    y_raw = df.pop(label_col).map(normalize_label)
    X_df = df
    for column in X_df.columns[X_df.dtypes == object]:
        X_df[column] = pd.to_numeric(X_df[column], errors="coerce")

    constant_columns = [
        column for column in X_df.columns
        if X_df[column].nunique(dropna=True) <= 1
    ]
    dropped_columns = []
    if "Fwd Header Length.1" in X_df.columns:
        dropped_columns.append("Fwd Header Length.1")
    dropped_columns.extend(
        column for column in constant_columns if column not in dropped_columns
    )
    detected_constants = set(constant_columns) - {"Fwd Header Length.1"}
    if detected_constants != EXPECTED_CONSTANT_COLUMNS:
        print(
            "CẢNH BÁO: cột hằng phát hiện khác báo cáo. "
            f"Phát hiện={sorted(detected_constants)}, "
            f"kỳ vọng={sorted(EXPECTED_CONSTANT_COLUMNS)}"
        )
    if dropped_columns:
        print(f"Cột đã bỏ: {dropped_columns}")
        X_df.drop(columns=dropped_columns, inplace=True)

    inf_cells = nan_cells = 0
    invalid = np.zeros(len(X_df), dtype=bool)
    for column in X_df.columns:           # theo từng cột để tránh sao chép toàn bộ ma trận
        values = X_df[column].to_numpy()
        if values.dtype.kind == "f":
            inf_mask = np.isinf(values)
            nan_mask = np.isnan(values)
            inf_cells += int(inf_mask.sum())
            nan_cells += int(nan_mask.sum())
            invalid |= inf_mask | nan_mask
    invalid |= (y_raw.isna() | (y_raw == "")).to_numpy()
    invalid_rows = int(invalid.sum())
    if invalid_rows:
        keep = ~invalid
        X_df = X_df.loc[keep].reset_index(drop=True)
        y_raw = y_raw.loc[keep].reset_index(drop=True)
    del df

    X_df["Label"] = y_raw.to_numpy()
    duplicate_mask = X_df.duplicated(keep="first")
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        X_df = X_df.loc[~duplicate_mask.to_numpy()].reset_index(drop=True)
    y_raw = X_df.pop("Label")

    report = {
        "raw_rows": raw_rows,
        "dropped_columns": dropped_columns,
        "detected_constant_columns": sorted(detected_constants),
        "inf_cells": inf_cells,
        "nan_cells": nan_cells,
        "invalid_rows_removed": invalid_rows,
        "duplicate_rows_removed": duplicate_rows,
        "clean_rows": int(len(X_df)),
    }
    return X_df, y_raw, report


def clean_cicids_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Tương thích API cũ, trả về dữ liệu sau toàn bộ bước làm sạch."""
    X_df, y_raw, _ = preprocess_cicids_dataframe(df)
    return X_df, y_raw


def load_raw_csvs_with_report(input_dir: Path, seed: int = 42) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Đọc toàn bộ file CSV trong thư mục raw và gộp lại."""
    csv_files = sorted(input_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy file CSV nào trong '{input_dir}'.\n"
            "Hãy tải bộ dữ liệu CIC-IDS2017 (MachineLearningCVE) về thư mục trên, "
            "hoặc chạy thử với '--source synthetic'."
        )

    frames = []
    for path in csv_files:
        print(f"Đang đọc {path.name}...")
        frames.append(pd.read_csv(path, low_memory=False,
                                  encoding="utf-8", encoding_errors="replace"))

    full_df = pd.concat(frames, ignore_index=True)
    del frames
    return preprocess_cicids_dataframe(full_df, inplace=True)


def load_raw_csvs(input_dir: Path, max_samples: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Tương thích API cũ; `max_samples` lấy mẫu sau khi làm sạch đầy đủ."""
    X_df, y_raw, _ = load_raw_csvs_with_report(input_dir, seed=seed)
    if max_samples is not None and len(X_df) > max_samples:
        X_df, _, y_raw, _ = train_test_split(
            X_df, y_raw, train_size=max_samples, stratify=y_raw, random_state=seed
        )
    return X_df.reset_index(drop=True), y_raw.reset_index(drop=True)


def generate_synthetic_cicids(
    n_samples: int = 30000,
    n_features: int = 78,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Tạo dữ liệu giả lập có cấu trúc 78 đặc trưng giống CIC-IDS2017 để kiểm thử pipeline."""
    weights = [0.55, 0.14, 0.10, 0.08, 0.05, 0.04, 0.04]
    X, y_idx = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=32,
        n_redundant=20,
        n_classes=len(SYNTHETIC_CLASSES),
        n_clusters_per_class=2,
        weights=weights,
        class_sep=1.3,
        random_state=seed,
    )
    cols = [f"Feature_{i}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=cols)
    y_raw = pd.Series([SYNTHETIC_CLASSES[i] for i in y_idx], name="Label")
    return X_df, y_raw


def encode_and_save(
    X_df: pd.DataFrame,
    y_raw: pd.Series,
    task_mode: str,
    output_root: Path,
    test_size: float = 0.2,
    seed: int = 42,
    preprocess_report: dict | None = None,
) -> None:
    """Mã hóa nhãn, chia train/test, chuẩn hóa StandardScaler và lưu ra đĩa."""
    if task_mode == "binary":
        y = (y_raw.str.upper() != "BENIGN").astype(np.int64).to_numpy()
        class_names = ["BENIGN", "ATTACK"]
    elif task_mode == "multiclass":
        # Gộp các nhãn quá hiếm (< 20 mẫu) nếu có để tránh lỗi stratify
        counts = y_raw.value_counts()
        rare_labels = counts[counts < 20].index
        y_clean = y_raw.where(~y_raw.isin(rare_labels), other="Other")
        le = LabelEncoder()
        y = le.fit_transform(y_clean).astype(np.int64)
        class_names = le.classes_.tolist()
    else:
        raise ValueError(f"task_mode không hợp lệ: {task_mode}")

    X = X_df.to_numpy(dtype=np.float32)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    out_dir = output_root / task_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_test.npy", X_test)
    np.save(out_dir / "y_test.npy", y_test)

    meta = {
        "task_mode": task_mode,
        "in_dim": int(X_train.shape[1]),
        "n_classes": len(class_names),
        "class_names": class_names,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    report = dict(preprocess_report or {})
    report.update({
        "task_mode": task_mode,
        "clean_rows": int(len(X_df)),
        "n_features": int(X_train.shape[1]),
        "label_counts": {
            class_names[int(k)]: int(v) for k, v in zip(*np.unique(y, return_counts=True))
        },
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_label_counts": {
            class_names[int(k)]: int(v)
            for k, v in zip(*np.unique(y_train, return_counts=True))
        },
        "test_label_counts": {
            class_names[int(k)]: int(v)
            for k, v in zip(*np.unique(y_test, return_counts=True))
        },
    })
    (out_dir / "preprocess_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{task_mode}] Đã lưu dữ liệu vào {out_dir}: {meta['n_train']} train, {meta['n_test']} test, {meta['in_dim']} features, {meta['n_classes']} classes.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chuẩn bị dữ liệu cho Federated Learning IDS.")
    parser.add_argument(
        "--source",
        choices=["local", "synthetic"],
        default="local",
        help="Nguồn dữ liệu: 'local' (đọc CSV CIC-IDS2017 từ --input-dir) hoặc 'synthetic' (dữ liệu giả lập).",
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"), help="Thư mục chứa các file CSV CIC-IDS2017.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"), help="Thư mục lưu dữ liệu đã tiền xử lý.")
    parser.add_argument("--task-mode", choices=["binary", "multiclass", "both"], default="binary")
    parser.add_argument("--max-samples", type=int, default=None, help="Số mẫu tối đa giữ lại sau làm sạch (chạy thử nhanh).")
    parser.add_argument("--synthetic-samples", type=int, default=30000, help="Số mẫu khi dùng --source synthetic.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.source == "local":
        X_df, y_raw, preprocess_report = load_raw_csvs_with_report(args.input_dir, seed=args.seed)
    else:
        print(f"Đang tạo dữ liệu mô phỏng ({args.synthetic_samples} mẫu, 78 đặc trưng)...")
        raw_X, raw_y = generate_synthetic_cicids(n_samples=args.synthetic_samples, seed=args.seed)
        raw_df = raw_X.copy()
        raw_df["Label"] = raw_y.to_numpy()
        X_df, y_raw, preprocess_report = preprocess_cicids_dataframe(raw_df)

    if args.max_samples is not None and len(X_df) > args.max_samples:
        X_df, _, y_raw, _ = train_test_split(
            X_df, y_raw, train_size=args.max_samples, stratify=y_raw, random_state=args.seed
        )
        X_df = X_df.reset_index(drop=True)
        y_raw = y_raw.reset_index(drop=True)

    modes = ["binary", "multiclass"] if args.task_mode == "both" else [args.task_mode]
    for mode in modes:
        encode_and_save(
            X_df, y_raw, mode, args.output_dir, seed=args.seed,
            preprocess_report=preprocess_report,
        )


if __name__ == "__main__":
    main()
