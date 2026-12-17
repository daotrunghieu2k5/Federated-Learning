"""Tiền xử lý dữ liệu CIC-IDS2017 (hoặc tạo dữ liệu mô phỏng) cho hệ thống Federated Learning."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Các cột định danh dễ gây rò rỉ thông tin (data leakage) trong CIC-IDS2017
IDENTIFIER_COLUMNS = {
    "flow id",
    "source ip",
    "src ip",
    "destination ip",
    "dst ip",
    "timestamp",
    "simillarhttp",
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


def clean_cicids_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Làm sạch DataFrame CIC-IDS2017: chuẩn hóa tên cột, bỏ NaN/Inf và cột định danh."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    label_col = next((c for c in df.columns if c.lower() == "label"), None)
    if label_col is None:
        raise ValueError("Không tìm thấy cột 'Label' trong dữ liệu.")

    # Loại bỏ các cột định danh (IP, Flow ID, Timestamp...)
    drop_cols = [c for c in df.columns if c.lower() in IDENTIFIER_COLUMNS]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    y_raw = df[label_col].astype(str).str.strip()
    X_df = df.drop(columns=[label_col])

    # Ép kiểu số và thay +/-inf bằng NaN để loại bỏ đồng nhất
    X_df = X_df.apply(pd.to_numeric, errors="coerce")
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    valid_mask = ~X_df.isna().any(axis=1) & y_raw.notna() & (y_raw != "")
    X_df = X_df.loc[valid_mask].reset_index(drop=True)
    y_raw = y_raw.loc[valid_mask].reset_index(drop=True)
    return X_df, y_raw


def load_raw_csvs(input_dir: Path, max_samples: int | None = None, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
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
        df = pd.read_csv(path, low_memory=False)
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)
    X_df, y_raw = clean_cicids_dataframe(full_df)

    if max_samples is not None and len(X_df) > max_samples:
        X_df, _, y_raw, _ = train_test_split(
            X_df, y_raw, train_size=max_samples, stratify=y_raw, random_state=seed
        )
        X_df = X_df.reset_index(drop=True)
        y_raw = y_raw.reset_index(drop=True)

    return X_df, y_raw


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
    parser.add_argument("--task-mode", choices=["binary", "multiclass", "both"], default="both")
    parser.add_argument("--max-samples", type=int, default=100000, help="Số mẫu tối đa giữ lại (lấy mẫu phân tầng).")
    parser.add_argument("--synthetic-samples", type=int, default=30000, help="Số mẫu khi dùng --source synthetic.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.source == "local":
        X_df, y_raw = load_raw_csvs(args.input_dir, max_samples=args.max_samples, seed=args.seed)
    else:
        print(f"Đang tạo dữ liệu mô phỏng ({args.synthetic_samples} mẫu, 78 đặc trưng)...")
        X_df, y_raw = generate_synthetic_cicids(n_samples=args.synthetic_samples, seed=args.seed)

    modes = ["binary", "multiclass"] if args.task_mode == "both" else [args.task_mode]
    for mode in modes:
        encode_and_save(X_df, y_raw, mode, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
