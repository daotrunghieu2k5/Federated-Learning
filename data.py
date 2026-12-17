"""Tải và phân chia dữ liệu (IID / Dirichlet Non-IID) cho từng client trong Flower."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from task import dirichlet_partition, iid_partition


def get_data_metadata(task_mode: str = "binary", data_dir: str = "data/processed") -> dict:
    """Đọc metadata (in_dim, n_classes, class_names) của tập dữ liệu đã tiền xử lý."""
    meta_path = Path(data_dir) / task_mode / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy '{meta_path}'. Hãy chạy 'python prepare_data.py' trước."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=4)
def _load_arrays(task_mode: str, data_dir: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    base = Path(data_dir) / task_mode
    meta = get_data_metadata(task_mode, data_dir)
    X_train = np.load(base / "X_train.npy")
    y_train = np.load(base / "y_train.npy")
    X_test = np.load(base / "X_test.npy")
    y_test = np.load(base / "y_test.npy")
    return X_train, y_train, X_test, y_test, meta


@lru_cache(maxsize=16)
def _compute_partitions(
    task_mode: str,
    data_dir: str,
    num_partitions: int,
    partition_type: str,
    alpha: float,
    seed: int,
) -> tuple[np.ndarray, ...]:
    _, y_train, _, _, _ = _load_arrays(task_mode, data_dir)
    if partition_type == "iid":
        parts = iid_partition(len(y_train), num_partitions, seed=seed, labels=y_train)
    elif partition_type == "dirichlet":
        parts = dirichlet_partition(y_train, num_partitions, alpha=alpha, seed=seed)
    else:
        raise ValueError(f"partition_type không hợp lệ: {partition_type}")
    return tuple(parts)


def load_client_data(
    partition_id: int,
    num_partitions: int,
    task_mode: str = "binary",
    partition_type: str = "iid",
    alpha: float = 0.5,
    batch_size: int = 64,
    seed: int = 42,
    data_dir: str = "data/processed",
) -> tuple[DataLoader, DataLoader, int, int]:
    """Trả về (trainloader, valloader, in_dim, n_classes) cho client `partition_id`."""
    X_train, y_train, _, _, meta = _load_arrays(task_mode, data_dir)
    partitions = _compute_partitions(
        task_mode, data_dir, num_partitions, partition_type, float(alpha), seed
    )

    idx = partitions[partition_id]
    X_local, y_local = X_train[idx], y_train[idx]

    # Chia cục bộ 80% train / 20% val; chỉ stratify nếu mọi lớp có >= 2 mẫu
    unique, counts = np.unique(y_local, return_counts=True)
    stratify_arg = y_local if (len(unique) > 1 and counts.min() >= 2 and len(y_local) >= 10) else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_local, y_local, test_size=0.2, random_state=seed + partition_id, stratify=stratify_arg
    )

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return trainloader, valloader, int(meta["in_dim"]), int(meta["n_classes"])


def get_partition_indices(
    task_mode: str = "binary",
    num_partitions: int = 10,
    partition_type: str = "iid",
    alpha: float = 0.5,
    seed: int = 42,
    data_dir: str = "data/processed",
) -> tuple[np.ndarray, ...]:
    """Trả về index partition đúng với pipeline mà Client Flower sử dụng."""
    return _compute_partitions(
        task_mode, data_dir, num_partitions, partition_type, float(alpha), seed
    )


def load_central_test_data(
    task_mode: str = "binary",
    batch_size: int = 256,
    data_dir: str = "data/processed",
) -> tuple[DataLoader, int, int]:
    """Trả về DataLoader tập kiểm thử toàn cục (global test set)."""
    _, _, X_test, y_test, meta = _load_arrays(task_mode, data_dir)
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))
    testloader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return testloader, int(meta["in_dim"]), int(meta["n_classes"])


def load_central_train_data(
    task_mode: str = "binary",
    batch_size: int = 64,
    data_dir: str = "data/processed",
) -> tuple[DataLoader, int, int]:
    """Trả về toàn bộ tập train dùng cho baseline centralized."""
    X_train, y_train, _, _, meta = _load_arrays(task_mode, data_dir)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    return trainloader, int(meta["in_dim"]), int(meta["n_classes"])
