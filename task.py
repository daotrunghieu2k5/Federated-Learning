"""Mô hình MLP IDS và huấn luyện cục bộ dùng chung cho Flower Client.

Mục 2.3: MLP, thiết kế/huấn luyện, huấn luyện cục bộ.
Mục 2.4: các hàm chuyển tham số và proximal loss được Client dùng trong Flower.
"""
from collections import OrderedDict
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold


HIDDEN = (128, 64)
DROPOUT = 0.2


def set_seed(seed: int = 42) -> None:
    """Đặt seed thống nhất cho các baseline và các phép kiểm thử."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MLP(nn.Module):
    """MLP hai lớp ẩn: d -> 128 -> 64 -> C; đầu ra là logits."""
    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: Sequence[int] = HIDDEN,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        layers = []
        prev = in_dim
        for width in hidden:
            layers.extend([
                nn.Linear(prev, width),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = width
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Giữ tên IDSNet để tương thích với các module Flower trong dự án nền.
IDSNet = MLP


def get_weights(model: nn.Module) -> list[np.ndarray]:
    """Đưa state_dict về list NumPy theo thứ tự Flower yêu cầu."""
    return [value.detach().cpu().numpy().copy()
            for value in model.state_dict().values()]


def set_weights(model: nn.Module, params: list[np.ndarray]) -> None:
    """Nạp tham số nhận từ Flower vào mô hình."""
    keys = list(model.state_dict().keys())
    if len(keys) != len(params):
        raise ValueError(
            f"Số tensor tham số không khớp: model={len(keys)}, received={len(params)}"
        )
    state = OrderedDict(
        (key, torch.as_tensor(value)) for key, value in zip(keys, params)
    )
    model.load_state_dict(state, strict=True)


def iid_partition(
    num_samples: int,
    num_clients: int,
    seed: int = 42,
    labels: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Chia IID; có labels thì giữ phân phối nhãn bằng StratifiedKFold."""
    if labels is not None:
        labels = np.asarray(labels)
        if len(labels) != num_samples:
            raise ValueError("labels phải có đúng num_samples phần tử")
        splitter = StratifiedKFold(
            n_splits=num_clients, shuffle=True, random_state=seed
        )
        dummy_x = np.zeros(num_samples, dtype=np.uint8)
        return [
            np.asarray(test_indices, dtype=np.int64)
            for _, test_indices in splitter.split(dummy_x, labels)
        ]

    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    return [np.asarray(part, dtype=np.int64)
            for part in np.array_split(indices, num_clients)]


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int = 42,
    min_samples_per_client: int = 10,
) -> list[np.ndarray]:
    """Chia Non-IID theo Dirichlet trên phân phối nhãn."""
    if num_clients < 1 or alpha <= 0:
        raise ValueError("num_clients phải >= 1 và alpha phải > 0")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)

    max_attempts = 1000
    min_count_seen = 0
    for _ in range(max_attempts):
        client_indices = [[] for _ in range(num_clients)]
        for label in classes:
            indices = np.where(labels == label)[0]
            rng.shuffle(indices)
            proportions = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(proportions) * len(indices)).astype(int)[:-1]
            for client_id, part in enumerate(np.split(indices, cuts)):
                client_indices[client_id].extend(part.tolist())
        min_count_seen = min(map(len, client_indices))
        if min_count_seen >= min_samples_per_client:
            return [np.asarray(part, dtype=np.int64) for part in client_indices]

    raise ValueError(
        "Không thể tạo Dirichlet partition đạt min_samples_per_client="
        f"{min_samples_per_client} sau {max_attempts} lần thử "
        f"(alpha={alpha}, num_clients={num_clients}, "
        f"min_count_lần_cuối={min_count_seen})."
    )


def train_local(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    global_params: list[np.ndarray] | None = None,
    mu: float = 0.0,
) -> float:
    """Huấn luyện cục bộ; mu=0 là CE (FedAvg), mu>0 thêm proximal term (FedProx).

    global_params phải là tham số toàn cục nhận từ Server ở đầu vòng hiện tại.
    """
    if epochs < 1 or lr <= 0 or mu < 0:
        raise ValueError("epochs phải >=1, learning rate >0 và mu >=0")
    if mu > 0.0 and global_params is None:
        raise ValueError("FedProx yêu cầu global_params khi mu > 0")

    model.to(device).train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)  # Không dùng Momentum.

    use_prox = mu > 0.0
    if use_prox:
        reference = [
            torch.as_tensor(value, device=device, dtype=parameter.dtype).detach().clone()
            for value, parameter in zip(global_params, model.parameters())
        ]
        if len(reference) != len(list(model.parameters())):
            raise ValueError("Tham số toàn cục không khớp kiến trúc MLP.")

    epoch_loss = 0.0
    for _ in range(epochs):
        total_loss, total_items = 0.0, 0
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)

            if use_prox:
                proximal = sum(
                    torch.sum((parameter - reference_parameter) ** 2)
                    for parameter, reference_parameter
                    in zip(model.parameters(), reference)
                )
                loss = loss + (mu / 2.0) * proximal

            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().item()) * len(labels)
            total_items += len(labels)
        epoch_loss = total_loss / max(total_items, 1)

    return epoch_loss


def train(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    proximal_mu: float = 0.0,
) -> float:
    """Wrapper tương thích với cách gọi cũ; chụp w_t trước khi cập nhật."""
    initial_global = get_weights(model) if proximal_mu > 0 else None
    return train_local(
        model, loader, epochs, lr, device,
        global_params=initial_global, mu=proximal_mu
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
) -> dict:
    """Tính metrics báo cáo, trả về chỉ kiểu Python nguyên thủy."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(n_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0

    if n_classes == 2:
        tn, fp, fn, tp = (int(value) for value in cm.ravel())
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=[1], average="binary", zero_division=0
        )
        macro_f1 = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )[2]
        return {
            "accuracy": accuracy,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "macro_f1": float(macro_f1),
            "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    fpr_values = []
    total = int(cm.sum())
    for class_id in labels:
        tp = int(cm[class_id, class_id])
        fn = int(cm[class_id, :].sum() - tp)
        fp = int(cm[:, class_id].sum() - tp)
        tn = total - tp - fn - fp
        fpr_values.append(fp / (fp + tn) if (fp + tn) else 0.0)
    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(f1),
        "fpr": float(np.mean(fpr_values)) if fpr_values else 0.0,
    }


@torch.no_grad()
def test_per_class(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Trả về recall từng lớp và confusion matrix trên toàn bộ `loader`."""
    model.to(device).eval()
    targets, predictions = [], []
    for features, labels in loader:
        logits = model(features.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.cpu().numpy())
    if not targets:
        raise ValueError("DataLoader đánh giá không có dữ liệu.")
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    recalls = np.zeros(n_classes, dtype=float)
    for class_id in range(n_classes):
        support = cm[class_id, :].sum()
        recalls[class_id] = cm[class_id, class_id] / support if support else 0.0
    return recalls, cm


@torch.no_grad()
def test(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Đánh giá Loss, Accuracy, Precision, Recall, F1 theo Macro-average."""
    model.to(device).eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    predictions, targets = [], []

    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        logits = model(features)
        total_loss += criterion(logits, labels).item()
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.cpu().numpy())

    if not targets:
        raise ValueError("DataLoader đánh giá không có dữ liệu.")
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    return total_loss / len(y_true), compute_metrics(y_true, y_pred, n_classes=int(logits.shape[1]))


# Tên hàm cũ của Dự án 2, để các đoạn mã ngoài dự án có thể import lại.
get_parameters = get_weights
set_parameters = set_weights
