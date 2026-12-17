"""Tương thích với mã MLP cũ của Repository Federated-Learning-IDS.

Triển khai chuẩn nằm trong task.py để Flower Server/Client và mục 2.3 dùng cùng một mô hình.
"""
from task import (
    HIDDEN, DROPOUT, MLP, IDSNet, get_weights, set_weights,
    get_parameters, set_parameters, train_local, train, test, compute_metrics,
)

evaluate = test
