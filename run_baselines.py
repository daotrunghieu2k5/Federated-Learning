"""Chạy baseline centralized và local-only dùng chung pipeline với Flower."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from data import load_central_test_data, load_central_train_data, load_client_data
from task import IDSNet, set_seed, test, train_local


CSV_COLUMNS = [
    "round", "loss", "accuracy", "precision", "recall", "f1", "macro_f1", "fpr",
    "tn", "fp", "fn", "tp",
]


def partition_name(partition_type: str, alpha: float) -> str:
    return "iid" if partition_type == "iid" else f"a{alpha:g}"


def metrics_row(round_id: int, loss: float, metrics: dict) -> dict:
    """Chuẩn hóa một dòng theo đúng schema CSV của server Flower."""
    return {
        "round": int(round_id),
        "loss": float(loss),
        **{key: metrics.get(key, "") for key in CSV_COLUMNS[2:]},
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(path, index=False)


def run_centralized(args, testloader, in_dim: int, n_classes: int) -> None:
    set_seed(args.seed)
    trainloader, _, _ = load_central_train_data(
        task_mode=args.task_mode, batch_size=args.batch_size, data_dir=args.data_dir
    )
    model = IDSNet(in_dim, n_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    history = []
    for epoch in range(1, args.epochs + 1):
        train_local(model, trainloader, 1, args.learning_rate, device)
        loss, metrics = test(model, testloader, device)
        history.append(metrics_row(epoch, loss, metrics))

    # analyze_results.py định nghĩa centralized.csv là một dòng tổng kết.
    write_csv(args.results_dir / "centralized.csv", [history[-1]])
    write_csv(args.results_dir / "centralized_history.csv", history)


def run_local_only(args, testloader, in_dim: int, n_classes: int, part_name: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    client_histories: list[list[dict]] = []
    for client_id in range(args.num_clients):
        set_seed(args.seed + client_id)
        trainloader, _, _, _ = load_client_data(
            partition_id=client_id,
            num_partitions=args.num_clients,
            task_mode=args.task_mode,
            partition_type=args.partition_type,
            alpha=args.alpha,
            batch_size=args.batch_size,
            seed=args.seed,
            data_dir=args.data_dir,
        )
        model = IDSNet(in_dim, n_classes)
        rows = []
        for epoch in range(1, args.epochs + 1):
            train_local(model, trainloader, 1, args.learning_rate, device)
            loss, metrics = test(model, testloader, device)
            rows.append(metrics_row(epoch, loss, metrics))
        client_histories.append(rows)

    # Chi tiết theo client để báo cáo độ lệch chuẩn; schema FL vẫn giữ nguyên.
    final_rows = [history[-1] for history in client_histories]
    write_csv(args.results_dir / f"local_only_{part_name}.csv", final_rows)
    detail_rows = []
    for client_id, history in enumerate(client_histories):
        for row in history:
            detail_rows.append({"client": client_id, **row})
    pd.DataFrame(detail_rows).to_csv(
        args.results_dir / f"local_only_clients_{part_name}.csv", index=False
    )

    mean_history = []
    for epoch in range(args.epochs):
        frame = pd.DataFrame([history[epoch] for history in client_histories])
        row = {"round": int(frame["round"].iloc[0])}
        for column in CSV_COLUMNS[1:]:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            row[column] = float(numeric.mean())
        mean_history.append(row)
    write_csv(args.results_dir / f"local_only_history_{part_name}.csv", mean_history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Centralized và local-only baselines cho IDS.")
    parser.add_argument("--task-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--partition-type", choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=30,
                        help="Số epoch baseline (mặc định 30, theo mục 2.5.1).")
    parser.add_argument("--only", choices=["centralized", "local_only", "both"], default="both")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    if args.num_clients < 1:
        parser.error("--num-clients phải >= 1")
    if args.epochs < 1:
        parser.error("--epochs phải >= 1")
    args.results_dir = Path(args.results_dir or Path("results") / args.task_mode)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    testloader, in_dim, n_classes = load_central_test_data(
        task_mode=args.task_mode, batch_size=256, data_dir=args.data_dir
    )
    if args.only in ("centralized", "both"):
        run_centralized(args, testloader, in_dim, n_classes)
    if args.only in ("local_only", "both"):
        run_local_only(
            args, testloader, in_dim, n_classes,
            partition_name(args.partition_type, args.alpha),
        )
    print(f"Đã ghi baseline vào {args.results_dir}")


if __name__ == "__main__":
    main()
