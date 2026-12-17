"""Flower ServerApp cho hệ thống phát hiện xâm nhập (IDS) với FedAvg & FedProx."""

import csv
import random
from pathlib import Path

import torch
from flwr.common import Context, Metrics, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg, FedProx

from data import get_data_metadata, load_central_test_data
from task import IDSNet, get_weights, set_seed, set_weights, test, test_per_class


def weighted_average(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Gộp các metrics có mặt theo số mẫu, không yêu cầu đủ mọi khóa."""
    keys = ["accuracy", "precision", "recall", "f1", "macro_f1", "fpr"]
    aggregated = {}
    for k in keys:
        present = [(n, m) for n, m in metrics if k in m]
        total = sum(n for n, _ in present)
        if total:
            aggregated[k] = float(sum(n * float(m[k]) for n, m in present) / total)
    return aggregated


def fit_metrics_average(metrics: list[tuple[int, Metrics]]) -> Metrics:
    """Gộp train_loss của các client theo số mẫu."""
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {}
    return {
        "train_loss": sum(n * float(m.get("train_loss", 0.0)) for n, m in metrics) / total
    }


def make_fit_config_fn(seed: int, num_clients: int, fraction: float):
    """Chọn client tham gia theo seed (xác định) và gửi danh sách qua config."""
    m = max(1, int(round(num_clients * fraction)))

    def fit_config(server_round: int) -> dict:
        rng = random.Random(seed * 1_000_003 + server_round)
        chosen = sorted(rng.sample(range(num_clients), m))
        return {"server_round": server_round,
                "active_partitions": ",".join(map(str, chosen))}
    return fit_config


def make_evaluate_fn(
    task_mode: str,
    data_dir: str,
    metrics_output: str | None,
    num_rounds: int,
):
    """Tạo hàm đánh giá tập trung trên global test set và ghi log CSV mỗi vòng."""
    testloader, in_dim, n_classes = load_central_test_data(
        task_mode=task_mode, data_dir=data_dir
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if metrics_output:
        out_path = Path(metrics_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "round", "loss", "accuracy", "precision", "recall", "f1",
                "macro_f1", "fpr", "tn", "fp", "fn", "tp",
            ])

    perclass_output = None
    if metrics_output:
        metrics_path = Path(metrics_output)
        perclass_output = metrics_path.with_name(f"perclass_{metrics_path.stem}.csv")

    def evaluate(server_round: int, parameters, config):
        model = IDSNet(in_dim, n_classes)
        set_weights(model, parameters)
        loss, metrics = test(model, testloader, device)

        if metrics_output:
            with Path(metrics_output).open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    server_round,
                    f"{loss:.6f}",
                    f"{metrics['accuracy']:.6f}",
                    f"{metrics['precision']:.6f}",
                    f"{metrics['recall']:.6f}",
                    f"{metrics['f1']:.6f}",
                    f"{metrics['macro_f1']:.6f}",
                    f"{metrics['fpr']:.6f}",
                    metrics.get("tn", ""), metrics.get("fp", ""),
                    metrics.get("fn", ""), metrics.get("tp", ""),
                ])
            if server_round == num_rounds:
                recalls, confusion = test_per_class(model, testloader, device, n_classes)
                meta = get_data_metadata(task_mode=task_mode, data_dir=data_dir)
                class_names = meta.get("class_names", [str(i) for i in range(n_classes)])
                with perclass_output.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["class", "precision", "recall", "f1", "support"])
                    for class_id, class_name in enumerate(class_names):
                        tp = int(confusion[class_id, class_id])
                        support = int(confusion[class_id, :].sum())
                        predicted = int(confusion[:, class_id].sum())
                        precision = tp / predicted if predicted else 0.0
                        f1 = (2 * precision * recalls[class_id] /
                              (precision + recalls[class_id])) if (precision + recalls[class_id]) else 0.0
                        writer.writerow([
                            class_name, f"{precision:.6f}", f"{recalls[class_id]:.6f}",
                            f"{f1:.6f}", support,
                        ])
        return float(loss), metrics

    return evaluate


def server_fn(context: Context):
    cfg = context.run_config
    num_rounds = int(cfg.get("num-server-rounds", 30))
    fraction_fit = float(cfg.get("fraction-fit", 0.5))
    fraction_evaluate = float(cfg.get("fraction-evaluate", 1.0))
    min_available_clients = int(cfg.get("min-available-clients", 10))
    strategy_name = str(cfg.get("strategy", "fedavg")).lower()
    proximal_mu = float(cfg.get("proximal-mu", 0.0))
    seed = int(cfg.get("seed", 42))
    task_mode = str(cfg.get("task-mode", "binary"))
    data_dir = str(cfg.get("data-dir", "data/processed"))
    metrics_output = str(cfg.get("metrics-output", "")).strip() or None
    set_seed(seed)

    meta = get_data_metadata(task_mode=task_mode, data_dir=data_dir)
    in_dim, n_classes = int(meta["in_dim"]), int(meta["n_classes"])
    init_params = ndarrays_to_parameters(get_weights(IDSNet(in_dim, n_classes)))

    evaluate_fn = make_evaluate_fn(task_mode, data_dir, metrics_output, num_rounds)

    common_kwargs = dict(
        fraction_fit=1.0,
        on_fit_config_fn=make_fit_config_fn(seed, min_available_clients, fraction_fit),
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_available_clients,
        min_evaluate_clients=max(1, int(min_available_clients * fraction_evaluate)),
        min_available_clients=min_available_clients,
        initial_parameters=init_params,
        evaluate_fn=evaluate_fn,
        evaluate_metrics_aggregation_fn=weighted_average,
        fit_metrics_aggregation_fn=fit_metrics_average,
    )

    if strategy_name == "fedprox":
        strategy = FedProx(proximal_mu=proximal_mu, **common_kwargs)
    elif strategy_name == "fedavg":
        strategy = FedAvg(**common_kwargs)
    else:
        raise ValueError(f"Chiến lược không hợp lệ: {strategy_name}. Chọn 'fedavg' hoặc 'fedprox'.")

    return ServerAppComponents(
        strategy=strategy,
        config=ServerConfig(num_rounds=num_rounds),
    )


app = ServerApp(server_fn=server_fn)
