"""Script chạy tự động toàn bộ kịch bản thực nghiệm so sánh FedAvg và FedProx."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


DEFAULT_EXPERIMENTS = [
    # (output_name, partition_type, alpha, strategy, proximal_mu)
    ("fedavg_iid", "iid", 0.5, "fedavg", 0.0),
    ("fedprox_mu0.1_iid", "iid", 0.5, "fedprox", 0.1),
    ("fedavg_a0.5", "dirichlet", 0.5, "fedavg", 0.0),
    ("fedprox_mu0.01_a0.5", "dirichlet", 0.5, "fedprox", 0.01),
    ("fedprox_mu0.1_a0.5", "dirichlet", 0.5, "fedprox", 0.1),
    ("fedprox_mu1.0_a0.5", "dirichlet", 0.5, "fedprox", 1.0),
    ("fedavg_a0.1", "dirichlet", 0.1, "fedavg", 0.0),
    ("fedprox_mu0.01_a0.1", "dirichlet", 0.1, "fedprox", 0.01),
    ("fedprox_mu0.1_a0.1", "dirichlet", 0.1, "fedprox", 0.1),
    ("fedprox_mu1.0_a0.1", "dirichlet", 0.1, "fedprox", 1.0),
]

def find_flwr_executable() -> str:
    """Tìm file thực thi flwr trong cùng môi trường Python hiện tại."""
    py_dir = Path(sys.executable).parent
    for candidate in [py_dir / "flwr.exe", py_dir / "flwr"]:
        if candidate.exists():
            return str(candidate)
    return "flwr"


def run_single(
    flwr_bin: str,
    name: str,
    task_mode: str,
    partition_type: str,
    alpha: float,
    strategy: str,
    mu: float,
    rounds: int,
    local_epochs: int,
    lr: float,
    batch_size: int,
    num_clients: int,
    out_csv: Path,
) -> bool:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        out_csv.unlink()
    run_cfg = (
        f'num-server-rounds={rounds} '
        f'local-epochs={local_epochs} '
        f'learning-rate={lr} '
        f'batch-size={batch_size} '
        f'min-available-clients={num_clients} '
        f'task-mode="{task_mode}" '
        f'partition-type="{partition_type}" '
        f'alpha={alpha} '
        f'strategy="{strategy}" '
        f'proximal-mu={mu} '
        f'metrics-output="{out_csv.as_posix()}"'
    )

    cmd = [
        flwr_bin,
        "run",
        ".",
        "local",
        "--stream",
        "--run-config",
        run_cfg,
    ]
    print(f"\n=== Chạy kịch bản: {name} ===")
    print(" ".join(cmd))
    env = os.environ.copy()
    py_dir = str(Path(sys.executable).parent)
    env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
    env["FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION"] = "1"
    subprocess.run(cmd, check=True, env=env)
    complete, detail = validate_metrics_csv(out_csv, rounds)
    if not complete:
        print(f"CẢNH BÁO: kịch bản {name} INCOMPLETE ({detail}).")
    return complete


def configure_simulation(flwr_bin: str, num_clients: int) -> None:
    """Đặt số SuperNode ảo của Simulation Runtime cho Flower 1.46.0."""
    cmd = [
        flwr_bin,
        "federation",
        "simulation-config",
        f"--num-supernodes={num_clients}",
    ]
    print("Cấu hình Simulation Runtime:", " ".join(cmd))
    env = os.environ.copy()
    py_dir = str(Path(sys.executable).parent)
    env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
    env["FLWR_DISABLE_RUNTIME_DEPENDENCY_INSTALLATION"] = "1"
    subprocess.run(cmd, check=True, env=env)


def validate_metrics_csv(csv_path: Path, expected_rounds: int) -> tuple[bool, str]:
    """Kiểm tra CSV có đủ đúng các round 0..expected_rounds hay không."""
    if not csv_path.exists():
        return False, "không tìm thấy CSV"
    try:
        df = pd.read_csv(csv_path)
        rounds = pd.to_numeric(df["round"], errors="raise").astype(int)
    except (KeyError, ValueError, TypeError, pd.errors.ParserError) as exc:
        return False, f"CSV không hợp lệ: {exc}"

    required = set(range(expected_rounds + 1))
    actual = set(rounds.tolist())
    if len(rounds) != len(actual) or actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        return False, f"rounds hiện có={sorted(actual)}, thiếu={missing}, thừa={extra}"
    return True, "đủ round 0.." + str(expected_rounds)


def summarize_results(
    results_dir: Path,
    experiments: list[tuple],
    rounds: int | None = None,
    statuses: dict[str, bool] | None = None,
) -> None:
    """Tổng hợp bảng kết quả cuối cùng ra summary.csv."""
    rows = []
    for name, part_type, alpha, strategy, mu in experiments:
        csv_path = results_dir / f"{name}.csv"
        complete = statuses.get(name, True) if statuses is not None else True
        if rounds is not None and complete:
            complete, _ = validate_metrics_csv(csv_path, rounds)
        if not complete or not csv_path.exists():
            rows.append({
                "experiment": name,
                "partition": part_type if part_type == "iid" else f"dirichlet(alpha={alpha})",
                "strategy": strategy.upper(),
                "proximal_mu": mu,
                "status": "INCOMPLETE",
                "final_round": None,
                "final_loss": None,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "rounds_to_95pct_best": None,
            })
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        final = df.iloc[-1]
        best_acc = df["accuracy"].max()
        target_acc = 0.95 * best_acc
        reached = df[(df["round"] > 0) & (df["accuracy"] >= target_acc)]
        conv_round = int(reached.iloc[0]["round"]) if not reached.empty else int(final["round"])

        rows.append({
            "experiment": name,
            "partition": part_type if part_type == "iid" else f"dirichlet(alpha={alpha})",
            "strategy": strategy.upper(),
            "proximal_mu": mu,
            "status": "COMPLETE",
            "final_round": int(final["round"]),
            "final_loss": round(float(final["loss"]), 4),
            "accuracy": round(float(final["accuracy"]), 4),
            "precision": round(float(final["precision"]), 4),
            "recall": round(float(final["recall"]), 4),
            "f1": round(float(final["f1"]), 4),
            "rounds_to_95pct_best": conv_round,
        })

    if rows:
        summary_path = results_dir / "summary.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        print(f"\nĐã lưu bảng tổng hợp tại: {summary_path}")
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy hàng loạt thực nghiệm FL (FedAvg vs FedProx).")
    parser.add_argument("--task-mode", choices=["binary", "multiclass"], default="multiclass")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Chạy nhanh 4 kịch bản đại diện (IID FedAvg, Non-IID a=0.5 FedAvg/FedProx, Non-IID a=0.1 FedAvg/FedProx).",
    )
    args = parser.parse_args()

    experiments = DEFAULT_EXPERIMENTS
    if args.quick:
        keep = {
            "fedavg_iid",
            "fedavg_a0.5",
            "fedprox_mu0.1_a0.5",
            "fedavg_a0.1",
            "fedprox_mu0.1_a0.1",
        }
        experiments = [e for e in DEFAULT_EXPERIMENTS if e[0] in keep]

    flwr_bin = find_flwr_executable()
    results_dir = Path("results") / args.task_mode

    configure_simulation(flwr_bin, args.num_clients)

    statuses = {}
    for name, part_type, alpha, strategy, mu in experiments:
        out_csv = results_dir / f"{name}.csv"
        try:
            statuses[name] = run_single(
                flwr_bin=flwr_bin,
                name=name,
                task_mode=args.task_mode,
                partition_type=part_type,
                alpha=alpha,
                strategy=strategy,
                mu=mu,
                rounds=args.rounds,
                local_epochs=args.local_epochs,
                lr=args.lr,
                batch_size=args.batch_size,
                num_clients=args.num_clients,
                out_csv=out_csv,
            )
        except subprocess.CalledProcessError as exc:
            statuses[name] = False
            print(f"CẢNH BÁO: kịch bản {name} INCOMPLETE (lệnh thoát {exc.returncode}).")

    summarize_results(results_dir, experiments, rounds=args.rounds, statuses=statuses)


if __name__ == "__main__":
    main()
