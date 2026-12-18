"""Script chạy tự động toàn bộ kịch bản thực nghiệm so sánh FedAvg và FedProx."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


PARTITIONS = [("iid", "iid", 0.5), ("a0.5", "dirichlet", 0.5), ("a0.1", "dirichlet", 0.1)]
PROXIMAL_MUS = ("0.001", "0.01", "0.1", "1.0")


def experiment_name(strategy: str, partition_name: str, mu: str = "0.0") -> str:
    """Tạo đúng một quy ước tên cho mọi thí nghiệm."""
    return (
        f"fedavg_{partition_name}"
        if strategy == "fedavg"
        else f"fedprox_mu{mu}_{partition_name}"
    )


DEFAULT_EXPERIMENTS = []
for partition_name, partition_type, alpha in PARTITIONS:
    DEFAULT_EXPERIMENTS.append(
        (experiment_name("fedavg", partition_name), partition_type, alpha, "fedavg", 0.0)
    )
    for mu_text in PROXIMAL_MUS:
        DEFAULT_EXPERIMENTS.append(
            (
                experiment_name("fedprox", partition_name, mu_text),
                partition_type,
                alpha,
                "fedprox",
                float(mu_text),
            )
        )

QUICK_NAMES = {
    experiment_name("fedavg", "iid"),
    experiment_name("fedavg", "a0.5"),
    experiment_name("fedprox", "a0.5", "0.1"),
    experiment_name("fedavg", "a0.1"),
    experiment_name("fedprox", "a0.1", "0.1"),
}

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
    data_dir: str,
    seed: int,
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
        f'seed={seed} '
        f'task-mode="{task_mode}" '
        f'partition-type="{partition_type}" '
        f'alpha={alpha} '
        f'strategy="{strategy}" '
        f'proximal-mu={mu} '
        f'data-dir="{Path(data_dir).as_posix()}" '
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
                "macro_f1": None,
                "fpr": None,
                "rounds_to_95pct_best": None,
            })
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        final = df.iloc[-1]
        after_init = df[df["round"] > 0]
        best_f1 = after_init["f1"].max()
        target_f1 = 0.95 * best_f1
        reached = after_init[after_init["f1"] >= target_f1]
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
            "macro_f1": round(float(final["macro_f1"]), 4),
            "fpr": round(float(final["fpr"]), 4),
            "rounds_to_95pct_best": conv_round,
        })

    if rows:
        summary_path = results_dir / "summary.csv"
        pd.DataFrame(rows).to_csv(summary_path, index=False)
        print(f"\nĐã lưu bảng tổng hợp tại: {summary_path}")
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy hàng loạt thực nghiệm FL (FedAvg vs FedProx).")
    parser.add_argument("--task-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default=None,
                        help="thư mục ghi CSV; mặc định results/<task-mode>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Chạy nhanh {len(QUICK_NAMES)} kịch bản đại diện.",
    )
    parser.add_argument("--list", action="store_true", help="In tên toàn bộ thí nghiệm rồi thoát.")
    parser.add_argument("--only", help="Chỉ chạy các tên, phân cách bằng dấu phẩy.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Bỏ qua CSV đã đủ rounds+1 dòng; hữu ích khi chạy tiếp sau Colab bị ngắt.",
    )
    args = parser.parse_args()

    if args.list:
        for experiment in DEFAULT_EXPERIMENTS:
            print(experiment[0])
        return

    experiments = DEFAULT_EXPERIMENTS.copy()
    if args.quick:
        experiments = [e for e in experiments if e[0] in QUICK_NAMES]
    if args.only:
        requested = [name.strip() for name in args.only.split(",") if name.strip()]
        known = {e[0] for e in DEFAULT_EXPERIMENTS}
        unknown = sorted(set(requested) - known)
        if unknown:
            parser.error(f"Tên thí nghiệm không hợp lệ: {', '.join(unknown)}")
        experiments = [e for e in experiments if e[0] in requested]

    flwr_bin = find_flwr_executable()
    results_dir = Path(args.results_dir or Path("results") / args.task_mode).resolve()

    statuses = {}
    pending = []
    for experiment in experiments:
        name = experiment[0]
        csv_path = results_dir / f"{name}.csv"
        if args.skip_existing:
            complete, detail = validate_metrics_csv(csv_path, args.rounds)
            if complete:
                print(f"Bỏ qua {name}: CSV đã đủ {args.rounds + 1} dòng.")
                statuses[name] = True
                continue
            print(f"Chạy lại {name}: {detail}.")
        pending.append(experiment)

    if pending:
        configure_simulation(flwr_bin, args.num_clients)

    for name, part_type, alpha, strategy, mu in pending:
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
                data_dir=args.data_dir,
                seed=args.seed,
                out_csv=out_csv,
            )
        except subprocess.CalledProcessError as exc:
            statuses[name] = False
            print(f"CẢNH BÁO: kịch bản {name} INCOMPLETE (lệnh thoát {exc.returncode}).")

    summarize_results(results_dir, experiments, rounds=args.rounds, statuses=statuses)


if __name__ == "__main__":
    main()
