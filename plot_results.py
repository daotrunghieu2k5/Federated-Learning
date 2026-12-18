"""Vẽ biểu đồ so sánh quá trình hội tụ (Accuracy, F1, Loss) của FedAvg và FedProx."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_group(
    results_dir: Path,
    files_labels: list[tuple[str, str]],
    title: str,
    out_file: Path,
) -> None:
    loaded = []
    for fname, label in files_labels:
        path = results_dir / f"{fname}.csv"
        if path.exists():
            loaded.append((pd.read_csv(path), label))

    if not loaded:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metrics = [("f1", "F1-score"), ("macro_f1", "Macro-F1"), ("fpr", "FPR")]

    for ax, (col, ylabel) in zip(axes, metrics):
        for df, label in loaded:
            ax.plot(df["round"], df[col], marker="o", markersize=3, linewidth=1.8, label=label)
        ax.set_xlabel("Vòng giao tiếp (Round)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=180)
    plt.close(fig)
    print(f"Đã lưu biểu đồ: {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ kết quả thực nghiệm FL.")
    parser.add_argument("--task-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--results-dir", default=None,
                        help="thư mục đọc CSV; mặc định results/<task-mode>")
    args = parser.parse_args()

    results_dir = Path(args.results_dir or Path("results") / args.task_mode)
    plots_dir = results_dir / "plots"

    # 1. So sánh FedAvg trên IID vs Non-IID (alpha = 0.5, 0.1)
    plot_group(
        results_dir,
        [
            ("fedavg_iid", "IID - FedAvg"),
            ("fedavg_a0.5", "Non-IID (α=0.5) - FedAvg"),
            ("fedavg_a0.1", "Non-IID (α=0.1) - FedAvg"),
        ],
        f"Ảnh hưởng của dữ liệu Non-IID lên FedAvg ({args.task_mode})",
        plots_dir / "fedavg_iid_vs_noniid.png",
    )

    # 2. So sánh FedAvg vs FedProx trên Non-IID alpha = 0.5
    plot_group(
        results_dir,
        [
            ("fedavg_a0.5", "FedAvg (μ=0)"),
            ("fedprox_mu0.001_a0.5", "FedProx (μ=0.001)"),
            ("fedprox_mu0.01_a0.5", "FedProx (μ=0.01)"),
            ("fedprox_mu0.1_a0.5", "FedProx (μ=0.1)"),
            ("fedprox_mu1.0_a0.5", "FedProx (μ=1.0)"),
        ],
        f"So sánh FedAvg và FedProx - Non-IID α=0.5 ({args.task_mode})",
        plots_dir / "compare_noniid_a0.5.png",
    )

    # 3. So sánh FedAvg vs FedProx trên Non-IID alpha = 0.1
    plot_group(
        results_dir,
        [
            ("fedavg_a0.1", "FedAvg (μ=0)"),
            ("fedprox_mu0.001_a0.1", "FedProx (μ=0.001)"),
            ("fedprox_mu0.01_a0.1", "FedProx (μ=0.01)"),
            ("fedprox_mu0.1_a0.1", "FedProx (μ=0.1)"),
            ("fedprox_mu1.0_a0.1", "FedProx (μ=1.0)"),
        ],
        f"So sánh FedAvg và FedProx - Non-IID α=0.1 ({args.task_mode})",
        plots_dir / "compare_noniid_a0.1.png",
    )


if __name__ == "__main__":
    main()
