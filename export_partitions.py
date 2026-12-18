"""Xuất phân bố nhãn train của từng client theo định dạng analyze_results.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import _load_arrays, get_data_metadata, get_partition_indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--partition-type", choices=["iid", "dirichlet"], default="iid")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--results-dir", default=None,
                        help="thư mục ghi partition CSV; mặc định results/<task-mode>")
    parser.add_argument("--output-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    meta = get_data_metadata(args.task_mode, args.data_dir)
    _, y_train, _, _, _ = _load_arrays(args.task_mode, args.data_dir)
    partitions = get_partition_indices(
        task_mode=args.task_mode,
        num_partitions=args.num_clients,
        partition_type=args.partition_type,
        alpha=args.alpha,
        seed=args.seed,
        data_dir=args.data_dir,
    )
    class_names = meta.get("class_names", [str(i) for i in range(meta["n_classes"])])
    rows = []
    for client_id, indices in enumerate(partitions):
        counts = {class_id: 0 for class_id in range(len(class_names))}
        for class_id, count in zip(*np.unique(y_train[indices], return_counts=True)):
            counts[int(class_id)] = int(count)
        for class_id, class_name in enumerate(class_names):
            rows.append({"client": client_id, "class": class_name, "count": counts[class_id]})

    if args.partition_type == "iid":
        partition_name = "iid"
    else:
        partition_name = f"a{args.alpha:g}"
    output_dir = Path(args.results_dir or args.output_dir or Path("results") / args.task_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"partition_{partition_name}.csv"
    pd.DataFrame(rows, columns=["client", "class", "count"]).to_csv(output, index=False)
    print(f"Đã ghi {output}")


if __name__ == "__main__":
    main()
