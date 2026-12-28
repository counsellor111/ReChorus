# -*- coding: UTF-8 -*-
"""统一实验入口：在两个数据集上依次训练 GRU4Rec / NARM / SASRec / FineRec，
解析每个模型最终 Test 指标，汇总保存为 results_summary.csv。

用法（在 ReChorus/src 目录下）:
    python run_experiments.py --epoch 15
"""
import os
import re
import subprocess
import argparse
import pandas as pd

PYTHON = r"C:\Users\23794\anaconda3\python.exe"
SRC = os.path.dirname(os.path.abspath(__file__))

# 数据集: (名称, --path)
DATASETS = [
    ("Grocery_and_Gourmet_Food", "../data"),
    ("ML_1MTOPK", "../data/MovieLens_1M"),
]

# 模型: 名称 -> 额外命令行参数
MODELS = {
    "GRU4Rec":  "--emb_size 64 --hidden_size 64 --lr 1e-3 --l2 1e-4 --history_max 20",
    "NARM":     "--emb_size 64 --hidden_size 100 --attention_size 4 --lr 1e-3 --l2 1e-4 --history_max 20",
    "SASRec":   "--emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20",
    "FineRec":  "--emb_size 64 --num_attr 8 --num_layers 2 --num_heads 1 --lr 1e-3 --l2 1e-6 --history_max 20",
}

METRIC_RE = re.compile(r"(HR|NDCG)@(\d+):([0-9.]+)")


def run_one(dataset, path, model, extra, epoch, early_stop):
    cmd = [
        PYTHON, "main.py",
        "--path", path,
        "--model_name", model,
        "--dataset", dataset,
        "--epoch", str(epoch),
        "--early_stop", str(early_stop),
        "--num_workers", "0",
        "--batch_size", "512",
        "--eval_batch_size", "512",
        "--metric", "NDCG,HR",
        "--topk", "10,20",
    ] + extra.split()
    print("\n>>> RUN:", model, dataset, "\n    ", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, encoding="utf-8")
    out = proc.stdout + "\n" + proc.stderr
    # 取最后一行 "Test After Training" 中的指标
    test_line = ""
    for line in out.splitlines():
        if "Test After Training" in line:
            test_line = line
    metrics = {"dataset": dataset, "model": model}
    for m, k, v in METRIC_RE.findall(test_line):
        metrics[f"{m}@{k}"] = float(v)
    if not test_line:
        print("!!! 未找到测试结果，模型可能报错:\n", out[-2000:])
        metrics["error"] = 1
    return metrics, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--early_stop", type=int, default=6)
    ap.add_argument("--only", type=str, default="", help="只跑指定模型, 逗号分隔")
    ap.add_argument("--only_dataset", type=str, default="", help="只跑指定数据集")
    args = ap.parse_args()

    only = set(x for x in args.only.split(",") if x)
    only_ds = set(x for x in args.only_dataset.split(",") if x)
    rows = []
    log_dir = os.path.join(SRC, "..", "exp_logs")
    os.makedirs(log_dir, exist_ok=True)
    out_csv = os.path.join(SRC, "..", "results_summary.csv")
    # 续跑：读取已有结果，跳过已完成（无 error 且指标齐全）的组合
    done = {}
    if os.path.exists(out_csv):
        old = pd.read_csv(out_csv)
        for _, r in old.iterrows():
            if "error" not in r or pd.isna(r.get("error")):
                done[(r["dataset"], r["model"])] = r.to_dict()
    rows = list(done.values())

    def save_rows():
        pd.DataFrame(rows).drop_duplicates(subset=["dataset", "model"]).to_csv(
            out_csv, index=False, encoding="utf-8-sig")

    for dataset, path in DATASETS:
        if only_ds and dataset not in only_ds:
            continue
        for model, extra in MODELS.items():
            if only and model not in only:
                continue
            if (dataset, model) in done:
                print(">>> SKIP (already done):", dataset, model, flush=True)
                continue
            metrics, out = run_one(dataset, path, model, extra, args.epoch, args.early_stop)
            rows.append(metrics)
            with open(os.path.join(log_dir, f"{model}__{dataset}.log"), "w", encoding="utf-8") as f:
                f.write(out)
            print(">>> RESULT:", metrics, flush=True)
            save_rows()  # 每完成一组就落盘，合并已有结果

    save_rows()
    df = pd.DataFrame(rows).drop_duplicates(subset=["dataset", "model"])
    print("\n=== Summary ===")
    print(df.to_string(index=False))
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
