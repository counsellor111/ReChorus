# -*- coding: UTF-8 -*-
"""读取 results_summary.csv，绘制两数据集 × 四模型的 HR/NDCG 对比柱状图。"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(SRC, "..", "results_summary.csv")
OUT = os.path.join(SRC, "..", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

df = pd.read_csv(CSV)
datasets = list(df["dataset"].unique())
models = ["GRU4Rec", "NARM", "SASRec", "FineRec"]
colors = ["#8FB9D6", "#7FB3A0", "#E8B07A", "#D96C5F"]

metrics = ["HR@10", "NDCG@10", "HR@20", "NDCG@20"]
fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 4.2), sharey=False)
if len(datasets) == 1:
    axes = [axes]

for ax, ds in zip(axes, datasets):
    sub = df[df.dataset == ds].set_index("model").reindex(models)
    x = range(len(models))
    w = 0.2
    for mi, met in enumerate(metrics):
        vals = sub[met].values
        ax.bar([i + (mi - 1.5) * w for i in x], vals, width=w, label=met, color=colors[mi])
    ax.set_title(ds)
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=20)
    ax.legend(fontsize=8)
    ax.set_ylabel("score")

fig.suptitle("FineRec 与基线在两个数据集上的 Top-k 推荐性能对比")
fig.tight_layout()
fig_path = os.path.join(OUT, "result_comparison.png")
fig.savefig(fig_path, dpi=150, bbox_inches="tight")
print("Saved:", fig_path)

# 单独输出 10 的对比（论文主表口径）
fig2, axes2 = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4))
if len(datasets) == 1:
    axes2 = [axes2]
for ax, ds in zip(axes2, datasets):
    sub = df[df.dataset == ds].set_index("model").reindex(models)
    x = range(len(models))
    w = 0.35
    ax.bar([i - w/2 for i in x], sub["HR@10"].values, width=w, label="HR@10", color="#5B8DB8")
    ax.bar([i + w/2 for i in x], sub["NDCG@10"].values, width=w, label="NDCG@10", color="#E89B6C")
    ax.set_title(ds)
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=20)
    ax.legend()
fig2.tight_layout()
fig2_path = os.path.join(OUT, "result_comparison_k10.png")
fig2.savefig(fig2_path, dpi=150, bbox_inches="tight")
print("Saved:", fig2_path)
