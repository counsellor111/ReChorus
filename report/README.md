# FineRec 细粒度序列推荐复现（ReChorus2.0）

本仓库是机器学习理论大作业：在 [ReChorus2.0](https://github.com/THUwangcy/ReChorus) 框架下复现论文
**FineRec: Exploring Fine-grained Sequential Recommendation**（SIGIR 2024），并与三个序列推荐基线对比。

## 1. 目录结构

```
ReChorus/
├── src/
│   ├── main.py                     # 框架主入口
│   ├── models/sequential/
│   │   ├── FineRec.py              # 本次复现 + 改进的 FineRec 模型（自注意力 + 属性注意力融合）
│   │   ├── FineRec_v1.py           # 原始复现版备份（GRU + 均值融合），用于消融对照
│   │   ├── GRU4Rec.py / NARM.py / SASRec.py   # 对比基线（框架内置）
│   │   └── ...
│   ├── run_experiments.py          # 统一实验脚本：两数据集 × 四模型，结果汇总到 CSV
│   ├── plot_results.py             # 读取结果 CSV 绘制对比柱状图
│   └── ...
├── data/
│   ├── Grocery_and_Gourmet_Food/   # 内置 Amazon 杂货 Top-k 数据
│   └── MovieLens_1M/
│       ├── build_topk.py           # 由原始 ratings.dat 生成 ML_1MTOPK Top-k 数据
│       └── ML_1MTOPK/               # 生成的 train/dev/test.csv
├── exp_logs/                       # 各模型训练日志
├── results_summary.csv             # 改进版汇总指标（HR@10/20, NDCG@10/20）
├── results_summary_v1.csv          # 原始复现版指标，用于改进消融对照
└── figures/                        # 对比结果图
```

## 仓库链接

> GitHub 仓库地址：`<push 成功后回填，如 https://github.com/<用户名>/FineRec-Reproduce>`

## 2. 环境

- Python 3.10+，PyTorch（CPU 可跑），pandas、numpy、scikit-learn、tqdm、python-docx、matplotlib
- 安装依赖：

```bash
pip install -r requirements.txt
pip install python-docx matplotlib
```

## 3. 数据集准备

### Grocery_and_Gourmet_Food
框架内置，直接可用。

### MovieLens-1M
1. 下载原始数据并解压到 `data/MovieLens_1M/ml-1m/`（`ratings.dat`）；
2. 运行预处理脚本生成 Top-k 版本：

```bash
cd data/MovieLens_1M
python build_topk.py
```

脚本保留评分 ≥4 的正反馈、迭代 5-core 过滤、按时间 80%/90% 切分 train/dev/test，并为 dev/test 各采 99 个负样本。

## 4. 运行实验

### 单模型单数据集

```bash
cd src
python main.py --path "../data" --model_name FineRec --dataset Grocery_and_Gourmet_Food \
    --emb_size 64 --num_attr 8 --num_layers 2 --num_heads 1 --history_max 20 \
    --epoch 15 --early_stop 6 --lr 1e-3 --l2 1e-6 \
    --batch_size 512 --eval_batch_size 512 --metric NDCG,HR --topk 10,20
```

ML1M 数据集把 `--path` 换成 `../data/MovieLens_1M`、`--dataset` 换成 `ML_1MTOPK`。

### 统一跑全部对比实验

```bash
cd src
python run_experiments.py --epoch 15 --early_stop 6
```

结果自动汇总到 `../results_summary.csv`；已有结果会自动跳过（断点续跑）。

### 绘制对比图

```bash
python plot_results.py
```

## 5. 复现说明与适配

论文原版依赖评论文本，由大语言模型抽取“属性-观点对”，在每个属性上构建 user-opinion-item 异构图。
本框架内置 Top-k 数据集只有交互三元组，不含评论与观点文本，因此在保留论文结构的前提下做了工程化适配：

- 用 `num_attr` 个属性视图，每个视图下用户/物品有独立嵌入；
- 观点用可学习观点原型嵌入替代，边权由属性空间嵌入相似度计算，多样性加权聚合对应论文式 (1)；
- 多属性卷积在属性维度向量化并行；
- 交互驱动融合：用户-物品相似度引导用户侧聚合物品信息、物品侧聚合用户信息；
- 训练采用框架默认 BPR 排序损失。

### 本作业的两项改进（FineRec-Improved）

在结构复现基础上做了两处可对照的改进，原始版本保留在 `FineRec_v1.py`：

- **因果自注意力替换 GRU**：短期序列编码由 GRU 改为两层因果自注意力 Transformer（含位置编码），只允许历史物品关注更早的交互，建模序列内物品依赖；
- **属性注意力融合替换均值**：N 个属性视图不再直接取平均，而是对用户侧、物品侧分别学习注意力权重，自适应加权聚合，抑制弱区分度视图的噪声。

改进前后指标对照见 `results_summary.csv`（改进版）与 `results_summary_v1.csv`（原始版），详细分析见报告第 5.3 节。

详细方法推导、实验结果与不足分析见 `../report/` 目录下的报告文档。

## 6. 对比基线

| 模型 | 类型 | 来源 |
|---|---|---|
| GRU4Rec | RNN 序列推荐 | 框架内置 |
| NARM | 注意力 + RNN 序列推荐 | 框架内置 |
| SASRec | 因果自注意力序列推荐 | 框架内置 |
| FineRec | 细粒度属性建模 + 自注意力/属性注意力融合（改进版） | 本次复现与改进 |
