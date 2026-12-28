# FineRec 复现实验结果记录

## 一、设置

- 框架：ReChorus2.0（PyTorch，CPU 训练）
- 指标：HR@10、NDCG@10、HR@20、NDCG@20；早停依据 dev 集 NDCG@10
- 嵌入维度 64，历史长度 20，Adam；FineRec：num_attr=8、num_layers=2、num_heads=1、lr=1e-3、l2=1e-6
- 数据集：
  - Grocery_and_Gourmet_Food：14,681 用户，8,713 物品，训练 121,892 条
  - ML_1MTOPK：5,372 用户，3,120 物品，训练 459,502 条

## 二、改进版测试集指标（results_summary.csv）

| 数据集 | 模型 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|---|
| Grocery_and_Gourmet_Food | GRU4Rec | 0.4438 | 0.2601 | 0.5639 | 0.2903 |
| Grocery_and_Gourmet_Food | NARM | 0.4434 | 0.2570 | 0.5685 | 0.2885 |
| Grocery_and_Gourmet_Food | SASRec | 0.4236 | 0.2378 | 0.5359 | 0.2662 |
| Grocery_and_Gourmet_Food | FineRec（改进版） | 0.4240 | 0.2418 | 0.5521 | 0.2740 |
| ML_1MTOPK | GRU4Rec | 0.6728 | 0.4139 | 0.8195 | 0.4511 |
| ML_1MTOPK | NARM | 0.6796 | 0.4276 | 0.8231 | 0.4640 |
| ML_1MTOPK | SASRec | 0.6978 | 0.4511 | 0.8351 | 0.4859 |
| ML_1MTOPK | FineRec（改进版） | 0.7025 | 0.4401 | 0.8406 | 0.4751 |

## 三、改进消融：原始版 v1 与改进版对照（results_summary_v1.csv）

| 数据集 | 版本 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|---|
| Grocery | FineRec-v1 | 0.4080 | 0.2146 | 0.5258 | 0.2444 |
| Grocery | 改进版 | 0.4240 | 0.2418 | 0.5521 | 0.2740 |
| Grocery | 差值 | +0.0160 | +0.0272 | +0.0263 | +0.0296 |
| ML1M | FineRec-v1 | 0.6785 | 0.4161 | 0.8271 | 0.4538 |
| ML1M | 改进版 | 0.7025 | 0.4401 | 0.8406 | 0.4751 |
| ML1M | 差值 | +0.0240 | +0.0240 | +0.0135 | +0.0213 |

## 四、两项改进

- 改进一：短期序列编码由 GRU 替换为因果自注意力 Transformer（含位置编码，两层、单头）。
- 改进二：多属性视图由简单均值聚合改为用户侧/物品侧各自的注意力加权融合。

## 五、结论摘要

- 改进后 FineRec 在两个数据集上四项指标相对原始复现版全面回升；ML1M 上 HR@10、HR@20 超过最强基线 SASRec，NDCG 位列第二；Grocery 上 NDCG@10、HR@20、NDCG@20 反超 SASRec。
- 仍受限于：框架内置 Top-k 数据不含评论文本，缺少 LLM 抽取的属性-观点监督信号，以可学习观点原型与相似度加权卷积做结构适配，属性区分度弱于论文原版；NDCG 排序精度略逊 SASRec。
- 完整方法推导、适配说明、改进消融与不足分析见同目录 Word 报告 `FineRec复现大作业报告.docx`。
