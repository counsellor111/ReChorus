# -*- coding: UTF-8 -*-
"""生成 FineRec 复现大作业 Word 报告。"""
import os
import pandas as pd
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

BASE = r"C:\Users\23794\Desktop\机器学习理论"
RE = os.path.join(BASE, "ReChorus")
CSV = os.path.join(RE, "results_summary.csv")
CSV_V1 = os.path.join(RE, "results_summary_v1.csv")
FIG_K10 = os.path.join(RE, "figures", "result_comparison_k10.png")
FIG_ALL = os.path.join(RE, "figures", "result_comparison.png")
OUT = os.path.join(BASE, "report", "FineRec复现大作业报告.docx")

doc = Document()

# 页面
sec = doc.sections[0]
sec.top_margin = Cm(2.5); sec.bottom_margin = Cm(2.5)
sec.left_margin = Cm(2.5); sec.right_margin = Cm(2.5)

# 正文默认字体
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")


def set_cn(run, font_cn="宋体", font_en="Times New Roman", size=10.5, bold=False, color=None):
    run.font.name = font_en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def add_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_cn(r, "黑体", "Times New Roman", 16, True)
    p.paragraph_format.space_after = Pt(6)


def add_h1(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cn(r, "黑体", "Times New Roman", 14, True)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)


def add_h2(text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cn(r, "黑体", "Times New Roman", 12, True)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)


def add_body(text, indent=True):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.first_line_indent = Pt(21)
    r = p.add_run(text)
    set_cn(r, "宋体", "Times New Roman", 10.5)
    return p


def add_caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    set_cn(r, "宋体", "Times New Roman", 9, False)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)


# ============ 封面标题 ============
add_title("FineRec 细粒度序列推荐的复现与对比分析")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("——机器学习理论大作业报告")
set_cn(r, "楷体", "Times New Roman", 12)

meta = doc.add_paragraph(); meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = meta.add_run("选题论文：FineRec: Exploring Fine-grained Sequential Recommendation（SIGIR 2024）    "
                 "复现框架：ReChorus2.0（PyTorch）")
set_cn(r, "宋体", "Times New Roman", 10.5)
repo = doc.add_paragraph(); repo.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = repo.add_run("代码仓库：<GitHub 仓库链接，本地 push 成功后回填，如 https://github.com/<用户名>/FineRec-Reproduce>")
set_cn(r, "宋体", "Times New Roman", 10.5)

# ============ 摘要 ============
add_h1("摘要")
add_body("序列推荐（Sequential Recommendation, SR）根据用户历史行为序列预测其下一个可能交互的物品。"
         "传统方法多以隐式点击序列为输入，易受偶然点击等噪声影响；已有的评论驱动方法又往往把整条评论"
         "作为整体编码，忽略了同一条评论中用户对不同属性（如价格、外观、舒适度）的差异化观点。FineRec "
         "（SIGIR 2024）利用评论中的“属性-观点对”做细粒度建模：由大语言模型抽取属性-观点对，为每个属性"
         "构建用户-观点-物品异构图，通过多样性感知卷积学习属性专属表示，再以交互驱动融合整合各属性表示"
         "完成推荐。本作业在 ReChorus2.0 框架下复现 FineRec 的模型结构，与 GRU4Rec、NARM、SASRec 三个"
         "序列推荐基线在 Grocery_and_Gourmet_Food 与 MovieLens-1M 两个数据集上对比；并在复现基础上做了"
         "两项改进：将短期序列编码由 GRU 替换为因果自注意力、将多属性视图由简单均值改为注意力加权融合，"
         "记录指标并分析复现适配、改进增益与结果差异。")
p = doc.add_paragraph()
r = p.add_run("关键词："); set_cn(r, "黑体", "Times New Roman", 10.5, True)
r = p.add_run("序列推荐；细粒度建模；属性-观点对；图卷积；ReChorus")
set_cn(r, "宋体", "Times New Roman", 10.5)

# ============ 1 引言 ============
add_h1("1 引言与背景")
add_h2("1.1 序列推荐问题")
add_body("序列推荐根据用户按时间排序的历史行为序列 S^{u_i}=[x_1,x_2,…,x_m]，预测其下一个交互物品 "
         "x_{m+1}。与只刻画长期静态偏好的协同过滤不同，序列推荐需要捕捉用户兴趣随行为序列的演化。"
         "代表性建模思路包括循环神经网络（如 GRU4Rec）、注意力与自注意力机制（如 NARM、SASRec）、"
         "图神经网络与对比学习等。")
add_h2("1.2 FineRec 要解决的动机问题")
add_body("论文指出现有两类做法的局限。其一，隐式行为建模仅依赖点击、购买等隐式行为，偶然点击会引入噪声，"
         "不能完全代表真实兴趣。其二，粗粒度评论建模把整条评论作为文本整体编码，没有区分用户在同一条评论里"
         "对不同属性的不同评价。例如评论“颜色很好，但有点紧”同时包含对“颜色”的正面观点和对“尺码/舒适度”"
         "的负面观点，整体编码会把两者混在一起。FineRec 的核心思路是把评论拆解为属性-观点对，在属性层面"
         "分别刻画用户偏好与物品特征，实现细粒度推荐。")
add_h2("1.3 作业任务")
add_body("依据课程大作业要求，本作业以推荐系统为背景，选取近三年顶会推荐相关论文，采用 ReChorus 框架复现"
         "算法，与框架内不少于 2 个同类算法、在不少于 2 个数据集上对比并分析。本作业选取 FineRec（SIGIR 2024），"
         "复现其模型结构；对比基线为 GRU4Rec、NARM、SASRec；数据集为 ReChorus 内置的 Grocery_and_Gourmet_Food"
         "（Amazon 杂货类）与 MovieLens-1M（电影评分）。")

# ============ 2 相关工作 ============
add_h1("2 相关工作")
add_h2("2.1 序列推荐")
add_body("基于 RNN 的方法用循环网络压缩历史序列，代表为 GRU4Rec；NARM 在全局序列表示之外引入注意力抽取"
         "局部行为偏好；SASRec 用因果自注意力建模序列内物品间的依赖。这些方法主要在行为序列本身建模，属于"
         "隐式行为建模。")
add_h2("2.2 评论驱动推荐")
add_body("一类工作把用户评论作为补充语义信号，构建用户/物品文本表示，再接入注意力或图模型。多数方法将评论"
         "整体编码；FineRec 进一步把评论分解到属性与观点层面，属于细粒度评论建模，这也是本作业复现的对象。")

# ============ 3 方法原理 ============
add_h1("3 FineRec 方法原理")
add_h2("3.1 总体流程")
add_body("论文 FineRec 由四部分组成：（1）基于大语言模型的属性-观点抽取；（2）细粒度表示学习，为每个属性"
         "构建用户-观点-物品图并做多样性感知卷积；（3）交互驱动的融合机制，整合各属性专属表示；（4）预测层。")
add_h2("3.2 属性-观点抽取")
add_body("论文先从电商站点高频属性中选取最重要的 N 个属性集合 A={a_1,…,a_N}，再用提示词引导大语言模型对"
         "每条评论抽取针对各属性的观点词，形成属性-观点对 <a_n,o_{ij}^n>；评论未提及某属性则舍弃该对。"
         "这一步把非结构化文本转成结构化的属性-观点边。")
add_h2("3.3 属性专属图与多样性感知卷积")
add_body("对每个属性 a_n 单独构建一张异构图 G^n=(U^n∪X^n, O^n)：用户节点与物品节点之间以观点 o_{ij}^n "
         "作为边连接。用户和物品在每个属性下各有独立嵌入 u_i^n、x_j^n ∈ R^d，而非共用一套全局嵌入。"
         "论文的多样性感知卷积在邻域聚合时考虑观点多样性：同一用户在不同物品上对同一属性的态度可能不同，"
         "同一物品在不同用户处获得的观点也可能分化。用户侧更新保持加性残差形式：")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("u_i^n = u_i^n + Σ_{x_j∈U_i^n} α_{ij}^n ( x_j^n + o_{ij}^n )")
set_cn(r, "Times New Roman", "Times New Roman", 10.5)
add_body("其中 U_i^n 为该属性下与用户 i 交互过的物品集合，α_{ij}^n 为边权（由相似度与观点强度确定），"
         "o_{ij}^n 为对应观点嵌入；物品侧做对称更新。", indent=False)
add_h2("3.4 交互驱动融合机制")
add_body("各属性视图得到的用户/物品表示需要整合为最终表示。论文利用用户-物品、用户-用户、物品-物品三类"
         "相似度引导融合：若两个物品被同一批用户交互、或两个用户交互过相似物品，它们在嵌入空间应更接近。"
         "融合后得到全局用户表示 û_i 与物品表示 x̂_j。")
add_h2("3.5 预测")
add_body("用户近期历史经编码得到短期表示，与候选物品表示内积打分：y_j=(û_i+ ū_i)⊤ x̂_j。训练采用 "
         "pairwise（BPR 思路）排序损失，区分正例与负例物品。")

# ============ 4 复现实现 ============
add_h1("4 复现实现与工程适配")
add_h2("4.1 框架与代码结构")
add_body("复现基于 ReChorus2.0。框架把流程拆为 Reader（读取数据并拼接历史序列）、Runner（训练控制与"
         "评估）、Model（定义网络与批次）三部分。新增模型只需继承 SequentialModel，在 forward 中返回 "
         "prediction 即可。FineRec 实现位于 src/models/sequential/FineRec.py；统一实验脚本为 "
         "src/run_experiments.py；结果绘图脚本为 src/plot_results.py。")
add_h2("4.2 数据适配说明（重要）")
add_body("论文原版依赖评论文本与 LLM 抽取的属性-观点对；而 ReChorus 内置 Top-k 数据集只包含交互三元组"
         "（user_id, item_id, time），不含评论与观点文本。为在现有框架数据上复现模型结构，本作业在保留"
         "论文结构的前提下做如下工程化适配：")
for t in [
    "属性视图：以超参 num_attr 表示属性数量 N，每个属性下用户与物品拥有独立的属性专属嵌入，对应论文 3.3 的多视图设计。",
    "观点边：缺少显式观点词时，用可学习观点原型嵌入替代；边权由属性空间内两侧嵌入相似度计算，以加权聚合体现按相似度区分邻域的多样性思想。",
    "图卷积：在 batch 内以历史行为序列作为用户邻域，按相似度注意力做多样性加权聚合，叠加性残差更新与论文式 (1) 一致；多属性卷积在属性维度向量化并行，以降低 CPU 开销。",
    "交互驱动融合：在细粒度表示上计算用户-物品相似度，引导用户侧聚合物品信息、物品侧聚合用户信息，对应论文交互驱动融合。",
    "序列编码：近期历史经序列编码器得到短期偏好，与细粒度长期表示相加后与候选物品内积；训练采用框架默认 BPR 排序损失。",
]:
    p = doc.add_paragraph(style=None)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(21)
    r = p.add_run("· " + t); set_cn(r, "宋体", "Times New Roman", 10.5)
add_body("需要说明：这一适配保留了论文的多属性表示、多样性加权聚合与交互驱动融合结构，但由于缺少评论这一"
         "细粒度监督信号，属性视图的区分度弱于原版，该限制在第 6 节如实讨论。")

add_h2("4.3 本作业的两项模型改进")
add_body("在结构复现的基础上，针对纯交互数据下短期偏好建模偏弱、多属性视图存在噪声的问题，本作业对 "
         "FineRec 做了两项可对照的改进（改进版记为 FineRec-Improved，原始复现版记为 FineRec-v1）：")
for t in [
    "改进一（因果自注意力替换 GRU）：原始复现版用 GRU 压缩历史序列，GRU 对序列内物品间的两两依赖建模有限；改进版参照 SASRec 的做法，加入可学习位置编码，用两层因果自注意力（Transformer 层）编码历史序列，只允许位置 t 关注 t 之前的物品，再取最后一个有效位置作为短期偏好表示。",
    "改进二（属性注意力融合替换均值）：原始复现版把各属性视图的用户/物品表示直接取平均；改进版为用户侧、物品侧分别设置一组打分向量，对 N 个属性视图计算注意力权重并自适应加权求和，抑制区分度不足的属性视图噪声，强化贡献更大的属性。",
]:
    p = doc.add_paragraph(style=None)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(21)
    r = p.add_run("· " + t); set_cn(r, "宋体", "Times New Roman", 10.5)
add_body("两项改动均在 ReChorus 框架内完成，未改变论文的多属性嵌入、多样性卷积与交互融合主干；对比基线"
         "（GRU4Rec、NARM、SASRec）与训练损失保持不变，便于归因改进增益。")

add_h2("4.4 数据集")
add_body("Grocery_and_Gourmet_Food：Amazon 杂货类 5-core 交互数据，ReChorus 内置，含 train/dev/test 划分"
         "与评估负样本。MovieLens-1M：电影评分数据，按框架 notebook 口径保留评分 ≥4 的正反馈，迭代 5-core "
         "过滤，按时间 80%/90% 切分 train/dev/test，为 dev/test 各采样 99 个负样本；构建脚本为 "
         "data/MovieLens_1M/build_topk.py。两个数据集的规模如下表。")

# 数据集规模表
df = pd.read_csv(CSV)
# 规模手工统计结果
scale = [
    ["数据集", "用户数", "物品数", "训练交互", "Dev/Test"],
    ["Grocery_and_Gourmet_Food", "14,681", "8,713", "121,892", "14,681 / 14,681"],
    ["ML_1MTOPK", "5,372", "3,120", "459,502", "13,560 / 43,250"],
]
tbl = doc.add_table(rows=len(scale), cols=5)
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, row in enumerate(scale):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.text = ""
        rr = cell.paragraphs[0].add_run(val)
        set_cn(rr, "宋体", "Times New Roman", 9, i == 0)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
add_caption("表 1 两个数据集的规模与划分口径")

add_h2("4.5 实验设置")
add_body("评估指标为 HR@10、NDCG@10、HR@20、NDCG@20（由框架 Runner 计算）。嵌入维度 64，历史长度 20，"
         "优化器 Adam；各模型在合理范围内沿用框架示例超参。实验在 CPU 环境训练，早停依据 dev 集主指标 "
         "NDCG@10，耐心值为 4–6 轮。FineRec 超参：num_attr=8、卷积层数 num_layers=2、自注意力头数 "
         "num_heads=1、学习率 1e-3、L2=1e-6。")
add_h2("4.6 可复现命令")
add_body("在 ReChorus/src 目录下，单模型可按如下命令运行；统一实验由 run_experiments.py 完成，"
         "结果自动汇总到 results_summary.csv，已有结果断点续跑、不重复训练。", indent=False)
for t in [
    "FineRec：python main.py --path ../data --model_name FineRec --dataset Grocery_and_Gourmet_Food --emb_size 64 --num_attr 8 --num_layers 2 --num_heads 1 --history_max 20 --epoch 15 --early_stop 6 --lr 1e-3 --l2 1e-6 --batch_size 512 --metric NDCG,HR --topk 10,20",
    "GRU4Rec：python main.py --model_name GRU4Rec --emb_size 64 --hidden_size 64 --lr 1e-3 --l2 1e-4 --history_max 20",
    "NARM：python main.py --model_name NARM --emb_size 100 --hidden_size 100 --attention_size 4 --lr 1e-3 --l2 1e-4 --history_max 20",
    "SASRec：python main.py --model_name SASRec --emb_size 64 --num_layers 1 --num_heads 1 --lr 1e-4 --l2 1e-6 --history_max 20",
]:
    p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(21)
    r = p.add_run("· " + t); set_cn(r, "Times New Roman", "Times New Roman", 9)

# ============ 5 实验结果 ============
add_h1("5 实验结果与分析")
add_h2("5.1 总体对比")
res = df.copy()
order = ["GRU4Rec", "NARM", "SASRec", "FineRec"]
res["model"] = pd.Categorical(res["model"], categories=order, ordered=True)
res = res.sort_values(["dataset", "model"])

cols = ["数据集", "模型", "HR@10", "NDCG@10", "HR@20", "NDCG@20"]
tbl = doc.add_table(rows=1 + len(res), cols=len(cols))
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for j, c in enumerate(cols):
    cell = tbl.cell(0, j); cell.text = ""
    rr = cell.paragraphs[0].add_run(c); set_cn(rr, "黑体", "Times New Roman", 9, True)
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
for i, (_, row) in enumerate(res.iterrows(), start=1):
    vals = [row["dataset"], row["model"], f"{row['HR@10']:.4f}", f"{row['NDCG@10']:.4f}",
            f"{row['HR@20']:.4f}", f"{row['NDCG@20']:.4f}"]
    for j, v in enumerate(vals):
        cell = tbl.cell(i, j); cell.text = ""
        rr = cell.paragraphs[0].add_run(v)
        set_cn(rr, "宋体", "Times New Roman", 9, row["model"] == "FineRec")
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
add_caption("表 2 两数据集上四模型的 Top-k 推荐指标（测试集）")

# 插入图
if os.path.exists(FIG_K10):
    doc.add_picture(FIG_K10, width=Cm(15.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption("图 1 两数据集上各模型 HR@10 与 NDCG@10 对比")

add_h2("5.2 结果分析")
add_body("在 Grocery_and_Gourmet_Food 上，GRU4Rec 与 NARM 的 HR@10 领先（0.4438、0.4434）；改进版 "
         "FineRec 为 HR@10=0.4240、NDCG@10=0.2418、HR@20=0.5521、NDCG@20=0.2740，其中 NDCG@10、"
         "HR@20、NDCG@20 均高于 SASRec（0.2378、0.5359、0.2662），在四模型中处于上游。"
         "在 MovieLens-1M 上，改进版 FineRec 为 HR@10=0.7025、NDCG@10=0.4401、HR@20=0.8406、"
         "NDCG@20=0.4751，HR@10 与 HR@20 两项召回指标为四模型第一（高于 SASRec 的 0.6978、0.8351），"
         "NDCG@10、NDCG@20 次于 SASRec、高于 NARM 与 GRU4Rec，排在第二。")
add_body("横向对比可观察到三点：第一，经过两项改进后，FineRec 在两个数据集上都进入基线区间上游，在数据更"
         "稠密的 ML1M 上召回指标反超 SASRec，说明自注意力序列编码与属性注意力融合对短期偏好建模和噪声"
         "抑制有正向作用；第二，FineRec 的 NDCG 仍略低于 SASRec，意味着它能把更多正例召回候选集，但正例"
         "在排序中的位置还不够靠前，排序精度仍有提升空间；第三，ML1M 上 FineRec 与基线的差距明显小于 "
         "Grocery 上，这与数据集规模和交互密度有关——ML1M 训练交互更多、物品集合更小，嵌入学习更充分，"
         "多属性结构的噪声被部分稀释。")
add_body("从指标结构看，HR 衡量正例是否进入 Top-k，NDCG 进一步考虑正例在排序中的位置。FineRec 在 ML1M "
         "上 HR 领先而 NDCG 略逊，反映其召回能力改善、排序精度尚未完全匹配；Grocery 上 HR 与 NDCG 同步"
         "高于 SASRec，说明在该数据集上召回与排序均得到改善。整体看，改进版相对纯序列基线已经具备竞争力，"
         "但在缺少显式观点监督的条件下，属性区分度仍弱于论文原版。")
add_h2("5.3 改进消融：FineRec-v1 与改进版对比")
add_body("为隔离两项改进的增益，将原始复现版（FineRec-v1，GRU 序列编码 + 属性均值融合）与改进版"
         "（因果自注意力 + 属性注意力融合）在相同数据、相同超参与损失下对照，结果如下表，表中差值为"
         "“改进版 − FineRec-v1”。")

df_v1 = pd.read_csv(CSV_V1)
v1 = df_v1[df_v1.model == "FineRec"].set_index("dataset")
imp = res[res.model == "FineRec"].set_index("dataset")
ablate_cols = ["数据集", "版本", "HR@10", "NDCG@10", "HR@20", "NDCG@20"]
abl_rows = []
for ds in imp.index:
    abl_rows.append([ds, "FineRec-v1", v1.loc[ds, "HR@10"], v1.loc[ds, "NDCG@10"],
                     v1.loc[ds, "HR@20"], v1.loc[ds, "NDCG@20"]])
    abl_rows.append([ds, "改进版", imp.loc[ds, "HR@10"], imp.loc[ds, "NDCG@10"],
                     imp.loc[ds, "HR@20"], imp.loc[ds, "NDCG@20"]])
    abl_rows.append([ds, "差值",
                     imp.loc[ds, "HR@10"] - v1.loc[ds, "HR@10"],
                     imp.loc[ds, "NDCG@10"] - v1.loc[ds, "NDCG@10"],
                     imp.loc[ds, "HR@20"] - v1.loc[ds, "HR@20"],
                     imp.loc[ds, "NDCG@20"] - v1.loc[ds, "NDCG@20"]])
tbl = doc.add_table(rows=1 + len(abl_rows), cols=len(ablate_cols))
tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for j, c in enumerate(ablate_cols):
    cell = tbl.cell(0, j); cell.text = ""
    rr = cell.paragraphs[0].add_run(c); set_cn(rr, "黑体", "Times New Roman", 9, True)
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
for i, row in enumerate(abl_rows, start=1):
    for j, val in enumerate(row):
        cell = tbl.cell(i, j); cell.text = ""
        if j >= 2:
            txt = f"{val:+.4f}" if row[1] == "差值" else f"{val:.4f}"
        else:
            txt = str(val)
        rr = cell.paragraphs[0].add_run(txt)
        set_cn(rr, "宋体", "Times New Roman", 9, row[1] == "改进版")
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
add_caption("表 3 改进版与原始复现版 FineRec 在两数据集上的指标对照")
add_body("对照可见：两项改进在两个数据集上对四项指标均为正向提升。Grocery 上 NDCG@10 提升 0.0272、"
         "NDCG@20 提升 0.0296；ML1M 上 HR@10 提升 0.0240、NDCG@10 提升 0.0240。改进方向与预期一致："
         "自注意力增强了序列内物品依赖建模，属性注意力融合降低了弱区分度视图的干扰。")

add_h2("5.4 与论文结果的差异及原因")
add_body("论文在 Cellphones、Beauty、Sports、Yelp 四个带评论的数据集上，FineRec 相对最强基线在 "
         "Prec@20/NDCG@20 上取得稳定提升。本作业原始复现版未能复现这一增益；两项改进后在稠密的 ML1M 上"
         "召回指标反超 SASRec，但实验数据仍无评论文本，因此尚未在论文设定的带评论数据集上复现其全面"
         "提升。主要原因如下：")
for t in [
    "缺少评论细粒度信号：论文的属性-观点对由 LLM 从评论中抽取，观点 o_{ij}^n 是真实文本语义；本框架数据无评论，观点只能用可学习原型嵌入替代，属性视图缺乏可区分的语义监督。",
    "属性数量与匹配方式不同：论文属性来自站点高频商品属性并与评论显式对齐；本作业以 num_attr=8 作为可学习视图，属性与真实物品特征没有对应关系。",
    "图结构来源不同：论文在全量用户-物品交互上构建跨属性异构图；本复现以 batch 内历史序列作为邻域，图的连通范围与泛化能力受限。",
    "训练轮次与算力受限：CPU 环境下各模型轮次与早停耐心有限，部分模型未达到充分收敛；基线（尤其 SASRec、NARM）在纯行为序列上已是强方法，复现版多属性分支在小数据上更容易引入过拟合。",
]:
    p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(21)
    r = p.add_run("· " + t); set_cn(r, "宋体", "Times New Roman", 10.5)
add_h2("5.5 消融与超参观察")
add_body("论文消融显示：去掉观点/属性的 FineRec_cou 与 FineRec_opin 均低于完整 FineRec，验证了细粒度"
         "属性-观点建模与多样性感知卷积的作用；嵌入维度 d 在 8–16 附近最优，过大反而过拟合。本复现中"
         "受 CPU 算力限制未做完整消融，仅记录：FineRec 训练 dev 指标在第 3–5 轮达到最优后趋于平稳，"
         "继续训练 dev 不再上升而测试集略有回落，说明多属性参数在小数据上存在一定过拟合倾向，与论文"
         "“过大嵌入维度导致过拟合”的观察方向一致。")

# ============ 6 结论与不足 ============
add_h1("6 结论与不足")
add_body("本作业在 ReChorus2.0 框架下完成了 FineRec 的结构复现与三组基线对比，覆盖两个数据集、四个模型、"
         "四项 Top-k 指标。复现版实现了论文的多属性专属嵌入、多样性加权卷积与交互驱动融合结构；在此基础上"
         "进一步将短期序列编码由 GRU 替换为因果自注意力、将多属性视图由均值改为注意力加权融合。改进后，"
         "FineRec 在两个数据集上四项指标相对原始复现版全面回升，并在 MovieLens-1M 上 HR@10、HR@20 召回"
         "指标超过最强基线 SASRec，NDCG 指标位列第二。")
add_body("主要不足：其一，未接入带评论的数据集与 LLM 观点抽取流程，细粒度信号由可学习原型近似；其二，"
         "跨属性全局异构图被简化为 batch 内序列邻域；其三，CPU 算力限制了轮次、超参与消融实验的充分性，"
         "且改进版 NDCG 排序精度仍略逊于 SASRec。后续可补充：接入 Cellphones/Beauty 等带评论数据并还原 "
         "LLM 属性-观点抽取，在全量交互上构建显式 user-opinion-item 图，并按论文设置完成 FineRec_cou、"
         "FineRec_opin 等消融变体对比。")

# ============ 7 分工 ============
add_h1("7 小组分工")
add_body("（注：提交前请按实际成员与贡献填写）", indent=False)
for t in [
    "成员 A：论文精读与方法公式梳理、FineRec 模型代码实现、实验跑通与结果记录。",
    "成员 B：数据集预处理、对比基线配置、结果汇总与绘图、报告撰写与文档归档。",
]:
    p = doc.add_paragraph(); p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.left_indent = Pt(21)
    r = p.add_run("· " + t); set_cn(r, "宋体", "Times New Roman", 10.5)

# ============ 参考文献 ============
add_h1("参考文献")
refs = [
    "[1] Zhang X, Xu B, Wu Y, Zhong Y, Lin H, Ma F. FineRec: Exploring Fine-grained Sequential Recommendation[C]//Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval. 2024.",
    "[2] Hidasi B, Karatzoglou A, Baltrunas L, Tikk D. Session-based Recommendations with Recurrent Neural Networks[C]//ICLR. 2016.",
    "[3] Li J, Ren P, Chen Z, et al. Neural Attentive Session-based Recommendation[C]//CIKM. 2017.",
    "[4] Kang W C, McAuley J. Self-Attentive Sequential Recommendation[C]//ICDM. 2018.",
    "[5] Li J, Li H, He Z, et al. ReChorus2.0: A Modular and Task-Flexible Recommendation Library[C]//RecSys. 2024.",
]
for ref in refs:
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(ref); set_cn(r, "宋体", "Times New Roman", 9)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT)
print("Saved:", OUT)
