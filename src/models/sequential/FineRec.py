# -*- coding: UTF-8 -*-
""" FineRec: Exploring Fine-grained Sequential Recommendation
Reference:
    "FineRec: Exploring Fine-grained Sequential Recommendation"
    Xiaokun Zhang, Bo Xu, Youlin Wu, Yuan Zhong, Hongfei Lin, Fenglong Ma. SIGIR'2024.

在 ReChorus 框架中的复现 + 改进说明
----------------------------------
论文原版依赖评论文本，由 LLM 抽取“属性-观点对”，在每个属性上构建 user-opinion-item 异构图。
本框架内置 Top-k 数据集只含交互序列，不含评论与观点文本，因此保留论文结构并做工程化适配：

1. 属性专属嵌入：``num_attr`` 个属性视图，每个视图下用户/物品拥有独立嵌入（论文 4.3.1）。
2. 多样性感知卷积：在属性视图上以历史交互为邻域，按相似度注意力加权聚合，加性残差更新（论文 4.3.2）。
3. 交互驱动融合：用户-物品相似度引导用户侧聚合物品信息、物品侧聚合用户信息（论文 4.4）。
4. 序列预测：近期历史经编码器得到短期偏好，与候选物品内积打分（论文 4.5）。

本作业在复现基础上做了两处改进（见报告 5.3）：
- 改进一：短期序列编码器由 GRU 替换为**因果自注意力 Transformer**，加位置编码，建模序列内物品依赖；
- 改进二：各属性视图由简单均值聚合改为**属性注意力融合**，按重要性自适应加权，抑制无关属性噪声。

CMD example:
    python main.py --model_name FineRec --emb_size 64 --num_attr 8 --num_layers 2 \
        --num_heads 1 --lr 1e-3 --l2 1e-6 --history_max 20 --dataset Grocery_and_Gourmet_Food
"""

import math
import numpy as np
import torch
import torch.nn as nn

from models.BaseModel import SequentialModel
from utils import layers


class FineRec(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_attr', 'num_layers', 'num_heads']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of base embedding vectors.')
        parser.add_argument('--num_attr', type=int, default=8,
                            help='Number of attributes N (attribute-specific views).')
        parser.add_argument('--num_layers', type=int, default=2,
                            help='Number of diversity-aware convolution layers.')
        parser.add_argument('--num_heads', type=int, default=1,
                            help='Number of heads in self-attention encoder.')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.num_attr = args.num_attr
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.max_his = args.history_max
        self._define_params()
        self.apply(self.init_weights)

    def _define_params(self):
        d, n = self.emb_size, self.num_attr
        # 共享一阶用户/物品嵌入
        self.u_base = nn.Embedding(self.user_num, d)
        self.i_base = nn.Embedding(self.item_num, d)
        # 属性专属嵌入：表内连续存放 N 份 d 维向量
        self.u_attr = nn.Embedding(self.user_num, n * d)
        self.i_attr = nn.Embedding(self.item_num, n * d)
        # 观点原型：每个属性一组可学习观点向量
        self.o_attr = nn.Embedding(n, n * d)
        # 交互驱动融合的线性变换（论文式 (7)(8)）
        self.W_uu = nn.Linear(d, d, bias=False)
        self.W_ui = nn.Linear(d, d, bias=False)
        self.W_iu = nn.Linear(d, d, bias=False)
        self.W_ii = nn.Linear(d, d, bias=False)
        self.fuse_out = nn.Linear(d, d, bias=False)

        # 改进二：属性视图注意力融合（用户侧 / 物品侧各一组打分）
        self.attr_attn_u = nn.Linear(d, 1, bias=False)
        self.attr_attn_i = nn.Linear(d, 1, bias=False)

        # 改进一：因果自注意力序列编码器 + 位置编码
        self.p_embeddings = nn.Embedding(self.max_his + 1, d)
        self.transformer = nn.ModuleList([
            layers.TransformerLayer(d_model=d, d_ff=d, n_heads=self.num_heads,
                                    dropout=self.dropout, kq_same=False)
            for _ in range(max(1, self.num_layers))
        ])
        self.dropout = nn.Dropout(self.dropout)

    # ------------------------------------------------------------------
    def _u_attr(self, u_ids):
        return self.u_attr(u_ids).view(-1, self.num_attr, self.emb_size)

    def _i_attr(self, i_ids):
        return self.i_attr(i_ids).view(-1, self.num_attr, self.emb_size)

    # ------------------------------------------------------------------
    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']            # [B, C]
        history = feed_dict['history_items']    # [B, L]
        lengths = feed_dict['lengths']           # [B]
        u_ids = feed_dict['user_id']
        batch_size, cand_num = i_ids.shape
        seq_len = history.shape[1]
        d, n = self.emb_size, self.num_attr

        valid = (history > 0).float()          # [B, L]

        # 共享嵌入
        u_base = self.u_base(u_ids)                              # [B, d]
        i_base = self.i_base(i_ids)                              # [B, C, d]

        # 属性专属嵌入
        u_attr = self._u_attr(u_ids)                             # [B, N, d]
        i_attr = self._i_attr(i_ids.reshape(-1)).view(
            batch_size, cand_num, n, d)                          # [B, C, N, d]
        hist_attr = self._i_attr(history.reshape(-1)).view(
            batch_size, -1, n, d)                                # [B, L, N, d]

        # 1. 多样性感知卷积：按属性维度向量化聚合历史邻域
        for _ in range(self.num_layers):
            sim = torch.einsum("bnd,blnd->bnl", u_attr, hist_attr) / math.sqrt(d)
            sim = sim.masked_fill(valid.unsqueeze(1) == 0, -1e9)
            alpha = torch.softmax(sim, dim=-1)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            msg = torch.einsum("bnl,blnd->bnd", alpha, hist_attr)
            o_proto = self.o_attr.weight.view(n, n, d)[:, 0, :]    # [N, d]
            o_score = torch.softmax(
                torch.einsum("bnd,nd->bn", u_attr, o_proto), dim=-1)
            o_rep = torch.einsum("bn,nd->bnd", o_score, o_proto)
            u_attr = u_attr + self.dropout(msg + o_rep)

        # 2. 改进二：属性视图注意力融合（替代简单均值）
        # 用户侧注意力权重 [B, N]
        a_u = torch.softmax(self.attr_attn_u(u_attr).squeeze(-1), dim=-1)
        u_fine = torch.einsum("bn,bnd->bd", a_u, u_attr)        # [B, d]
        # 物品侧：[B, C, N, d] -> 注意力权重 [B, C, N]
        a_i = torch.softmax(self.attr_attn_i(i_attr).squeeze(-1), dim=-1)
        i_fine = torch.einsum("bcn,bcnd->bcd", a_i, i_attr)     # [B, C, d]

        # 交互驱动融合
        ui_sim = torch.softmax(
            (u_fine.unsqueeze(1) * i_fine).sum(-1) / math.sqrt(d), dim=1)
        u_neighbor_i = (ui_sim.unsqueeze(-1) * self.W_ui(i_fine)).sum(1)
        u_fused = self.fuse_out(u_base + u_fine + self.W_uu(u_fine) + u_neighbor_i)
        i_neighbor_u = self.W_iu(u_fused).unsqueeze(1)
        i_fused = i_base + i_fine + self.W_ii(i_fine) + i_neighbor_u

        # 3. 改进一：因果自注意力序列编码（替代 GRU）
        hist_base = self.i_base(history)
        hist_seq = hist_base + hist_attr.mean(dim=2)
        # 位置编码：位置序号从最近一次交互向前计数
        len_range = torch.arange(seq_len, device=self.device)
        position = (lengths[:, None] - len_range[None, :]) * valid.long()
        hist_seq = hist_seq + self.p_embeddings(position)
        # 因果掩码
        causality = np.tril(np.ones((1, 1, seq_len, seq_len), dtype=int))
        attn_mask = torch.from_numpy(causality).to(self.device)
        for block in self.transformer:
            hist_seq = block(hist_seq, attn_mask)
        hist_seq = hist_seq * valid[:, :, None].float()
        # 取每个序列最后一个有效位置作为短期偏好表示
        seq_u = hist_seq[torch.arange(batch_size), lengths - 1, :]

        u_repr = self.fuse_out(u_fused + seq_u)
        prediction = (u_repr.unsqueeze(1) * i_fused).sum(-1)
        return {'prediction': prediction.view(batch_size, cand_num)}
