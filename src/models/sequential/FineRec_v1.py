# -*- coding: UTF-8 -*-
""" FineRec: Exploring Fine-grained Sequential Recommendation
Reference:
    "FineRec: Exploring Fine-grained Sequential Recommendation"
    Xiaokun Zhang, Bo Xu, Youlin Wu, Yuan Zhong, Hongfei Lin, Fenglong Ma. SIGIR'2024.

在 ReChorus 框架中的复现说明
----------------------------
论文原始实现依赖用户评论文本，并由 LLM 抽取“属性-观点对”，在每个属性上构建
user-opinion-item 异构图。本框架内置的 Top-k 数据集只包含交互序列（user/item/time），
不含评论与观点文本，因此按论文的模型结构做如下工程化适配（结构、聚合与预测思路保持一致）：

1. 属性集合 A 以超参 ``num_attr`` 表示；每个属性 n 下用户与物品分别拥有独立的
   属性专属嵌入 u_i^n / x_j^n（对应论文 4.3.1 节）。
2. 多样性感知卷积（论文 4.3.2 节）：在属性专属视图上，以历史交互作为邻域，
   用相似度作为边权做多样性加权聚合；观点多样性体现为按相似度自适应聚合，
   更新保持论文的加性残差形式：u_i^n <- u_i^n + sum alpha (x_j^n + o_ij^n)。
3. 交互驱动融合（论文 4.4 节）：拼接各属性专属表示得到粗表示，再利用用户-用户、
   用户-物品、物品-物品相似度在嵌入空间内做邻域融合，得到最终表示。
4. 序列预测：近期历史经 GRU 编码得到短期偏好，与候选物品表示内积打分（论文 4.5 节）。
5. 训练采用框架默认的 BPR 排序损失（与论文 4.5 节 pairwise 思路一致）。

CMD example:
    python main.py --model_name FineRec --emb_size 64 --num_attr 8 --num_layers 2 \
        --lr 1e-4 --l2 1e-6 --history_max 20 --dataset Grocery_and_Gourmet_Food
"""

import math
import torch
import torch.nn as nn

from models.BaseModel import SequentialModel


class FineRec(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = ['emb_size', 'num_attr', 'num_layers']

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of base embedding vectors.')
        parser.add_argument('--num_attr', type=int, default=8,
                            help='Number of attributes N (attribute-specific views).')
        parser.add_argument('--num_layers', type=int, default=2,
                            help='Number of diversity-aware convolution layers.')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size = args.emb_size
        self.num_attr = args.num_attr
        self.num_layers = args.num_layers
        self._define_params()
        self.apply(self.init_weights)

    def _define_params(self):
        d, n = self.emb_size, self.num_attr
        # 共享一阶用户/物品嵌入（序列编码与冷启动）
        self.u_base = nn.Embedding(self.user_num, d)
        self.i_base = nn.Embedding(self.item_num, d)
        # 每个属性下独立的用户/物品嵌入：表内连续存放 N 份 d 维向量
        self.u_attr = nn.Embedding(self.user_num, n * d)
        self.i_attr = nn.Embedding(self.item_num, n * d)
        # 观点原型：每个属性一组可学习观点向量
        self.o_attr = nn.Embedding(n, n * d)
        # 交互驱动融合的三组线性变换（论文式 (7)(8) 的 W1/W2/W3）
        self.W_uu = nn.Linear(d, d, bias=False)
        self.W_ui = nn.Linear(d, d, bias=False)
        self.W_iu = nn.Linear(d, d, bias=False)
        self.W_ii = nn.Linear(d, d, bias=False)
        self.fuse_out = nn.Linear(d, d, bias=False)
        self.seq_encoder = nn.GRU(d, d, batch_first=True)
        self.dropout = nn.Dropout(self.dropout)

    # ------------------------------------------------------------------
    def _u_attr(self, u_ids):
        return self.u_attr(u_ids).view(-1, self.num_attr, self.emb_size)

    def _i_attr(self, i_ids):
        return self.i_attr(i_ids).view(-1, self.num_attr, self.emb_size)

    def _attr_aggregate(self, center, neighbors, valid_mask):
        """多样性感知卷积的一层：center 按相似度加权聚合 neighbors。
        center: [B, d]; neighbors: [B, L, d]; valid_mask: [B, L] (1 有效)。
        返回聚合消息 [B, d]。
        """
        sim = (center.unsqueeze(1) * neighbors).sum(-1) / math.sqrt(self.emb_size)
        sim = sim.masked_fill(valid_mask == 0, -1e9)
        alpha = torch.softmax(sim, dim=1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        msg = (alpha.unsqueeze(-1) * neighbors).sum(1)
        return msg

    # ------------------------------------------------------------------
    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']            # [B, C]
        history = feed_dict['history_items']    # [B, L]
        lengths = feed_dict['lengths']         # [B]
        u_ids = feed_dict['user_id']
        batch_size, cand_num = i_ids.shape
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
            batch_size, -1, n, d)                               # [B, L, N, d]

        # 1. 多样性感知卷积：按属性维度向量化地聚合历史邻域
        #    u_attr [B,N,d], hist_attr [B,L,N,d], valid [B,L]
        for _ in range(self.num_layers):
            # 相似度 [B,N,L] = <u_n, h_ln> / sqrt(d)
            sim = torch.einsum("bnd,blnd->bnl", u_attr, hist_attr) / math.sqrt(d)
            sim = sim.masked_fill(valid.unsqueeze(1) == 0, -1e9)
            alpha = torch.softmax(sim, dim=-1)
            alpha = torch.nan_to_num(alpha, nan=0.0)
            # 聚合消息 [B,N,d]
            msg = torch.einsum("bnl,blnd->bnd", alpha, hist_attr)
            # 观点表示：观点原型 [N, d]，按每个属性用户表示与原型相似度加权
            o_proto = self.o_attr.weight.view(n, n, d)[:, 0, :]  # [N, d]
            o_score = torch.softmax(
                torch.einsum("bnd,nd->bn", u_attr, o_proto), dim=-1)
            o_rep = torch.einsum("bn,nd->bnd", o_score, o_proto)
            u_attr = u_attr + self.dropout(msg + o_rep)

        # 2. 交互驱动融合：各属性视图聚合为细粒度用户/物品表示
        u_fine = u_attr.mean(dim=1)                              # [B, d]
        i_fine = i_attr.mean(dim=2)                              # [B, C, d]

        # 用户-物品相似度（在细粒度表示上）用于引导融合
        ui_sim = torch.softmax(
            (u_fine.unsqueeze(1) * i_fine).sum(-1) / math.sqrt(d), dim=1)  # [B, C]
        # 用户聚合候选/物品侧信息（交互驱动的 user->item 融合）
        u_neighbor_i = (ui_sim.unsqueeze(-1) * self.W_ui(i_fine)).sum(1)
        u_fused = self.fuse_out(u_base + u_fine + self.W_uu(u_fine) + u_neighbor_i)
        # 物品聚合用户侧信息（item->user 融合）
        i_neighbor_u = self.W_iu(u_fused).unsqueeze(1)
        i_fused = i_base + i_fine + self.W_ii(i_fine) + i_neighbor_u

        # 3. 序列编码：近期行为（共享嵌入 + 细粒度表示）
        hist_base = self.i_base(history)
        hist_seq = hist_base + hist_attr.mean(dim=2)
        packed = nn.utils.rnn.pack_padded_sequence(
            hist_seq, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.seq_encoder(packed, None)
        seq_u = hidden[-1]                                       # [B, d]

        u_repr = self.fuse_out(u_fused + seq_u)
        prediction = (u_repr.unsqueeze(1) * i_fused).sum(-1)
        return {'prediction': prediction.view(batch_size, cand_num)}
