# -*- coding: UTF-8 -*-
"""按 ReChorus notebook 的口径，把 MovieLens-1M 原始 ratings 转成 Top-k 推荐所需的 train/dev/test.csv。
口径：5-core 过滤、rating>=4 视为正交互、按时间 80%/90% 切分、对 dev/test 各采 99 个负样本。
"""
import os
import json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "ml-1m")
OUT = os.path.join(BASE, "ML_1MTOPK")
os.makedirs(OUT, exist_ok=True)

RANDOM_SEED = 0
NEG = 99

# 1. 读取原始评分
rows = []
with open(os.path.join(RAW, "ratings.dat"), encoding="latin-1") as f:
    for line in f:
        uid, iid, rating, ts = line.strip().split("::")
        rows.append([uid, iid, int(float(rating)), int(float(ts))])
df = pd.DataFrame(rows, columns=["original_user_id", "item_raw", "rating", "time"])
df = df[df.rating >= 4].copy()  # 仅保留正反馈

# 2. 迭代 5-core 过滤
def freq_count(d):
    u, i = {}, {}
    for u_, i_ in zip(d.original_user_id, d.item_raw):
        u[u_] = u.get(u_, 0) + 1
        i[i_] = i.get(i_, 0) + 1
    return u, i

while True:
    u_freq, i_freq = freq_count(df)
    keep_u = {k for k, v in u_freq.items() if v >= 5}
    keep_i = {k for k, v in i_freq.items() if v >= 5}
    new = df[df.original_user_id.isin(keep_u) & df.item_raw.isin(keep_i)]
    if len(new) == len(df):
        break
    df = new
print("After 5-core: users=%d items=%d interactions=%d" % (
    df.original_user_id.nunique(), df.item_raw.nunique(), len(df)))

# 3. 按时间切分（80% / 90%）
df = df.sort_values("time").reset_index(drop=True)
t_max = df.time.max()
t1 = df.time.quantile(0.8)
t2 = df.time.quantile(0.9)
train = df[df.time <= t1].copy()
val = df[(df.time > t1) & (df.time <= t2)].copy()
test = df[df.time > t2].copy()

train_u, train_i = set(train.original_user_id), set(train.item_raw)
val = val[val.original_user_id.isin(train_u) & val.item_raw.isin(train_i)]
test = test[test.original_user_id.isin(train_u) & test.item_raw.isin(train_i)]

# 4. 重排 id（从 1 开始）
u2id = {u: i for i, u in enumerate(sorted(df.original_user_id.unique()), 1)}
i2id = {i: j for j, i in enumerate(sorted(df.item_raw.unique()), 1)}
for d in (train, val, test):
    d["user_id"] = d.original_user_id.map(u2id)
    d["item_id"] = d.item_raw.map(i2id)

# 5. 负样本采样
def gen_neg(data, all_items, clicked, seed):
    rng = np.random.default_rng(seed)
    neg = rng.choice(all_items, (len(data), NEG))
    neg = neg.tolist()
    for k, uid in enumerate(data.user_id.values):
        clicked_set = clicked[uid]
        for j in range(NEG):
            while neg[k][j] in clicked_set or neg[k][j] in neg[k][:j]:
                neg[k][j] = rng.choice(all_items)
    return neg

all_df = pd.concat([train, val, test], axis=0)
clicked = {u: set(g.item_id) for u, g in all_df.groupby("user_id")}
all_items = np.array(all_df.item_id.unique())
val["neg_items"] = gen_neg(val, all_items, clicked, 1)
test["neg_items"] = gen_neg(test, all_items, clicked, 2)

cols = ["user_id", "item_id", "time"]
train[cols].to_csv(os.path.join(OUT, "train.csv"), sep="\t", index=False)
val[cols + ["neg_items"]].to_csv(os.path.join(OUT, "dev.csv"), sep="\t", index=False)
test[cols + ["neg_items"]].to_csv(os.path.join(OUT, "test.csv"), sep="\t", index=False)

json.dump(u2id, open(os.path.join(OUT, "user2newid.json"), "w"))
json.dump(i2id, open(os.path.join(OUT, "item2newid.json"), "w"))
print("Train: %d, Dev: %d, Test: %d" % (len(train), len(val), len(test)))
print("Saved to", OUT)
