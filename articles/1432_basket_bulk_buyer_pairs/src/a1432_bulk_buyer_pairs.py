"""1432 何十品もまとめて買う客が少しまざると、組の上位はどれだけ入れかわるか（架空のかご、seed 1432）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN

T0 = time.time()
SEED = 1432
SRC = "出典：架空のスーパーの買い物のかご（作成者が置いた売れやすさ・結びつき・まとめ買いの客からの乱数、seed 1432）"
N_ITEM = 200
N_PAIR = 12        # 本当に結びついた組
N_ORD = 30000      # ふつうの客のかご
MIN_CO = 10        # 一緒に買われた件数の足切り（固定）
TOP = 20
N_FAV = 30         # まとめ買いの客がよく買う品の数
FAV_P = 0.3        # よく買う品を1回に買う割合
CUT = 15           # 「品数の多いかごを除く」ときの品数


def draw_matrix(N, p, rng):
    X = np.zeros((N, p.size), bool)
    for i, pi in enumerate(p):
        if pi <= 0:
            continue
        m = int(N * pi * 1.3 + 6 * np.sqrt(N * pi) + 20)
        idx = np.cumsum(rng.geometric(pi, m)) - 1
        while idx[-1] < N:
            idx = np.concatenate([idx, idx[-1] + np.cumsum(rng.geometric(pi, m))])
        X[idx[idx < N], i] = True
    return X


def make_store(rng):
    p = np.exp(rng.uniform(np.log(0.002), np.log(0.06), N_ITEM))
    perm = rng.permutation(N_ITEM)
    src, tgt = perm[:N_PAIR], perm[N_PAIR:2 * N_PAIR]
    fav = rng.choice(N_ITEM, N_FAV, replace=False)       # 店で使う分としてよく買う品（でたらめに選ぶ）
    return dict(p=p, src=src, tgt=tgt, fav=fav)


def ordinary(st, N, L, rng):
    p = st["p"]
    X = draw_matrix(N, p, rng)
    for a, b in zip(st["src"], st["tgt"]):
        rows = np.where(X[:, a])[0]
        r = np.clip(p[b] * (L - 1) / (1 - p[b]), 0, 1)
        X[rows[rng.random(rows.size) < r], b] = True
    return X[X.any(1)]


def bulk(st, nb, size, mode, rng):
    """まとめ買いのかご。mode='pop'：売れやすさどおりに size 品前後。mode='fav'：よく買う30品を7割ずつ＋残りを売れやすさどおり。"""
    p = st["p"]
    if nb == 0:
        return np.zeros((0, N_ITEM), bool)
    if mode == "pop":
        q = np.minimum(p / p.sum() * size, 0.95)
        X = draw_matrix(nb, q, rng)
    else:
        q = np.minimum(p / p.sum() * max(size - FAV_P * N_FAV, 0), 0.95)
        q[st["fav"]] = FAV_P
        X = draw_matrix(nb, q, rng)
    return X


def comat(X):
    Xf = X.astype(np.float32)
    return (Xf.T @ Xf).astype(np.int64)


def pair_stats(co, N):
    n = np.diag(co).astype(float)
    iu, ju = np.triu_indices(N_ITEM, 1)
    c = co[iu, ju]
    boost = c * N / np.maximum(n[iu] * n[ju], 1)
    return c, boost


def top(c, boost):
    ok = np.where(c >= MIN_CO)[0]
    return ok[np.lexsort((-c[ok], -boost[ok]))][:TOP]


IU, JU = np.triu_indices(N_ITEM, 1)
POS = np.full((N_ITEM, N_ITEM), -1); POS[IU, JU] = np.arange(IU.size)


def one(st, Xo, Xb):
    true_idx = np.array([POS[min(a, b), max(a, b)] for a, b in zip(st["src"], st["tgt"])])
    co0, cob = comat(Xo), comat(Xb)
    bo, bb = Xo.sum(1) >= CUT, Xb.sum(1) >= CUT
    c0, l0 = pair_stats(co0, Xo.shape[0])
    c1, l1 = pair_stats(co0 + cob, Xo.shape[0] + Xb.shape[0])
    cb = cob[IU, JU]
    c2, l2 = pair_stats(co0 - comat(Xo[bo]) + cob - comat(Xb[bb]), Xo.shape[0] + Xb.shape[0] - bo.sum() - bb.sum())
    t0, t1, t2 = top(c0, l0), top(c1, l1), top(c2, l2)
    s0 = set(t0)
    fromb = (cb[t1] / np.maximum(c1[t1], 1)) >= 0.5
    return dict(true0=int(np.isin(t0, true_idx).sum()), true1=int(np.isin(t1, true_idx).sum()),
                true2=int(np.isin(t2, true_idx).sum()),
                replaced=int(TOP - len(s0 & set(t1))), replaced_cut=int(TOP - len(s0 & set(t2))),
                bulk_major=int(fromb.sum()),
                boost_true0=float(np.median(l0[true_idx])), boost_true1=float(np.median(l1[true_idx])),
                ord_removed=int((Xo.sum(1) >= CUT).sum()), bulk_kept=int((Xb.sum(1) < CUT).sum()),
                bulk_items_mean=float(Xb.sum(1).mean()) if Xb.shape[0] else 0.0,
                ord_items_mean=float(Xo.sum(1).mean()), ord_items_max=int(Xo.sum(1).max())), (t0, t1, t2, c0, l0, c1, l1, cb, true_idx)


def run(share, size, mode, L, reps, rng):
    out = []
    for _ in range(reps):
        st = make_store(rng)
        Xo = ordinary(st, N_ORD, L, rng)
        nb = int(round(Xo.shape[0] * share / (1 - share)))
        Xb = bulk(st, nb, size, mode, rng)
        out.append(one(st, Xo, Xb)[0])
    return pd.DataFrame(out).mean()


rng = np.random.default_rng(SEED)
L, SIZE, MODE = 3.0, 40, "fav"
SHARES = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
sweep = []
for s in SHARES:
    m = run(s, SIZE, MODE, L, 30, rng)
    sweep.append(dict(bulk_share_pct=s * 100, **m.to_dict()))
sweep = pd.DataFrame(sweep).round(3)
sweep.to_csv(RES / "share_sweep.csv", index=False)

# 1回分のデータ（まとめ買いのかご 1%）
rng1 = np.random.default_rng(SEED + 1)
st1 = make_store(rng1)
Xo1 = ordinary(st1, N_ORD, L, rng1)
nb1 = int(round(Xo1.shape[0] * 0.01 / 0.99))
Xb1 = bulk(st1, nb1, SIZE, MODE, rng1)
o1, (t0, t1, t2, c0, l0, c1, l1, cb, true_idx) = one(st1, Xo1, Xb1)
nm = np.array([f"商品{i + 1:03d}" for i in range(N_ITEM)])
favset = set(st1["fav"].tolist())
rows = []
for lab, tt, cc, ll in [("まとめ買いのかごなし", t0, c0, l0), ("まとめ買いのかご1%をまぜる", t1, c1, l1)]:
    for r, t in enumerate(tt):
        rows.append(dict(counting=lab, rank=r + 1, item_a=nm[IU[t]], item_b=nm[JU[t]], together=int(cc[t]),
                         together_from_bulk=int(cb[t]) if lab != "まとめ買いのかごなし" else 0,
                         boost=round(float(ll[t]), 3), true_pair=bool(t in set(true_idx)),
                         both_bulk_favorites=bool(IU[t] in favset and JU[t] in favset)))
pd.DataFrame(rows).to_csv(DATA / "one_run_top20.csv", index=False)
pd.DataFrame(dict(item=nm, base_prob=np.round(st1["p"], 5), bulk_favorite=[i in favset for i in range(N_ITEM)])).to_csv(
    DATA / "one_run_items.csv", index=False)

# 確かめ：まざる割合×まとめ買いの品数×買い方（24通り）
grid = []
for mode in ["fav", "pop"]:
    for size in [20, 40, 80]:
        for s in [0.001, 0.002, 0.005, 0.01]:
            m = run(s, size, mode, L, 6, rng)
            grid.append(dict(mode={"fav": "よく買う30品に寄る", "pop": "売れやすさどおり"}[mode], bulk_size=size,
                             bulk_share_pct=s * 100, **m[["true0", "true1", "true2", "replaced", "replaced_cut",
                                                          "bulk_major", "bulk_items_mean", "bulk_kept"]].to_dict()))
grid = pd.DataFrame(grid).round(3)
grid.to_csv(RES / "grid.csv", index=False)

r2 = lambda x: round(float(x), 2)
row = lambda s: sweep[sweep.bulk_share_pct == s * 100].iloc[0]
b1 = row(0.01)
gf, gp = grid[grid["mode"] == "よく買う30品に寄る"], grid[grid["mode"] == "売れやすさどおり"]
res = dict(
    setting=dict(items=N_ITEM, true_pairs=N_PAIR, ordinary_baskets=N_ORD, boost_set=L, bulk_size=SIZE,
                 bulk_favorites=N_FAV, bulk_favorite_prob=FAV_P, min_together=MIN_CO, top=TOP, cut_items=CUT, reps=30),
    ordinary_items_mean=r2(sweep.ord_items_mean.mean()), ordinary_items_max_mean=r2(sweep.ord_items_max.mean()),
    bulk_items_mean_at_1pct=r2(b1.bulk_items_mean),
    no_bulk=dict(true_in_top20=r2(row(0.0).true1)),
    at_1pct=dict(true_in_top20=r2(b1.true1), replaced=r2(b1.replaced), bulk_major=r2(b1.bulk_major),
                 cut_true_in_top20=r2(b1.true2), cut_replaced=r2(b1.replaced_cut),
                 boost_true_median_no_bulk=r2(b1.boost_true0), boost_true_median_mixed=r2(b1.boost_true1),
                 ordinary_baskets_removed_by_cut=r2(b1.ord_removed)),
    sweep={f"{s * 100:g}%": dict(true_in_top20=r2(row(s).true1), replaced=r2(row(s).replaced),
                                 bulk_major=r2(row(s).bulk_major), cut_true=r2(row(s).true2),
                                 cut_replaced=r2(row(s).replaced_cut)) for s in SHARES},
    grid=dict(fav_replaced_range=[r2(gf.replaced.min()), r2(gf.replaced.max())],
              pop_replaced_range=[r2(gp.replaced.min()), r2(gp.replaced.max())],
              fav_true_range=[r2(gf.true1.min()), r2(gf.true1.max())],
              pop_true_range=[r2(gp.true1.min()), r2(gp.true1.max())],
              no_bulk_true_range=[r2(grid.true0.min()), r2(grid.true0.max())],
              cut_replaced_range_size40_80=[r2(grid[grid.bulk_size >= 40].replaced_cut.min()), r2(grid[grid.bulk_size >= 40].replaced_cut.max())],
              cut_replaced_range_size20=[r2(grid[grid.bulk_size == 20].replaced_cut.min()), r2(grid[grid.bulk_size == 20].replaced_cut.max())],
              bulk_kept_size20_mean=r2(grid[grid.bulk_size == 20].bulk_kept.mean())),
    one_run=dict(replaced=o1["replaced"], true0=o1["true0"], true1=o1["true1"], bulk_major=o1["bulk_major"],
                 bulk_baskets=int(nb1), ordinary_baskets=int(Xo1.shape[0])),
)
with open(RES / "a1432_main.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)

# 図1：まざる割合と上位20組
fig, ax = plt.subplots(figsize=(7.4, 4.3))
xs = np.arange(len(SHARES))
ax.plot(xs, sweep.replaced, "o-", color=ORANGE, label="まとめ買いのかごなしの上位20組から入れかわった組")
ax.plot(xs, sweep.true1, "o-", color=BLUE, label="上位20組に入った本当の組（12組のうち）")
ax.plot(xs, sweep.true2, "o--", color=GREEN, label="品数15以上のかごを除いて数えたときの本当の組")
for x, y in zip(xs, sweep.replaced):
    ax.text(x - 0.12, y + 0.6, f"{y:.2f}", ha="right", va="bottom", fontsize=8, color=ORANGE)
for x, y in zip(xs, sweep.true1):
    if y > 1:
        ax.text(x - 0.12, y - 0.4, f"{y:.2f}", ha="right", va="top", fontsize=8, color=BLUE)
    else:
        ax.text(x + 0.12, y + 0.5, f"{y:.2f}", ha="left", va="bottom", fontsize=8, color=BLUE)
ax.set_xticks(xs, [f"{s * 100:g}%" for s in SHARES])
ax.set_xlabel("かご全体に占めるまとめ買いのかごの割合")
ax.set_ylabel("組の数（30回の平均）")
ax.set_ylim(0, 22)
ax.set_title("まとめ買いのかごが0.2%まざると、上位20組のほぼすべてが入れかわる")
ax.legend(frameon=False, fontsize=8.5, loc="center right")
save(fig, "a1432_share_sweep.png", SRC + "\nふつうの客のかご30,000、まとめ買いのかごは約40品（よく買う30品を3割ずつ）、一緒に10件以上の組")

# 図2：1%のときの上位20組の中身
fig, ax = plt.subplots(figsize=(7.0, 4.0))
labs = ["まとめ買いの\nかごなし", "まとめ買いの\nかご1%をまぜる", "まぜたうえで品数15以上の\nかごを除いて数える"]
tr = [b1.true0, b1.true1, b1.true2]
bm = [0, b1.bulk_major, np.nan]
ax.bar(np.arange(3) - 0.2, tr, 0.4, color=BLUE, label="本当の組")
ax.bar(np.arange(2) + 0.2, bm[:2], 0.4, color=ORANGE, label="一緒の件数の半分以上がまとめ買いのかごの組")
for i, v in enumerate(tr):
    ax.text(i - 0.2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
for i, v in enumerate(bm[:2]):
    ax.text(i + 0.2, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(np.arange(3), labs)
ax.set_ylim(0, 22)
ax.set_ylabel("上位20組のうちの数（30回の平均）")
ax.set_title("まとめ買いのかご1%で、上位20組の中身")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1432_top20_at_1pct.png", SRC + "\n3本とも、まとめ買いのかご1%の30回と同じ店で数えた値。除いて数えたときは、まとめ買いのかごの組はほぼ残らないので棒を描いていない")

# 図3：確かめ
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
for ax, (mlab, g) in zip(axs, [("よく買う30品に寄る", gf), ("売れやすさどおり", gp)]):
    for size, col in zip([20, 40, 80], [GRAY, BLUE, ORANGE]):
        gg = g[g.bulk_size == size]
        ax.plot(np.arange(4), gg.replaced, "o-", color=col, label=f"まとめ買い1回 約{size}品")
    ax.set_xticks(np.arange(4), ["0.1%", "0.2%", "0.5%", "1%"])
    ax.set_title(f"まとめ買いの客の買い方：{mlab}", fontsize=11)
    ax.set_xlabel("まとめ買いのかごの割合")
    ax.set_ylim(0, 21)
axs[0].set_ylabel("上位20組で入れかわった組（6回の平均）")
axs[1].legend(frameon=False, fontsize=9)
save(fig, "a1432_grid.png", SRC + "\n確かめの24通り（買い方2×品数3×割合4）")
print(json.dumps(res, ensure_ascii=False, indent=1))
print("sec", round(time.time() - T0, 1))
