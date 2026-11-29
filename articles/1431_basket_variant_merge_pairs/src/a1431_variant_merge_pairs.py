"""1431 色・大きさ違いを1つの商品にまとめるか分けるかで、組の順位はどう入れかわるか（架空のかご、seed 1431）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN

T0 = time.time()
SEED = 1431
SRC = "出典：架空のスーパーの買い物のかご（作成者が置いた売れやすさと結びつきからの乱数、seed 1431）"
N_SINGLE = 160      # 色・大きさ違いのない商品
N_PARENT = 8        # 色・大きさ違いのある商品
N_PAIR = 8          # 結びつきの種類ごとの組の数
MIN_CO = 10         # 一緒に買われた件数の足切り（固定）
TOP = 20


def make_store(k, rng):
    """商品と本当の組を置く。"""
    p_single = np.exp(rng.uniform(np.log(0.002), np.log(0.06), N_SINGLE))
    p_parent = np.exp(rng.uniform(np.log(0.01), np.log(0.06), N_PARENT))
    shares = rng.dirichlet(np.full(k, 1.5), N_PARENT)          # 色ごとの売れる割合
    p_var = (p_parent[:, None] * shares).ravel()                 # 色ごとの売れやすさ
    parent_of = np.concatenate([np.full(N_SINGLE, -1), np.repeat(np.arange(N_PARENT), k)])
    p = np.concatenate([p_single, p_var])
    perm = rng.permutation(N_SINGLE)
    tgt_P, tgt_V = perm[:N_PAIR], perm[N_PAIR:2 * N_PAIR]
    src_S, tgt_S = perm[2 * N_PAIR:3 * N_PAIR], perm[3 * N_PAIR:4 * N_PAIR]
    var_V = N_SINGLE + np.arange(N_PARENT) * k + rng.integers(0, k, N_PARENT)  # 1つの色だけが結びつく
    return dict(p=p, k=k, parent_of=parent_of, shares=shares, tgt_P=tgt_P, tgt_V=tgt_V,
                src_S=src_S, tgt_S=tgt_S, var_V=var_V)


def r_for(pB, L):
    return np.clip(pB * (L - 1) / (1 - pB), 0, 1)


def draw_matrix(N, p, rng):
    """かご N 個 × 商品。商品ごとに、入るかごの間隔を幾何分布で引いて置く（1つずつ確率 p で入るのと同じ）。"""
    X = np.zeros((N, p.size), bool)
    for i, pi in enumerate(p):
        m = int(N * pi * 1.3 + 6 * np.sqrt(N * pi) + 20)
        idx = np.cumsum(rng.geometric(pi, m)) - 1
        while idx[-1] < N:
            idx = np.concatenate([idx, idx[-1] + np.cumsum(rng.geometric(pi, m))])
        X[idx[idx < N], i] = True
    return X


def add_pair(X, src_mask, b, r, rng):
    rows = np.where(src_mask)[0]
    X[rows[rng.random(rows.size) < r], b] = True


def make_baskets(st, N, L, rng):
    p, k = st["p"], st["k"]
    X = draw_matrix(N, p, rng)
    var_cols = N_SINGLE + np.arange(N_PARENT * k).reshape(N_PARENT, k)
    par = X[:, var_cols].any(2)                                  # どれかの色が入ったかご
    for j in range(N_PAIR):
        add_pair(X, par[:, j], st["tgt_P"][j], r_for(p[st["tgt_P"][j]], L), rng)
        add_pair(X, X[:, st["var_V"][j]].copy(), st["tgt_V"][j], r_for(p[st["tgt_V"][j]], L), rng)
        add_pair(X, X[:, st["src_S"][j]].copy(), st["tgt_S"][j], r_for(p[st["tgt_S"][j]], L), rng)
    X = X[X.any(1)]
    return X


def pair_table(X, valid):
    Xf = X.astype(np.float32)
    co = (Xf.T @ Xf).astype(np.int64)
    n = np.diag(co).astype(float)
    N = X.shape[0]
    iu, ju = np.where(np.triu(valid, 1))
    c = co[iu, ju]
    boost = c * N / np.maximum(n[iu] * n[ju], 1)
    return iu, ju, c, boost


def top_by_boost(c, boost, top=TOP):
    ok = np.where(c >= MIN_CO)[0]
    order = ok[np.lexsort((-c[ok], -boost[ok]))]
    return order[:top]


def analyse(st, X):
    k = st["k"]
    nI = st["p"].size
    parent_of = st["parent_of"]
    # 分ける：色ごとに1つの商品。同じ商品の色どうしの組は数えない
    valid_s = ~((parent_of[:, None] == parent_of[None, :]) & (parent_of[:, None] >= 0))
    np.fill_diagonal(valid_s, False)
    iu, ju, c, boost = pair_table(X, valid_s)
    # まとめる：色違いを1つの商品にする
    var_cols = N_SINGLE + np.arange(N_PARENT * k).reshape(N_PARENT, k)
    Xm = np.concatenate([X[:, :N_SINGLE], X[:, var_cols].any(2)], 1)
    valid_m = ~np.eye(N_SINGLE + N_PARENT, dtype=bool)
    im, jm, cm, boostm = pair_table(Xm, valid_m)
    to_m = np.where(parent_of < 0, np.arange(nI), N_SINGLE + parent_of)   # 色→まとめた商品
    # 本当の組の名前（まとめた単位）と種類
    kind = {}
    for j in range(N_PAIR):
        kind[tuple(sorted((N_SINGLE + j, st["tgt_P"][j])))] = "P"
        kind[tuple(sorted((N_SINGLE + j, st["tgt_V"][j])))] = "V"
        kind[tuple(sorted((st["src_S"][j], st["tgt_S"][j])))] = "S"
    true_sku = {}
    for j in range(N_PAIR):
        for v in range(k):
            true_sku[tuple(sorted((N_SINGLE + j * k + v, st["tgt_P"][j])))] = "P"
        true_sku[tuple(sorted((st["var_V"][j], st["tgt_V"][j])))] = "V"
        true_sku[tuple(sorted((st["src_S"][j], st["tgt_S"][j])))] = "S"
    ts = top_by_boost(c, boost)
    tm = top_by_boost(cm, boostm)
    split_names = [tuple(sorted((to_m[iu[t]], to_m[ju[t]]))) for t in ts]
    split_kind = [true_sku.get((iu[t], ju[t]), "F") for t in ts]
    merged_names = [(im[t], jm[t]) for t in tm]
    merged_kind = [kind.get(nm, "F") for nm in merged_names]
    sset = set(split_names)
    in_both = sum(nm in sset for nm in merged_names)
    merged_only = [kd for nm, kd in zip(merged_names, merged_kind) if nm not in sset]
    sp_u = {}
    for nm, kd in zip(split_names, split_kind):
        sp_u.setdefault(nm, kd)
    split_only = [kd for nm, kd in sp_u.items() if nm not in set(merged_names)]
    # 本当の組ごとの値
    rec = []
    ps = np.full((nI, nI), -1); ps[iu, ju] = np.arange(iu.size)
    pm = np.full((N_SINGLE + N_PARENT,) * 2, -1); pm[im, jm] = np.arange(im.size)
    pos_s = lambda ab: ps[ab[0], ab[1]]
    pos_m = lambda ab: pm[ab[0], ab[1]]
    for j in range(N_PAIR):
        a, b = N_SINGLE + j, st["tgt_V"][j]
        tv = pos_s(sorted((st["var_V"][j], b)))
        tmm = pos_m(sorted((a, b)))
        share_in_parent = X[:, st["var_V"][j]].sum() / max(X[:, var_cols[j]].any(1).sum(), 1)
        rec.append(dict(kind="V", parent=j, share=share_in_parent, boost_split=boost[tv], boost_merged=boostm[tmm],
                        co_split=c[tv], co_merged=cm[tmm]))
        b = st["tgt_P"][j]
        tmm = pos_m(sorted((a, b)))
        cs = [c[pos_s(sorted((N_SINGLE + j * k + v, b)))] for v in range(k)]
        rec.append(dict(kind="P", parent=j, share=np.nan, boost_split=np.nan, boost_merged=boostm[tmm],
                        co_split=max(cs), co_merged=cm[tmm], co_split_below=float(np.mean(np.array(cs) < MIN_CO))))
    cnt = lambda lst, kd: sum(x == kd for x in lst)
    uniq = {}
    for nm, kd in zip(split_names, split_kind):
        uniq.setdefault(nm, kd)
    out = dict(split={kd: cnt(list(uniq.values()), kd) for kd in "PVSF"},
               split_slots={kd: cnt(split_kind, kd) for kd in "PVSF"}, merged={kd: cnt(merged_kind, kd) for kd in "PVSF"},
               in_both=in_both, merged_only={kd: cnt(merged_only, kd) for kd in "PVSF"},
               split_only={kd: cnt(split_only, kd) for kd in "PVSF"},
               split_unique=len(sset), basket_mean=float(X.sum(1).mean()), N=int(X.shape[0]))
    return out, rec, (iu, ju, c, boost, ts, split_kind, im, jm, cm, boostm, tm, merged_kind)


def run(k, L, N, reps, rng):
    outs, recs = [], []
    for r in range(reps):
        st = make_store(k, rng)
        X = make_baskets(st, N, L, rng)
        o, rc, _ = analyse(st, X)
        outs.append(o); recs += rc
    agg = lambda key: {kd: float(np.mean([o[key][kd] for o in outs])) for kd in "PVSF"}
    return dict(split=agg("split"), split_slots=agg("split_slots"), merged=agg("merged"), merged_only=agg("merged_only"),
                split_only=agg("split_only"),
                in_both=float(np.mean([o["in_both"] for o in outs])),
                split_unique=float(np.mean([o["split_unique"] for o in outs])),
                basket_mean=float(np.mean([o["basket_mean"] for o in outs]))), pd.DataFrame(recs)


rng = np.random.default_rng(SEED)
K, L, N, REPS = 4, 3.0, 30000, 120
main, rec = run(K, L, N, REPS, rng)
V = rec[rec.kind == "V"].copy()
V["ratio"] = (V.boost_merged - 1) / (V.boost_split - 1)
P = rec[rec.kind == "P"].copy()

# 1回分のデータ
rng1 = np.random.default_rng(SEED + 1)
st1 = make_store(K, rng1)
X1 = make_baskets(st1, N, L, rng1)
o1, rc1, (iu, ju, c, boost, ts, sk, im, jm, cm, boostm, tm, mk) = analyse(st1, X1)
names = np.array([f"商品{i + 1:03d}" for i in range(N_SINGLE)] +
                 [f"色違い{j + 1}-{v + 1}" for j in range(N_PARENT) for v in range(K)])
names_m = np.array([f"商品{i + 1:03d}" for i in range(N_SINGLE)] + [f"色違い{j + 1}（まとめ）" for j in range(N_PARENT)])
kname = {"P": "どの色でも結びつく", "V": "1つの色だけ結びつく", "S": "色違いのない商品どうし", "F": "本当の組ではない"}
d1 = pd.DataFrame(dict(rank=np.arange(1, TOP + 1), item_a=names[iu[ts]], item_b=names[ju[ts]], together=c[ts],
                       boost=np.round(boost[ts], 3), true_kind=[kname[x] for x in sk]))
d1.to_csv(DATA / "one_run_top20_split.csv", index=False)
d2 = pd.DataFrame(dict(rank=np.arange(1, TOP + 1), item_a=names_m[im[tm]], item_b=names_m[jm[tm]], together=cm[tm],
                       boost=np.round(boostm[tm], 3), true_kind=[kname[x] for x in mk]))
d2.to_csv(DATA / "one_run_top20_merged.csv", index=False)
pd.DataFrame(dict(item=names, parent=[("" if q < 0 else f"色違い{q + 1}") for q in st1["parent_of"]],
                  base_prob=np.round(st1["p"], 5))).to_csv(DATA / "one_run_items.csv", index=False)

# 確かめ：色の数×結びつきの強さ×かごの数
grid = []
for k in [2, 4, 8]:
    for Lg in [2.0, 3.0, 5.0]:
        for Ng in [10000, 30000, 90000]:
            g, rg = run(k, Lg, Ng, 6, rng)
            vg = rg[rg.kind == "V"]
            grid.append(dict(variants=k, boost_set=Lg, baskets=Ng,
                             split_P=g["split"]["P"], split_V=g["split"]["V"], split_S=g["split"]["S"],
                             merged_P=g["merged"]["P"], merged_V=g["merged"]["V"], merged_S=g["merged"]["S"],
                             in_both=g["in_both"], merged_only_P=g["merged_only"]["P"],
                             merged_only_false=g["merged_only"]["F"],
                             one_color_merged_over_split=float(((vg.boost_merged - 1) / (vg.boost_split - 1)).median())))
grid = pd.DataFrame(grid).round(3)
grid.to_csv(RES / "grid.csv", index=False)

r2 = lambda x: round(float(x), 2)
r3 = lambda x: round(float(x), 3)
res = dict(
    setting=dict(single_items=N_SINGLE, items_with_variants=N_PARENT, variants=K, boost_set=L, baskets=N, reps=REPS,
                 min_together=MIN_CO, top=TOP, pairs_per_kind=N_PAIR),
    basket_mean_items=r2(main["basket_mean"]),
    top20_split={kname[k]: r2(v) for k, v in main["split"].items()},
    top20_split_slots={kname[k]: r2(v) for k, v in main["split_slots"].items()},
    top20_merged={kname[k]: r2(v) for k, v in main["merged"].items()},
    split_top20_unique_names=r2(main["split_unique"]),
    merged_top20_also_in_split=r2(main["in_both"]),
    merged_only={kname[k]: r2(v) for k, v in main["merged_only"].items()},
    split_only={kname[k]: r2(v) for k, v in main["split_only"].items()},
    one_color=dict(boost_split_median=r3(V.boost_split.median()), boost_merged_median=r3(V.boost_merged.median()),
                   share_median=r3(V.share.median()),
                   ratio_median=r3(V.ratio.median()),
                   ratio_minus_share_median=r3((V.ratio - V.share).median()),
                   ratio_median_by_share={f"{lo}-{hi}": dict(n=int(((V.share >= lo) & (V.share < hi)).sum()),
                                                              ratio=r3(V[(V.share >= lo) & (V.share < hi)].ratio.median()))
                                          for lo, hi in [(0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1.01)]}),
    any_color=dict(split_below_min_share=r3(P.co_split_below.mean()),
                   merged_below_min_share=r3((P.co_merged < MIN_CO).mean()),
                   co_split_max_median=r2(P.co_split.median()), co_merged_median=r2(P.co_merged.median())),
    grid=dict(merged_P_minus_split_P_range=[r2((grid.merged_P - grid.split_P).min()), r2((grid.merged_P - grid.split_P).max())],
              split_V_minus_merged_V_range=[r2((grid.split_V - grid.merged_V).min()), r2((grid.split_V - grid.merged_V).max())],
              in_both_range=[r2(grid.in_both.min()), r2(grid.in_both.max())],
              one_color_ratio_by_variants={int(k): r3(grid[grid.variants == k].one_color_merged_over_split.median()) for k in [2, 4, 8]},
              merged_P_by_variants={int(k): r2(grid[grid.variants == k].merged_P.mean()) for k in [2, 4, 8]},
              split_P_by_variants={int(k): r2(grid[grid.variants == k].split_P.mean()) for k in [2, 4, 8]},
              merged_V_by_variants={int(k): r2(grid[grid.variants == k].merged_V.mean()) for k in [2, 4, 8]},
              split_V_by_variants={int(k): r2(grid[grid.variants == k].split_V.mean()) for k in [2, 4, 8]},
              cells_merged_P_ge_split_P=int((grid.merged_P >= grid.split_P).sum()),
              cells_split_V_ge_merged_V=int((grid.split_V >= grid.merged_V).sum())),
    one_run=dict(split_kinds=o1["split"], merged_kinds=o1["merged"], merged_top20_also_in_split=o1["in_both"]),
)
res["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1431_main.json", "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in res.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)

# 図1：上位20組の中身
fig, ax = plt.subplots(figsize=(7.6, 4.2))
cats = ["P", "V", "S", "F"]
labels = ["どの色でも\n結びつく組", "1つの色だけ\n結びつく組", "色違いのない\n商品どうしの組", "本当の組では\nない組"]
x = np.arange(4)
a = [main["split"][k] for k in cats]; b = [main["merged"][k] for k in cats]
ax.bar(x - 0.2, a, 0.4, color=BLUE, label="色ごとに分けて数える")
ax.bar(x + 0.2, b, 0.4, color=ORANGE, label="色違いをまとめて数える")
for i in range(4):
    ax.text(x[i] - 0.2, a[i] + 0.15, f"{a[i]:.2f}", ha="center", fontsize=9)
    ax.text(x[i] + 0.2, b[i] + 0.15, f"{b[i]:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, labels)
ax.set_ylim(0, max(a + b) * 1.2)
ax.set_ylabel("持ち上げの度合いの上位20組に入った数\n（120回の平均）")
ax.set_title("数え方で、上位20組に入る本当の組の種類が入れかわる")
ax.legend(frameon=False)
save(fig, "a1431_top20_kinds.png", SRC + "\n色違いのある商品8つ（各4色）、種類ごとに本当の組8組、かご30,000、一緒に10件以上の組。分けた数え方で同じ組の別の色が何組も入ったときは1組と数えた")

# 図2：1つの色だけ結びつく組の薄まり
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.scatter(V.share, V.ratio.clip(-0.2, 1.5), s=6, color=BLUE, alpha=0.35)
ax.plot([0, 1], [0, 1], color=ORANGE, lw=1.5, label="その色の割合と同じ（目安の線）")
ax.set_xlim(0, 1); ax.set_ylim(-0.2, 1.5)
ax.set_xlabel("色違いの商品を買ったかごのうち、結びつく色が入っていた割合")
ax.set_ylabel("（持ち上げ−1）の比：まとめる÷分ける")
ax.set_title("1つの色だけの結びつきは、まとめるとその色の割合ほどに薄まる")
ax.legend(frameon=False, loc="upper left")
save(fig, "a1431_one_color_dilution.png", SRC + "\n1つの色だけ結びつく組 960組（120回×8組）。縦軸は−0.2〜1.5で切った")

# 図3：色の数で変わる
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
ks = [2, 4, 8]
for ax, kd, ttl in [(axs[0], "P", "どの色でも結びつく組"), (axs[1], "V", "1つの色だけ結びつく組")]:
    s = [grid[grid.variants == k][f"split_{kd}"].mean() for k in ks]
    m = [grid[grid.variants == k][f"merged_{kd}"].mean() for k in ks]
    xx = np.arange(3)
    ax.bar(xx - 0.2, s, 0.4, color=BLUE, label="分ける")
    ax.bar(xx + 0.2, m, 0.4, color=ORANGE, label="まとめる")
    for i in range(3):
        ax.text(xx[i] - 0.2, s[i] + 0.1, f"{s[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(xx[i] + 0.2, m[i] + 0.1, f"{m[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx, [f"{k}色" for k in ks]); ax.set_title(ttl)
    ax.set_ylim(0, 8.5)
axs[0].set_ylabel("上位20組に入った数（9通りの平均）")
axs[1].legend(*axs[0].get_legend_handles_labels(), frameon=False)
fig.suptitle("色の数ごとの、上位20組に入った本当の組の数（種類ごとに8組）", y=1.02)
save(fig, "a1431_by_variants.png", SRC + "\n確かめの27通り（色の数×置いた持ち上げ2・3・5×かご1万・3万・9万）を色の数ごとに平均")
print(json.dumps(res, ensure_ascii=False, indent=1))
