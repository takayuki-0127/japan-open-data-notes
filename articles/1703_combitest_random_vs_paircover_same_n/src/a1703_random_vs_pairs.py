"""1703 同じ件数をでたらめに選んだテストと、組をそろえたテストの比べ（組み合わせテスト）"""
import itertools, json, time
from math import lgamma, exp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1703
REPS = 1000
N_LIST = [10, 20, 40, 80]
SRC = "出典：架空のプログラムの設定10項目（作成者が置いた企画76の共通の場 種1701、場面の乱数 種1703）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
c.write_field_data(f)
base, singles, pairs, triples = f["base"], f["singles"], f["pairs"], f["triples"]
NB = len(base)
ALL = c.n_all(); NP = c.n_tuples(t=2); NT = c.n_tuples(t=3)
K = len(c.LEVELS)
PAIRS = list(itertools.combinations(range(K), 2))


def pair_cov(tests):
    n = 0
    for i, j in PAIRS:
        n += np.unique(tests[:, i] * 3 + tests[:, j]).size
    return n


def summarize(tests):
    return {"pairs_cov": pair_cov(tests), "triples_cov": c.covered_tuples(tests, t=3),
            "singles": sum(c.found(tests, x) for x in singles), "pairs": sum(c.found(tests, x) for x in pairs),
            "triples": sum(c.found(tests, x) for x in triples)}


def p_miss(fault, n):
    """でたらめに n 件（重ならない）を選んで、その値（組）を含む組み合わせが1件も入らない見込み（式どおり）"""
    fault = (fault,) if isinstance(fault[0], (int, np.integer)) else fault
    m = ALL // int(np.prod([c.LEVELS[i] for i, _ in fault]))
    return exp(lgamma(ALL - m + 1) - lgamma(ALL - m - n + 1) - lgamma(ALL + 1) + lgamma(ALL - n + 1))


def formula(n):
    e_pairs = sum(1 - p_miss(((i, a), (j, b)), n) for i, j in PAIRS for a in range(c.LEVELS[i]) for b in range(c.LEVELS[j]))
    return {"pairs_cov_pct": round(100 * e_pairs / NP, 4),
            "singles": round(sum(1 - p_miss(x, n) for x in singles), 4),
            "pairs": round(sum(1 - p_miss(x, n) for x in pairs), 4),
            "triples": round(sum(1 - p_miss(x, n) for x in triples), 4),
            "miss_one_value_of_3": round(p_miss((0, 0), n), 6), "miss_one_3x3_pair": round(p_miss(((0, 0), (1, 0)), n), 4),
            "miss_one_3x3x3_triple": round(p_miss(((0, 0), (1, 0), (2, 0)), n), 4)}


base_s = summarize(base)
base_s["pairs_cov_pct"] = round(100 * base_s["pairs_cov"] / NP, 2)
base_s["triples_cov_pct"] = round(100 * base_s["triples_cov"] / NT, 2)

# ---- でたらめに選ぶテスト：N ごとに1,000回（条件ごとに場面の種1703で生成器を作り直す） ----
by_n = []
trials20 = None
for N in N_LIST:
    rng = np.random.default_rng(SCENE_SEED)
    rows = []
    for r in range(REPS):
        t = c.decode(rng.choice(ALL, N, replace=False))
        rows.append(summarize(t))
    df = pd.DataFrame(rows)
    if N == NB:
        trials20 = df.copy()
    fm = formula(N)
    by_n.append({"N": N, "reps": REPS,
                 "pairs_cov_pct_mean": round(100 * df.pairs_cov.mean() / NP, 2),
                 "pairs_cov_pct_min": round(100 * df.pairs_cov.min() / NP, 2),
                 "pairs_cov_pct_max": round(100 * df.pairs_cov.max() / NP, 2),
                 "share_all_pairs_pct": round(100 * float((df.pairs_cov == NP).mean()), 1),
                 "triples_cov_pct_mean": round(100 * df.triples_cov.mean() / NT, 2),
                 "singles_mean": round(df.singles.mean(), 3), "share_singles_all_pct": round(100 * float((df.singles == 10).mean()), 1),
                 "share_singles_missed_ge1_pct": round(100 * float((df.singles < 10).mean()), 1),
                 "pairs_mean": round(df.pairs.mean(), 3), "share_pairs_all_pct": round(100 * float((df.pairs == 20).mean()), 1),
                 "triples_mean": round(df.triples.mean(), 3), "share_triples_ge4_pct": round(100 * float((df.triples >= 4).mean()), 1),
                 "share_triples_all_pct": round(100 * float((df.triples == 5).mean()), 1),
                 "formula_pairs_cov_pct": fm["pairs_cov_pct"], "formula_singles": fm["singles"],
                 "formula_pairs": fm["pairs"], "formula_triples": fm["triples"]})
byn = pd.DataFrame(by_n)
byn.to_csv(c.RES / "random_by_n.csv", index=False)
trials20.insert(0, "rep", np.arange(1, REPS + 1))
trials20.to_csv(c.DATA / "random20_trials.csv", index=False)
r20 = byn[byn.N == NB].iloc[0].to_dict()
d20 = {"pairs_found_dist": {int(k): int((trials20.pairs == k).sum()) for k in range(trials20.pairs.min(), 21)},
       "triples_found_dist": {int(k): int((trials20.triples == k).sum()) for k in range(6)},
       "singles_found_dist": {int(k): int((trials20.singles == k).sum()) for k in range(trials20.singles.min(), 11)},
       "pairs_missed_mean": round(20 - trials20.pairs.mean(), 3),
       "share_random_triples_gt_base_pct": round(100 * float((trials20.triples > base_s["triples"]).mean()), 1),
       "share_random_triples_eq_base_pct": round(100 * float((trials20.triples == base_s["triples"]).mean()), 1),
       "share_random_triples_lt_base_pct": round(100 * float((trials20.triples < base_s["triples"]).mean()), 1),
       "share_random_triples_cov_ge_base_pct": round(100 * float((trials20.triples_cov >= base_s["triples_cov"]).mean()), 1),
       "random_triples_cov_min": int(trials20.triples_cov.min()), "random_triples_cov_max": int(trials20.triples_cov.max())}

# ---- 確かめ：組をそろえたテストを作り直す（場面の種1703で作り直した生成器、100回） ----
rng = np.random.default_rng(SCENE_SEED)
rb = []
for r in range(100):
    t = c.build_cover(rng)
    s_ = summarize(t); s_["tests"] = len(t); rb.append(s_)
rb = pd.DataFrame(rb)
rb.insert(0, "rebuild", np.arange(1, 101))
rb.to_csv(c.RES / "paircover_rebuild_100.csv", index=False)
rebuild = {"reps": 100, "tests_mean": float(rb.tests.mean()), "tests_min": int(rb.tests.min()), "tests_max": int(rb.tests.max()),
           "singles_mean": float(rb.singles.mean()), "pairs_mean": float(rb.pairs.mean()),
           "triples_mean": float(rb.triples.mean()), "triples_min": int(rb.triples.min()), "triples_max": int(rb.triples.max()),
           "triples_cov_pct_mean": round(100 * float(rb.triples_cov.mean()) / NT, 2),
           "tests20": {"reps": int((rb.tests == NB).sum()), "triples_mean": round(float(rb[rb.tests == NB].triples.mean()), 4),
                       "triples_cov_pct_mean": round(100 * float(rb[rb.tests == NB].triples_cov.mean()) / NT, 2)}}

# ---- 確かめ：でたらめに選び続けて、2つずつの組を全部含むまでの件数（1,000回、場面の種1703で作り直す） ----
rng = np.random.default_rng(SCENE_SEED)
need = []
for r in range(REPS):
    order = c.decode(rng.permutation(ALL)[:600])
    last = 0
    for i, j in PAIRS:
        code = order[:, i] * 3 + order[:, j]
        u, first = np.unique(code, return_index=True)
        assert u.size == c.LEVELS[i] * c.LEVELS[j]
        last = max(last, int(first.max()))
    need.append(last + 1)
need = np.array(need)
pd.DataFrame({"rep": np.arange(1, REPS + 1), "tests_needed": need}).to_csv(c.RES / "random_need_all_pairs.csv", index=False)
need_s = {"reps": REPS, "mean": float(need.mean()), "median": float(np.quantile(need, 0.5)),
          "q10": float(np.quantile(need, 0.1)), "q90": float(np.quantile(need, 0.9)),
          "min": int(need.min()), "max": int(need.max()), "mean_over_base": round(float(need.mean()) / NB, 4)}

main = {"field_check": fc, "field_expected_match": True, "base": base_s, "random_N20": r20, "random_N20_detail": d20,
        "formula_N20": formula(NB), "paircover_rebuild": rebuild, "random_by_n": by_n, "random_need_all_pairs": need_s}
(c.RES / "a1703_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ---- 図1：20件で含む2つずつの組の割合 ----
fig, ax = plt.subplots(figsize=(8, 4))
pct = 100 * trials20.pairs_cov / NP
bins = np.arange(np.floor(pct.min()) - 0.5, 101.5, 1)
ax.hist(pct, bins=bins, color=c.LIGHT, edgecolor=c.BLUE, label=f"でたらめに選んだ{NB}件（1,000回）")
ax.axvline(100, color=c.ORANGE, lw=2, label=f"組をそろえた{NB}件（場の基本のテスト）")
ax.set_xlabel("含む2つずつの組の割合（%、352組のうち）"); ax.set_ylabel("回数（1,000回のうち）")
ax.legend(fontsize=9, frameon=False, loc="upper left")
ax.set_title(f"同じ{NB}件：でたらめは平均{r20['pairs_cov_pct_mean']:.2f}%（{r20['pairs_cov_pct_min']:.2f}〜{r20['pairs_cov_pct_max']:.2f}%）、そろえると100%")
c.save(fig, "a1703_pair_cov.png", SRC)

# ---- 図2：見つかる不具合（種類ごとの割合） ----
fig, ax = plt.subplots(figsize=(8.5, 4.4))
kinds = [("1つの値（10件）", 10, "singles"), ("2項目の組（20件）", 20, "pairs"), ("3項目の組（5件）", 5, "triples")]
x = np.arange(3); w = 0.27
series = [(f"でたらめに選んだ{NB}件（1,000回の平均）", [r20[f"{k}_mean"] for _, _, k in kinds], c.LIGHT, c.BLUE, "{:.3f}件"),
          ("組をそろえて作り直した100回の平均（17〜21件）", [rebuild[f"{k}_mean"] for _, _, k in kinds], c.GREEN, c.GREEN, "{:.2f}件"),
          (f"組をそろえた{NB}件（場の基本のテスト）", [base_s[k] for _, _, k in kinds], c.ORANGE, c.ORANGE, "{:.0f}件")]
for sidx, (lab_, vals, col, ec, fmt) in enumerate(series):
    xs = x + (sidx - 1) * w
    pv = [100 * v / tot for v, (_, tot, _) in zip(vals, kinds)]
    ax.bar(xs, pv, w, color=col, edgecolor=ec, label=lab_)
    for xi, p_, v in zip(xs, pv, vals):
        ax.text(xi, p_ + 1.5, fmt.format(v), ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([k[0] for k in kinds]); ax.set_ylim(0, 135); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("見つかった割合（%）")
ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)
ax.set_title(f"同じ{NB}件で：1つの値はどれも10件、2項目の組でそろえた側が{20 - r20['pairs_mean']:.3f}件多い", fontsize=11.5)
c.save(fig, "a1703_found.png", SRC)

# ---- 図3：件数を変えたとき ----
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
ax = axs[0]
ax.plot(byn.N, byn.pairs_cov_pct_mean, marker="o", color=c.BLUE, label="2つずつの組を含む割合")
ax.plot(byn.N, 100 * byn.pairs_mean / 20, marker="s", color=c.GREEN, label="2項目の不具合を見つけた割合")
ax.plot(byn.N, 100 * byn.triples_mean / 5, marker="^", color=c.GRAY, label="3項目の不具合を見つけた割合")
ax.scatter([NB], [100], color=c.ORANGE, zorder=5, label=f"組をそろえた{NB}件（2つずつ）")
ax.set_ylim(0, 105); ax.set_xticks(N_LIST); ax.set_xlabel("でたらめに選んだ件数 N（件）"); ax.set_ylabel("割合（%、1,000回の平均）")
ax.legend(fontsize=8, frameon=False, loc="lower right"); ax.set_title("でたらめに選ぶ件数を変えると", fontsize=11.5)
ax = axs[1]
bins = np.arange(0, need.max() + 10, 10)
ax.hist(need, bins=bins, color=c.LIGHT, edgecolor=c.BLUE)
ax.axvline(NB, color=c.ORANGE, lw=2); ax.text(NB - 1.5, ax.get_ylim()[1] * 0.92, f"そろえた{NB}件", color=c.ORANGE, fontsize=9, ha="right")
ax.set_xlabel("でたらめに選び続けて352組を全部含むまでの件数（件）"); ax.set_ylabel("回数（1,000回のうち）")
ax.set_title(f"全部含むまで：中央値{need_s['median']:.0f}件（10〜90%点 {need_s['q10']:.0f}〜{need_s['q90']:.0f}件）", fontsize=11.5)
c.save(fig, "a1703_by_n.png", SRC)

print(json.dumps(main, ensure_ascii=False, default=float)[:4000])
print("sec", round(time.time() - t0, 1))
