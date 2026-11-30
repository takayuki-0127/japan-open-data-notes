"""1733 1日の衝突の平均の件数で「1日◯件」と見込むと、多い日はどれだけ外れ、何日に1日はその倍を超えるのか（企画78の共通の場）"""
import json, time
from math import exp, lgamma, log
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, qpoint, rank_probs, N_DAYS)

SEED = 1733
N_SETS = 200
WEEK = 5                      # 平日5日を1週とする
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1733）"
t0 = time.time()

fd = make_field()
chk, cf0, sm0 = field_check(fd)
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))


def indep_pmf(m, kmax):
    """件数が1件ずつたがいに無関係に、でたらめに起きるとしたときの式（平均 m、分散も m）で、k 件の日の割合"""
    return np.array([exp(-m + k * log(m) - lgamma(k + 1)) for k in range(kmax + 1)])


def day_stats(per_day, unit_days=1):
    """per_day：1日ごとの件数。unit_days 日ずつまとめた区切りで数える"""
    x = np.asarray(per_day)
    if unit_days > 1:
        n = x.size // unit_days
        x = x[: n * unit_days].reshape(n, unit_days).sum(1)
    m = x.mean()
    over2 = x > 2 * m
    pmf = indep_pmf(m, int(4 * m) + 40)
    return {"periods": int(x.size), "mean": float(m), "var": float(x.var()), "var_over_mean": float(x.var() / m),
            "sd": float(x.std()), "min": int(x.min()), "q10": int(qpoint(x, 0.1)), "q50": int(qpoint(x, 0.5)),
            "q90": int(qpoint(x, 0.9)), "q95": int(qpoint(x, 0.95)), "max": int(x.max()),
            "q90_minus_mean": float(qpoint(x, 0.9) - m), "q90_over_mean": float(qpoint(x, 0.9) / m),
            "max_over_mean": float(x.max() / m),
            "zero_periods": int((x == 0).sum()), "zero_pct": float(100 * (x == 0).mean()),
            "double_threshold": float(2 * m),
            "over_double_periods": int(over2.sum()), "over_double_pct": float(100 * over2.mean()),
            "one_in_n_periods": float(x.size / over2.sum()) if over2.sum() else None,
            "over_1_5x_pct": float(100 * (x > 1.5 * m).mean()),
            "indep_over_double_pct": float(100 * pmf[np.arange(pmf.size) > 2 * m].sum()),
            "indep_q90": int(np.searchsorted(pmf.cumsum(), 0.9 - 1e-12))}


# ---- 場の250日（60秒） ----
per_day = sm0["per_day"]
ed = fd["edits"]
edits_day = np.bincount(ed["day"], minlength=N_DAYS)
daily = day_stats(per_day)
weekly = day_stats(per_day, WEEK)
vals, cnts = np.unique(per_day, return_counts=True)
kmax = int(per_day.max())
pmf = indep_pmf(daily["mean"], kmax)
hist = pd.DataFrame({"conflicts_in_day": np.arange(kmax + 1),
                     "days": np.bincount(per_day, minlength=kmax + 1),
                     "days_indep_formula": pmf * N_DAYS})
corr_edits = float(np.corrcoef(edits_day, per_day)[0, 1])
# 多い日と少ない日の編集の数（その日の全体の編集の数が効いているか）
hi = per_day > 2 * daily["mean"]
edits_on = {"over_double_days_mean_edits": float(edits_day[hi].mean()), "other_days_mean_edits": float(edits_day[~hi].mean())}
# いちばん多い日の中身と、よく書き換えられる行に入った衝突の割合（行の順位は場の並べかえから）
rank_of_row = np.empty(fd["n_rows"], np.int64); rank_of_row[fd["perm"]] = np.arange(1, fd["n_rows"] + 1)
nodes = cf0["nodes"]
c_day = ed["day"][nodes]; c_rank = rank_of_row[ed["row"][nodes] - 1]
# まとまりごとに1つ（まとまりの中の最初の編集）の行の順位で数える
_, first = np.unique(cf0["roots"], return_index=True)
cl_day, cl_rank = c_day[first], c_rank[first]
dmax = int(np.argmax(per_day))
hot = {"max_day": dmax + 1, "max_day_conflicts": int(per_day[dmax]),
       "max_day_in_rank1_row": int(((cl_day == dmax) & (cl_rank == 1)).sum()),
       "max_day_in_top20_rows": int(((cl_day == dmax) & (cl_rank <= 20)).sum()),
       "all_in_rank1_row_pct": float(100 * (cl_rank == 1).mean()),
       "all_in_top20_rows_pct": float(100 * (cl_rank <= 20).mean()),
       "formula_rank1_row_pct": float(100 * rank_probs()[0] ** 2 / (rank_probs() ** 2).sum()),
       "formula_top20_rows_pct": float(100 * (rank_probs()[:20] ** 2).sum() / (rank_probs() ** 2).sum()),
       "rank1_row_edit_share_pct": float(100 * rank_probs()[0])}

# 前半125日の平均で見込んで、後半125日に当てはめる（見込みを先に立てる場合の確かめ）
h1, h2 = per_day[:125], per_day[125:]
half = {"first_half_mean": float(h1.mean()), "second_half_mean": float(h2.mean()),
        "second_half_over_double_of_first_pct": float(100 * (h2 > 2 * h1.mean()).mean()),
        "second_half_over_double_of_first_days": int((h2 > 2 * h1.mean()).sum())}

# ---- 確かめ1：送る間隔 10・300秒（編集は場のまま。送る時刻のずれは φ×間隔÷60） ----
irows = []
for iv in [10, 60, 300]:
    s = summarize(fd, conflicts(fd, interval=iv))
    irows.append({"interval_sec": iv, **{f"day_{k}": v for k, v in day_stats(s["per_day"]).items()},
                  **{f"week_{k}": v for k, v in day_stats(s["per_day"], WEEK).items()}})
by_interval = pd.DataFrame(irows)

# ---- 確かめ2：同じ作り方の250日を200組（種1733の生成器1つから続けて引く） ----
rng = np.random.default_rng(SEED)
srows = []
for s_ in range(N_SETS):
    f2 = make_edits(rng)
    pdd = summarize(f2, conflicts(f2))["per_day"]
    st = day_stats(pdd)
    srows.append({"set": s_ + 1, "mean": st["mean"], "var_over_mean": st["var_over_mean"], "q90": st["q90"],
                  "max": st["max"], "over_double_days": st["over_double_periods"], "over_double_pct": st["over_double_pct"],
                  "over_field_double_days": int((pdd > 2 * daily["mean"]).sum()),
                  "zero_days": st["zero_periods"]})
sets = pd.DataFrame(srows)


def qs(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
            "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}


sets_sum = {c: qs(sets[c]) for c in sets.columns if c != "set"}
# 倍を超える最初の件数（平均の倍が6件より少ない組は6件から、6件以上の組は7件から数える）
sets["first_count_over_double"] = np.floor(2 * sets["mean"]).astype(int) + 1
sets_sum["by_first_count_over_double"] = {
    str(k): {"sets": int(g.shape[0]), "over_double_pct_mean": float(g.over_double_pct.mean()),
             "over_double_pct_min": float(g.over_double_pct.min()), "over_double_pct_max": float(g.over_double_pct.max())}
    for k, g in sets.groupby("first_count_over_double")}
sets_sum["pooled_over_double_pct"] = float(100 * sets.over_double_days.sum() / (N_SETS * N_DAYS))
sets_sum["pooled_one_in_n_days"] = float(N_SETS * N_DAYS / sets.over_double_days.sum())

# ---- 保存 ----
hist.to_csv(RES / "daily_histogram.csv", index=False)
pd.DataFrame({"day": np.arange(1, N_DAYS + 1), "edits": edits_day, "conflicts": per_day}).to_csv(
    RES / "per_day.csv", index=False)
by_interval.to_csv(RES / "by_interval.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
d0 = ed["day"] == 0
pd.DataFrame({"time_ms_from_9": ed["tms"][d0], "terminal": [f"P{k + 1:02d}" for k in ed["term"][d0]],
              "row": ed["row"][d0], "col": ed["col"][d0] + 1}).to_csv(DATA / "field_day1_edits.csv", index=False)

out = {"field_check": chk, "daily": daily, "weekly_5days": weekly, "corr_edits_conflicts_by_day": corr_edits,
       "edits_on_heavy_days": edits_on, "hot_rows": hot, "half_split": half, "by_interval": irows, "sets200": sets_sum}

# ---- 図1：1日の衝突の件数ごとの日数（場の250日）と、無関係に起きるとした式 ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xs = np.arange(kmax + 1)
col = [ORANGE if k > 2 * daily["mean"] else BLUE for k in xs]
ax.bar(xs, hist.days, color=col, width=0.75)
ax.plot(xs, hist.days_indep_formula, "o--", color=GRAY, ms=4, label="1件ずつ無関係に起きるとした式（平均を同じにした）")
ax.axvline(daily["mean"], color=INK, lw=1)
ax.axvline(2 * daily["mean"], color=ORANGE, lw=1, ls=":")
ax.text(daily["mean"] + 0.15, hist.days.max() * 1.02, f"平均 {daily['mean']:.3f}件", fontsize=9)
ax.text(2 * daily["mean"] + 0.15, hist.days.max() * 0.8, f"平均の倍 {2 * daily['mean']:.3f}件\nを超えた日 {daily['over_double_periods']}日",
        fontsize=9, color=ORANGE)
ax.set_xticks(xs); ax.set_ylim(0, hist.days.max() * 1.15)
ax.set_xlabel("1日の衝突の件数"); ax.set_ylabel("日数（250日）")
ax.set_title("平均3件ほどの日々でも、倍を超える日が混ざった")
ax.legend(fontsize=8.5, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.62))
save(fig, "a1733_daily_histogram.png", SRC)

# ---- 図2：250日の並び ----
fig, ax = plt.subplots(figsize=(8, 3.8))
d = np.arange(1, N_DAYS + 1)
ax.bar(d, per_day, color=[ORANGE if v > 2 * daily["mean"] else LIGHT for v in per_day], width=1.0)
ax.axhline(daily["mean"], color=INK, lw=1, label=f"平均 {daily['mean']:.3f}件")
ax.axhline(2 * daily["mean"], color=ORANGE, lw=1, ls=":", label=f"平均の倍 {2 * daily['mean']:.3f}件")
ax.set_xlim(0, N_DAYS + 1); ax.set_ylim(0, per_day.max() + 1.5)
ax.set_xlabel("日（1〜250日目）"); ax.set_ylabel("1日の衝突の件数")
ax.set_title("倍を超えた日は、250日の中に散らばっていた")
ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=2)
save(fig, "a1733_daily_series.png", SRC)

# ---- 図3：平均の倍を超えた区切りの割合（送る間隔・1日と5日） ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
labels, v, cc = [], [], []
for _, r in by_interval.iterrows():
    labels.append(f"{int(r.interval_sec)}秒\n1日ごと\n（平均{r.day_mean:.3f}件）"); v.append(r.day_over_double_pct); cc.append(BLUE)
for _, r in by_interval.iterrows():
    labels.append(f"{int(r.interval_sec)}秒\n5日ごと\n（平均{r.week_mean:.2f}件）"); v.append(r.week_over_double_pct); cc.append(GREEN)
x = np.arange(len(v))
ax.bar(x, v, color=cc, width=0.6)
for i, y in enumerate(v):
    ax.text(i, y + 0.15, f"{y:.2f}%", ha="center", fontsize=9)
ax.set_xticks(x, labels, fontsize=8.5)
ax.set_ylim(0, max(v) * 1.2 + 0.5)
ax.set_ylabel("平均の倍を超えた区切りの割合")
ax.set_title("平均の件数が多いほど、また長く区切るほど、倍を超えにくかった")
save(fig, "a1733_over_double_by_interval.png", SRC)

json.dump(out, open(RES / "a1733_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["daily", "weekly_5days", "corr_edits_conflicts_by_day", "edits_on_heavy_days", "hot_rows",
                                      "half_split", "sets200"]}, ensure_ascii=False, indent=1, default=float))
print(by_interval[["interval_sec", "day_mean", "day_var_over_mean", "day_q90", "day_max", "day_zero_pct",
                   "day_over_double_periods", "day_over_double_pct", "day_one_in_n_periods", "day_indep_over_double_pct",
                   "week_mean", "week_over_double_periods", "week_over_double_pct"]].to_string())
print(hist.to_string())
print("run_sec", round(time.time() - t0, 1))
