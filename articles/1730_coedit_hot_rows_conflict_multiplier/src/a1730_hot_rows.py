"""1730 よく書き換えられる行に偏ると、衝突はどの行も同じ割合のときの何倍になるのか（同時編集）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1730
EXPONENTS = [0.0, 0.5, 1.0, 1.2]
SETS = 30
SRC = "出典：架空の共有の表と端末20台（作成者が置いた企画78の共通の場 種1725、場面の乱数 種1730）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
c.write_field_data(f)


def measure(fl, interval=c.INTERVAL):
    e = fl["edits"]; term = e.term.values
    ph = fl["phi"] * interval / 60
    a, b, arr = c.conflict_pairs(e, ph, interval)
    comp = c.components(a, b, term)
    per_day = np.bincount(e.day.values[comp["first"].values], minlength=c.DAYS + 1)[1:]
    top20 = set(fl["perm"][:20] + 1)
    return {"edits": int(len(e)), "conflicts": int(len(comp)), "conflicts_per_day": round(len(comp) / c.DAYS, 4),
            "pairs_per_day": round(len(a) / c.DAYS, 4), "lost_per_day": round(len(c.lost_edits(a, b, arr, term)) / c.DAYS, 4),
            "conflicts_3plus_terms": int((comp.n_term >= 3).sum()), "conflicts_max_day": int(per_day.max()),
            "conflicts_zero_days": int((per_day == 0).sum()),
            "conflicts_on_top20_rows": int(np.isin(e.row.values[comp["first"].values], list(top20)).sum())}


# 主な結果：指数ごとに、場面の種1730で生成器を作り直して作る（並べかえ→ずれ φ→時計のずれ→編集。指数だけ変える）
main, fields = [], {}
for a in EXPONENTS:
    fl = c.make_field(seed=SCENE_SEED, a=a); fields[a] = fl
    p = c.rank_share(a=a)
    m = measure(fl)
    m.update({"exponent": a, "sum_sq_share": round(float((p ** 2).sum()), 6), "top20_share_pct": round(100 * float(p[:20].sum()), 4),
              "top1_share_pct": round(100 * float(p[0]), 4)})
    main.append(m)
mt = pd.DataFrame(main)
base = mt.iloc[0]
mt["conflicts_x_uniform"] = (mt.conflicts_per_day / base.conflicts_per_day).round(4)
mt["pairs_x_uniform"] = (mt.pairs_per_day / base.pairs_per_day).round(4)
mt["sum_sq_x_uniform"] = (mt.sum_sq_share / base.sum_sq_share).round(4)
mt["pairs_per_conflict"] = (mt.pairs_per_day / mt.conflicts_per_day).round(4)
cols = ["exponent", "top1_share_pct", "top20_share_pct", "sum_sq_share", "sum_sq_x_uniform", "conflicts", "conflicts_per_day",
        "conflicts_x_uniform", "pairs_per_day", "pairs_x_uniform", "pairs_per_conflict", "lost_per_day", "conflicts_3plus_terms",
        "conflicts_max_day", "conflicts_zero_days", "conflicts_on_top20_rows", "edits"]
mt[cols].to_csv(c.RES / "by_exponent.csv", index=False)

# 確かめ1：送る間隔 10・300秒（送る時刻のずれは φ×間隔÷60。編集は主な結果のまま）
iv_rows = []
for iv in [10.0, 60.0, 300.0]:
    for a in EXPONENTS:
        m = measure(fields[a], iv)
        iv_rows.append({"interval_sec": iv, "exponent": a, "conflicts_per_day": m["conflicts_per_day"], "pairs_per_day": m["pairs_per_day"]})
iv = pd.DataFrame(iv_rows)
iv["conflicts_x_uniform"] = (iv.conflicts_per_day / iv.groupby("interval_sec").conflicts_per_day.transform("first")).round(4)
iv["pairs_x_uniform"] = (iv.pairs_per_day / iv.groupby("interval_sec").pairs_per_day.transform("first")).round(4)
iv.to_csv(c.RES / "by_interval.csv", index=False)

# 確かめ2：作り直し30組（場面の種1730から分けた30の種。4つの指数で同じ30の種を使う）
children = np.random.SeedSequence(SCENE_SEED).spawn(SETS)
rs = []
for s, ch in enumerate(children):
    for a in EXPONENTS:
        m = measure(c.make_field(seed=ch, a=a))
        rs.append({"set": s + 1, "exponent": a, "conflicts_per_day": m["conflicts_per_day"], "pairs_per_day": m["pairs_per_day"],
                   "conflicts_3plus_terms": m["conflicts_3plus_terms"]})
rs = pd.DataFrame(rs); rs.to_csv(c.RES / "sets_30.csv", index=False)
agg = rs.groupby("exponent").agg(conf_mean=("conflicts_per_day", "mean"), pairs_mean=("pairs_per_day", "mean")).reset_index()
agg["conflicts_x_uniform"] = (agg.conf_mean / agg.conf_mean.iloc[0]).round(4)
agg["pairs_x_uniform"] = (agg.pairs_mean / agg.pairs_mean.iloc[0]).round(4)
agg["conf_mean"] = agg.conf_mean.round(4); agg["pairs_mean"] = agg.pairs_mean.round(4)
spread = {}
for a in EXPONENTS:
    x = rs[rs.exponent == a].conflicts_per_day.values
    spread[str(a)] = {"p10": float(c.quantile_step(x, 0.1)), "p50": float(c.quantile_step(x, 0.5)), "p90": float(c.quantile_step(x, 0.9)),
                      "min": float(x.min()), "max": float(x.max())}
pv = rs.pivot(index="set", columns="exponent", values="conflicts_per_day")
ratio10 = (pv[1.0] / pv[0.0]).replace(np.inf, np.nan)
rr = ratio10.dropna().round(4).values
spread["ratio_1.0_over_0_per_set"] = {"p10": float(c.quantile_step(rr, 0.1)), "p50": float(c.quantile_step(rr, 0.5)),
                                      "p90": float(c.quantile_step(rr, 0.9)), "min": float(rr.min()), "max": float(rr.max()), "sets_with_zero_uniform": int(ratio10.isna().sum())}
agg.to_csv(c.RES / "sets_30_mean.csv", index=False)

res = {"field_check": fc, "field_check_matches": True, "by_exponent": mt[cols + ["pairs_x_uniform"]].to_dict("records"),
       "by_interval": iv.to_dict("records"), "sets_30_mean": agg.to_dict("records"), "sets_30_spread": spread,
       "field_a1_conflicts_per_day": fc["conflicts_per_day"]}

# ---- 図 ----
labs = [f"指数{a:g}" for a in EXPONENTS]
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.bar(labs, mt.conflicts_per_day, color=[c.GRAY, c.LIGHT, c.BLUE, c.ORANGE])
for i, (v, r) in enumerate(zip(mt.conflicts_per_day, mt.conflicts_x_uniform)):
    ax.text(i, v + 0.15, f"1日{v:.3f}件\n（{r:.2f}倍）", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, mt.conflicts_per_day.max() * 1.3); ax.set_ylabel("衝突の件数（1日平均、250日）")
ax.set_title("行の偏りの指数ごとの衝突（かっこは指数0のときの何倍か）")
c.save(fig, "a1730_by_exponent.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(EXPONENTS)); w = 0.26
ax.bar(x - w, mt.sum_sq_x_uniform, w, color=c.GRAY, label="割合の2乗の和（式）")
ax.bar(x, agg.pairs_x_uniform, w, color=c.LIGHT, label="衝突の組の数（30組の平均）")
ax.bar(x + w, agg.conflicts_x_uniform, w, color=c.ORANGE, label="衝突の件数（30組の平均）")
for i in range(len(EXPONENTS)):
    for dx, v in [(-w, mt.sum_sq_x_uniform[i]), (0, agg.pairs_x_uniform[i]), (w, agg.conflicts_x_uniform[i])]:
        ax.text(i + dx, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(x, labs); ax.set_ylabel("指数0のときの何倍か"); ax.set_ylim(0, mt.sum_sq_x_uniform.max() * 1.15)
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("偏りの倍率：式の割合の2乗の和、衝突の組の数、つながりで1件の件数")
c.save(fig, "a1730_ratio.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
for a, col in zip(EXPONENTS, [c.GRAY, c.LIGHT, c.BLUE, c.ORANGE]):
    p = c.rank_share(a=a)
    ax.plot(np.arange(1, 201), 100 * np.cumsum(p)[:200], color=col, lw=2, label=f"指数{a:g}（上位20行で{100 * p[:20].sum():.2f}%）")
ax.set_xlabel("よく書き換えられる順位（上位200行まで）"); ax.set_ylabel("上位の行に集まる編集の割合（%、式）")
ax.set_ylim(0, 100); ax.set_xlim(0, 200); ax.legend(frameon=False, fontsize=9)
ax.set_title("置いた行の偏り：上位の行に集まる編集の割合")
c.save(fig, "a1730_share.png", SRC, y=-0.07)

run_sec = round(time.time() - t0, 1)  # 所要時間は results に入れない（流し直しで一致させるため）
(c.RES / "a1730_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
print(mt[cols].to_string()); print(iv.to_string()); print(agg.to_string()); print(json.dumps(spread, indent=1)); print(run_sec)
