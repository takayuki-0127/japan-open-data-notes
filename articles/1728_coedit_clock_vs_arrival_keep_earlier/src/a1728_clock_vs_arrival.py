"""1728 端末の時計で後の方を残すと、本当は先の編集が残る割合はどれだけか（同時編集）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1728
REDRAWS = 200
MULTS = [1, 5, 15]            # 時計のずれ：場の値×1（標準偏差2秒）・×5（10秒）・×15（30秒）
SRC = "出典：架空の共有の表と端末20台（作成者が置いた企画78の共通の場 種1725、場面の乱数 種1728）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
c.write_field_data(f)
e = f["edits"]; term = e.term.values; t = e.t.values; day = e.day.values
cell = c.cell_of(e)
key = day.astype(np.int64) * 10**8 + cell
pairs_all = c.same_cell_pairs(day, cell)
idx = np.arange(len(e))


def finals(sub, arr, clock_off):
    """セルごと（1日の中）に、本当の時刻でいちばん後の編集・着いた順で残る編集・時計で残る編集"""
    k = key[sub]
    o_true = np.lexsort((idx[sub], k))                       # 日の中の並び（時刻、同じなら端末の小さい順）
    o_arr = np.lexsort((term[sub], arr[sub], k))             # 着いた順（同じなら端末の大きい方が後）
    ct = t[sub] + clock_off[term[sub]]
    o_clk = np.lexsort((term[sub], arr[sub], ct, k))         # 時計の時刻（同じなら着いた順で後の方）
    last = np.r_[np.flatnonzero(np.diff(k[o_true])), len(sub) - 1]
    return k[o_true][last], sub[o_true][last], sub[o_arr][last], sub[o_clk][last]


def evaluate(phase, clock, mults=MULTS, with_nonconf=False):
    a, b, arr = c.conflict_pairs(e, phase, pairs=pairs_all)
    ck = np.unique(key[a])
    sub = idx[np.isin(key, ck)]
    out = {"conflicts": int(len(c.components(a, b, term))), "conflict_pairs": int(len(a)), "conflict_cells": int(len(ck))}
    for m in mults:
        kk, lt, fa, fcl = finals(sub, arr, clock * m)
        out[f"arr_wrong"] = int((fa != lt).sum())
        out[f"clk{m}_wrong"] = int((fcl != lt).sum())
    # 衝突の組ごと：先の編集 a が後の編集 b に勝つ（a が残る側）か
    out["pair_arr_earlier_wins"] = int(((arr[a] > arr[b]) | ((arr[a] == arr[b]) & (term[a] > term[b]))).sum())
    for m in mults:
        out[f"pair_clk{m}_earlier_wins"] = int((t[a] + clock[term[a]] * m > t[b] + clock[term[b]] * m).sum())
    if with_nonconf:
        aa, bb = pairs_all
        diff_term_keys = np.unique(key[aa[term[aa] != term[bb]]])
        nk = np.setdiff1d(diff_term_keys, ck)
        sub2 = idx[np.isin(key, nk)]
        out["nonconf_cells"] = int(len(nk))
        for m in mults:
            kk, lt, fa, fcl = finals(sub2, arr, clock * m)
            out["nonconf_arr_wrong"] = int((fa != lt).sum())
            out[f"nonconf_clk{m}_wrong"] = int((fcl != lt).sum())
    return out, (a, b, arr, ck)


pct = lambda x, n: round(100 * x / n, 4)
main, (a, b, arr, ck) = evaluate(f["phi"], f["clock"], with_nonconf=True)
n_cell = main["conflict_cells"]; n_pair = main["conflict_pairs"]
main_tbl = [{"rule": "サーバーに着いた順で後の方を残す", "clock_sd_sec": None, "cells": n_cell,
             "earlier_kept": main["arr_wrong"], "earlier_kept_pct": pct(main["arr_wrong"], n_cell),
             "pairs": n_pair, "pair_earlier_wins": main["pair_arr_earlier_wins"],
             "pair_earlier_wins_pct": pct(main["pair_arr_earlier_wins"], n_pair),
             "nonconf_cells": main["nonconf_cells"], "nonconf_earlier_kept": main["nonconf_arr_wrong"]}]
for m in MULTS:
    main_tbl.append({"rule": "端末の時計の時刻で後の方を残す", "clock_sd_sec": c.CLOCK_SD * m, "cells": n_cell,
                     "earlier_kept": main[f"clk{m}_wrong"], "earlier_kept_pct": pct(main[f"clk{m}_wrong"], n_cell),
                     "pairs": n_pair, "pair_earlier_wins": main[f"pair_clk{m}_earlier_wins"],
                     "pair_earlier_wins_pct": pct(main[f"pair_clk{m}_earlier_wins"], n_pair),
                     "nonconf_cells": main["nonconf_cells"], "nonconf_earlier_kept": main[f"nonconf_clk{m}_wrong"],
                     "nonconf_earlier_kept_pct": pct(main[f"nonconf_clk{m}_wrong"], main["nonconf_cells"])})
mt = pd.DataFrame(main_tbl); mt.to_csv(c.RES / "rules_main.csv", index=False)

# 衝突の組の、本当の時刻の差と時計のずれの差
gap = t[b] - t[a]
cdiff = f["clock"][term[a]] - f["clock"][term[b]]
pairs_df = pd.DataFrame({"day": day[a], "row": e.row.values[a], "col": e.col.values[a],
                         "term_a": [c.TERM_NAMES[k] for k in term[a]], "term_b": [c.TERM_NAMES[k] for k in term[b]],
                         "t_a": t[a], "t_b": t[b], "gap_sec": gap.round(3), "arr_a": arr[a].round(4), "arr_b": arr[b].round(4),
                         "clock_diff_a_minus_b": cdiff.round(4)})
pairs_df.to_csv(c.RES / "conflict_pairs.csv", index=False)
gap_q = {f"p{int(q * 100)}": float(c.quantile_step(gap.round(3), q)) for q in [0.1, 0.5, 0.9]}
gap_share = {f"le_{s}s_pct": pct(int((gap <= s).sum()), n_pair) for s in [2.828, 14.142, 42.426]}
# 時計のずれの差の標準偏差（式）＝ 2秒×√2 ＝ 2.828秒（10秒なら14.142、30秒なら42.426）

# 確かめ：送る時刻のずれ φ と時計のずれを、場面の乱数で200組引き直す（編集は場のまま）
rng = np.random.default_rng(SCENE_SEED)
rows = []
for r in range(REDRAWS):
    phase = rng.random(c.N_TERM) * 60
    clock = rng.normal(0, c.CLOCK_SD, c.N_TERM)
    o, _ = evaluate(phase, clock)
    rows.append({"set": r + 1, **o})
rd = pd.DataFrame(rows)
for col in ["arr_wrong"] + [f"clk{m}_wrong" for m in MULTS]:
    rd[col + "_pct"] = (100 * rd[col] / rd.conflict_cells).round(4)
rd.to_csv(c.RES / "redraw_200.csv", index=False)


def summ(x):
    x = np.asarray(x, float)
    return {"mean": round(float(x.mean()), 4), "p10": float(c.quantile_step(x, 0.1)), "p50": float(c.quantile_step(x, 0.5)),
            "p90": float(c.quantile_step(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


redraw = {"sets": REDRAWS, "conflict_cells": summ(rd.conflict_cells), "conflicts_per_day": summ(rd.conflicts / c.DAYS),
          "arr_pct": summ(rd.arr_wrong_pct)}
for m in MULTS:
    redraw[f"clk{m}_pct"] = summ(rd[f"clk{m}_wrong_pct"])
    redraw[f"sets_clk{m}_below_arr"] = int((rd[f"clk{m}_wrong_pct"] < rd.arr_wrong_pct).sum())
    redraw[f"sets_clk{m}_above_arr"] = int((rd[f"clk{m}_wrong_pct"] > rd.arr_wrong_pct).sum())

res = {"field_check": fc, "field_check_matches": True, "main": main, "rules": main_tbl,
       "conflict_pair_gap_sec": gap_q, "conflict_pair_gap_share": gap_share,
       "clock_diff_sd_formula_sec": {str(c.CLOCK_SD * m): round(c.CLOCK_SD * m * np.sqrt(2), 3) for m in MULTS},
       "redraw": redraw}

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.2, 4.0))
labs = ["着いた順", "時計（ずれ2秒）", "時計（ずれ10秒）", "時計（ずれ30秒）"]
vals = list(mt.earlier_kept_pct)
cols = [c.ORANGE, c.BLUE, c.LIGHT, c.GRAY]
ax.bar(labs, vals, color=cols)
for i, v in enumerate(vals):
    ax.text(i, v + 0.08, f"{v:.2f}%\n（{int(mt.earlier_kept[i])}か所）", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, max(vals) * 1.3); ax.set_ylabel("本当は先の編集が残った割合（%）")
ax.set_title(f"衝突のあるセル{n_cell}か所で、1日の終わりに本当は先の編集が残った割合")
c.save(fig, "a1728_rules.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.hist(np.minimum(gap, 120), bins=np.arange(0, 122, 2), color=c.BLUE)
ytop = ax.get_ylim()[1]
for s, lab, col, yy in [(2.828, "ずれ2秒の2台：2.828秒", c.ORANGE, 1.02), (14.142, "ずれ10秒の2台：14.142秒", c.GREEN, 0.95),
                        (42.426, "ずれ30秒の2台：42.426秒", c.INK, 0.88)]:
    ax.axvline(s, color=col, lw=1.2, ls="--"); ax.text(s + 1.0, ytop * yy, lab, color=col, fontsize=8.5,
                                                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
ax.set_ylim(0, ytop * 1.08)
ax.set_xlabel("衝突の組の2つの編集の、本当の時刻の差（秒。120秒以上は120に寄せた）"); ax.set_ylabel("組の数")
ax.set_title(f"衝突の組{n_pair}組の時刻の差と、2台の時計のずれの差の標準偏差（点線）")
c.save(fig, "a1728_gap.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
data = [rd.arr_wrong_pct, rd.clk1_wrong_pct, rd.clk5_wrong_pct, rd.clk15_wrong_pct]
ax.boxplot(data, whis=(10, 90), showfliers=True, widths=0.5,
           medianprops={"color": c.INK}, boxprops={"color": c.BLUE}, whiskerprops={"color": c.BLUE}, capprops={"color": c.BLUE},
           flierprops={"marker": ".", "markersize": 3, "markeredgecolor": c.GRAY})
ax.set_xticks([1, 2, 3, 4], labs)
ax.set_ylim(0, None); ax.set_ylabel("本当は先の編集が残った割合（%）")
ax.set_title("送る時刻のずれと時計のずれを200組引き直したとき（ひげは10%点〜90%点）")
c.save(fig, "a1728_redraw.png", SRC)

run_sec = round(time.time() - t0, 1)  # 所要時間は results に入れない（流し直しで一致させるため）
(c.RES / "a1728_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
print(json.dumps({k: res[k] for k in ["main", "conflict_pair_gap_sec", "conflict_pair_gap_share", "redraw"]}, ensure_ascii=False, indent=1, default=float))
print(mt.to_string()); print(run_sec)
