"""1736 表を行で2倍にするのと列で2倍にするのとで、同じ編集の数でも衝突はそれぞれ何割減るか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, qpoint, rank_probs, N_DAYS)

SEED = 1736
N_SETS = 200
TABLES = [("base", 2000, 10, "2,000行×10列（もと）"), ("rows2x", 4000, 10, "4,000行×10列（行で2倍）"),
          ("cols2x", 2000, 20, "2,000行×20列（列で2倍）")]
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1736）"
t0 = time.time()

chk, cf0, sm0 = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))


def sumsq(n_rows, n_cols, expo=1.0):
    """1つのセルが選ばれる割合の2乗の和＝行の順位の割合の2乗の和÷列の数（式）"""
    p = rank_probs(n_rows, expo)
    return float((p ** 2).sum() / n_cols)


# ---- 式 ----
formula = []
for key, nr, nc, lab in TABLES:
    p = rank_probs(nr)
    formula.append({"table": key, "label": lab, "rows": nr, "cols": nc, "cells": nr * nc,
                    "sum_sq_rows": float((p ** 2).sum()), "sum_sq_cells": sumsq(nr, nc),
                    "top20_share_pct": float(100 * p[:20].sum()),
                    "rank_over_2000_share_pct": float(100 * p[2000:].sum()) if nr > 2000 else 0.0})
ftab = pd.DataFrame(formula)
ftab["vs_base"] = ftab.sum_sq_cells / ftab.sum_sq_cells.iloc[0]
ftab["cut_pct"] = 100 * (1 - ftab.vs_base)

# 確かめ（式だけ）：偏りの指数を変える・行を4倍にする・足した行が元の行と同じ使われ方のとき
fx = []
for expo in [0.0, 0.5, 1.0, 1.2]:
    b = sumsq(2000, 10, expo)
    fx.append({"exponent": expo, "rows2x_vs_base": sumsq(4000, 10, expo) / b, "rows4x_vs_base": sumsq(8000, 10, expo) / b,
               "cols2x_vs_base": sumsq(2000, 20, expo) / b})
fx = pd.DataFrame(fx)
dup_ratio = 0.5   # 元の2,000行をそのまま写して、どの行も半分ずつ使われると置いたとき：割合が半分になるので2乗の和は (1/2)^2×2＝1/2（式どおり）

# ---- 主な結果：表ごとに種1736の生成器を作り直し、場と同じ順（並べかえ→ずれ φ→時計のずれ→250日の編集）で作る ----
main, fields = [], {}
for key, nr, nc, lab in TABLES:
    f = make_edits(np.random.default_rng(SEED), n_rows=nr, n_cols=nc)
    sm = summarize(f, conflicts(f))
    fields[key] = (f, sm)
    n3 = sum(r["terms"] >= 3 for r in sm["clusters"])
    ed = f["edits"]
    hot = set((f["perm"][:20] + 1).tolist())
    main.append({"table": key, "label": lab, "rows": nr, "cols": nc, "edits": sm["edits"],
                 "edits_per_day": sm["edits"] / N_DAYS,
                 "conflicts_per_day": sm["conflicts_per_day"], "conflicts_total": sm["conflicts"],
                 "pairs_per_day": sm["pairs_per_day"], "same_cell_pairs_per_day": sm["same_cell_pairs_per_day"],
                 "lost_per_day": sm["lost_per_day"], "clusters_3plus": int(n3),
                 "edits_on_top20_rows_pct": float(100 * np.isin(ed["row"], list(hot)).mean()),
                 "edits_on_rank_over_2000_pct": float(100 * np.isin(ed["row"], (f["perm"][2000:] + 1)).mean()) if nr > 2000 else 0.0})
mtab = pd.DataFrame(main)
for c in ["conflicts_per_day", "pairs_per_day", "same_cell_pairs_per_day"]:
    mtab[c + "_vs_base"] = mtab[c] / mtab[c].iloc[0]
mtab["conflicts_cut_pct"] = 100 * (1 - mtab.conflicts_per_day_vs_base)
mtab["formula_vs_base"] = ftab.vs_base.to_numpy()
base_is_field_size = bool(mtab.rows.iloc[0] == 2000 and mtab.cols.iloc[0] == 10)

# ---- 確かめ：同じ作り方の250日を200組。種1736から分けた200の種を使い、1つの種で3つの表を作る ----
children = np.random.SeedSequence(SEED).spawn(N_SETS)
srows = []
for s, ch in enumerate(children):
    r = {"set": s + 1}
    for key, nr, nc, lab in TABLES:
        f = make_edits(np.random.default_rng(ch), n_rows=nr, n_cols=nc)
        sm = summarize(f, conflicts(f))
        r[f"conflicts_{key}"] = sm["conflicts_per_day"]; r[f"pairs_{key}"] = sm["pairs_per_day"]
        r[f"samecell_{key}"] = sm["same_cell_pairs_per_day"]
    r["ratio_rows2x"] = r["conflicts_rows2x"] / r["conflicts_base"]
    r["ratio_cols2x"] = r["conflicts_cols2x"] / r["conflicts_base"]
    srows.append(r)
sets = pd.DataFrame(srows)
ss = {}
for c in sets.columns[1:]:
    v = sets[c].to_numpy()
    ss[c] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
             "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}
for key in ["rows2x", "cols2x"]:
    ss[f"ratio_of_means_{key}"] = ss[f"conflicts_{key}"]["mean"] / ss["conflicts_base"]["mean"]
    ss[f"pairs_ratio_of_means_{key}"] = ss[f"pairs_{key}"]["mean"] / ss["pairs_base"]["mean"]
    ss[f"samecell_ratio_of_means_{key}"] = ss[f"samecell_{key}"]["mean"] / ss["samecell_base"]["mean"]
ss["sets_rows2x_cut_less_than_cols2x_pct"] = float(100 * (sets.ratio_rows2x > sets.ratio_cols2x).mean())
ss["sets_rows2x_not_reduced_pct"] = float(100 * (sets.ratio_rows2x >= 1).mean())

# ---- 書き出し ----
ftab.to_csv(RES / "formula.csv", index=False)
fx.to_csv(RES / "formula_by_exponent.csv", index=False)
mtab.to_csv(RES / "by_table.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
pd.DataFrame({"rank": np.arange(1, 4001), "share_2000rows": np.append(rank_probs(2000), np.full(2000, np.nan)),
              "share_4000rows": rank_probs(4000)}).to_csv(DATA / "rank_share.csv", index=False)
out = {"field_check": chk, "formula": formula, "formula_by_exponent": fx.to_dict("records"),
       "duplicate_rows_ratio_formula": dup_ratio, "by_table": mtab.to_dict("records"),
       "base_is_field_size": base_is_field_size, "sets200": ss}

# ---- 図1：表ごとの1日の衝突（場面の250日）と式の比で見込んだ値 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(3)
v = mtab.conflicts_per_day.to_numpy(); g = v[0] * ftab.vs_base.to_numpy()
ax.bar(x - 0.18, v, width=0.36, color=BLUE, label="数えた衝突の件数（250日）")
ax.bar(x + 0.18, g, width=0.36, color=LIGHT, label="もとの件数×割合の2乗の和の比（式）")
for i in range(3):
    ax.text(i - 0.18, v[i] + 0.06, f"{v[i]:.3f}", ha="center", fontsize=9, color=INK)
    ax.text(i + 0.18, g[i] + 0.06, f"{g[i]:.3f}", ha="center", fontsize=9, color=GRAY)
ax.set_xticks(x, ["2,000行×10列\n（もと）", "4,000行×10列\n（行で2倍）", "2,000行×20列\n（列で2倍）"])
ax.set_ylim(0, max(v.max(), g.max()) * 1.25)
ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title(f"同じ編集の数で、行で2倍は{v[1] / v[0]:.3f}倍、列で2倍は{v[2] / v[0]:.3f}倍（250日の1組）", fontsize=12)
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1736_by_table.png", SRC)

# ---- 図2：順位ごとの選ばれる割合（2,000行と4,000行） ----
fig, ax = plt.subplots(figsize=(7, 4.2))
r2, r4 = rank_probs(2000), rank_probs(4000)
ax.loglog(np.arange(1, 2001), 100 * r2, color=BLUE, label="2,000行")
ax.loglog(np.arange(1, 4001), 100 * r4, color=ORANGE, ls="--", label="4,000行（足した行は順位2,001〜4,000）")
ax.set_xlabel("よく書き換えられる順位（対数の目盛り）"); ax.set_ylabel("1回の編集がその行に来る割合（%、対数の目盛り）")
ax.set_title(f"足した2,000行に来る編集は{ftab.rank_over_2000_share_pct.iloc[1]:.2f}%（式）")
ax.legend(fontsize=8.5, frameon=False)
save(fig, "a1736_rank_share.png", SRC)

# ---- 図3：200組の倍率 ----
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(0.3, 1.3, 41)
ax.hist(sets.ratio_rows2x, bins=bins, color=BLUE, alpha=0.8, label="行で2倍÷もと")
ax.hist(sets.ratio_cols2x, bins=bins, color=ORANGE, alpha=0.7, label="列で2倍÷もと")
ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
ax.axvline(ftab.vs_base.iloc[1], color=BLUE, ls="--", lw=1)
ax.axvline(ftab.vs_base.iloc[2], color=ORANGE, ls="--", lw=1)
ax.text(ftab.vs_base.iloc[1], ax.get_ylim()[1] * 0.95, f" 式 {ftab.vs_base.iloc[1]:.3f}", color=BLUE, fontsize=8.5, va="top")
ax.text(ftab.vs_base.iloc[2], ax.get_ylim()[1] * 0.95, f" 式 {ftab.vs_base.iloc[2]:.3f}", color=ORANGE, fontsize=8.5, va="top")
ax.set_xlabel("1組ごとの衝突の件数の倍率（もとの表を1とする）"); ax.set_ylabel("組の数")
ax.set_title("同じ作り方の250日を200組作り直したときの倍率")
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
save(fig, "a1736_sets_ratio.png", SRC)

json.dump(out, open(RES / "a1736_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(ftab.to_string()); print(fx.to_string()); print(mtab.to_string())
print(json.dumps({k: ss[k] for k in ss if "ratio" in k or "pct" in k}, ensure_ascii=False, indent=1, default=float))
print("run_sec", round(time.time() - t0, 1))
