"""1725 書き換える人を10人から20人・40人にすると、同じセルの衝突は何倍になるか（企画78の共通の場）"""
import json, time
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, rank_probs, qpoint, N_DAYS, EDITS_MEAN, INTERVAL, DAY_SEC, N_COLS)

SEED = 1725
NS = [10, 20, 40]
N_SETS = 200
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1725）"
t0 = time.time()

# ---- 共通の場の確かめ ----
chk, cf0, sm0 = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))

sum_sq_cell = float((rank_probs() ** 2).sum()) / N_COLS       # セルごとの選ばれる割合の2乗の和
window_share = 2 * INTERVAL / DAY_SEC                          # 目安：同じセルの組が衝突になる割合（2×60秒÷8時間）


def one(fd):
    cf = conflicts(fd)
    sm = summarize(fd, cf)
    n3 = sum(r["terms"] >= 3 for r in sm["clusters"])
    return sm, n3


def expect_pairs(n):
    """同じセル・別の端末の編集の組の数の見込み（1日）＝人数から2人を選ぶ組の数×40×40×セルの割合の2乗の和"""
    return comb(n, 2) * EDITS_MEAN ** 2 * sum_sq_cell


# ---- 場面：人数だけ変えて作り直す（人数ごとに種1725の生成器を作り直す。20人は場と同じ） ----
rows, perday = [], {}
for n in NS:
    fd = make_edits(np.random.default_rng(SEED), n_term=n)
    sm, n3 = one(fd)
    perday[n] = sm["per_day"]
    rows.append({"people": n, "edits_per_day": sm["edits"] / N_DAYS,
                 "same_cell_pairs_per_day": sm["same_cell_pairs_per_day"],
                 "same_cell_pairs_expect": expect_pairs(n),
                 "conflict_pairs_per_day": sm["pairs_per_day"],
                 "conflicts_per_day": sm["conflicts_per_day"], "conflicts_total": sm["conflicts"],
                 "lost_per_day": sm["lost_per_day"],
                 "share_pairs_conflict_pct": 100 * sm["pairs"] / sm["same_cell_pairs"],
                 "clusters_3plus": n3, "clusters_3plus_pct": 100 * n3 / sm["conflicts"],
                 "conflict_pairs_expect": expect_pairs(n) * window_share})
by_n = pd.DataFrame(rows)
same_as_field = bool(by_n.loc[by_n.people == 20, "conflicts_total"].iloc[0] == chk["conflicts_total"])
base = by_n.set_index("people")


def ratios(col):
    v = base[col]
    return {"20_vs_10": float(v[20] / v[10]), "40_vs_20": float(v[40] / v[20]), "40_vs_10": float(v[40] / v[10])}


ratio = {c: ratios(c) for c in ["edits_per_day", "same_cell_pairs_per_day", "conflict_pairs_per_day",
                                "conflicts_per_day", "lost_per_day"]}
ratio["formula_n_times_n_minus_1"] = {"20_vs_10": 20 * 19 / (10 * 9), "40_vs_20": 40 * 39 / (20 * 19),
                                      "40_vs_10": 40 * 39 / (10 * 9)}

# ---- 確かめ：同じ作り方の250日を200組（種1725の生成器1つから、10人200組→20人200組→40人200組の順に引く） ----
rng = np.random.default_rng(SEED)
srows = []
for n in NS:
    for s in range(N_SETS):
        sm, n3 = one(make_edits(rng, n_term=n))
        srows.append({"people": n, "set": s + 1, "conflicts_per_day": sm["conflicts_per_day"],
                      "conflict_pairs_per_day": sm["pairs_per_day"],
                      "same_cell_pairs_per_day": sm["same_cell_pairs_per_day"], "clusters_3plus": n3})
sets = pd.DataFrame(srows)
sets_sum = {}
for n in NS:
    v = sets.loc[sets.people == n, "conflicts_per_day"].to_numpy()
    p = sets.loc[sets.people == n, "conflict_pairs_per_day"].to_numpy()
    sets_sum[str(n)] = {"conflicts_mean": float(v.mean()), "conflicts_q10": float(qpoint(v, 0.1)),
                        "conflicts_q50": float(qpoint(v, 0.5)), "conflicts_q90": float(qpoint(v, 0.9)),
                        "conflicts_min": float(v.min()), "conflicts_max": float(v.max()),
                        "pairs_mean": float(p.mean())}
m = {n: sets_sum[str(n)]["conflicts_mean"] for n in NS}
pm = {n: sets_sum[str(n)]["pairs_mean"] for n in NS}
sets_ratio = {"conflicts_20_vs_10": m[20] / m[10], "conflicts_40_vs_20": m[40] / m[20],
              "pairs_20_vs_10": pm[20] / pm[10], "pairs_40_vs_20": pm[40] / pm[20]}
# 10人の場面の値（0.568件）が200組の中のどこにあるか
v10 = sets.loc[sets.people == 10, "conflicts_per_day"].to_numpy()
rank10 = {"sets_ge_scene_pct": float(100 * (v10 >= base.loc[10, "conflicts_per_day"]).mean())}

# ---- 目安の式の線（5〜80人） ----
curve = pd.DataFrame({"people": np.arange(2, 81)})
curve["same_cell_pairs_expect"] = [expect_pairs(int(n)) for n in curve.people]
curve["conflict_pairs_expect"] = curve.same_cell_pairs_expect * window_share

# ---- 保存 ----
by_n.to_csv(RES / "by_people.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
curve.to_csv(RES / "formula_curve.csv", index=False)
pd.DataFrame({"day": np.arange(1, N_DAYS + 1), **{f"people_{n}": perday[n] for n in NS}}).to_csv(
    RES / "per_day_by_people.csv", index=False)
fd0 = make_field()
e = fd0["edits"]; d0 = e["day"] == 0
pd.DataFrame({"time_ms_from_9": e["tms"][d0], "terminal": [f"P{k + 1:02d}" for k in e["term"][d0]],
              "row": e["row"][d0], "col": e["col"][d0] + 1}).to_csv(DATA / "field_day1_edits.csv", index=False)

out = {"field_check": chk, "scene_20_equals_field": same_as_field,
       "sum_sq_cell_share": sum_sq_cell, "window_share_guide": window_share,
       "by_people": rows, "ratios": ratio, "sets200": sets_sum, "sets200_ratio_of_means": sets_ratio,
       "scene10_in_sets": rank10}

# ---- 図1：人数ごとの1日の衝突（場面の値と200組の10〜90%点） ----
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(3)
vals = base["conflicts_per_day"].to_numpy()
lo = np.array([sets_sum[str(n)]["conflicts_q10"] for n in NS]); hi = np.array([sets_sum[str(n)]["conflicts_q90"] for n in NS])
ax.bar(x, vals, color=BLUE, width=0.55, label="場の作り方で1組（250日）")
ax.errorbar(x + 0.0, [m[n] for n in NS], yerr=[[m[n] - lo[i] for i, n in enumerate(NS)], [hi[i] - m[n] for i, n in enumerate(NS)]],
            fmt="o", color=ORANGE, capsize=5, label="200組の平均と10〜90%点")
prop = [vals[0], vals[0] * 2, vals[0] * 4]
ax.plot(x, prop, "--", color=GRAY, marker="s", label="人数に比例したら（10人の値×2・×4）")
for i, v in enumerate(vals):
    ax.text(i - 0.2, v + 0.3, f"{v:.3f}件", ha="center", color=INK, fontsize=10)
ax.set_xticks(x, [f"{n}人" for n in NS]); ax.set_ylim(0, max(hi) * 1.15)
ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title("人数を2倍にすると、1日の衝突は約4〜5倍になった")
ax.legend(fontsize=8.5, loc="upper left", frameon=False)
save(fig, "a1725_conflicts_by_people.png", SRC)

# ---- 図2：10人を1としたときの倍率（編集の数・同じセルの組・衝突の組・衝突の件数） ----
fig, ax = plt.subplots(figsize=(7.4, 4.2))
cols = [("edits_per_day", "編集の数", LIGHT), ("same_cell_pairs_per_day", "同じセル・別の端末の組", GREEN),
        ("conflict_pairs_per_day", "衝突の組", ORANGE), ("conflicts_per_day", "衝突の件数", BLUE)]
w = 0.2
for j, (c, lab, col) in enumerate(cols):
    r = base[c] / base.loc[10, c]
    ax.bar(np.arange(3) + (j - 1.5) * w, r, width=w, color=col, label=lab)
    for i, v in enumerate(r):
        ax.text(i + (j - 1.5) * w, v + 0.3, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(np.arange(3), [f"{n}人" for n in NS]); ax.set_ylim(0, 25)
ax.set_ylabel("10人のときを1とした倍率")
ax.set_title("編集は人数に比例、同じセルの組は人数×（人数−1）で増えた")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1725_ratio_vs_10.png", SRC)

# ---- 図3：目安の式の線と、場面の衝突の組 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(curve.people, curve.conflict_pairs_expect, color=GRAY, label="目安の式：組の数の見込み×(2×60秒÷8時間)")
ax.plot(curve.people, curve.people / 20 * curve.loc[curve.people == 20, "conflict_pairs_expect"].iloc[0], ":",
        color=LIGHT, label="人数に比例したら（20人の目安から）")
ax.scatter(NS, base["conflict_pairs_per_day"], color=ORANGE, zorder=3, label="場面の衝突の組（1日平均）")
ax.scatter(NS, base["conflicts_per_day"], color=BLUE, marker="x", zorder=3, label="場面の衝突の件数（1日平均）")
ax.set_xlim(0, 82); ax.set_ylim(0, None)
ax.set_xlabel("書き換える人の数"); ax.set_ylabel("1日あたり")
ax.set_title("衝突の組は、人数のほぼ2乗で増える目安の式に沿った")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1725_formula_curve.png", SRC)

json.dump(out, open(RES / "a1725_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["by_people", "ratios", "sets200", "sets200_ratio_of_means", "scene10_in_sets"]},
                 ensure_ascii=False, indent=1, default=float))
print("run_sec", round(time.time() - t0, 1))
