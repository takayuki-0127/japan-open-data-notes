"""1731 衝突をセルごとに数えるか、行ごとか、表まるごとかで、件数は何倍違うのか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, field_check, rank_probs, qpoint, send_times, N_DAYS, INTERVAL, DELAY, N_COLS, N_ROWS)

SEED = 1731
UNITS = ["cell", "row", "table"]
UNIT_JA = {"cell": "セルごと", "row": "行ごと", "table": "表まるごと"}
INTERVALS = [10, 60, 300]
N_SETS = 200
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1731）"
t0 = time.time()

# ---- 共通の場の確かめ ----
fd = make_field()
chk, cf0, sm0 = field_check(fd)
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))


def unit_key(fd, unit):
    """同じものと見る単位の番号（日ごと）。セル：日×行×列、行：日×行、表まるごと：日"""
    ed = fd["edits"]
    day = ed["day"].astype(np.int64)
    if unit == "cell":
        return (day * fd["n_rows"] + (ed["row"] - 1)) * fd["n_cols"] + ed["col"]
    if unit == "row":
        return day * fd["n_rows"] + (ed["row"] - 1)
    return day


def conflicts_unit(fd, unit, interval=INTERVAL):
    """共通の場の衝突の数え方を、同じものと見る単位だけ変えて数える（セルごとは common.conflicts と同じ値）。
    同じ単位の2つの編集 a（先、本当の時刻で。同じ時刻なら端末の記号の小さい方が先）と b（後）が別の端末で、
    b を書き換えた時刻が、b の端末が a を受け取った時刻より小さいとき衝突の組。組でつながるまとまりを1件"""
    ed = fd["edits"]; nt = fd["n_term"]
    phases = fd["phi"] * interval / 60.0
    S = [send_times(phases[k], interval) for k in range(nt)]
    flat = np.concatenate([S[k] + k * 1e5 for k in range(nt)])
    raw = np.concatenate(S)
    ends = np.cumsum([s.size for s in S])
    t, term = ed["t"], ed["term"]
    send = raw[np.searchsorted(flat, t + term * 1e5, "left")]
    arr = send + DELAY
    key = unit_key(fd, unit)
    o = np.lexsort((term, ed["tms"], key))          # 単位→本当の時刻→端末の記号の順
    ks, ts = key[o], t[o]
    W = 2 * interval + DELAY + 1e-6                 # これより離れた組は衝突にならない（common と同じ絞り方）
    A, B = [], []
    idx = np.arange(ks.size - 1)
    d = 1
    while idx.size:
        idx = idx[idx + d < ks.size]
        idx = idx[(ks[idx + d] == ks[idx]) & (ts[idx + d] - ts[idx] < W)]
        A.append(o[idx]); B.append(o[idx + d]); d += 1
    a = np.concatenate(A); b = np.concatenate(B)
    keep = term[a] != term[b]
    a, b = a[keep], b[keep]
    n_cand = int(a.size)                           # 同じ単位・別の端末で、時刻の差が窓より小さい組
    tb = term[b]
    j = np.searchsorted(flat, arr[a] + tb * 1e5, "left")
    ok = j < ends[tb]
    recv = np.full(a.size, np.inf)
    recv[ok] = raw[j[ok]]
    c = t[b] < recv
    a, b = a[c], b[c]
    a_first = (arr[a] < arr[b]) | ((arr[a] == arr[b]) & (term[a] < term[b]))
    lost_idx = np.unique(np.where(a_first, a, b))
    nodes = np.unique(np.concatenate([a, b]))
    # つながりで1件（番号を詰めてから、つながった成分を求める）
    ia = np.searchsorted(nodes, a); ib = np.searchsorted(nodes, b)
    g = coo_matrix((np.ones(ia.size), (ia, ib)), shape=(nodes.size, nodes.size))
    _, roots = connected_components(g, directed=False)
    roots = roots.astype(np.int64)
    return {"pair_a": a, "pair_b": b, "nodes": nodes, "roots": roots, "lost": lost_idx,
            "cand_pairs": n_cand}


def describe(fd, cf, n_days=N_DAYS):
    ed = fd["edits"]
    nodes, roots = cf["nodes"], cf["roots"]
    _, inv, size = np.unique(roots, return_inverse=True, return_counts=True)
    n_cl = size.size
    day_of = np.zeros(n_cl, np.int64); day_of[inv] = ed["day"][nodes]
    # まとまりごとの端末の数
    tm = ed["term"][nodes]
    pair_t = np.unique(inv * 1000 + tm)
    n_terms = np.bincount(pair_t // 1000, minlength=n_cl)
    per_day = np.bincount(day_of, minlength=n_days)
    lost_mask = np.isin(nodes, cf["lost"])
    lost_per_cl = np.bincount(inv, weights=lost_mask, minlength=n_cl)
    return {"conflicts": int(n_cl), "conflicts_per_day": n_cl / n_days,
            "pairs": int(cf["pair_a"].size), "pairs_per_day": cf["pair_a"].size / n_days,
            "cand_pairs_per_day": cf["cand_pairs"] / n_days,
            "lost": int(cf["lost"].size), "lost_per_day": cf["lost"].size / n_days,
            "lost_share_pct": 100 * cf["lost"].size / ed["t"].size,
            "edits_in_conflict": int(nodes.size), "edits_in_conflict_per_day": nodes.size / n_days,
            "edits_per_conflict_mean": float(size.mean()), "edits_per_conflict_max": int(size.max()),
            "edits_per_conflict_q50": int(qpoint(size, 0.5)), "edits_per_conflict_q90": int(qpoint(size, 0.9)),
            "terms_per_conflict_mean": float(n_terms.mean()), "terms_per_conflict_max": int(n_terms.max()),
            "conflicts_3plus_terms_pct": float(100 * (n_terms >= 3).mean()),
            "lost_per_conflict_mean": float(lost_per_cl.mean()),
            "per_day_max": int(per_day.max()), "per_day_q90": int(qpoint(per_day, 0.9)),
            "days_zero": int((per_day == 0).sum()),
            "_per_day": per_day, "_size": size}


# ---- セルごとが共通の場の数え方と同じになることの確かめ ----
cf_cell = conflicts_unit(fd, "cell")
same_as_common = bool(np.array_equal(np.sort(cf_cell["lost"]), np.sort(cf0["lost"]))
                      and cf_cell["pair_a"].size == cf0["pair_a"].size
                      and describe(fd, cf_cell)["conflicts"] == chk["conflicts_total"])

# ---- 場の250日：3つの単位 × 送る間隔 10・60・300秒 ----
rows, perday = [], {}
for iv in INTERVALS:
    for u in UNITS:
        cf = cf_cell if (u == "cell" and iv == 60) else conflicts_unit(fd, u, iv)
        r = describe(fd, cf)
        if iv == 60:
            perday[u] = r["_per_day"]
            if u == "table":
                sizes_table = r["_size"]
        rows.append({"interval_sec": iv, "unit": u, **{k: v for k, v in r.items() if not k.startswith("_")}})
by = pd.DataFrame(rows)
b60 = by[by.interval_sec == 60].set_index("unit")


def ratio_tab(df):
    out = {}
    for iv in INTERVALS:
        s = df[df.interval_sec == iv].set_index("unit")
        out[str(iv)] = {c: {"row_vs_cell": float(s.loc["row", c] / s.loc["cell", c]),
                            "table_vs_cell": float(s.loc["table", c] / s.loc["cell", c]),
                            "table_vs_row": float(s.loc["table", c] / s.loc["row", c])}
                        for c in ["conflicts_per_day", "pairs_per_day", "lost_per_day", "cand_pairs_per_day",
                                  "edits_in_conflict_per_day"]}
    return out


ratios = ratio_tab(by)

# ---- 式：同じ単位の2つの編集が選ばれる割合（同じ組の起きやすさ）の比 ----
p = rank_probs()
share_same = {"cell": float((p ** 2).sum() / N_COLS), "row": float((p ** 2).sum()), "table": 1.0}
formula = {"same_unit_share": share_same,
           "row_vs_cell": share_same["row"] / share_same["cell"],
           "table_vs_cell": share_same["table"] / share_same["cell"],
           "table_vs_row": share_same["table"] / share_same["row"]}

# ---- 表まるごとの上限：1日のうちで衝突のまとまりは、時刻でつながる帯なので、帯の数を超えない ----
# 1日の衝突（表まるごと）の件数と、その日の編集の数
ed = fd["edits"]
edits_day = np.bincount(ed["day"], minlength=N_DAYS)

# ---- 確かめ：同じ作り方の250日を200組（種1731の生成器1つから続けて引く。1組を3つの単位で数える） ----
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    f2 = make_edits(rng)
    for u in UNITS:
        r = describe(f2, conflicts_unit(f2, u))
        srows.append({"set": s + 1, "unit": u, "conflicts_per_day": r["conflicts_per_day"],
                      "pairs_per_day": r["pairs_per_day"], "lost_per_day": r["lost_per_day"]})
sets = pd.DataFrame(srows)
wide = sets.pivot(index="set", columns="unit", values="conflicts_per_day")
set_ratio_row = (wide["row"] / wide["cell"]).to_numpy()
set_ratio_table = (wide["table"] / wide["cell"]).to_numpy()
sets_sum = {}
for u in UNITS:
    v = wide[u].to_numpy()
    sets_sum[u] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
                   "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max()),
                   "q10_q90_width_pct_of_mean": float(100 * (qpoint(v, 0.9) - qpoint(v, 0.1)) / v.mean())}
for nm, v in [("row_vs_cell", set_ratio_row), ("table_vs_cell", set_ratio_table)]:
    sets_sum["ratio_" + nm] = {"mean_of_ratio": float(v.mean()), "q10": float(qpoint(v, 0.1)),
                               "q50": float(qpoint(v, 0.5)), "q90": float(qpoint(v, 0.9)),
                               "min": float(v.min()), "max": float(v.max())}
sets_sum["ratio_of_means"] = {"row_vs_cell": sets_sum["row"]["mean"] / sets_sum["cell"]["mean"],
                              "table_vs_cell": sets_sum["table"]["mean"] / sets_sum["cell"]["mean"]}

# ---- 保存 ----
by.to_csv(RES / "by_unit_interval.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
pd.DataFrame({"day": np.arange(1, N_DAYS + 1), "edits": edits_day,
              **{f"conflicts_{u}": perday[u] for u in UNITS}}).to_csv(RES / "per_day_by_unit.csv", index=False)
sz_u, sz_c = np.unique(sizes_table, return_counts=True)
pd.DataFrame({"edits_in_conflict": sz_u, "conflicts": sz_c}).to_csv(RES / "table_conflict_sizes.csv", index=False)
d0 = ed["day"] == 0
pd.DataFrame({"time_ms_from_9": ed["tms"][d0], "terminal": [f"P{k + 1:02d}" for k in ed["term"][d0]],
              "row": ed["row"][d0], "col": ed["col"][d0] + 1}).to_csv(DATA / "field_day1_edits.csv", index=False)

out = {"field_check": chk, "cell_equals_common_count": same_as_common,
       "by_unit_interval": rows, "ratios": ratios, "formula": formula, "sets200": sets_sum,
       "table_corr_edits_conflicts_by_day": float(np.corrcoef(edits_day, perday["table"])[0, 1])}

# ---- 図1：単位ごとの1日の衝突の件数（60秒、場の250日と200組の10〜90%点） ----
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(3)
vals = b60.loc[UNITS, "conflicts_per_day"].to_numpy()
ax.bar(x, vals, color=[BLUE, GREEN, ORANGE], width=0.55)
lo = [sets_sum[u]["q10"] for u in UNITS]; hi = [sets_sum[u]["q90"] for u in UNITS]
mm = [sets_sum[u]["mean"] for u in UNITS]
ax.errorbar(x + 0.33, mm, yerr=[np.array(mm) - lo, np.array(hi) - mm], fmt="o", color=INK, capsize=4,
            label="200組の平均と10〜90%点")
for i, v in enumerate(vals):
    ax.text(i, v + 2.5, f"{v:.3f}件", ha="center", color=INK, fontsize=10)
ax.set_xticks(x, [UNIT_JA[u] for u in UNITS]); ax.set_ylim(0, max(hi) * 1.18)
ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title("同じ編集の記録でも、数える単位で衝突の件数は大きく変わった")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1731_conflicts_by_unit.png", SRC)

# ---- 図2：送る間隔ごとの、単位ごとの1日の衝突の件数（場の250日） ----
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xs = np.arange(len(INTERVALS))
for u, col, mk in [("cell", BLUE, "o"), ("row", GREEN, "s"), ("table", ORANGE, "^")]:
    v = [by[(by.interval_sec == iv) & (by.unit == u)]["conflicts_per_day"].iloc[0] for iv in INTERVALS]
    ax.plot(xs, v, color=col, marker=mk, label=UNIT_JA[u])
    for i, y in enumerate(v):
        if u == "cell":
            ax.text(i - 0.07, y + 4, f"{y:.3f}", fontsize=8.5, color=col, ha="right")
        elif u == "row":   # 線が右上へ上がるので、点の左上に置いて線と重ならないようにした
            ax.text(i - 0.07, y + 5, f"{y:.3f}", fontsize=8.5, color=col, ha="right")
        else:
            ax.text(i + 0.07, y + 3, f"{y:.3f}", fontsize=8.5, color=col, ha="left")
ax.set_xticks(xs, [f"{iv}秒" for iv in INTERVALS]); ax.set_xlim(-0.45, 2.6)
ax.set_ylim(0, 165)
ax.set_xlabel("送る間隔（間の目盛りは等間隔にした）"); ax.set_ylabel("衝突の件数（1日平均）")
ax.set_title("表まるごとの件数だけは、300秒で1日1件ほどに減った")
ax.legend(fontsize=9, frameon=False, loc="upper right")
save(fig, "a1731_by_interval.png", SRC)

# ---- 図3：表まるごとで数えたとき、1件に入った編集の数の分布 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
cap = 30
cnt = np.bincount(np.minimum(sizes_table, cap), minlength=cap + 1)
xs = np.arange(2, cap + 1)
ax.bar(xs, cnt[2:], color=ORANGE, width=0.8)
ax.set_xticks([2, 5, 10, 15, 20, 25, 30], ["2", "5", "10", "15", "20", "25", f"{cap}以上"])
ax.set_xlabel("1件の衝突に入った編集の数（表まるごとで数えたとき、60秒）")
ax.set_ylabel("衝突の件数（250日）")
ax.set_ylim(0, None)
ax.set_title("表まるごとで数えると、何件もの重なりが1件にまとまった")
save(fig, "a1731_table_cluster_sizes.png", SRC)

json.dump(out, open(RES / "a1731_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["cell_equals_common_count", "ratios", "formula", "sets200"]},
                 ensure_ascii=False, indent=1, default=float))
print(by[["interval_sec", "unit", "conflicts_per_day", "pairs_per_day", "lost_per_day", "cand_pairs_per_day",
          "edits_per_conflict_mean", "edits_per_conflict_max", "terms_per_conflict_mean", "conflicts_3plus_terms_pct",
          "per_day_max", "days_zero"]].to_string())
print("run_sec", round(time.time() - t0, 1))
