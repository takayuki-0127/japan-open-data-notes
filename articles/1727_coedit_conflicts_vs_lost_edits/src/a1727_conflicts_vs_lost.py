"""1727 衝突の件数と、上書きで消えた編集の件数は同じか。3台以上が重なるとどれだけ食い違うか（企画78の共通の場）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, make_field, make_edits, conflicts,
                    summarize, cluster_table, field_check, qpoint, N_DAYS)

SEED = 1727
N_SETS = 200
HEAVY = [60, 120, 300, 600]
SRC = "出典：架空の共有の表（企画78の共通の場、作成者が乱数で作成、共通の場 seed 1725、場面 seed 1727）"
t0 = time.time()

chk, cf, sm = field_check(make_field())
if not chk["matches_field_values"]:
    raise SystemExit("共通の場の確かめの値と合わない: " + json.dumps(chk, ensure_ascii=False))
fd = make_field()
cl = pd.DataFrame(sm["clusters"])
cl["extra_lost"] = cl.lost - 1          # 1件を「消えた1件」と読んだときの食い違い
in_conflict = int(cf["nodes"].size)      # 衝突のまとまりに入った編集の数

field = {"conflicts": sm["conflicts"], "conflicts_per_day": sm["conflicts_per_day"],
         "pairs": sm["pairs"], "pairs_per_day": sm["pairs_per_day"],
         "lost": sm["lost"], "lost_per_day": sm["lost_per_day"],
         "edits_in_conflicts": in_conflict, "edits_in_conflicts_per_day": in_conflict / N_DAYS,
         "kept_in_conflicts": in_conflict - sm["lost"],
         "lost_minus_conflicts": sm["lost"] - sm["conflicts"],
         "lost_vs_conflicts": sm["lost"] / sm["conflicts"],
         "pairs_minus_lost": sm["pairs"] - sm["lost"],
         "edits_total": sm["edits"], "lost_share_of_edits_pct": 100 * sm["lost"] / sm["edits"]}

# まとまりの形ごと（重なった台数・入った編集の数）
by_terms = cl.groupby("terms").agg(clusters=("lost", "size"), edits=("edits", "sum"), pairs=("pairs", "sum"),
                                   lost=("lost", "sum")).reset_index()
by_terms["lost_per_cluster"] = by_terms.lost / by_terms.clusters
by_terms["clusters_pct"] = 100 * by_terms.clusters / by_terms.clusters.sum()
by_terms["extra_lost"] = by_terms.lost - by_terms.clusters
by_shape = cl.groupby(["terms", "edits"]).agg(clusters=("lost", "size"), pairs=("pairs", "sum"),
                                              lost=("lost", "sum")).reset_index()
by_shape["lost_per_cluster"] = by_shape.lost / by_shape.clusters
by_pairs = cl.groupby(["terms", "pairs"]).size().rename("clusters").reset_index()
lost_dist = cl.groupby("lost").size().rename("clusters").reset_index()
extra_from_3plus = int(cl.loc[cl.terms >= 3, "extra_lost"].sum())
extra_from_2 = int(cl.loc[cl.terms == 2, "extra_lost"].sum())

# ---- 確かめ1：重なりを増やす（場の編集のまま、送る間隔だけ 60・120・300・600秒） ----
hrows = []
for I in HEAVY:
    s2 = summarize(fd, conflicts(fd, interval=I))
    c2 = pd.DataFrame(s2["clusters"])
    n3 = int((c2.terms >= 3).sum())
    hrows.append({"interval_sec": I, "conflicts_per_day": s2["conflicts_per_day"], "pairs_per_day": s2["pairs_per_day"],
                  "lost_per_day": s2["lost_per_day"], "lost_vs_conflicts": s2["lost"] / s2["conflicts"],
                  "clusters_3plus": n3, "clusters_3plus_pct": 100 * n3 / s2["conflicts"],
                  "lost_per_cluster_2": float(c2.loc[c2.terms == 2, "lost"].mean()),
                  "lost_per_cluster_3plus": float(c2.loc[c2.terms >= 3, "lost"].mean()) if n3 else float("nan"),
                  "extra_from_3plus_pct": 100 * float((c2.loc[c2.terms >= 3, "lost"] - 1).sum()) / max(s2["lost"] - s2["conflicts"], 1),
                  "max_terms": int(c2.terms.max()),
                  "conflicts_understate_lost_pct": 100 * (1 - s2["conflicts"] / s2["lost"])})   # 衝突の件数で読むと、消えた編集を何%少なく見るか
heavy = pd.DataFrame(hrows)

# ---- 確かめ2：同じ作り方の250日を200組（種1727の生成器1つから続けて引く） ----
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    f = make_edits(rng)
    s2 = summarize(f, conflicts(f))
    c2 = pd.DataFrame(s2["clusters"])
    srows.append({"set": s + 1, "conflicts": s2["conflicts"], "pairs": s2["pairs"], "lost": s2["lost"],
                  "lost_vs_conflicts": s2["lost"] / s2["conflicts"],
                  "clusters_3plus": int((c2.terms >= 3).sum()),
                  "extra_lost": s2["lost"] - s2["conflicts"],
                  "extra_from_3plus": int((c2.loc[c2.terms >= 3, "lost"] - 1).sum())})
sets = pd.DataFrame(srows)
ss = {}
for c in ["conflicts", "lost", "lost_vs_conflicts", "clusters_3plus", "extra_lost", "extra_from_3plus"]:
    v = sets[c].to_numpy()
    ss[c] = {"mean": float(v.mean()), "q10": float(qpoint(v, 0.1)), "q50": float(qpoint(v, 0.5)),
             "q90": float(qpoint(v, 0.9)), "min": float(v.min()), "max": float(v.max())}
ss["extra_from_3plus_share_pct"] = float(100 * sets.extra_from_3plus.sum() / sets.extra_lost.sum())
ss["sets_lost_eq_conflicts"] = int((sets.lost == sets.conflicts).sum())

# ---- 保存 ----
cl[["day", "edits", "terms", "pairs", "lost"]].assign(day=lambda d: d.day + 1).to_csv(DATA / "field_clusters.csv", index=False)
by_terms.to_csv(RES / "by_terms.csv", index=False)
by_shape.to_csv(RES / "by_shape.csv", index=False)
heavy.to_csv(RES / "by_interval.csv", index=False)
sets.to_csv(RES / "sets200.csv", index=False)
out = {"field_check": chk, "field": field, "by_terms": by_terms.to_dict("records"),
       "by_shape": by_shape.to_dict("records"), "lost_per_cluster_dist": lost_dist.to_dict("records"),
       "clusters_by_terms_pairs": by_pairs.to_dict("records"),
       "extra_from_3plus": extra_from_3plus, "extra_from_2terms": extra_from_2,
       "heavy": hrows, "sets200": ss}

# ---- 図1：場の250日で、衝突の件数・組・消えた編集・衝突に入った編集 ----
fig, ax = plt.subplots(figsize=(7, 4.2))
labs = ["衝突の件数\n（つながりで1件）", "衝突の組", "消えた編集", "衝突に入った編集"]
vals = [field["conflicts"], field["pairs"], field["lost"], field["edits_in_conflicts"]]
cols = [BLUE, LIGHT, ORANGE, GRAY]
ax.bar(range(4), vals, color=cols, width=0.6)
for i, v in enumerate(vals):
    ax.text(i, v + 15, f"{v:,}", ha="center", color=INK)
ax.set_xticks(range(4), labs); ax.set_ylim(0, max(vals) * 1.15)
ax.set_ylabel("250日の合計")
ax.set_title("場の250日では、消えた編集は衝突の件数より13件多いだけだった")
save(fig, "a1727_field_counts.png", SRC)

# ---- 図2：重なった台数ごとの、1件あたりの消えた編集（場の250日） ----
fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = np.arange(len(by_terms))
ax.bar(x, by_terms.lost_per_cluster, color=[BLUE, ORANGE, GREEN][:len(x)], width=0.55)
for i, r in by_terms.iterrows():
    ax.text(i, r.lost_per_cluster + 0.04, f"{r.lost_per_cluster:.3f}件\n（{int(r.clusters)}件のまとまり）", ha="center", fontsize=9.5)
ax.axhline(1, color=GRAY, ls="--", lw=1)
ax.set_xticks(x, [f"{int(t)}台" for t in by_terms.terms]); ax.set_ylim(0, by_terms.lost_per_cluster.max() * 1.35)
ax.set_xlabel("1件の衝突に重なった端末の数"); ax.set_ylabel("1件あたりの消えた編集")
ax.set_title("3台が重なった衝突では、1件で2件の編集が消えた")
save(fig, "a1727_lost_per_cluster.png", SRC)

# ---- 図3：送る間隔を延ばして重なりを増やすと（消えた編集÷衝突の件数、3台以上の割合） ----
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.9))
x = np.arange(len(HEAVY))
axs[0].bar(x, heavy.lost_vs_conflicts, color=ORANGE, width=0.55)
for i, v in enumerate(heavy.lost_vs_conflicts):
    axs[0].text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=9.5)
axs[0].set_ylim(0, heavy.lost_vs_conflicts.max() * 1.2)
axs[0].set_ylabel("消えた編集÷衝突の件数")
axs[1].bar(x, heavy.clusters_3plus_pct, color=BLUE, width=0.55)
for i, v in enumerate(heavy.clusters_3plus_pct):
    axs[1].text(i, v + 0.3, f"{v:.2f}%", ha="center", fontsize=9.5)
axs[1].set_ylim(0, heavy.clusters_3plus_pct.max() * 1.2)
axs[1].set_ylabel("3台以上が重なった件数の割合")
for ax in axs:
    ax.set_xticks(x, [f"{I}秒" for I in HEAVY]); ax.set_xlabel("送る間隔（場の編集のまま）")
fig.suptitle("重なりが増えるほど、消えた編集は衝突の件数より多くなった", fontsize=12)
save(fig, "a1727_heavier_overlap.png", SRC)

json.dump(out, open(RES / "a1727_main.json", "w"), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(json.dumps({k: out[k] for k in ["field", "by_terms", "by_shape", "lost_per_cluster_dist", "clusters_by_terms_pairs", "extra_from_3plus",
                                      "extra_from_2terms", "heavy", "sets200"]}, ensure_ascii=False, indent=1, default=float))
print("run_sec", round(time.time() - t0, 1))
