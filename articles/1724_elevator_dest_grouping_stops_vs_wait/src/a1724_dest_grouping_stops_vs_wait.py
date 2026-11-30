"""1724 乗る前に行き先を入れてもらい、同じ行き先の人を同じかごにまとめると、止まる階の数が減る分と待ちが延びる分はどう釣り合うのか？"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import make_field, simulate_morning, draw_morning_day, save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS

SEED = 1724
N_SETS = 50
KS = [1, 2, 3, 4]
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場 seed 1713、作り直し seed 1724）"
t0 = time.time()


def qpt(x, p):
    s = np.sort(np.asarray(x)); k = int(np.ceil(p * len(s) - 1e-12)) - 1
    return float(s[max(k, 0)])


def summ(o):
    w = o["wait"] / 10; inc = (o["arr"] - o["dep"]) / 10; ar = o["arr"] / 10; tr = o["trips"]
    return {"wait_mean": float(w.mean()), "wait_p90": qpt(w, 0.9), "wait_max": float(w.max()),
            "share_wait_ge30_pct": float((w >= 30).mean() * 100),
            "incar_mean": float(inc.mean()), "arr_mean": float(ar.mean()), "dep_mean": float(o["dep"].mean() / 10),
            "board_to_dep_mean": float((o["dep"] - o["wait"]).mean() / 10),
            "trips": int(len(tr)), "riders_mean": float(tr[:, 2].mean()), "stops_mean": float(tr[:, 3].mean()),
            "cycle_mean": float(((tr[:, 1] - tr[:, 0]) / 10).mean()),
            "stops_per_person": float(tr[:, 3].sum() / tr[:, 2].sum())}


F = make_field(peak=False)
M = F["morning"]
o_def = simulate_morning(M); s_def = summ(o_def)
rows = [dict(rule="既定（番号の若い開いたかご）", k=0, reading="-", **s_def)]
outs = {}
for k in KS:
    for rd, qf in (("B", False), ("A", True)):
        o = simulate_morning(M, dest_limit=k, queue_first=qf)
        rows.append(dict(rule=f"行き先でまとめる（{k}つ）", k=k, reading=rd, **summ(o)))
        outs[(k, rd)] = o
df = pd.DataFrame(rows)
df.to_csv(RES / "rules.csv", index=False)
s3 = df[(df.k == 3) & (df.reading == "B")].iloc[0].to_dict()

# 行き先の階ごと（既定と、まとめる3つ・読み方B）
o3 = outs[(3, "B")]
frows = []
for f in range(2, 13):
    a = o_def["dest"] == f; b = o3["dest"] == f
    frows.append({"floor": f, "n": int(a.sum()),
                  "wait_def": float(o_def["wait"][a].mean() / 10), "wait_grp": float(o3["wait"][b].mean() / 10),
                  "incar_def": float(((o_def["arr"] - o_def["dep"])[a]).mean() / 10),
                  "incar_grp": float(((o3["arr"] - o3["dep"])[b]).mean() / 10),
                  "arr_def": float(o_def["arr"][a].mean() / 10), "arr_grp": float(o3["arr"][b].mean() / 10)})
fdf = pd.DataFrame(frows)
fdf["arr_diff"] = fdf.arr_grp - fdf.arr_def
fdf.to_csv(RES / "by_floor.csv", index=False)

# 作り直し（種1724、場と同じ作り方の朝30日を1組）
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    md = [draw_morning_day(rng) for _ in range(DAYS)]
    a = summ(simulate_morning(md)); b = summ(simulate_morning(md, dest_limit=3))
    srows.append({"set": s + 1, "wait_def": a["wait_mean"], "wait_grp": b["wait_mean"],
                  "incar_def": a["incar_mean"], "incar_grp": b["incar_mean"],
                  "arr_def": a["arr_mean"], "arr_grp": b["arr_mean"],
                  "stops_def": a["stops_mean"], "stops_grp": b["stops_mean"]})
sdf = pd.DataFrame(srows)
sdf["arr_diff"] = sdf.arr_grp - sdf.arr_def
sdf.to_csv(RES / "redraw_sets.csv", index=False)

main = {
    "default": s_def, "group3_B": {k: s3[k] for k in s_def},
    "diff3_B": {"wait_s": s3["wait_mean"] - s_def["wait_mean"], "incar_s": s3["incar_mean"] - s_def["incar_mean"],
                "arr_s": s3["arr_mean"] - s_def["arr_mean"],
                "board_to_dep_s": s3["board_to_dep_mean"] - s_def["board_to_dep_mean"],
                "stops_per_trip": s3["stops_mean"] - s_def["stops_mean"],
                "stops_per_trip_pct": (s3["stops_mean"] / s_def["stops_mean"] - 1) * 100,
                "trips_pct": (s3["trips"] / s_def["trips"] - 1) * 100,
                "stops_total_def": int(o_def["trips"][:, 3].sum()), "stops_total_grp": int(o3["trips"][:, 3].sum())},
    "redraw": {"n_sets": N_SETS, "seed": SEED,
               "arr_diff_min": float(sdf.arr_diff.min()), "arr_diff_max": float(sdf.arr_diff.max()),
               "arr_diff_mean": float(sdf.arr_diff.mean()), "n_arr_shorter": int((sdf.arr_diff < 0).sum()),
               "wait_grp_min": float(sdf.wait_grp.min()), "wait_grp_max": float(sdf.wait_grp.max()),
               "incar_grp_min": float(sdf.incar_grp.min()), "incar_grp_max": float(sdf.incar_grp.max())},
    "author_check": {"group3_wait": 10.56, "group3_incar": 19.00, "group3_arr": 36.50, "group2_wait": 19.11, "group4_wait": 7.17,
                     "default_wait": 5.483, "default_arr": 37.19, "default_stops_mean": 3.521},
}
main["group3_B"]["stops_total"] = main["diff3_B"]["stops_total_grp"]

# data：場の朝の人ごと（既定と、まとめる3つ）
recs = []; kk = 0
for d, (t, de) in enumerate(M):
    n = len(t)
    recs.append(pd.DataFrame({"day": d + 1, "time_s": t / 10, "to_floor": de,
                              "wait_s_def": o_def["wait"][kk:kk + n] / 10, "arrive_s_def": o_def["arr"][kk:kk + n] / 10,
                              "wait_s_grp3": o3["wait"][kk:kk + n] / 10, "arrive_s_grp3": o3["arr"][kk:kk + n] / 10}))
    kk += n
pd.concat(recs).to_csv(DATA / "field_morning_grouping.csv", index=False, float_format="%.1f")

# 図1：待ちとかごの中の時間（積み上げ）
sub = df[(df.reading != "A")].reset_index(drop=True)
lab = ["既定"] + [f"まとめる\n（{k}つ）" for k in KS]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
x = np.arange(len(sub))
ax.bar(x, sub.wait_mean, color=ORANGE, label="1階の待ち（乗れるまで）")
ax.bar(x, sub.dep_mean - sub.wait_mean, bottom=sub.wait_mean, color=GRAY, label="乗ってから出発まで")
ax.bar(x, sub.incar_mean, bottom=sub.dep_mean, color=LIGHT, label="かごの中（出発から着くまで）")
for i, v in enumerate(sub.arr_mean):
    ax.text(i, v + 0.8, f"着くまで\n{v:.3f}秒", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("平均（秒）")
ax.set_ylim(0, sub.arr_mean.max() * 1.22); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("行き先でまとめる決まりと、着くまでの時間の内わけ（朝、30日）")
save(fig, "a1724_breakdown.png", SRC)

# 図2：1回の止まる階の数と、1人あたりの止まる階の数
fig, ax = plt.subplots(figsize=(7.0, 4.2))
b = ax.bar(x, sub.stops_mean, color=BLUE, width=0.6)
for i, v in enumerate(sub.stops_mean):
    ax.text(i, v + 0.05, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("1回の上りで止まる階の数（平均）")
ax.set_ylim(0, sub.stops_mean.max() * 1.18)
ax.set_title("行き先でまとめると、1回の上りで止まる階の数は減る（朝、30日）")
save(fig, "a1724_stops.png", SRC)

# 図3：行き先の階ごとの着くまでの差
fig, ax = plt.subplots(figsize=(7.0, 4.2))
cols = [ORANGE if v > 0 else BLUE for v in fdf.arr_diff]
ax.bar(fdf.floor, fdf.arr_diff, color=cols, width=0.65)
ax.axhline(0, color=INK, lw=0.8)
for f, v in zip(fdf.floor, fdf.arr_diff):
    ax.text(f, v + (0.3 if v > 0 else -0.3), f"{v:+.3f}", ha="center", va="bottom" if v > 0 else "top", fontsize=7.5)
ax.set_xticks(fdf.floor); ax.set_xticklabels([f"{f}階" for f in fdf.floor])
lo, hi = fdf.arr_diff.min(), fdf.arr_diff.max()
ax.set_ylim(min(lo * 1.3, -1), max(hi * 1.3, 1))
ax.set_ylabel("着くまでの差（秒、まとめる3つ − 既定）")
ax.set_title("行き先の階ごとの、着くまでの時間の差（朝、30日）")
save(fig, "a1724_by_floor.png", SRC)

print("run_sec", round(time.time() - t0, 1))
with open(RES / "a1724_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ("diff3_B", "redraw")}, ensure_ascii=False, indent=0))
print(df[["rule", "reading", "wait_mean", "incar_mean", "arr_mean", "stops_mean", "trips", "riders_mean", "wait_p90", "share_wait_ge30_pct", "stops_per_person"]].to_string())
print(fdf.round(2).to_string())
