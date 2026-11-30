"""1722 昼の上下がまざる時間の待ちを、朝の1周の時間から「1周÷台数÷2」で見込むと、どれだけ外れるのか？"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, simulate_morning, simulate_noon, draw_morning_day, draw_noon_day,
                    save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS)

SEED = 1722
N_SETS = 20
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場 seed 1713、作り直し seed 1722）"
t0 = time.time()


def qpt(x, p):
    """小さい順に並べて累積の割合が初めて p 以上になる値"""
    s = np.sort(np.asarray(x))
    k = int(np.ceil(p * len(s) - 1e-12)) - 1
    return float(s[max(k, 0)])


def morning_summary(o):
    w = o["wait"] / 10; tr = o["trips"]
    cyc = (tr[:, 1] - tr[:, 0]) / 10
    return {"wait_mean": float(w.mean()), "share_wait_pos_pct": float((w > 0).mean() * 100),
            "share_wait_ge30_pct": float((w >= 30).mean() * 100), "wait_max": float(w.max()),
            "dep_mean": float(o["dep"].mean() / 10), "arr_mean": float(o["arr"].mean() / 10),
            "trips": int(len(tr)), "riders_mean": float(tr[:, 2].mean()), "stops_mean": float(tr[:, 3].mean()),
            "top_mean": float(tr[:, 4].mean()), "cycle_mean": float(cyc.mean())}


def noon_summary(o):
    w = o["wait"] / 10
    up = o["org"] == 1; dn = o["dest"] == 1; it = ~(up | dn)
    return {"wait_mean": float(w.mean()), "share_wait0_pct": float((w == 0).mean() * 100),
            "share_wait_ge30_pct": float((w >= 30).mean() * 100),
            "wait_p50": qpt(w, 0.5), "wait_p90": qpt(w, 0.9), "wait_max": float(w.max()),
            "arr_mean": float(o["arr"].mean() / 10), "stops_per_day": float(o["stops"].mean()),
            "wait_up_from1": float(w[up].mean()), "wait_down_to1": float(w[dn].mean()),
            "wait_between": float(w[it].mean()),
            "n_up_from1": int(up.sum()), "n_down_to1": int(dn.sum()), "n_between": int(it.sum())}


F = make_field()
m0 = F["morning"][0]; n0 = F["noon"][0]
field_vals = {
    "morning_day1_first3_time_s": [round(float(v) / 10, 1) for v in m0[0][:3]],
    "morning_day1_first3_dest": [int(v) for v in m0[1][:3]],
    "morning_day1_dest_sum": int(m0[1].sum()),
    "noon_day1_first3_time_s": [round(float(v) / 10, 1) for v in n0[0][:3]],
    "noon_day1_first3_org": [int(v) for v in n0[1][:3]],
    "noon_day1_first3_dest": [int(v) for v in n0[2][:3]],
    "peak_day1_in_peak": int(((F["peak"][0][0] >= 24000) & (F["peak"][0][0] < 30000)).sum()),
}

# ---- 4台（既定）----
om = simulate_morning(F["morning"]); ms = morning_summary(om)
on = simulate_noon(F["noon"]); ns = noon_summary(on)
est = ms["cycle_mean"] / 4 / 2
est_incl8 = (ms["cycle_mean"] + 8.0) / 4 / 2
main = {
    "morning_4cars": ms, "noon_4cars": ns,
    "estimate_cycle_div_cars_div2": est,
    "estimate_with_lobby_8s": est_incl8,
    "actual_over_estimate": ns["wait_mean"] / est,
    "under_pct": (ns["wait_mean"] - est) / ns["wait_mean"] * 100,
    "share_noon_wait_gt_estimate_pct": float((on["wait"] / 10 > est).mean() * 100),
}

# ---- かごの台数を変える ----
rows = []
for nc in (3, 4, 5, 6):
    if nc == 4:
        a, b = ms, ns
    else:
        a = morning_summary(simulate_morning(F["morning"], ncars=nc))
        b = noon_summary(simulate_noon(F["noon"], ncars=nc))
    e = a["cycle_mean"] / nc / 2
    rows.append({"cars": nc, "morning_cycle_mean": a["cycle_mean"], "morning_wait_mean": a["wait_mean"],
                 "estimate": e, "noon_wait_mean": b["wait_mean"], "noon_wait_up_from1": b["wait_up_from1"],
                 "noon_wait_down_to1": b["wait_down_to1"], "noon_wait_between": b["wait_between"],
                 "actual_over_estimate": b["wait_mean"] / e, "noon_stops_per_day": b["stops_per_day"]})
cars_df = pd.DataFrame(rows)
cars_df.to_csv(RES / "cars.csv", index=False)

# ---- 作り直し（種1722、場と同じ作り方の朝30日→昼30日を1組とする）----
rng = np.random.default_rng(SEED)
srows = []
for s in range(N_SETS):
    md = [draw_morning_day(rng) for _ in range(DAYS)]
    nd = [draw_noon_day(rng) for _ in range(DAYS)]
    a = morning_summary(simulate_morning(md)); b = noon_summary(simulate_noon(nd))
    e = a["cycle_mean"] / 8
    srows.append({"set": s + 1, "morning_cycle_mean": a["cycle_mean"], "estimate": e,
                  "noon_wait_mean": b["wait_mean"], "actual_over_estimate": b["wait_mean"] / e})
sets_df = pd.DataFrame(srows)
sets_df.to_csv(RES / "redraw_sets.csv", index=False)
main["redraw"] = {"n_sets": N_SETS, "seed": SEED,
                  "estimate_min": float(sets_df.estimate.min()), "estimate_max": float(sets_df.estimate.max()),
                  "noon_wait_min": float(sets_df.noon_wait_mean.min()), "noon_wait_max": float(sets_df.noon_wait_mean.max()),
                  "ratio_min": float(sets_df.actual_over_estimate.min()), "ratio_max": float(sets_df.actual_over_estimate.max()),
                  "ratio_mean": float(sets_df.actual_over_estimate.mean())}

# ---- data ----
recs = []
k = 0
for d, (t, o_, de) in enumerate(F["noon"]):
    n = len(t)
    recs.append(pd.DataFrame({"day": d + 1, "time_s": t / 10, "from_floor": o_, "to_floor": de,
                              "wait_s": on["wait"][k:k + n] / 10, "arrive_s": on["arr"][k:k + n] / 10}))
    k += n
pd.concat(recs).to_csv(DATA / "field_noon_4cars.csv", index=False, float_format="%.1f")

check = {"author": {"morning_wait_mean": 5.483, "morning_share_wait_pos_pct": 47.39, "morning_share_ge30_pct": 2.57,
                    "morning_wait_max": 54.5, "morning_dep_mean": 11.78, "morning_arr_mean": 37.19, "trips": 5988,
                    "riders_mean": 4.409, "stops_mean": 3.521, "top_mean": 9.865, "cycle_mean": 60.99,
                    "noon_wait_mean": 12.638, "noon_share_ge30_pct": 10.36, "noon_arr_mean": 35.94,
                    "noon_stops_per_day": 919.5, "noon_wait_up_from1": 10.85, "noon_wait_down_to1": 13.97,
                    "estimate": 7.62},
         "field_values": field_vals}
main["field_check"] = check
main["author_noon_over_estimate"] = 12.638 / est
main["author_noon_over_author_estimate"] = 12.638 / (60.99 / 8)
main["noon_minus_author_s"] = ns["wait_mean"] - 12.638

# ---- 図1：見込みと昼の実際（人の分け方ごと）----
fig, ax = plt.subplots(figsize=(7.4, 4.2))
labels = ["見込み\n（朝の1周÷4÷2）", "昼の全員", "1階から上る人", "上の階から\n1階へ下る人", "階どうしの人"]
vals = [est, ns["wait_mean"], ns["wait_up_from1"], ns["wait_down_to1"], ns["wait_between"]]
cols = [GRAY, ORANGE, LIGHT, LIGHT, LIGHT]
bars = ax.bar(labels, vals, color=cols, width=0.62)
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 0.25, f"{v:.3f}秒", ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, max(vals) * 1.18); ax.set_ylabel("平均の待ち（秒）")
ax.set_title("朝の1周から出した見込みと、昼の待ちの平均（かご4台、30日）")
save(fig, "a1722_estimate_vs_noon.png", SRC)

# ---- 図2：台数ごと ----
fig, ax = plt.subplots(figsize=(7.0, 4.2))
x = np.arange(len(cars_df)); wdt = 0.36
b1 = ax.bar(x - wdt / 2, cars_df.estimate, wdt, color=GRAY, label="見込み（朝の1周÷台数÷2）")
b2 = ax.bar(x + wdt / 2, cars_df.noon_wait_mean, wdt, color=ORANGE, label="昼の待ちの平均（実際）")
for bb, vv in ((b1, cars_df.estimate), (b2, cars_df.noon_wait_mean)):
    for b_, v in zip(bb, vv):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.3, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels([f"{c}台" for c in cars_df.cars])
ax.set_ylabel("秒"); ax.set_ylim(0, cars_df.noon_wait_mean.max() * 1.2)
ax.legend(frameon=False, fontsize=9)
ax.set_title("かごの台数を変えたときの見込みと昼の実際（30日）")
save(fig, "a1722_by_cars.png", SRC)

# ---- 図3：昼の待ちの分かれ方 ----
w = on["wait"] / 10
fig, ax = plt.subplots(figsize=(7.0, 4.2))
bins = np.arange(0, 142, 4)
ax.hist(w, bins=bins, color=LIGHT, edgecolor="white")
ax.axvline(est, color=INK, lw=1.2, ls="--"); ax.text(30, ax.get_ylim()[1] * 0.92, f"破線：見込み {est:.3f}秒", fontsize=9)
ax.axvline(ns["wait_mean"], color=ORANGE, lw=1.4); ax.text(30, ax.get_ylim()[1] * 0.82, f"実線：実際の平均 {ns['wait_mean']:.3f}秒", fontsize=9, color=ORANGE)
ax.set_xlabel("昼の待ち（秒、4秒ごと）"); ax.set_ylabel("人数（30日の合計）")
ax.set_title("昼の待ちの分かれ方（かご4台、30日・22,200人）")
save(fig, "a1722_noon_wait_hist.png", SRC)

print("run_sec", round(time.time() - t0, 1))
with open(RES / "a1722_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ("estimate_cycle_div_cars_div2", "actual_over_estimate", "under_pct", "redraw")}, ensure_ascii=False))
