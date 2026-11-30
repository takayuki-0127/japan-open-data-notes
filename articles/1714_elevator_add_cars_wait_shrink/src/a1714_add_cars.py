"""A1714 かごを4台から5台・6台に足すと、朝の待ちはどれだけ縮み、何台目から縮み方が小さくなるのか"""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, sim_morning, check_field, run_morning, gen_morning_day, first_ge, save, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, DAYS, TOP)

SCENE_SEED = 1714
NCARS = [3, 4, 5, 6]
SRC = "出典：架空の事務所の建物とエレベーター（作成者が置いた値。共通の場 seed 1713、作り直しは seed 1714）"


def metrics(r):
    w, d, a, tr = r["wait"], r["depart"], r["arrive"], r["trips"]
    return {"wait_mean": float(w.mean()), "share_gt0_pct": float((w > 0).mean() * 100),
            "share_ge30_pct": float((w >= 30).mean() * 100), "wait_q90": first_ge(w, 0.9), "wait_max": float(w.max()),
            "depart_mean": float(d.mean()), "arrive_mean": float(a.mean()), "incar_mean": float((a - d).mean()),
            "board_to_depart_mean": float((d - w).mean()),
            "trips": int(len(tr)), "riders_mean": float(tr[:, 3].mean()), "stops_mean": float(tr[:, 4].mean()),
            "top_mean": float(tr[:, 5].mean()), "cycle_mean": float(tr[:, 6].mean() / 10),
            "full_trips_pct": float((tr[:, 3] >= 16).mean() * 100),
            "no_open_time_share_pct": float(r["no_open_share"].mean() * 100)}


def one_set(days):
    return [float(run_morning(days, nc)["wait"].mean()) for nc in NCARS]


def main():
    field = make_field()
    out = {"field_check": check_field(field)}
    fm = {}
    for nc in NCARS + [7]:
        fm[str(nc)] = metrics(run_morning(field["morning"], nc))
    out["field"] = fm
    steps = {}
    for a, b in zip(NCARS[:-1], NCARS[1:]):
        x, y = fm[str(a)], fm[str(b)]
        steps[f"{a}to{b}"] = {"wait_cut_s": x["wait_mean"] - y["wait_mean"],
                              "wait_cut_pct": (x["wait_mean"] - y["wait_mean"]) / x["wait_mean"] * 100,
                              "ge30_cut_pt": x["share_ge30_pct"] - y["share_ge30_pct"],
                              "arrive_cut_s": x["arrive_mean"] - y["arrive_mean"],
                              "incar_cut_s": x["incar_mean"] - y["incar_mean"]}
    steps["6to7"] = {"wait_cut_s": fm["6"]["wait_mean"] - fm["7"]["wait_mean"],
                     "arrive_cut_s": fm["6"]["arrive_mean"] - fm["7"]["arrive_mean"]}
    out["field_steps"] = steps
    pd.DataFrame(fm).T.to_csv(RES / "field_by_cars.csv", index_label="cars")
    # 作り直した200組（場面の種1714、場とは別の生成器。組ごとに30日分の朝）
    rng = np.random.default_rng(SCENE_SEED)
    sets = [[gen_morning_day(rng) for _ in range(DAYS)] for _ in range(200)]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(one_set, sets, chunksize=10))
    sdf = pd.DataFrame(res, columns=[f"cars{nc}" for nc in NCARS]); sdf.index = range(1, 201)
    sdf["cut34"] = sdf["cars3"] - sdf["cars4"]; sdf["cut45"] = sdf["cars4"] - sdf["cars5"]; sdf["cut56"] = sdf["cars5"] - sdf["cars6"]
    sdf.to_csv(RES / "sets200.csv", index_label="set")
    out["sets200"] = {c: {"mean": float(sdf[c].mean()), "min": float(sdf[c].min()), "max": float(sdf[c].max()),
                          "q05": first_ge(sdf[c], 0.05), "q95": first_ge(sdf[c], 0.95)} for c in sdf.columns}
    out["sets200"]["order_cut34_gt_cut45_gt_cut56_sets"] = int(((sdf["cut34"] > sdf["cut45"]) & (sdf["cut45"] > sdf["cut56"])).sum())
    out["sets200"]["cut45_over_cut34_min"] = float((sdf["cut45"] / sdf["cut34"]).min())
    out["sets200"]["cut45_over_cut34_max"] = float((sdf["cut45"] / sdf["cut34"]).max())
    out["sets200"]["cut56_over_cut45_min"] = float((sdf["cut56"] / sdf["cut45"]).min())
    out["sets200"]["cut56_over_cut45_max"] = float((sdf["cut56"] / sdf["cut45"]).max())
    # 頑健性：各階の人数 60・100人（場面の生成器で200組のあとに30日ずつ）
    rob = {}
    for per in (60, 100):
        days = [gen_morning_day(rng, per * (TOP - 1)) for _ in range(DAYS)]
        rob[str(per)] = {str(nc): metrics(run_morning(days, nc)) for nc in NCARS}
    rob["80"] = {str(nc): fm[str(nc)] for nc in NCARS}
    out["robust_per_floor"] = rob
    out["robust_steps"] = {per: {f"{a}to{b}": rob[per][str(a)]["wait_mean"] - rob[per][str(b)]["wait_mean"]
                                 for a, b in zip(NCARS[:-1], NCARS[1:])} for per in ("60", "80", "100")}
    with open(RES / "a1714_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    # かごの回の記録（場の朝・台数ごと）
    rows = []
    for nc in NCARS:
        for day, (t, f) in enumerate(field["morning"], 1):
            *_, tr, _ = sim_morning(t, f, nc)
            for x in tr:
                rows.append((nc, day, "ABCDEF"[x[0]], *[int(v) for v in x[1:]]))
    pd.DataFrame(rows, columns=["cars", "day", "car", "open_tick", "depart_tick", "riders", "stops", "top_floor", "cycle_ticks"]).to_csv(
        DATA / "field_trips_by_cars.csv", index=False)

    # 図1：台数ごとの平均の待ち（場）と200組の幅
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    vals = [fm[str(nc)]["wait_mean"] for nc in NCARS]
    lo = [out["sets200"][f"cars{nc}"]["min"] for nc in NCARS]; hi = [out["sets200"][f"cars{nc}"]["max"] for nc in NCARS]
    ax.bar(range(4), vals, color=[LIGHT, BLUE, LIGHT, LIGHT])
    ax.errorbar(range(4), vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none", ecolor=INK, capsize=5, lw=1)
    for i, v in enumerate(vals):
        ax.text(i, hi[i] + 0.3, f"{v:.3f}秒", ha="center", fontsize=9)
    for i, (a, b) in enumerate(zip(NCARS[:-1], NCARS[1:])):
        cut = steps[f"{a}to{b}"]["wait_cut_s"]
        ax.text(i + 0.5, 14.6, f"{a}→{b}台\n−{cut:.3f}秒", ha="center", color=ORANGE, fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{nc}台" for nc in NCARS]); ax.set_ylim(0, 16)
    ax.set_ylabel("朝の平均の待ち（秒）"); ax.set_title("かごを1台足すごとの朝の待ち（棒は場の30日、線は作り直した200組の幅）", fontsize=11.5, pad=28)
    save(fig, "a1714_wait_by_cars.png", SRC, y=-0.06)
    # 図2：着くまでの内訳
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    wv = np.array([fm[str(nc)]["wait_mean"] for nc in NCARS])
    lb = np.array([fm[str(nc)]["board_to_depart_mean"] for nc in NCARS])
    ic = np.array([fm[str(nc)]["incar_mean"] for nc in NCARS])
    ax.bar(range(4), wv, color=ORANGE, label="乗れるまでの待ち")
    ax.bar(range(4), lb, bottom=wv, color=LIGHT, label="乗ってから1階を出るまで")
    ax.bar(range(4), ic, bottom=wv + lb, color=BLUE, label="1階を出てから着くまで（かごの中）")
    for i in range(4):
        ax.text(i, wv[i] + lb[i] + ic[i] + 0.8, f"{wv[i]+lb[i]+ic[i]:.2f}秒", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{nc}台" for nc in NCARS]); ax.set_ylim(0, 58)
    ax.set_ylabel("秒（26,400人の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("1階に来てから行き先の階に着くまでの内訳（場の30日）", fontsize=12)
    save(fig, "a1714_arrive_breakdown.png", SRC, y=-0.06)
    # 図3：各階の人数を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for per, col, lab in [("60", GRAY, "各階60人（660人）"), ("80", BLUE, "各階80人（880人・場）"), ("100", ORANGE, "各階100人（1,100人）")]:
        v = [rob[per][str(nc)]["wait_mean"] for nc in NCARS]
        ax.plot(NCARS, v, marker="o", color=col, label=lab)
        for x, y in zip(NCARS, v):
            yy = {"60": 0.1, "80": 1.3, "100": 2.5}[per] if x == 6 else y + 0.4
            ax.text(x + 0.07, yy, f"{y:.2f}", fontsize=8.5, color=col)
    ax.set_xticks(NCARS); ax.set_xticklabels([f"{nc}台" for nc in NCARS]); ax.set_ylim(0, 25)
    ax.set_ylabel("朝の平均の待ち（秒）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("各階の人数を変えても、3台→4台の縮みがいちばん大きい", fontsize=12)
    save(fig, "a1714_robust_per_floor.png", SRC, y=-0.06)


if __name__ == "__main__":
    main()
