"""1719 待ち時間を「乗れるまで」「出発するまで」「着くまで」のどれで数えるかで、1階で扉を閉めるまでの時間の良し悪しはどう入れかわるのか（エレベーターの待ち）

企画77の共通の場（種1713）：架空の事務所の建物（12階、2〜12階に各80人）、エレベーター4台（定員16人、1階分2.0秒、
止まると扉6.0秒＋1人1.0秒）、朝 8:00〜9:00 に1階から上る880人×30日。
1階では、最初の人が乗ってから決まった時間で扉を閉めて出発する（16人になればその時刻に出発）。
出発までの時間を 4.0・8.0・16.0秒（共通の場は8.0秒）にして、待ち時間を3つの数え方で数える。
 ①乗れるまで（既定）：1階に着いてから、かごに乗った時刻まで
 ②出発するまで：乗ったかごが1階を出る時刻まで
 ③着くまで：行き先の階にかごが着いた時刻まで
確かめ：出発までの時間を 0〜20秒（2秒きざみ）に変える、場面の乱数（種1719）で同じ作り方の30日分を200組作り直す。
"""
import json
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    run_morning, gen_morning, r3, pct)

SEED = 1719
SRC = "出典：架空の建物とエレベーター（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1719）"
HOLDS = [40, 80, 160]                       # 刻み（0.1秒）
CURVE = list(range(0, 201, 20))             # 0〜20秒、2秒きざみ
DEFS = [("wait", "乗れるまで"), ("to_dep", "出発するまで"), ("to_arr", "着くまで")]
N_SETS = 200


def q(x, p):
    """小さい順に並べて、累積の割合が初めて p 以上になる値"""
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(p * len(s))) - 1, 0)]


def summary(rec, trips):
    out = {}
    for key, _ in DEFS:
        v = rec[key]
        out[key] = {"mean_s": r3(v.mean() / 10), "mean_raw_s": float(v.mean() / 10),
                    "p50_s": round(float(q(v, 0.5)) / 10, 1), "p90_s": round(float(q(v, 0.9)) / 10, 1),
                    "ge30_pct": pct((v >= 300).mean())}
    out["in_car_mean_s"] = r3(rec["in_car"].mean() / 10)
    out["board_to_dep_mean_s"] = r3((rec["to_dep"] - rec["wait"]).mean() / 10)
    out["wait_zero_pct"] = pct((rec["wait"] == 0).mean())
    out["trips"] = int(len(trips))
    out["load_mean"] = r3(trips[:, 3].mean())
    out["stops_mean"] = r3(trips[:, 4].mean())
    out["cycle_mean_s"] = r3((trips[:, 2] - trips[:, 1]).mean() / 10)
    return out


def main():
    t0 = time.time()
    F = make_field()
    field_check, _, _ = check_field(F)
    days = F["morning"]

    # ---- 場の1組：4.0・8.0・16.0秒 ----
    main_res, recs = {}, {}
    for h in HOLDS:
        rec, tr = run_morning(days, hold=h)
        recs[h] = rec
        main_res[f"hold_{h / 10:.0f}s"] = summary(rec, tr)
    best = {}
    for key, _ in DEFS:
        vals = {h: recs[h][key].mean() for h in HOLDS}
        best[key] = f"{min(vals, key=vals.get) / 10:.0f}s"

    # ---- 出発までの時間を 0〜20秒に ----
    rows = []
    for h in CURVE:
        rec, tr = run_morning(days, hold=h)
        s = summary(rec, tr)
        rows.append({"hold_s": h / 10, "wait_mean_s": s["wait"]["mean_s"], "to_dep_mean_s": s["to_dep"]["mean_s"],
                     "to_arr_mean_s": s["to_arr"]["mean_s"], "wait_p90_s": s["wait"]["p90_s"],
                     "to_dep_p90_s": s["to_dep"]["p90_s"], "to_arr_p90_s": s["to_arr"]["p90_s"],
                     "in_car_mean_s": s["in_car_mean_s"], "board_to_dep_mean_s": s["board_to_dep_mean_s"],
                     "wait_zero_pct": s["wait_zero_pct"], "trips": s["trips"], "load_mean": s["load_mean"],
                     "stops_mean": s["stops_mean"], "cycle_mean_s": s["cycle_mean_s"]})
    curve = pd.DataFrame(rows)
    curve.to_csv(RES / "hold_curve.csv", index=False)
    curve_best = {k: float(curve.loc[curve[f"{k}_mean_s"].idxmin(), "hold_s"]) for k, _ in DEFS}

    # ---- 200組（場面の乱数 種1719、場の生成器とは別） ----
    rng = np.random.default_rng(SEED)
    srows = []
    for s_i in range(N_SETS):
        d = gen_morning(rng)
        row = {"set": s_i + 1}
        for h in HOLDS:
            rec, _ = run_morning(d, hold=h)
            for key, _ in DEFS:
                row[f"{key}_{h / 10:.0f}s"] = float(rec[key].mean() / 10)
        srows.append(row)
    sets = pd.DataFrame(srows)
    sets.round(6).to_csv(RES / "sets200.csv", index=False)
    sets_sum = {}
    for key, _ in DEFS:
        a, b, c = sets[f"{key}_4s"], sets[f"{key}_8s"], sets[f"{key}_16s"]
        diff = c - a
        sets_sum[key] = {"mean_4s": r3(a.mean()), "mean_8s": r3(b.mean()), "mean_16s": r3(c.mean()),
                         "diff_16_minus_4_min": r3(diff.min()), "diff_16_minus_4_max": r3(diff.max()),
                         "sets_16_shorter_than_4": int((c < a).sum()),
                         "sets_order_16_8_4": int(((c < b) & (b < a)).sum()),
                         "sets_order_4_8_16": int(((a < b) & (b < c)).sum())}

    # ---- データ：場の1組の人ごとの記録（刻み＝0.1秒） ----
    day = np.concatenate([np.full(len(t), k + 1) for k, (t, _) in enumerate(days)])
    df = pd.DataFrame({"day": day, "arrive_tick": recs[80]["t"], "dest": recs[80]["dest"]})
    for h in HOLDS:
        lab = f"{h / 10:.0f}s"
        df[f"wait_{lab}"] = recs[h]["wait"]; df[f"to_dep_{lab}"] = recs[h]["to_dep"]; df[f"to_arr_{lab}"] = recs[h]["to_arr"]
    df.to_csv(DATA / "field_morning_by_hold.csv", index=False)

    out = {"field_check": field_check, "main": main_res, "best_of_3": best, "curve_best_hold_s": curve_best,
           "sets200": sets_sum, "n_people": int(len(recs[80]["t"])), "run_sec_note": "run_sec は status に書く"}
    with open(RES / "a1719_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：3つの数え方 × 3つの出発までの時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w = 0.26
    cols = [LIGHT, BLUE, ORANGE]
    for j, h in enumerate(HOLDS):
        vals = [main_res[f"hold_{h / 10:.0f}s"][k]["mean_s"] for k, _ in DEFS]
        xs = np.arange(3) + (j - 1) * w
        ax.bar(xs, vals, width=w, color=cols[j], label=f"出発まで {h / 10:.1f}秒")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.5, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{lab}" for _, lab in DEFS])
    ax.set_ylabel("平均（秒）"); ax.set_ylim(0, 46)
    ax.set_title("待ちを数える終わりの時点で、短い出発と長い出発の良し悪しが入れかわる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1719_three_definitions.png", SRC)

    # ---- 図2：出発までの時間 0〜20秒 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (key, lab), c in zip(DEFS, [BLUE, GREEN, ORANGE]):
        ax.plot(curve["hold_s"], curve[f"{key}_mean_s"], marker="o", color=c, label=lab)
    ax.set_xlabel("1階で最初の人が乗ってから出発するまでの時間（秒）")
    ax.set_ylabel("平均（秒）"); ax.set_ylim(0, None)
    ax.set_xticks(curve["hold_s"])
    ax.set_title("乗れるまでは長く待つほど短く、出発・着くまでは長く待つほど長い")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1719_hold_curve.png", SRC)

    # ---- 図3：200組の、16秒と4秒の差 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, ((key, lab), c) in enumerate(zip(DEFS, [BLUE, GREEN, ORANGE])):
        diff = (sets[f"{key}_16s"] - sets[f"{key}_4s"]).to_numpy()
        jit = ((np.arange(len(diff)) % 7) - 3) * 0.05
        ax.scatter(diff, j + jit, s=9, color=c, alpha=0.6)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks(range(3)); ax.set_yticklabels([lab for _, lab in DEFS])
    ax.set_xlabel("出発まで16.0秒の平均 − 4.0秒の平均（秒）。左なら16秒が短い")
    ax.set_title(f"作り直した{N_SETS}組（1組＝30日）でも、数え方ごとの向きは全組で同じ")
    save(fig, "a1719_sets200_diff.png", SRC)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
