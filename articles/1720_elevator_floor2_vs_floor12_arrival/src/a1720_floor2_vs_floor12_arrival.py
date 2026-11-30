"""1720 2階に行く人と12階に行く人で、乗ってから着くまでの時間は何倍違い、全員の平均の「着くまで」はどの階の人の時間に近いのか（エレベーターの待ち）

企画77の共通の場（種1713）：架空の事務所の建物（12階、2〜12階に各80人）、エレベーター4台（定員16人、1階分2.0秒、
止まると扉6.0秒＋1人1.0秒）、朝 8:00〜9:00 に1階から上る880人×30日、1階で最初の人が乗ってから8.0秒で出発。
行き先の階ごとに、待ち（乗れるまで）・乗ってから出発まで・かごの中の時間（出発から着くまで）・着くまでの時間を数える。
確かめ：出発までの時間 4.0・16.0秒、かご3台・5台、場面の乱数（種1720）で同じ作り方の30日分を200組作り直す。
"""
import json
import math
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    run_morning, gen_morning, r3, pct, FLOOR, TOP)

SEED = 1720
SRC = "出典：架空の建物とエレベーター（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1720）"
FLOORS = list(range(2, TOP + 1))
N_SETS = 200


def q(x, p):
    """小さい順に並べて、累積の割合が初めて p 以上になる値"""
    s = np.sort(np.asarray(x))
    return s[max(int(math.ceil(p * len(s))) - 1, 0)]


def by_floor(rec):
    rows = []
    b2d = rec["to_dep"] - rec["wait"]
    b2a = rec["to_arr"] - rec["wait"]
    for f in FLOORS:
        m = rec["dest"] == f
        rows.append({"floor": f, "n": int(m.sum()),
                     "wait_mean_s": r3(rec["wait"][m].mean() / 10),
                     "board_to_dep_mean_s": r3(b2d[m].mean() / 10),
                     "in_car_mean_s": r3(rec["in_car"][m].mean() / 10),
                     "board_to_arr_mean_s": r3(b2a[m].mean() / 10),
                     "to_arr_mean_s": r3(rec["to_arr"][m].mean() / 10),
                     "to_arr_p10_s": round(float(q(rec["to_arr"][m], 0.1)) / 10, 1),
                     "to_arr_p50_s": round(float(q(rec["to_arr"][m], 0.5)) / 10, 1),
                     "to_arr_p90_s": round(float(q(rec["to_arr"][m], 0.9)) / 10, 1),
                     "in_car_move_only_s": round((f - 1) * FLOOR / 10, 1),
                     "in_car_min_s": round(float(rec["in_car"][m].min()) / 10, 1),
                     "in_car_max_s": round(float(rec["in_car"][m].max()) / 10, 1)})
    return pd.DataFrame(rows)


def overall(rec):
    return {"to_arr_mean_s": r3(rec["to_arr"].mean() / 10), "to_arr_mean_raw_s": float(rec["to_arr"].mean() / 10),
            "to_arr_p50_s": round(float(q(rec["to_arr"], 0.5)) / 10, 1),
            "in_car_mean_s": r3(rec["in_car"].mean() / 10), "wait_mean_s": r3(rec["wait"].mean() / 10),
            "board_to_arr_mean_s": r3((rec["to_arr"] - rec["wait"]).mean() / 10),
            "dest_mean": r3(rec["dest"].mean())}


def nearest(tab, col, value):
    d = (tab[col] - value).abs()
    k = int(d.idxmin())
    return {"floor": int(tab.loc[k, "floor"]), "floor_value_s": float(tab.loc[k, col]), "gap_s": r3(d[k])}


def ratios(tab):
    a, b = tab.set_index("floor").loc[2], tab.set_index("floor").loc[12]
    return {"in_car_12_over_2": r3(b["in_car_mean_s"] / a["in_car_mean_s"]),
            "board_to_arr_12_over_2": r3(b["board_to_arr_mean_s"] / a["board_to_arr_mean_s"]),
            "to_arr_12_over_2": r3(b["to_arr_mean_s"] / a["to_arr_mean_s"]),
            "wait_12_over_2": r3(b["wait_mean_s"] / a["wait_mean_s"])}


def main():
    t0 = time.time()
    F = make_field()
    field_check, (rec, trips), _ = check_field(F)
    tab = by_floor(rec)
    tab.to_csv(RES / "by_floor.csv", index=False)
    ov = overall(rec)
    near = {"to_arr": nearest(tab, "to_arr_mean_s", ov["to_arr_mean_s"]),
            "in_car": nearest(tab, "in_car_mean_s", ov["in_car_mean_s"]),
            "board_to_arr": nearest(tab, "board_to_arr_mean_s", ov["board_to_arr_mean_s"])}
    # 全員の着くまでの平均を下回る人の割合（中央値との比べ）
    share_below_mean = pct((rec["to_arr"] < rec["to_arr"].mean()).mean())
    # かごの中の時間の内わけ（12階）：移動 22.0秒と、途中の階で止まった分
    m12 = rec["dest"] == 12
    stop_part_12 = r3(rec["in_car"][m12].mean() / 10 - 22.0)

    # ---- 確かめ：出発までの時間・かごの台数を変える（場の1組） ----
    alt = {}
    for lab, kw in [("hold_4s", {"hold": 40}), ("hold_16s", {"hold": 160}), ("cars_3", {"ncars": 3}),
                    ("cars_5", {"ncars": 5})]:
        r2, _ = run_morning(F["morning"], **kw)
        t2 = by_floor(r2)
        o2 = overall(r2)
        alt[lab] = {"ratios": ratios(t2), "overall": o2, "nearest_to_arr": nearest(t2, "to_arr_mean_s", o2["to_arr_mean_s"]),
                    "to_arr_2_s": float(t2.loc[0, "to_arr_mean_s"]), "to_arr_7_s": float(t2.loc[5, "to_arr_mean_s"]),
                    "to_arr_12_s": float(t2.loc[10, "to_arr_mean_s"]),
                    "in_car_12_s": float(t2.loc[10, "in_car_mean_s"])}

    # ---- 200組（場面の乱数 種1720、場の生成器とは別） ----
    rng = np.random.default_rng(SEED)
    srows = []
    for s_i in range(N_SETS):
        r2, _ = run_morning(gen_morning(rng))
        t2 = by_floor(r2)
        o2 = overall(r2)
        rt = ratios(t2)
        srows.append({"set": s_i + 1, "to_arr_all_s": o2["to_arr_mean_raw_s"],
                      "to_arr_2_s": float(t2.loc[0, "to_arr_mean_s"]), "to_arr_7_s": float(t2.loc[5, "to_arr_mean_s"]),
                      "to_arr_12_s": float(t2.loc[10, "to_arr_mean_s"]), "in_car_12_s": float(t2.loc[10, "in_car_mean_s"]),
                      "in_car_12_over_2": rt["in_car_12_over_2"], "to_arr_12_over_2": rt["to_arr_12_over_2"],
                      "board_to_arr_12_over_2": rt["board_to_arr_12_over_2"],
                      "nearest_floor": nearest(t2, "to_arr_mean_s", o2["to_arr_mean_s"])["floor"]})
    sets = pd.DataFrame(srows)
    sets.round(6).to_csv(RES / "sets200.csv", index=False)
    s_sum = {c: {"min": r3(sets[c].min()), "max": r3(sets[c].max())} for c in
             ["to_arr_all_s", "to_arr_2_s", "to_arr_7_s", "to_arr_12_s", "in_car_12_s", "in_car_12_over_2",
              "to_arr_12_over_2", "board_to_arr_12_over_2"]}
    s_sum["nearest_floor_counts"] = {int(k): int(v) for k, v in sets["nearest_floor"].value_counts().sort_index().items()}

    # ---- データ ----
    day = np.concatenate([np.full(len(t), k + 1) for k, (t, _) in enumerate(F["morning"])])
    pd.DataFrame({"day": day, "arrive_tick": rec["t"], "dest": rec["dest"], "wait_tick": rec["wait"],
                  "to_dep_tick": rec["to_dep"], "to_arr_tick": rec["to_arr"]}).to_csv(DATA / "field_morning_people.csv", index=False)

    out = {"field_check": field_check, "overall": ov, "ratios": ratios(tab), "nearest_floor": near,
           "share_below_overall_mean_pct": share_below_mean, "floor12_in_car_minus_move_22s": stop_part_12,
           "alternatives": alt, "sets200": s_sum}
    with open(RES / "a1720_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：階ごとの内わけ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(FLOORS))
    a = tab["wait_mean_s"].to_numpy(); b = tab["board_to_dep_mean_s"].to_numpy(); c = tab["in_car_mean_s"].to_numpy()
    ax.bar(x, a, color=LIGHT, label="待ち（乗れるまで）")
    ax.bar(x, b, bottom=a, color=GRAY, label="乗ってから出発まで")
    ax.bar(x, c, bottom=a + b, color=BLUE, label="かごの中（出発から着くまで）")
    for xi, v in zip(x, tab["to_arr_mean_s"]):
        ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.axhline(ov["to_arr_mean_s"], color=ORANGE, lw=1.2, ls="--")
    ax.text(-0.4, ov["to_arr_mean_s"] + 1.0, f"全員の平均 {ov['to_arr_mean_s']:.3f}秒", color=ORANGE,
            ha="left", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{f}階" for f in FLOORS])
    ax.set_ylabel("着くまでの平均（秒）"); ax.set_ylim(0, 70)
    ax.set_title("行き先の階ごとの、1階に着いてから行き先の階に着くまで")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1720_by_floor.png", SRC)

    # ---- 図2：かごの中の時間と、移動だけの時間 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(x, tab["in_car_move_only_s"], color=LIGHT, label="移動だけ（階の差×2.0秒）")
    ax.bar(x, tab["in_car_mean_s"] - tab["in_car_move_only_s"], bottom=tab["in_car_move_only_s"], color=BLUE,
           label="途中の階で止まった分")
    for xi, v in zip(x, tab["in_car_mean_s"]):
        ax.text(xi, v + 0.6, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{f}階" for f in FLOORS])
    ax.set_ylabel("かごの中の時間の平均（秒）"); ax.set_ylim(0, 56)
    ax.set_title("上の階ほど、移動に加えて途中で止まる時間がたまる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1720_in_car.png", SRC)

    # ---- 図3：一人ひとりの着くまでの時間の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(0, 125, 2.5)
    ax.hist(rec["to_arr"] / 10, bins=bins, color=LIGHT, edgecolor="white")
    for f, c_ in [(2, GREEN), (7, BLUE), (12, INK)]:
        v = float(tab.set_index("floor").loc[f, "to_arr_mean_s"])
        ax.axvline(v, color=c_, lw=1.2)
        ax.text(v + 0.8, ax.get_ylim()[1] * (0.92 if f != 7 else 0.80), f"{f}階の平均\n{v:.1f}秒", color=c_, fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(ov["to_arr_mean_s"], color=ORANGE, lw=1.2, ls="--")
    ax.text(ov["to_arr_mean_s"] + 0.8, ax.get_ylim()[1] * 0.62, f"全員の平均\n{ov['to_arr_mean_s']:.1f}秒", color=ORANGE,
            fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlabel("1階に着いてから行き先の階に着くまで（秒）"); ax.set_ylabel("人数（30日の合計）")
    ax.set_title("全員の平均は、まん中の7階の人の平均とほぼ重なる")
    save(fig, "a1720_people_hist.png", SRC)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
