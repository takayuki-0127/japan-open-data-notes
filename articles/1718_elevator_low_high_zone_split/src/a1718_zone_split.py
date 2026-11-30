"""1718 低い階（2〜7階）用に2台、高い階（8〜12階）用に2台と分けると、待ちとかごの中の時間はそれぞれどう変わり、着くまでの時間は縮むのか（企画77 場面6）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, make_mornings, sim_mornings, morning_summary, check_field, noon_summary, save, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, TOP)

SEED = 1718          # 場面の乱数（場を作った生成器とは別）
SETS = 200
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1718）"


def split_groups(border):
    """A・B は 2〜border 階、C・D は border+1〜12 階だけを受け持つ"""
    return [([0, 1], set(range(2, border + 1))), ([2, 3], set(range(border + 1, TOP + 1)))]


def summ(P, T, border=7):
    d = morning_summary(P, T)
    for name, m in (("low", P["dest"] <= border), ("high", P["dest"] > border)):
        d[f"{name}_n"] = int(m.sum())
        for k in ("wait", "to_dep", "in_car", "to_arr"):
            d[f"{name}_{k}_mean_s"] = float(P[k][m].mean() / 10)
        d[f"{name}_wait_ge30_pct"] = float((P["wait"][m] >= 300).mean() * 100)
    d["wait_q90_s"] = float(np.sort(P["wait"])[int(np.ceil(0.9 * len(P["wait"]))) - 1] / 10)
    d["to_arr_q90_s"] = float(np.sort(P["to_arr"])[int(np.ceil(0.9 * len(P["to_arr"]))) - 1] / 10)
    return d


def main():
    t0 = time.time()
    F = make_field()
    P0, T0 = sim_mornings(F["morning"])
    fc = check_field(F, P0, T0)
    noon = noon_summary(F["noon"])
    noon_exp = {"noon_wait_mean_s": (12.638, 3), "noon_wait_ge30_pct": (10.36, 2), "noon_to_arr_mean_s": (35.94, 2),
                "noon_stops_per_day": (919.5, 1)}
    noon_check = {k: {"expected": v, "got": noon[k], "match": bool(round(noon[k], dg) == v)} for k, (v, dg) in noon_exp.items()}

    P1, T1 = sim_mornings(F["morning"], groups=split_groups(7))
    base = summ(P0, T0); split = summ(P1, T1)
    # 受け持ちごとのかごの回
    for d, T in ((base, T0), (split, T1)):
        for name, cs in (("AB", (0, 1)), ("CD", (2, 3))):
            m = np.isin(T[:, 1], cs)
            d[f"trips_{name}"] = int(m.sum())
            d[f"riders_mean_{name}"] = float(T[m, 3].mean())
            d[f"stops_mean_{name}"] = float(T[m, 4].mean())
            d[f"cycle_mean_s_{name}"] = float(T[m, 6].mean() / 10)
    diff = {k: split[k] - base[k] for k in base if isinstance(base[k], float)}
    m8 = P1["dest"] == 8
    split["floor8_in_car_min_s"] = float(P1["in_car"][m8].min() / 10)
    split["floor8_in_car_max_s"] = float(P1["in_car"][m8].max() / 10)

    # 行き先の階ごと
    floors = []
    for f in range(2, TOP + 1):
        row = {"floor": f}
        for lab, P in (("base", P0), ("split", P1)):
            m = P["dest"] == f
            for k in ("wait", "in_car", "to_arr"):
                row[f"{lab}_{k}_s"] = float(P[k][m].mean() / 10)
        row["to_arr_diff_s"] = row["split_to_arr_s"] - row["base_to_arr_s"]
        floors.append(row)

    # 置き方を変えた分け方（場の朝）
    borders = []
    for b in (6, 7, 8):
        Pb, Tb = sim_mornings(F["morning"], groups=split_groups(b))
        s = summ(Pb, Tb, border=b)
        s0 = summ(P0, T0, border=b)
        borders.append({"border": b, "low_floors": f"2〜{b}", "high_floors": f"{b + 1}〜12",
                        "wait_mean_s": s["wait_mean_s"], "in_car_mean_s": s["in_car_mean_s"], "to_arr_mean_s": s["to_arr_mean_s"],
                        "to_arr_diff_s": s["to_arr_mean_s"] - s0["to_arr_mean_s"],
                        "low_wait_mean_s": s["low_wait_mean_s"], "high_wait_mean_s": s["high_wait_mean_s"],
                        "low_to_arr_diff_s": s["low_to_arr_mean_s"] - s0["low_to_arr_mean_s"],
                        "high_to_arr_diff_s": s["high_to_arr_mean_s"] - s0["high_to_arr_mean_s"],
                        "low_share_pct": s["low_n"] / (s["low_n"] + s["high_n"]) * 100})

    # 作り直し：同じ作り方の朝30日分を200組（場面の種1718）、同じ朝で分けない・分けるをくらべる
    rng = np.random.default_rng(SEED)
    rs = []
    for k in range(SETS):
        days = make_mornings(rng)
        a = summ(*sim_mornings(days)); b = summ(*sim_mornings(days, groups=split_groups(7)))
        rs.append({"set": k, "base_wait": a["wait_mean_s"], "split_wait": b["wait_mean_s"],
                   "base_in_car": a["in_car_mean_s"], "split_in_car": b["in_car_mean_s"],
                   "base_to_arr": a["to_arr_mean_s"], "split_to_arr": b["to_arr_mean_s"],
                   "to_arr_diff": b["to_arr_mean_s"] - a["to_arr_mean_s"],
                   "low_to_arr_diff": b["low_to_arr_mean_s"] - a["low_to_arr_mean_s"],
                   "high_to_arr_diff": b["high_to_arr_mean_s"] - a["high_to_arr_mean_s"]})
    rdf = pd.DataFrame(rs)
    resim = {"sets": SETS, "seed": SEED,
             **{f"{c}_{a}": float(getattr(rdf[c], a)()) for c in rdf.columns if c != "set" for a in ("min", "max", "mean")},
             "share_split_shorter_pct": float((rdf["to_arr_diff"] < 0).mean() * 100),
             "share_low_shorter_pct": float((rdf["low_to_arr_diff"] < 0).mean() * 100),
             "share_high_shorter_pct": float((rdf["high_to_arr_diff"] < 0).mean() * 100)}

    # データ・結果
    keep = ["day", "t", "dest", "board", "dep", "arr"]
    df = pd.DataFrame({k: P0[k] for k in keep}).rename(columns={"board": "board_base", "dep": "dep_base", "arr": "arr_base"})
    df["board_split"] = P1["board"]; df["dep_split"] = P1["dep"]; df["arr_split"] = P1["arr"]
    df.to_csv(DATA / "field_morning_people_base_vs_split.csv", index=False)
    pd.DataFrame(floors).to_csv(RES / "by_floor.csv", index=False)
    pd.DataFrame(borders).to_csv(RES / "borders.csv", index=False)
    rdf.to_csv(RES / "resim_sets.csv", index=False)
    out = {"field_check": fc, "noon_check": noon_check, "base": base, "split": split, "diff_split_minus_base": diff,
           "by_floor": floors, "borders": borders, "resim": resim}
    (RES / "a1718_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：待ち・かごの中・着くまで
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    labs = ["乗れるまでの待ち", "1階で出発を待つ分", "かごの中", "着くまで（合計）"]
    b0 = [base["wait_mean_s"], base["to_dep_mean_s"] - base["wait_mean_s"], base["in_car_mean_s"], base["to_arr_mean_s"]]
    b1 = [split["wait_mean_s"], split["to_dep_mean_s"] - split["wait_mean_s"], split["in_car_mean_s"], split["to_arr_mean_s"]]
    x = np.arange(4)
    ax.bar(x - 0.2, b0, width=0.4, color=LIGHT, label="分けない（4台で全部の階）")
    ax.bar(x + 0.2, b1, width=0.4, color=ORANGE, label="分ける（2〜7階に2台、8〜12階に2台）")
    for i in range(4):
        ax.text(i - 0.2, b0[i] + 0.6, f"{b0[i]:.3f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, b1[i] + 0.6, f"{b1[i]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 45); ax.set_ylabel("1人あたりの平均（秒）")
    ax.set_title("分けると待ちは延び、かごの中は縮み、着くまではほぼ同じ")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1718_wait_incar_arrive.png", SRC)

    # 図2：行き先の階ごとの着くまで
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    fx = np.arange(2, TOP + 1)
    ax.plot(fx, [r["base_to_arr_s"] for r in floors], color=BLUE, marker="o", lw=2, label="分けない")
    ax.plot(fx, [r["split_to_arr_s"] for r in floors], color=ORANGE, marker="o", lw=2, label="分ける")
    ax.axvline(7.5, color=GRAY, ls="--", lw=1)
    ax.text(7.6, 4, "ここから上は高い階用の2台", fontsize=8.5, color=GRAY)
    ax.set_xticks(fx); ax.set_ylim(0, 70)
    ax.set_xlabel("行き先の階"); ax.set_ylabel("着くまでの時間の平均（秒）")
    ax.set_title("行き先の階ごとの、来てから着くまでの時間")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1718_arrive_by_floor.png", SRC)

    # 図3：200組の着くまでの差
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    v = rdf["to_arr_diff"].to_numpy()
    edges = np.round(np.arange(np.floor(v.min() * 10) / 10, np.ceil(v.max() * 10) / 10 + 0.1, 0.1), 1)
    ax.hist(v, bins=edges, color=LIGHT, edgecolor="white")
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(diff["to_arr_mean_s"], color=ORANGE, lw=2, label=f"場の朝 {diff['to_arr_mean_s']:+.3f}秒")
    ax.set_xlabel("分ける−分けない（着くまでの平均、秒）"); ax.set_ylabel("組の数")
    ax.set_title("200組の朝で、分けたときの着くまでの差")
    ax.legend(frameon=False)
    save(fig, "a1718_resim_arrive_diff.png", SRC)

    print(json.dumps({"run_sec": round(time.time() - t0, 1), "field_ok": all(v["match"] for v in fc.values())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
