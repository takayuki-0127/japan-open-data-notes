"""1717 1周の時間を「行き先の階の平均」と「止まる階の数の平均」で見込むと、いちばん上の階まで行く分と降りる分をどれだけ読み落とすのか（企画77 場面5）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, make_mornings, sim_mornings, check_field, noon_summary, save, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED = 1717          # 場面の乱数（場を作った生成器とは別）
SETS = 200
FL = 11
LS = list(range(1, 17))
MEAN_FLOOR = 7       # 行き先の階の平均（2〜12階の真ん中）
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1717）"


def estimate(stops_mean):
    """見込み（秒）＝4.0秒×（行き先の階の平均7−1）＋6.0秒×（止まる階の数の平均）"""
    return 4.0 * (MEAN_FLOOR - 1) + 6.0 * stops_mean


def parts(T):
    """1周（秒）を、上り下り・扉・降りる人に分ける（1回ごとに 4.0×(いちばん上−1)＋6.0×止まる階＋1.0×乗った人数）"""
    top, stops, riders, cyc = T[:, 5].astype(float), T[:, 4].astype(float), T[:, 3].astype(float), T[:, 6] / 10
    d = {"cycle_mean_s": float(cyc.mean()), "top_mean": float(top.mean()), "stops_mean": float(stops.mean()),
         "riders_mean": float(riders.mean()), "trips": int(len(T)),
         "move_s": float(4.0 * (top.mean() - 1)), "door_s": float(6.0 * stops.mean()), "alight_s": float(riders.mean())}
    d["identity_gap_s"] = float(d["cycle_mean_s"] - (d["move_s"] + d["door_s"] + d["alight_s"]))
    d["estimate_s"] = estimate(d["stops_mean"])
    d["gap_s"] = d["cycle_mean_s"] - d["estimate_s"]
    d["gap_pct_of_actual"] = d["gap_s"] / d["cycle_mean_s"] * 100
    d["top_extra_s"] = 4.0 * (d["top_mean"] - MEAN_FLOOR)
    d["top_extra_share_pct"] = d["top_extra_s"] / d["gap_s"] * 100
    d["alight_share_pct"] = d["alight_s"] / d["gap_s"] * 100
    return d


def formula_L(L):
    """行き先が11階から同じ割合のとき、L 人の回のいちばん上の階・止まる階の数・1周（秒）の平均と見込み"""
    stops = FL * (1 - (10 / 11) ** L)
    top = 12 - sum((m / FL) ** L for m in range(1, FL))
    cyc = 4.0 * (top - 1) + 6.0 * stops + 1.0 * L
    est = estimate(stops)
    return {"L": L, "top": top, "stops": stops, "cycle_s": cyc, "estimate_s": est, "gap_s": cyc - est,
            "gap_pct_of_actual": (cyc - est) / cyc * 100, "top_extra_s": 4.0 * (top - MEAN_FLOOR), "alight_s": float(L)}


def main():
    t0 = time.time()
    F = make_field()
    P, T = sim_mornings(F["morning"])
    fc = check_field(F, P, T)
    noon = noon_summary(F["noon"])
    noon_exp = {"noon_wait_mean_s": (12.638, 3), "noon_wait_ge30_pct": (10.36, 2), "noon_to_arr_mean_s": (35.94, 2),
                "noon_stops_per_day": (919.5, 1)}
    noon_check = {k: {"expected": v, "got": noon[k], "match": bool(round(noon[k], dg) == v)} for k, (v, dg) in noon_exp.items()}

    base = parts(T)
    base["rider_dest_mean"] = float(P["dest"].mean())
    # 1回ごとの見込みとの差（その回の止まる階の数で見込んだとき）
    est_trip = 4.0 * (MEAN_FLOOR - 1) + 6.0 * T[:, 4]
    gap_trip = T[:, 6] / 10 - est_trip
    base["trip_gap_min_s"] = float(gap_trip.min()); base["trip_gap_max_s"] = float(gap_trip.max())
    j = int(np.argmin(gap_trip))
    base["trip_gap_min_example"] = {"riders": int(T[j, 3]), "stops": int(T[j, 4]), "top": int(T[j, 5]),
                                    "cycle_s": float(T[j, 6] / 10), "estimate_s": float(est_trip[j])}
    base["trip_share_under_estimate_pct"] = float((gap_trip > 0).mean() * 100)
    base["trip_share_top_ge_10_pct"] = float((T[:, 5] >= 10).mean() * 100)

    # 乗る人数ごと（式と場の回）
    rows = []
    for L in LS:
        f = formula_L(L)
        m = T[:, 3] == L
        f["field_trips"] = int(m.sum())
        f["field_cycle_s"] = float((T[m, 6] / 10).mean()) if m.any() else None
        f["field_top"] = float(T[m, 5].mean()) if m.any() else None
        rows.append(f)

    # 決まりを変えた場の朝
    conds = []
    for name, kw in (("cars3", {"n_cars": 3}), ("cars4", {}), ("cars5", {"n_cars": 5}), ("cars6", {"n_cars": 6}),
                     ("depart4", {"depart": 40}), ("depart16", {"depart": 160})):
        if name == "cars4":
            d = dict(base)
        else:
            P2, T2 = sim_mornings(F["morning"], **kw)
            d = parts(T2)
        d["name"] = name
        conds.append(d)

    # 作り直し：同じ作り方の朝30日分を200組（場面の種1717）
    rng = np.random.default_rng(SEED)
    rs = []
    for s in range(SETS):
        _, Ts = sim_mornings(make_mornings(rng))
        d = parts(Ts)
        rs.append({k: d[k] for k in ("cycle_mean_s", "estimate_s", "gap_s", "gap_pct_of_actual", "top_mean",
                                     "stops_mean", "riders_mean", "top_extra_share_pct")})
    rdf = pd.DataFrame(rs)
    resim = {"sets": SETS, "seed": SEED, **{f"{k}_{a}": float(getattr(rdf[k], a)()) for k in rdf.columns for a in ("min", "max", "mean")}}

    # データ・結果
    pd.DataFrame(T, columns=["day", "car", "depart_tick", "riders", "stops", "top_floor", "cycle_tick"]).assign(
        car=lambda d: d["car"].map(lambda c: "ABCDEF"[c])).to_csv(DATA / "field_morning_trips.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "by_riders.csv", index=False)
    pd.DataFrame(conds).to_csv(RES / "conditions.csv", index=False)
    rdf.to_csv(RES / "resim_sets.csv", index=False)
    out = {"field_check": fc, "noon_check": noon_check, "base": base, "by_riders": rows, "conditions": conds,
           "resim": resim}
    (RES / "a1717_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：見込みと実際の1周の内訳
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    est_parts = [("上り下り（平均の階7まで）", 4.0 * (MEAN_FLOOR - 1), LIGHT), ("扉（止まる階の数×6.0秒）", base["door_s"], BLUE)]
    act_parts = est_parts + [("いちばん上の階までの残り", base["top_extra_s"], ORANGE), ("降りる人（1人1.0秒）", base["alight_s"], GREEN)]
    for x, ps in ((0, est_parts), (1, act_parts)):
        b = 0
        for lab, v, c in ps:
            ax.bar(x, v, bottom=b, color=c, width=0.55, label=lab if x == 1 else None)
            ax.text(x, b + v / 2, f"{v:.3f}", ha="center", va="center", fontsize=9, color=INK)
            b += v
        ax.text(x, b + 1.2, f"{b:.3f}秒", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["見込み", "場の朝の実際（平均）"])
    ax.set_ylim(0, 75); ax.set_ylabel("1周の時間（秒）")
    ax.set_title("1周の見込みは、いちばん上の階の分と降りる人の分が抜ける")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1717_cycle_parts.png", SRC)

    # 図2：乗る人数ごとの1周
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    Lx = np.array(LS)
    ax.plot(Lx, [r["cycle_s"] for r in rows], color=ORANGE, lw=2.2, label="実際の1周（式）")
    ax.plot(Lx, [r["estimate_s"] for r in rows], color=BLUE, lw=2.2, label="見込み（平均の階7と止まる階の数）")
    ax.scatter(Lx, [r["field_cycle_s"] for r in rows], color=ORANGE, s=[max(10, min(80, r["field_trips"] / 8)) for r in rows],
               zorder=3, edgecolor="white", label="場の朝のかごの回の平均（点の大きさ＝回の数）")
    for L in (1, 8, 16):
        r = rows[L - 1]
        ax.annotate(f"差 {r['gap_s']:.3f}秒", (L, r["cycle_s"]), textcoords="offset points",
                    xytext=(22, -14) if L == 1 else (0, 9), ha="center", fontsize=8.5)
    ax.set_xlim(0.5, 16.5); ax.set_ylim(0, 125); ax.set_xticks(LS)
    ax.set_xlabel("1回の上りに乗った人数（人）"); ax.set_ylabel("1周の時間（秒）")
    ax.set_title("乗る人数が多い回ほど、見込みとの差が広がる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1717_cycle_by_riders.png", SRC)

    # 図3：決まりを変えた朝の見込みと実際
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = {"cars3": "3台", "cars4": "4台・8.0秒\n（既定）", "cars5": "5台", "cars6": "6台", "depart4": "出発4.0秒", "depart16": "出発16.0秒"}
    x = np.arange(len(conds))
    ax.bar(x - 0.2, [c["estimate_s"] for c in conds], width=0.4, color=BLUE, label="見込み")
    ax.bar(x + 0.2, [c["cycle_mean_s"] for c in conds], width=0.4, color=ORANGE, label="実際の1周の平均")
    for i, c in enumerate(conds):
        ax.text(i + 0.2, c["cycle_mean_s"] + 1, f"{c['gap_pct_of_actual']:.2f}%\n少なく見込む", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([labs[c["name"]] for c in conds], fontsize=9)
    ax.set_ylim(0, 100); ax.set_ylabel("1周の時間（秒）")
    ax.set_title("かごの台数・出発までの時間を変えた朝の、見込みと実際")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    save(fig, "a1717_conditions.png", SRC)

    print(json.dumps({"run_sec": round(time.time() - t0, 1), "field_ok": all(v["match"] for v in fc.values())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
