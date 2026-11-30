"""1716 1回の上りに乗る人数が8人・12人・16人のとき、かごは何階に止まり、止まる階の数はなぜ人数に比例しないのか（企画77 場面4）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, make_mornings, sim_mornings, check_field, noon_summary, save, RES, DATA,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, TOP)

SEED = 1716          # 場面の乱数（場を作った生成器とは別）
SETS = 200
LS = list(range(1, 17))
FL = 11              # 行き先の階の数（2〜12階）
SRC = "出典：架空の事務所の建物（作成者が置いた値。共通の場は乱数 seed 1713、作り直しは seed 1716）"


def expected_stops(L, p):
    """行き先の割合 p（2〜12階）で L 人乗ったときの、止まる階の数の平均＝Σ(1−(1−p)の L 乗)"""
    p = np.asarray(p, dtype=float)
    return float(np.sum(1 - (1 - p) ** L))


def stops_dist(L, m=FL):
    """行き先が m 階から同じ割合のとき、L 人で止まる階の数がちょうど k になる割合（k＝0〜m）"""
    d = np.zeros(m + 1); d[0] = 1.0
    for _ in range(L):
        nd = np.zeros(m + 1)
        for k in range(m + 1):
            if d[k] == 0:
                continue
            nd[k] += d[k] * k / m
            if k < m:
                nd[k + 1] += d[k] * (m - k) / m
        d = nd
    return d


def q_point(dist, q):
    """累積の割合が初めて q 以上になる値（整数の量は整数のまま）"""
    c = np.cumsum(dist)
    return int(np.argmax(c >= q - 1e-12))


def by_L(T):
    out = {}
    for L in LS:
        m = T[:, 3] == L
        s = T[m, 4].astype(float)
        n = int(m.sum())
        out[L] = {"n": n, "mean": float(s.mean()) if n else None,
                  "sd": float(s.std(ddof=1)) if n > 1 else None}
    return out


def main():
    t0 = time.time()
    F = make_field()
    P, T = sim_mornings(F["morning"])
    fc = check_field(F, P, T)
    noon = noon_summary(F["noon"])
    noon_exp = {"noon_wait_mean_s": 12.638, "noon_wait_ge30_pct": 10.36, "noon_to_arr_mean_s": 35.94,
                "noon_stops_per_day": 919.5}
    noon_check = {k: {"expected": v, "got": noon[k], "match": bool(round(noon[k], 3 if k == "noon_wait_mean_s" else 2 if k != "noon_stops_per_day" else 1) == v)}
                  for k, v in noon_exp.items()}

    # 式
    p_eq = np.full(FL, 1 / FL)
    formula = []
    for L in LS:
        s = expected_stops(L, p_eq)
        formula.append({"L": L, "stops": s, "proportional": min(L, FL), "stops_per_rider": s / L,
                        "new_floor_share_of_Lth_pct": (10 / 11) ** (L - 1) * 100,
                        "riders_sharing_floor": L - s})
    fdict = {r["L"]: r for r in formula}
    dists = {}
    for L in (8, 12, 16):
        d = stops_dist(L)
        k = np.arange(FL + 1)
        mean = float((d * k).sum()); sd = float(np.sqrt((d * k * k).sum() - mean ** 2))
        dists[L] = {"share_pct": [float(x * 100) for x in d], "mean": mean, "sd": sd,
                    "q10": q_point(d, 0.1), "q50": q_point(d, 0.5), "q90": q_point(d, 0.9)}

    # 場の朝のかごの回（既定：4台・出発8.0秒）
    fb = by_L(T)
    field_rows = []
    for L in LS:
        r = fb[L]
        se = r["sd"] / np.sqrt(r["n"]) if r["sd"] is not None else None
        diff = r["mean"] - fdict[L]["stops"] if r["mean"] is not None else None
        field_rows.append({"L": L, "trips": r["n"], "trip_share_pct": r["n"] / len(T) * 100,
                           "mean_stops": r["mean"], "formula": fdict[L]["stops"], "diff": diff,
                           "se_from_formula_sd": None, "diff_over_se": None})
    # 振れの目安は式の分布の標準偏差÷√回数
    for row in field_rows:
        L = row["L"]
        d = stops_dist(L); k = np.arange(FL + 1)
        mu = (d * k).sum(); sd = np.sqrt((d * k * k).sum() - mu ** 2)
        if row["trips"] > 0 and sd > 0:
            row["se_from_formula_sd"] = float(sd / np.sqrt(row["trips"]))
            row["diff_over_se"] = float(row["diff"] / row["se_from_formula_sd"])
    full_trips = int((T[:, 3] == 16).sum())

    # 置き方を変えた場の朝（かご3台、出発16.0秒）
    variants = {}
    for name, kw in (("cars3", {"n_cars": 3}), ("depart16", {"depart": 160})):
        P2, T2 = sim_mornings(F["morning"], **kw)
        b = by_L(T2)
        variants[name] = {"trips": int(len(T2)), "wait_mean_s": float(P2["wait"].mean() / 10), "riders_mean": float(T2[:, 3].mean()),
                          "stops_mean": float(T2[:, 4].mean()),
                          "by_L": {L: {"n": b[L]["n"], "mean": b[L]["mean"], "formula": fdict[L]["stops"]}
                                   for L in (8, 12, 16)}}

    # 作り直し：同じ作り方の30日分を200組（場面の種1716）
    rng = np.random.default_rng(SEED)
    pooled = {L: [0, 0.0] for L in LS}
    set_means = {L: [] for L in (8, 12, 16)}
    riders_means = []
    for s in range(SETS):
        days = make_mornings(rng)
        _, Ts = sim_mornings(days)
        riders_means.append(float(Ts[:, 3].mean()))
        for L in LS:
            m = Ts[:, 3] == L
            pooled[L][0] += int(m.sum()); pooled[L][1] += float(Ts[m, 4].sum())
            if L in set_means and m.any():
                set_means[L].append(float(Ts[m, 4].mean()))
    resim = {"sets": SETS, "seed": SEED,
             "pooled": {L: {"trips": pooled[L][0], "mean_stops": pooled[L][1] / pooled[L][0],
                            "formula": fdict[L]["stops"]} for L in LS},
             "set_mean_range": {L: {"min": min(v), "max": max(v), "sets_with_trip": len(v)} for L, v in set_means.items()},
             "riders_mean_range": [min(riders_means), max(riders_means)]}

    # 置き方を変えた行き先の割合（式だけ）
    w_b = np.array([1.0] * 6 + [2.0] * 5); w_b /= w_b.sum()          # 2〜7階：8〜12階＝1：2
    w_c = np.array([0.7 / 10] * 10 + [0.3])                           # 12階だけ3割、ほかは同じ割合
    skew = {}
    for name, p in (("equal", p_eq), ("upper_double", w_b), ("top30", w_c)):
        skew[name] = {"p": [float(x) for x in p],
                      "stops": {L: expected_stops(L, p) for L in (8, 12, 16)}}

    # データ
    pd.DataFrame(T, columns=["day", "car", "depart_tick", "riders", "stops", "top_floor", "cycle_tick"]).assign(
        car=lambda d: d["car"].map(lambda c: "ABCDEF"[c])).to_csv(DATA / "field_morning_trips.csv", index=False)
    pd.DataFrame(field_rows).to_csv(RES / "field_trips_by_riders.csv", index=False)
    pd.DataFrame(formula).to_csv(RES / "formula_by_riders.csv", index=False)

    out = {"field_check": fc, "noon_check": noon_check, "formula": formula, "dists": dists,
           "field_by_L": field_rows, "field_full_trips": full_trips, "field_trips": int(len(T)),
           "field_full_share_pct": full_trips / len(T) * 100,
           "field_share_L_le3_pct": float((T[:, 3] <= 3).mean() * 100),
           "ratio_16_over_8": fdict[16]["stops"] / fdict[8]["stops"],
           "ratio_12_over_8": fdict[12]["stops"] / fdict[8]["stops"],
           "variants": variants, "resim": resim, "skew": skew}
    (RES / "a1716_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：乗る人数ごとの止まる階の数
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    Lx = np.array(LS)
    ax.plot(Lx, [min(L, FL) for L in LS], color=GRAY, ls="--", lw=1.2, label="人数に比例（11階で頭打ち）")
    ax.plot(Lx, [fdict[L]["stops"] for L in LS], color=BLUE, lw=2.2, label="式 11×(1−(10/11)の L 乗)")
    fm = [r["mean_stops"] for r in field_rows]
    ax.scatter(Lx, fm, color=ORANGE, s=[max(10, min(80, r["trips"] / 8)) for r in field_rows], zorder=3,
               label="場の朝のかごの回の平均（点の大きさ＝回の数）")
    for L in (8, 12, 16):
        ax.annotate(f"{fdict[L]['stops']:.3f}", (L, fdict[L]["stops"]), textcoords="offset points", xytext=(-10, 10),
                    fontsize=9, color=BLUE)
    ax.set_xlabel("1回の上りに乗った人数 L（人）"); ax.set_ylabel("止まる階の数（階）")
    ax.set_ylim(0, 12); ax.set_xlim(0.5, 16.5); ax.set_xticks(LS)
    ax.set_title("乗る人数が2倍でも、止まる階の数は2倍にならない")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a1716_stops_by_riders.png", SRC)

    # 図2：L 人目が新しい階を増やす割合
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    v = [fdict[L]["new_floor_share_of_Lth_pct"] for L in LS]
    ax.bar(Lx, v, color=[ORANGE if L in (8, 12, 16) else LIGHT for L in LS])
    for L in (1, 8, 12, 16):
        ax.text(L, v[L - 1] + 1.5, f"{v[L - 1]:.2f}%", ha="center", fontsize=8.5)
    ax.set_ylim(0, 110); ax.set_xticks(LS)
    ax.set_xlabel("乗った順番（L 人目）"); ax.set_ylabel("止まる階が1つ増える割合（%）")
    ax.set_title("L 人目が、まだだれも行かない階へ行く割合（式どおり）")
    save(fig, "a1716_new_floor_share.png", SRC)

    # 図3：止まる階の数の分布
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    k = np.arange(FL + 1)
    for j, (L, c) in enumerate(((8, LIGHT), (12, BLUE), (16, ORANGE))):
        ax.bar(k + (j - 1) * 0.27, dists[L]["share_pct"], width=0.27, color=c, label=f"{L}人")
    ax.set_xticks(k); ax.set_xlim(0.5, 11.5); ax.set_ylim(0, 45)
    ax.set_xlabel("止まる階の数（階）"); ax.set_ylabel("割合（%）")
    ax.set_title("乗る人数ごとの止まる階の数の分かれ方（式どおり）")
    ax.legend(frameon=False)
    save(fig, "a1716_stops_distribution.png", SRC)

    print(json.dumps({"run_sec": round(time.time() - t0, 1), "field_ok": all(v["match"] for v in fc.values()),
                      "noon": noon_check}, ensure_ascii=False))


if __name__ == "__main__":
    main()
