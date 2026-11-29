"""1594 2つの部署の車の組を、1Lあたりの距離の平均で比べるか、100kmあたりの燃料の平均で比べるか（架空のデータ）

企画67の共通の場（a1594_fleet.py）の20台・1年の給油の記録から、車ごとの燃費（km/L）と100kmあたりの燃料（L/100km）を出す。
車を2つの部署に分け、①km/L の平均、②L/100km の平均、③部署の距離の合計÷燃料の合計（合計の燃費）で、どちらの部署が良いかを比べる。
③を「部署全体で同じ距離を走るのに要る燃料」の答えとし、①②の順が③と入れかわる割合を数える。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1594_fleet import CARS, CITY, K_TRUE, draw_driving, run_year

SEED = 1594
REPS = 1000
SRC = "出典：架空の会社の車20台の1年の給油の記録（作成者が置いた燃費・使い方・満タンの誤差からの乱数、seed 1594）"
SUB = np.arange(12, 20)   # 郊外の便 M〜T
CIT = np.arange(0, 12)    # 街中の配送 A〜L
EX1 = ["M", "N", "Q", "S", "T"]; EX2 = ["O", "P", "R"]


def bipartitions(idx):
    """idx の車を2つの組に分ける全部の分け方（先頭の車を組1に固定、組2が空でないもの）"""
    n = len(idx); out = []
    for m in range(2 ** (n - 1) - 1):
        a = np.zeros(n, bool); a[0] = True
        for i in range(n - 1):
            if m >> i & 1:
                a[i + 1] = True
        out.append(a)
    return np.array(out)


def compare(o, idx, masks):
    """分け方ごと・回ごとに、3つの比べ方で組1が良いか"""
    km, f = o["rec_km"][:, idx], o["rec_fuel"][:, idx]
    r = km / f; l100 = 100 * f / km
    A = masks.astype(float).T; B = (~masks).astype(float).T
    na, nb = A.sum(0), B.sum(0)
    pooled1, pooled2 = (km @ A) / (f @ A), (km @ B) / (f @ B)
    m1, m2 = (r @ A) / na, (r @ B) / nb
    l1, l2 = (l100 @ A) / na, (l100 @ B) / nb
    # 距離で重みを付けた L/100km の平均（＝合計の燃料÷合計の距離×100）
    w1, w2 = ((l100 * km) @ A) / (km @ A), ((l100 * km) @ B) / (km @ B)
    P = pooled1 > pooled2
    return {"kmpl_mean_disagree": (m1 > m2) != P, "l100_mean_disagree": (l1 < l2) != P,
            "l100_wmean_disagree": (w1 < w2) != P,
            "l100_mean_gap_pct": 100 * np.abs(l1 - 100 / pooled1) / (100 / pooled1),
            "kmpl_mean_gap_pct": 100 * np.abs(m1 - pooled1) / pooled1}


def summarize(name, o, idx, masks, note):
    c = compare(o, idx, masks)
    per_split = c["kmpl_mean_disagree"].mean(0)
    return {"case": name, "note": note, "cars": len(idx), "splits": int(len(masks)),
            "kmpl_mean_disagree_pct": float(100 * c["kmpl_mean_disagree"].mean()),
            "l100_mean_disagree_pct": float(100 * c["l100_mean_disagree"].mean()),
            "l100_wmean_disagree_pct": float(100 * c["l100_wmean_disagree"].mean()),
            "splits_kmpl_disagree_any": int((per_split > 0).sum()),
            "splits_l100_disagree_any": int((c["l100_mean_disagree"].mean(0) > 0).sum()),
            "splits_kmpl_disagree_majority": int((per_split > 0.5).sum()),
            "splits_l100_disagree_majority": int((c["l100_mean_disagree"].mean(0) > 0.5).sum()),
            "l100_mean_gap_pct_max": float(c["l100_mean_gap_pct"].max()),
            "l100_mean_gap_pct_median": float(np.median(c["l100_mean_gap_pct"])),
            "kmpl_mean_gap_pct_median": float(np.median(c["kmpl_mean_gap_pct"]))}


def main():
    rng = np.random.default_rng(SEED)
    drv = draw_driving(rng, REPS)
    base = run_year(drv, keep_rep0=True)

    # 例の2つの部署
    km, f = base["rec_km"], base["rec_fuel"]
    r = km / f; l100 = 100 * f / km
    ex_rows = []
    for name, cars in [("部署1", EX1), ("部署2", EX2)]:
        ix = [CARS.index(c) for c in cars]
        pooled = km[:, ix].sum(1) / f[:, ix].sum(1)
        ex_rows.append({"dept": name, "cars": "・".join(cars), "true_kmpl_running_mean": float(K_TRUE[ix].mean()),
                        "kmpl_mean": float(np.median(r[:, ix].mean(1))), "l100_mean": float(np.median(l100[:, ix].mean(1))),
                        "pooled_kmpl": float(np.median(pooled)), "pooled_l100": float(np.median(100 / pooled)),
                        "km_per_car_median": float(np.median(km[:, ix].mean(1))),
                        "_m": r[:, ix].mean(1), "_l": l100[:, ix].mean(1), "_p": pooled})
    d1, d2 = ex_rows
    ex_share = {"kmpl_mean_says_dept1_better_pct": float(100 * (d1["_m"] > d2["_m"]).mean()),
                "l100_mean_says_dept1_better_pct": float(100 * (d1["_l"] < d2["_l"]).mean()),
                "pooled_says_dept1_better_pct": float(100 * (d1["_p"] > d2["_p"]).mean()),
                "kmpl_mean_diff_median": float(np.median(d1["_m"] - d2["_m"])),
                "pooled_l100_diff_pct_median": float(np.median(100 * (100 / d1["_p"] - 100 / d2["_p"]) / (100 / d2["_p"]))),
                "l100_mean_diff_pct_median": float(np.median(100 * (d1["_l"] - d2["_l"]) / d2["_l"]))}
    exdf = pd.DataFrame([{k: v for k, v in d.items() if not k.startswith("_")} for d in ex_rows])
    exdf.round(4).to_csv(RES / "example_depts.csv", index=False)

    # 郊外の便8台を2つに分ける127通り（同じ距離ずつ走る組）
    ms = bipartitions(SUB)
    cs = compare(base, SUB, ms)
    split_rows = []
    for j, m in enumerate(ms):
        split_rows.append({"dept1": "・".join(CARS[i] for i in SUB[m]), "dept2": "・".join(CARS[i] for i in SUB[~m]),
                           "kmpl_mean_disagree_pct": 100 * cs["kmpl_mean_disagree"][:, j].mean(),
                           "l100_mean_disagree_pct": 100 * cs["l100_mean_disagree"][:, j].mean()})
    pd.DataFrame(split_rows).round(4).to_csv(RES / "suburb_127_splits.csv", index=False)

    # 確かめ
    rng2 = np.random.default_rng(SEED + 1)
    m20 = np.array([rng2.permutation(np.r_[np.ones(10, bool), np.zeros(10, bool)]) for _ in range(2000)])
    rows = [summarize("郊外の便8台（基本）", base, SUB, ms, "同じ距離ずつ（1台1日120〜200km）"),
            summarize("街中の配送12台", base, CIT, bipartitions(CIT), "同じ距離ずつ（1台1日40〜80km）"),
            summarize("20台を10台ずつ", base, np.arange(20), m20, "距離がそろわない（街中と郊外がまざる、2,000通り）")]
    o0 = run_year(drv, warm=0.0)
    rows.append(summarize("郊外の便8台・暖まる分0L", o0, SUB, ms, "暖まるまでの燃料を0Lにした"))
    kw = K_TRUE.copy(); kw[12:] = np.linspace(7, 17, 8)
    ow = run_year(drv, k=kw)
    rows.append(summarize("郊外の便8台・燃費7〜17km/L", ow, SUB, ms, "郊外の便の本当の燃費を7〜17km/Lの等間隔にした"))
    kn = K_TRUE.copy(); kn[12:] = np.linspace(11, 13, 8)
    on = run_year(drv, k=kn)
    rows.append(summarize("郊外の便8台・燃費11〜13km/L", on, SUB, ms, "郊外の便の本当の燃費を11〜13km/Lの等間隔にした"))
    sdf = pd.DataFrame(rows)
    sdf.round(4).to_csv(RES / "disagree_by_case.csv", index=False)

    main = {"setup": {"cars": 20, "days": 250, "reps": REPS, "warm_l": 0.05,
                      "true_kmpl_suburb": [round(float(v), 4) for v in K_TRUE[12:]], "seed": SEED},
            "example": {"dept1": {k: v for k, v in d1.items() if not k.startswith("_")},
                        "dept2": {k: v for k, v in d2.items() if not k.startswith("_")}, **ex_share},
            "suburb_splits_with_kmpl_reversal_true_values": None,
            "cases": {row["case"]: {k: v for k, v in row.items() if k != "case"} for row in rows}}
    # 本当の値（暖まる分を入れた1年の燃費）で入れかわる分け方の数
    eff = np.median(base["true_km"] / base["true_fuel"], 0)[SUB]
    km1 = np.median(base["true_km"], 0)[SUB]
    cnt = 0
    for m in ms:
        a = eff[m].mean() > eff[~m].mean()
        p = km1[m].sum() / (km1[m] / eff[m]).sum() > km1[~m].sum() / (km1[~m] / eff[~m]).sum()
        cnt += a != p
    main["suburb_splits_with_kmpl_reversal_true_values"] = int(cnt)

    def rnd(x, k=4):
        if isinstance(x, dict):
            return {kk: rnd(v, k) for kk, v in x.items()}
        if isinstance(x, list):
            return [rnd(v, k) for v in x]
        if isinstance(x, (float, np.floating)):
            return round(float(x), k)
        if isinstance(x, (np.integer,)):
            return int(x)
        return x
    with open(RES / "a1594_main.json", "w", encoding="utf-8") as fo:
        json.dump(rnd(main), fo, ensure_ascii=False, indent=1)

    # データ
    pd.DataFrame({"car": CARS, "use": np.where(CITY, "街中の配送", "郊外の便"), "true_kmpl_running": np.round(K_TRUE, 4),
                  "rec_km_rep1": base["rec_km"][0].astype(int), "rec_fuel_l_rep1": np.round(base["rec_fuel"][0], 2)}
                 ).to_csv(DATA / "cars_rep1.csv", index=False)
    pd.DataFrame(base["records"], columns=["car", "fill_no", "day", "odometer_km", "fuel_l"]).sort_values(
        ["car", "fill_no"]).to_csv(DATA / "fills_rep1.csv", index=False)

    # 図1：例の2つの部署（km/L の平均と L/100km の平均）
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.3))
    labs = [f"部署1\n（{exdf.cars[0]}）", f"部署2\n（{exdf.cars[1]}）"]
    for ax, col, ttl, unit, better in [(axs[0], "kmpl_mean", "1Lあたりの距離の平均", "km/L", "大きいほど良い"),
                                       (axs[1], "l100_mean", "100kmあたりの燃料の平均", "L/100km", "小さいほど良い")]:
        v = exdf[col].values
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=0.6)
        for i in range(2):
            ax.text(i, v[i] * 1.01, f"{v[i]:.4f}", ha="center", va="bottom")
        ax.set_xticks([0, 1]); ax.set_xticklabels(labs, fontsize=9)
        ax.set_ylim(0, v.max() * 1.2); ax.set_ylabel(unit)
        ax.set_title(f"{ttl}（{better}）", fontsize=11)
    fig.suptitle("同じ2つの部署でも、比べ方で良い方が入れかわる\n（127通りの分け方のうち入れかわる3通りから作成者が選んだ例、1,000回の中央値）", y=1.06, fontsize=12)
    save(fig, "a1594_example_depts.png", SRC, y=-0.03)

    # 図2：例の部署の合計の燃費（答え）
    fig, ax = plt.subplots(figsize=(8, 3.8))
    v = exdf.pooled_l100.values
    ax.barh([0, 1], v, color=[ORANGE, BLUE], height=0.55)
    for i in range(2):
        ax.text(v[i] + 0.05, i, f"{v[i]:.4f} L/100km（{exdf.pooled_kmpl[i]:.4f} km/L）", va="center")
    ax.set_yticks([0, 1]); ax.set_yticklabels(labs, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, v.max() * 1.45); ax.set_xlabel("部署の燃料の合計÷距離の合計（L/100km、1,000回の中央値）")
    ax.set_title("部署全体で100km走るのに要った燃料")
    save(fig, "a1594_example_pooled.png", SRC, y=-0.06)

    # 図3：入れかわる割合（ケースごと）
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(sdf)); h = 0.38
    ax.barh(y - h / 2, sdf.kmpl_mean_disagree_pct, h, color=ORANGE, label="km/L の平均で比べる")
    ax.barh(y + h / 2, sdf.l100_mean_disagree_pct, h, color=BLUE, label="L/100km の平均で比べる")
    for i in range(len(sdf)):
        ax.text(sdf.kmpl_mean_disagree_pct[i] + 0.2, i - h / 2, f"{sdf.kmpl_mean_disagree_pct[i]:.4f}%", va="center", fontsize=8.5)
        ax.text(sdf.l100_mean_disagree_pct[i] + 0.2, i + h / 2, f"{sdf.l100_mean_disagree_pct[i]:.4f}%", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(sdf.case, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0, max(sdf.kmpl_mean_disagree_pct.max(), sdf.l100_mean_disagree_pct.max()) * 1.3)
    ax.set_xlabel("合計の燃費と良い方が食い違った割合（%、分け方×1,000回）")
    ax.set_title("2つの組に分けたとき、合計の燃費と順が食い違う割合")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "a1594_disagree_share.png", SRC)


if __name__ == "__main__":
    main()
