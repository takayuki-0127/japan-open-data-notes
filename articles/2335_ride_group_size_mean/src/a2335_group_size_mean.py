"""2335 来る人数が同じでも、組の人数の平均が2人から3人になると、空いて出る席は1日に何席変わるのか？（乗り物の待ち列）

企画128の共通の場の作り（来る人は RATE_BASE、60日）で、組の人数の割合だけを変えて場を作り直す（場の種2335）。
平均2人＝1人30%・2人50%・3人10%・4人10%・5人0%、平均3人＝1人5%・2人30%・3人30%・4人30%・5人5%。
空いて出る席（列に人が残っていたのに空いたまま出た台の空いた席）の1日の合計を比べ、
奇数の組の隣の1席と、空いた列の2席に分ける。
確かめ：基準の割合（平均2.8人）、奇数の組の少ない平均2人・多い平均3人、240人/時の一定、くり返しの場 seed=[2335, k]（k＝1〜3）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, mean_size, sizes_from_u, FIELD_EXPECTED,
                    SIZE_P_BASE, RATE_BASE, HOURS, OPEN_S, RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT)

NO = 2335
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場の作り、組の人数の割合を変えて場の種{NO}で作り直した60日"
DISTS = [("mean2", "平均2人", (0.30, 0.50, 0.10, 0.10, 0.0)),
         ("mean3", "平均3人", (0.05, 0.30, 0.30, 0.30, 0.05)),
         ("base2.8", "平均2.8人（基準の割合）", SIZE_P_BASE),
         ("mean2_odd20", "平均2人・奇数の組20%", (0.10, 0.80, 0.10, 0.0, 0.0)),
         ("mean3_odd60", "平均3人・奇数の組60%", (0.05, 0.20, 0.50, 0.20, 0.05))]


def breakdown(res):
    """列に人が残ったまま出た台の空いた席を、奇数の組の隣の席と、空いた列の席に分ける（1日の合計の平均）。
    奇数の組の数・組の数（1日の平均）も返す"""
    half, rows, odd, ng = [], [], [], []
    for g, c in res:
        m = c["left"] > 0
        b = g["board"]; ok = b >= 0
        idx = np.searchsorted(c["T"], b[ok])
        oddg = (g["size"][ok] % 2 == 1).astype(int)
        h_car = np.bincount(idx, weights=oddg, minlength=len(c["T"]))[:len(c["T"])]
        e = c["empty"]
        half.append(float(h_car[m].sum())); rows.append(float((e[m] - h_car[m]).sum()))
        odd.append(int((g["size"] % 2 == 1).sum())); ng.append(len(g["size"]))
    return {"half_seats_per_day": float(np.mean(half)), "row_seats_per_day": float(np.mean(rows)),
            "odd_groups_per_day": float(np.mean(odd)), "groups_per_day": float(np.mean(ng))}


def sat(res):
    """場面1の置き方（240人/時の一定）：10:02〜19:00 に出た台の空いた席の平均と、1時間に乗った人"""
    e = []; r = []
    for g, c in res:
        m = (c["T"] >= 3720) & (c["T"] <= OPEN_S)
        e += list(c["empty"][m]); r += list(c["riders"][m])
    return {"empty_per_car": float(np.mean(e)), "riders_per_hour": float(np.sum(r)) / len(res) / 9}


def formula(sp):
    """4列がいつも埋まるときの式：1台に乗る人＝8×平均の人数÷(2×組が使う列の平均)、空く席＝8−それ"""
    rows = float(np.dot([1, 1, 2, 2, 3], sp)); m = mean_size(sp)
    return {"mean_size": m, "mean_rows": rows, "odd_share": float(sp[0] + sp[2] + sp[4]),
            "formula_people_per_full_car": 8 * m / (2 * rows), "formula_empty_per_full_car": 8 - 8 * m / (2 * rows),
            "formula_groups_per_day": float(RATE_BASE.sum()) / m,
            "formula_odd_groups_per_day": float(RATE_BASE.sum()) / m * float(sp[0] + sp[2] + sp[4])}


def one(seed, sp, with_sat=True):
    F = make_field(seed=seed, size_p=sp)
    res = run_field(F, size_p=sp)
    r = {"seats": seat_stats(res), "normal": line_stats(res, 0), "breakdown": breakdown(res)}
    if with_sat:
        r["sat240"] = sat(run_field(make_field(seed=seed, size_p=sp, rates=np.full(HOURS, 240.0)), size_p=sp))
    return r


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "raw": raw, "all_equal": got == FIELD_EXPECTED}}
    allr = {}
    for key, name, sp in DISTS:
        r = one(NO, sp); r["name"] = name; r["size_p"] = list(sp); r.update(formula(sp))
        allr[key] = r
        print(key, round(time.time() - t0, 1))
    out["by_dist"] = allr
    a, b = allr["mean2"], allr["mean3"]
    out["main"] = {"waste_per_day_mean2": a["seats"]["waste_per_day"], "waste_per_day_mean3": b["seats"]["waste_per_day"],
                   "diff_waste_per_day_3_minus_2": b["seats"]["waste_per_day"] - a["seats"]["waste_per_day"],
                   "waste_per_car_mean2": a["seats"]["waste_per_car"], "waste_per_car_mean3": b["seats"]["waste_per_car"],
                   "diff_half_seats": b["breakdown"]["half_seats_per_day"] - a["breakdown"]["half_seats_per_day"],
                   "diff_row_seats": b["breakdown"]["row_seats_per_day"] - a["breakdown"]["row_seats_per_day"]}

    rep = []
    for k in (1, 2, 3):
        for key, name, sp in DISTS:
            r = one([NO, k], sp, with_sat=False)
            rep.append({"seed": f"[{NO}, {k}]", "dist": key, "waste_per_day": r["seats"]["waste_per_day"],
                        "waste_per_car": r["seats"]["waste_per_car"], "half_seats_per_day": r["breakdown"]["half_seats_per_day"],
                        "row_seats_per_day": r["breakdown"]["row_seats_per_day"], "normal_mean": r["normal"]["mean"]})
    out["repeat"] = rep
    for k in (1, 2, 3):
        x = {r["dist"]: r["waste_per_day"] for r in rep if r["seed"] == f"[{NO}, {k}]"}
        out.setdefault("repeat_diff_3_minus_2", []).append(x["mean3"] - x["mean2"])
    print("repeat", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    rows = []
    for key, name, sp in DISTS:
        r = allr[key]
        rows.append({"dist": key, "p1": sp[0], "p2": sp[1], "p3": sp[2], "p4": sp[3], "p5": sp[4], "mean_size": r["mean_size"],
                     "odd_share": r["odd_share"], "groups_per_day": r["breakdown"]["groups_per_day"],
                     "odd_groups_per_day": r["breakdown"]["odd_groups_per_day"],
                     "waste_per_day": r["seats"]["waste_per_day"], "waste_per_car": r["seats"]["waste_per_car"],
                     "half_seats_per_day": r["breakdown"]["half_seats_per_day"], "row_seats_per_day": r["breakdown"]["row_seats_per_day"],
                     "cars_per_day": r["seats"]["cars"], "riders_per_day": r["seats"]["riders"],
                     "empty_all_per_day": r["seats"]["empty_all_per_day"], "normal_mean_wait_min": r["normal"]["mean"],
                     "sat240_empty_per_car": r["sat240"]["empty_per_car"], "sat240_riders_per_hour": r["sat240"]["riders_per_hour"],
                     "formula_empty_per_full_car": r["formula_empty_per_full_car"],
                     "formula_odd_groups_per_day": r["formula_odd_groups_per_day"]})
    wcsv(RES / "by_dist.csv", rows)
    wcsv(RES / "repeat.csv", rep)
    # 1日目の組の人数の数（図のもと）
    drows = []
    for key, name, sp in DISTS:
        F1 = make_field(seed=NO, size_p=sp, days=1)
        s = sizes_from_u(F1[0]["u_size"], sp)
        drows.append({"dist": key, **{f"n_size{k}": int((s == k).sum()) for k in range(1, 6)}, "people": int(s.sum())})
    wcsv(DATA / "day1_group_sizes.csv", drows)
    wcsv(DATA / "waste_breakdown.csv", [{k: r[k] for k in ("dist", "odd_groups_per_day", "half_seats_per_day", "row_seats_per_day", "waste_per_day")} for r in rows])

    # ---- 図1：平均2人と平均3人（主な比べ）の空いて出る席の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    keys = ["mean2", "mean3"]
    hs = [allr[k]["breakdown"]["half_seats_per_day"] for k in keys]
    rs = [allr[k]["breakdown"]["row_seats_per_day"] for k in keys]
    ax.bar([0, 1], hs, color=BLUE, width=0.5, label="奇数の組の隣の1席")
    ax.bar([0, 1], rs, bottom=hs, color=LIGHT, width=0.5, label="空いた列の2席")
    for i, k in enumerate(keys):
        tot = allr[k]["seats"]["waste_per_day"]
        ax.text(i, tot + 6, f"{tot:.3f}席", ha="center", fontsize=10)
        ax.text(i, hs[i] / 2, f"{hs[i]:.3f}", ha="center", va="center", fontsize=9, color="white")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"平均2人\n（組 {allr['mean2']['breakdown']['groups_per_day']:.0f}組/日）",
                        f"平均3人\n（組 {allr['mean3']['breakdown']['groups_per_day']:.0f}組/日）"])
    ax.set_ylabel("空いて出る席（1日の合計、60日の平均）")
    ax.set_ylim(0, max(allr[k]["seats"]["waste_per_day"] for k in keys) * 1.2)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("来る人数が同じでも、組の数が多いほど奇数の組の隣が多く空く")
    save(fig, f"a{NO}_waste_mean2_vs_mean3.png", SRC + "。列に人が残っていたのに空いて出た席")

    # ---- 図2：奇数の組の数と空いて出る席（5つの割合） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    cols = {"mean2": ORANGE, "mean3": BLUE, "base2.8": GRAY, "mean2_odd20": ORANGE, "mean3_odd60": BLUE}
    mk = {"mean2": "o", "mean3": "o", "base2.8": "s", "mean2_odd20": "^", "mean3_odd60": "^"}
    offs = {"mean2": (-92, -10), "mean3": (10, 0), "base2.8": (10, 10), "mean2_odd20": (10, -12), "mean3_odd60": (-128, 4)}
    for key, name, sp in DISTS:
        r = allr[key]
        x = r["breakdown"]["odd_groups_per_day"]; y = r["seats"]["waste_per_day"]
        ax.scatter(x, y, color=cols[key], marker=mk[key], s=60, edgecolor=INK, zorder=3)
        ax.annotate(f"{name}\n{y:.1f}席", (x, y), textcoords="offset points", xytext=offs[key], fontsize=8.5,
                    ha="left", va="center")
    ax.set_xlabel("1日に来た奇数（1・3・5人）の組の数（60日の平均）")
    ax.set_ylabel("空いて出る席（1日の合計）")
    ax.set_xlim(0, 440); ax.set_ylim(0, 450)
    ax.set_title("空いて出る席は、平均の人数より奇数の組の数にそろう")
    save(fig, f"a{NO}_waste_vs_odd_groups.png", SRC + "。●平均2人と平均3人、▲奇数の組の割合を変えた確かめ、■基準の割合")

    # ---- 図3：くり返しの場 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    order = [k for k, _, _ in DISTS]
    for i, key in enumerate(order):
        ys = [r["waste_per_day"] for r in rep if r["dist"] == key]
        ax.scatter([i] * len(ys), ys, color=GRAY, s=26, zorder=2)
        ax.scatter([i], [allr[key]["seats"]["waste_per_day"]], color=cols[key], marker="D", s=46, edgecolor=INK, zorder=3)
    ax.scatter([], [], color=GRAY, s=26, label="くり返しの場（3つ）")
    ax.scatter([], [], color=GRAY, marker="D", s=46, edgecolor=INK, label=f"場の種{NO}")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([n.replace("（基準の割合）", "\n（基準）").replace("・", "\n") for _, n, _ in DISTS], fontsize=9)
    ax.set_ylabel("空いて出る席（1日の合計）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    ax.set_title("別の60日（くり返しの場）でも、5つの割合の並びは同じ")
    save(fig, f"a{NO}_repeat.png", SRC + f"。くり返しの場は seed=[{NO}, 1〜3]")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
