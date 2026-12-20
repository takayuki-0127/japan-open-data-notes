"""2333 ひとり乗りの列の待ちはふつうの列より何分短く、ひとり乗りに並ぶ人が来る人の5%から15%に増えるとどうなるのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）に、ひとり乗りの列を作る（single_line=True）。
優先でない組で u_single＜q の組は、組の人がばらばらにひとり乗りの列に並ぶ（来る人のおよそ q）。
q＝5%・10%・15% で、ひとり乗りの列とふつうの列の待ちの平均・1日の最長の待ちを数える。
確かめ：q を3〜15% の1%刻み、くり返しの場 seed=[2333, k]（k＝1〜3）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, FIELD_EXPECTED, HOURS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN)

NO = 2333
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
QS_MAIN = (0.05, 0.10, 0.15)
QS_GRID = tuple(round(0.01 * k, 2) for k in range(3, 16))


def by_hour(res, line):
    """着いた時間帯（9時台〜18時台）ごとの、その列で乗った人の待ちの平均（分）"""
    W = np.zeros(HOURS); P = np.zeros(HOURS)
    for g, c in res:
        ok = (g["board"] >= 0) & (g["line"] == line)
        h = (g["t"][ok] // 3600).astype(int)
        W += np.bincount(h, weights=g["wait_person_sum"][ok], minlength=HOURS)
        P += np.bincount(h, weights=g["size"][ok], minlength=HOURS)
    with np.errstate(invalid="ignore", divide="ignore"):
        return W / P / 60


def supply_by_hour(res):
    """台が出た時間帯ごとに、組を乗せたあとに残った席（ひとり乗りの人が座れる席）と、
    ひとり乗りの列に着いた人（着いた時間帯）の1日の平均"""
    NB = HOURS + 1
    seats = np.zeros(NB); come = np.zeros(NB); took = np.zeros(NB)
    for g, c in res:
        h = np.minimum((c["T"] - 1) // 3600, NB - 1).astype(int)
        cars = np.bincount(h, minlength=NB)
        okg = (g["board"] >= 0) & (g["line"] != 2)
        hb = np.minimum((g["board"][okg] - 1) // 3600, NB - 1).astype(int)
        grp = np.bincount(hb, weights=g["size"][okg], minlength=NB)
        rid = np.bincount(h, weights=c["riders"], minlength=NB)
        seats += 8 * cars - grp; took += rid - grp
        s2 = g["line"] == 2
        come += np.bincount((g["t"][s2] // 3600).astype(int), weights=g["size"][s2], minlength=NB)
    n = len(res)
    return {"seats_after_groups": seats / n, "single_boarded": took / n, "single_arrived": come / n}


def one(field, q):
    res = run_field(field, single_line=True, q_single=q)
    n = line_stats(res, 0); s = line_stats(res, 2); ss = seat_stats(res)
    come = float(np.mean([int(g["size"].sum()) for g, c in res]))
    return res, {"q_single": q, "normal": n, "single": s, "seats": ss,
                 "single_people_share_pct": 100 * s["people"] / come,
                 "single_minus_normal_min": s["mean"] - n["mean"]}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "raw": raw, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    base = run_field(F)
    out["base_no_single_line"] = {"normal": line_stats(base, 0), "seats": seat_stats(base)}

    main_rows, hours, supply = {}, {}, {}
    grid = []
    for q in QS_GRID:
        res, r = one(F, q)
        grid.append(r)
        if any(abs(q - m) < 1e-9 for m in QS_MAIN):
            main_rows[f"{q:.2f}"] = r
            hours[f"{q:.2f}"] = {"normal": by_hour(res, 0), "single": by_hour(res, 2)}
            supply[f"{q:.2f}"] = supply_by_hour(res)
    out["main"] = main_rows
    # ひとり乗りの列の待ちがふつうの列を初めて超える q（1%刻み）
    cross = [r["q_single"] for r in grid if r["single"]["mean"] > r["normal"]["mean"]]
    out["crossover_q_first"] = cross[0] if cross else None
    out["grid"] = [{"q_single": r["q_single"], "normal_mean": r["normal"]["mean"], "single_mean": r["single"]["mean"],
                    "normal_max_mean": r["normal"]["max_mean"], "single_max_mean": r["single"]["max_mean"],
                    "single_people_per_day": r["single"]["people"], "single_people_share_pct": r["single_people_share_pct"],
                    "waste_per_car": r["seats"]["waste_per_car"], "waste_per_day": r["seats"]["waste_per_day"],
                    "empty_all_per_day": r["seats"]["empty_all_per_day"], "cars_per_day": r["seats"]["cars"]} for r in grid]
    print("grid", round(time.time() - t0, 1))

    # くり返しの場
    rep = []
    for k in (1, 2, 3):
        Fk = make_field(seed=[NO, k])
        b = line_stats(run_field(Fk), 0)["mean"]
        for q in QS_MAIN:
            _, r = one(Fk, q)
            rep.append({"seed": f"[{NO}, {k}]", "q_single": q, "base_normal_mean": b, "normal_mean": r["normal"]["mean"],
                        "single_mean": r["single"]["mean"], "single_minus_normal": r["single_minus_normal_min"],
                        "single_max_mean": r["single"]["max_mean"]})
    out["repeat"] = rep
    print("repeat", round(time.time() - t0, 1))

    out["supply_by_depart_hour"] = {q: {k: [float(x) for x in v] for k, v in d.items()} for q, d in supply.items()}
    out["by_hour"] = {q: {k: [float(x) for x in v] for k, v in d.items()} for q, d in hours.items()}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "grid_q.csv", out["grid"])
    wcsv(RES / "repeat.csv", rep)
    hrows = []
    for h in range(HOURS):
        row = {"hour": f"{9 + h}時台"}
        for q in hours:
            row[f"normal_{q}"] = float(hours[q]["normal"][h]); row[f"single_{q}"] = float(hours[q]["single"][h])
        hrows.append(row)
    wcsv(DATA / "wait_by_hour.csv", hrows)
    srows = []
    for h in range(HOURS + 1):
        row = {"hour": f"{9 + h}時台" if h < HOURS else "19時以後"}
        for q in supply:
            for k in ("seats_after_groups", "single_arrived", "single_boarded"):
                row[f"{k}_{q}"] = float(supply[q][k][h])
        srows.append(row)
    wcsv(DATA / "single_seats_by_hour.csv", srows)

    # ---- 図1：q と2つの列の待ちの平均 ----
    qx = np.array([r["q_single"] for r in grid]) * 100
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(qx, [r["normal"]["mean"] for r in grid], "-o", color=BLUE, ms=4, label="ふつうの列")
    ax.plot(qx, [r["single"]["mean"] for r in grid], "-o", color=ORANGE, ms=4, label="ひとり乗りの列")
    for q in QS_MAIN:
        r = main_rows[f"{q:.2f}"]
        for v, c, xy in ((r["normal"]["mean"], BLUE, (-8, -16)), (r["single"]["mean"], ORANGE, (-34, 8))):
            ax.annotate(f"{v:.1f}分", (q * 100, v), textcoords="offset points", xytext=xy, fontsize=8.5, color=c)
    ax.set_xlabel("ひとり乗りの列に並ぶ組の割合 q（%、来る人のおよそ q）")
    ax.set_ylabel("乗った人の待ちの平均（分、60日）")
    ax.set_xticks(qx); ax.set_ylim(0, None)
    ax.set_title("並ぶ人が増えると、ひとり乗りの列の待ちがふつうの列を追いこす")
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_wait_by_share.png", SRC + "。ひとり乗りの列あり")

    # ---- 図2：着いた時間帯ごとの待ち（5% と15%） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    hx = np.arange(9, 19)
    for ax, q in zip(axes, ("0.05", "0.15")):
        ax.plot(hx, hours[q]["normal"], "-o", color=BLUE, ms=4, label="ふつうの列")
        ax.plot(hx, hours[q]["single"], "-o", color=ORANGE, ms=4, label="ひとり乗りの列")
        ax.set_xticks(hx); ax.set_xticklabels([f"{h}時" for h in hx], fontsize=8.5)
        ax.set_xlabel("着いた時間帯"); ax.set_title(f"ひとり乗り {int(round(float(q) * 100))}%")
        ax.set_ylim(0, None); ax.set_ylabel("待ちの平均（分、60日）")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("着いた時間帯ごとの待ち（縦軸の目盛りは左右で違う）", y=1.02)
    fig.tight_layout()
    save(fig, f"a{NO}_wait_by_hour.png", SRC + "。ひとり乗りの列あり")

    # ---- 図3：くり返しの場 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = {0.05: 0, 0.10: 1, 0.15: 2}
    for r in rep:
        x = xs[round(r["q_single"], 2)]
        ax.scatter(x - 0.08, r["normal_mean"], color=BLUE, s=28)
        ax.scatter(x + 0.08, r["single_mean"], color=ORANGE, s=28)
    for q in QS_MAIN:
        r = main_rows[f"{q:.2f}"]; x = xs[q]
        ax.scatter(x - 0.08, r["normal"]["mean"], color=BLUE, marker="D", s=40, edgecolor=INK)
        ax.scatter(x + 0.08, r["single"]["mean"], color=ORANGE, marker="D", s=40, edgecolor=INK)
    ax.scatter([], [], color=BLUE, s=28, label="ふつうの列")
    ax.scatter([], [], color=ORANGE, s=28, label="ひとり乗りの列")
    ax.scatter([], [], color=GRAY, marker="D", s=40, edgecolor=INK, label="◆は場の種2325、●はくり返しの場3つ")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["5%", "10%", "15%"])
    ax.set_xlabel("ひとり乗りの列に並ぶ組の割合 q"); ax.set_ylabel("待ちの平均（分、60日）")
    ax.set_ylim(0, None); ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("別の60日（くり返しの場）でも同じ形")
    save(fig, f"a{NO}_repeat.png", SRC + f"。くり返しの場は seed=[{NO}, 1〜3]")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
