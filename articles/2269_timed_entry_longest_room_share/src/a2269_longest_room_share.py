"""2269 止まる時間がいちばん長い部屋には、館内の人数の何割がいて、6つの部屋に均等にいると見たときより何人多いのか？（時間指定の入場）

企画123の共通の場（場の種2265）をそのまま使う。10:30〜16:30 の1分ごと（361点）で、
部屋3（止まる時間の平均18分）の人数の合計÷館内の人数の合計（館内には通路の人も入る）を数える。
「均等」＝館内の人数÷6。多い人数＝1分ごとの（部屋3−館内÷6）の平均。
この場面は場面の乱数を使わない（場面の種2269は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, count_rooms, room_s, field_check, FIELD_EXPECTED, GRID,
                    ROOM_MEAN_MIN, EXIT_WALK_S, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2269）。企画123の共通の場（架空の展示館、乱数 seed 2265）"
MID = (GRID >= 5400) & (GRID <= 27000)      # 10:30〜16:30（361点）


def run(field, room_mean=ROOM_MEAN_MIN, sd_p=0.3, keep_curves=False):
    """60日。部屋ごとの人数と館内の人数を 10:30〜16:30 で足し、山の時刻の部屋ごとの人数も数える"""
    sum_room = np.zeros(6); sum_in = 0.0; ex3 = []; at_peak = []; peak_in = []
    curves_r = np.zeros((6, len(GRID))); curves_in = np.zeros(len(GRID))
    for u, za, zp, zr in field:
        rooms = None
        if room_mean is not ROOM_MEAN_MIN or sd_p != 0.3:
            rooms = room_s(zp, zr, room_mean=room_mean, sd_p=sd_p)
        p = build_day(u, za, zp, zr, rooms=rooms)
        ins = count_inside(p["entry"], p["exit"])
        rc = count_rooms(p["entry"], p["rooms"])
        sum_room += rc[:, MID].sum(axis=1); sum_in += ins[MID].sum()
        ex3.extend((rc[2, MID] - ins[MID] / 6).tolist())
        i = int(np.argmax(ins))
        at_peak.append(rc[:, i]); peak_in.append(ins[i])
        if keep_curves:
            curves_r += rc; curves_in += ins
    share = sum_room / sum_in
    at_peak = np.array(at_peak, dtype=float)
    out = {"share_room_pct": [float(100 * v) for v in share], "share_walk_pct": float(100 * (1 - share.sum())),
           "share_room3_pct": float(100 * share[2]), "equal_share_pct": 100 / 6,
           "excess_room3_mean": float(np.mean(ex3)),
           "mean_inside_1030_1630": float(sum_in / (MID.sum() * 60)),
           "mean_room_1030_1630": [float(v / (MID.sum() * 60)) for v in sum_room],
           "at_peak_room_mean": [float(v) for v in at_peak.mean(axis=0)],
           "at_peak_inside_mean": float(np.mean(peak_in)), "at_peak_equal": float(np.mean(peak_in) / 6),
           "formula_share_room_pct": [float(100 * m / (sum(room_mean) + EXIT_WALK_S / 60)) for m in room_mean],
           "formula_share_walk_pct": float(100 * (EXIT_WALK_S / 60) / (sum(room_mean) + EXIT_WALK_S / 60))}
    out["formula_share_room3_pct"] = out["formula_share_room_pct"][2]
    out["equal_1030_1630"] = out["mean_inside_1030_1630"] / 6
    out["max_abs_share_minus_formula_pt"] = float(max(abs(a - b) for a, b in zip(out["share_room_pct"] + [out["share_walk_pct"]],
                                                                             out["formula_share_room_pct"] + [out["formula_share_walk_pct"]])))
    if keep_curves:
        return out, curves_r / 60, curves_in / 60
    return out


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())
    base, cr, ci = run(field, keep_curves=True)
    out["main"] = base
    print("main", round(time.time() - t0, 1))

    rob = [{"variant": "共通の場（主な値）", **{k: base[k] for k in ("share_room3_pct", "excess_room3_mean", "formula_share_room3_pct")},
            "at_peak_room1": base["at_peak_room_mean"][0], "at_peak_room3": base["at_peak_room_mean"][2],
            "at_peak_equal": base["at_peak_equal"]}]
    for name, rm, sp in [("部屋3の平均を12分", (8.0, 10.0, 12.0, 12.0, 15.0, 7.0), 0.3), ("人ごとの係数の振れ0", ROOM_MEAN_MIN, 0.0)]:
        r = run(field, room_mean=rm, sd_p=sp)
        rob.append({"variant": name, "share_room3_pct": r["share_room3_pct"], "excess_room3_mean": r["excess_room3_mean"],
                    "formula_share_room3_pct": r["formula_share_room3_pct"], "at_peak_room1": r["at_peak_room_mean"][0],
                    "at_peak_room3": r["at_peak_room_mean"][2], "at_peak_equal": r["at_peak_equal"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / "a2269_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "by_room.csv", "w", encoding="utf-8") as f:
        f.write("room,mean_stay_min,share_pct,formula_share_pct,mean_count_1030_1630,mean_count_at_peak\n")
        for r in range(6):
            f.write(f"{r + 1},{ROOM_MEAN_MIN[r]:g},{base['share_room_pct'][r]:.6f},{base['formula_share_room_pct'][r]:.6f},"
                    f"{base['mean_room_1030_1630'][r]:.6f},{base['at_peak_room_mean'][r]:.6f}\n")
    with open(DATA / "mean_by_minute.csv", "w", encoding="utf-8") as f:
        f.write("t_s,clock,inside," + ",".join(f"room{r + 1}" for r in range(6)) + "\n")
        for i, t in enumerate(GRID):
            f.write(f"{t},{9 + t // 3600}:{(t % 3600) // 60:02d},{ci[i]:.4f}," + ",".join(f"{cr[r, i]:.4f}" for r in range(6)) + "\n")

    # 図1：部屋ごとの割合
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    x = np.arange(7)
    v = base["share_room_pct"] + [base["share_walk_pct"]]
    fm = base["formula_share_room_pct"] + [base["formula_share_walk_pct"]]
    cols = [LIGHT, LIGHT, ORANGE, LIGHT, LIGHT, LIGHT, GRAY]
    ax.bar(x, v, color=cols, width=0.6, label="数えた割合（10:30〜16:30、60日）")
    ax.plot(x, fm, "o", color=INK, ms=5, label="式：止まる時間の平均÷75分")
    ax.axhline(100 / 6, color=BLUE, ls="--", lw=1.2)
    ax.text(6.45, 100 / 6 + 0.5, "均等（6で割る）16.667%", color=BLUE, fontsize=8.5, ha="right")
    for xi, vv in zip(x, v):
        ax.text(xi, vv + 1.0, f"{vv:.1f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"部屋{r + 1}\n{ROOM_MEAN_MIN[r]:g}分" for r in range(6)] + ["通路\n5分"], fontsize=9)
    ax.set_ylabel("館内の人数に占める割合（%）"); ax.set_ylim(0, 30)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("いちばん長い部屋3に、館内の24%がいる")
    save(fig, "a2269_share_by_room.png", SRC)

    # 図2：60日の平均の曲線（部屋3と館内÷6）
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    hrs = 9 + GRID / 3600
    ax.plot(hrs, cr[2], color=ORANGE, lw=1.6, label="部屋3（18分）")
    ax.plot(hrs, cr[0], color=GREEN, lw=1.2, label="部屋1（8分）")
    ax.plot(hrs, ci / 6, color=BLUE, lw=1.2, ls="--", label="館内の人数÷6（均等）")
    ax.axvspan(10.5, 16.5, color=GRAY, alpha=0.12, lw=0)
    ax.set_xlim(9, 17.5); ax.set_ylim(0, None)
    ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)], fontsize=9)
    ax.set_ylabel("人数（60日の平均）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax.set_ylim(0, max(cr[0].max(), cr[2].max()) * 1.25)
    ax.set_title("部屋3はならすと均等より多いが、部屋1は枠の始まりの直後に跳ねる")
    save(fig, "a2269_room_curves.png", SRC + "。1分ごとの人数を60日で平均した。灰色の帯は数えた時間（10:30〜16:30）")

    # 図3：平らな所の平均と、その日の山の時刻
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    w = 0.38
    m1 = base["mean_room_1030_1630"]; m2 = base["at_peak_room_mean"]
    ax.bar(np.arange(6) - w / 2, m1, w, color=LIGHT, label="10:30〜16:30 の平均")
    ax.bar(np.arange(6) + w / 2, m2, w, color=ORANGE, label="その日の山の時刻（60日の平均）")
    ax.hlines(base["mean_inside_1030_1630"] / 6, -0.5, 5.5, color=BLUE, ls="--", lw=1)
    ax.hlines(base["at_peak_equal"], -0.5, 5.5, color=INK, ls=":", lw=1)
    ax.text(5.5, base["mean_inside_1030_1630"] / 6 - 4, f"均等 {base['mean_inside_1030_1630'] / 6:.1f}人", color=BLUE, fontsize=8, ha="right")
    ax.text(5.5, base["at_peak_equal"] + 1.5, f"山の時刻の均等\n{base['at_peak_equal']:.1f}人", color=INK, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"部屋{r + 1}\n{ROOM_MEAN_MIN[r]:g}分" for r in range(6)], fontsize=9)
    ax.set_ylabel("部屋の人数（人）"); ax.set_ylim(0, max(m2) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("館内の山の時刻には、部屋1がいちばん混む")
    save(fig, "a2269_peak_time_rooms.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
