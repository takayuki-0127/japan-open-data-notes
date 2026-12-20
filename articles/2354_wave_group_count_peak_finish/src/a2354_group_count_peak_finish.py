"""2354 組の数を1から6に増やすと、狭い区間の人数の山はどこまで下がり、最後の人がゴールする時刻は何分遅れるのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
組の数1（一斉）〜6（5分おき・速い組から・人数を均等）で、狭い区間の人数の山と、
最後の人のゴール（合図から）・一斉からの遅れ（1回ごとの差の平均）を数える。追い越しの数は添えるだけ。
確かめ：間隔2.5分・10分、場を作り直す（種235401〜235405）。
この場面は場面の乱数を使わない（場面の種2354は、場を作り直す確かめの種 2354×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, simulate, paces, make_groups, line_cross, run_course, narrow_count, field_check_rounded,
                    q_inv, round_half_up, FIELD_EXPECTED, BASE, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2354
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画130の共通の場、乱数 seed 2349、200回）"
GROUPS = (1, 2, 3, 4, 5, 6)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def kw_of(groups, interval_min):
    return dict(groups=1, interval_min=0.0) if groups == 1 else dict(BASE, groups=groups, interval_min=interval_min)


def light(z, e, u, w, groups, interval_min, fast_first=True, split="count"):
    """simulate() と同じ手順で、追い越しの数だけを数えない軽い版（山・ゴール・遅れ・最後の人の組）"""
    p, d, pk = paces(z, e, w)
    g = make_groups(d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first)
    T, a, b, delay = run_course(t0, pk)
    tt, c = narrow_count(a, b)
    i_last = int(np.argmax(T[:, -1]))
    return {"peak": int(c.max()), "peak_t": float(tt[int(np.argmax(c))]), "last_min": float(T[:, -1].max()) / 60,
            "line_min": float(t0.max()) / 60, "delay_min": float(delay.sum() / 60), "last_group": int(g[i_last]),
            "last_line_min": float(t0[i_last]) / 60, "count_t": tt, "count": c}


def run_light(field, groups, interval_min):
    return [light(z, e, u, w, **kw_of(groups, interval_min)) for z, e, u, w in field]


def table(rows_by_g, one_rows, interval_min):
    out = []
    for gr in GROUPS:
        rows = rows_by_g[gr]
        last = np.array([r["last_min"] for r in rows]); one_last = np.array([r["last_min"] for r in one_rows])
        out.append({"groups": gr, "interval_min": 0.0 if gr == 1 else interval_min,
                    "last_signal_min": 0.0 if gr == 1 else (gr - 1) * interval_min,
                    "peak": summ([r["peak"] for r in rows]), "peak_t_min": summ([r["peak_t"] / 60 for r in rows]),
                    "last_min": summ(last), "last_delay_vs_one": summ(last - one_last),
                    "line_min": summ([r["line_min"] for r in rows]),
                    "delay_min": summ([r["delay_min"] for r in rows]),
                    "last_in_last_group_pct": float(100 * np.mean([r["last_group"] == gr - 1 for r in rows])),
                    "last_runner_line_min": summ([r["last_line_min"] for r in rows])})
    return out


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    # ---- 主な比べ：組の数1〜6（5分おき）。追い越しの数は simulate() で添える ----
    rows5 = {gr: run_light(field, gr, 5.0) for gr in GROUPS}
    main_tab = table(rows5, rows5[1], 5.0)
    ot = {}
    same = True
    for gr in GROUPS:
        v = []
        for (z, e, u, w), r in zip(field, rows5[gr]):
            s = simulate(z, e, u, w, **kw_of(gr, 5.0))
            v.append(int(s["ot"].sum()))
            same &= (s["peak"] == r["peak"]) and (s["last_finish"] / 60 == r["last_min"])
        ot[gr] = v
        print("groups", gr, round(time.time() - t_start, 1))
    for row in main_tab:
        row["ot"] = summ(ot[row["groups"]])
    out["main"] = {"interval_min": 5.0, "by_groups": main_tab, "light_equals_simulate": bool(same)}

    # ---- 確かめ：間隔2.5分・10分 ----
    rob_iv = {}
    for iv in (2.5, 10.0):
        rows = {1: rows5[1]} | {gr: run_light(field, gr, iv) for gr in GROUPS[1:]}
        rob_iv[str(iv)] = table(rows, rows5[1], iv)
        print("interval", iv, round(time.time() - t_start, 1))
    out["robust_interval"] = rob_iv

    # ---- 確かめ：場を作り直す ----
    rob_seed = {}
    for k in range(1, 6):
        sd = NO * 100 + k
        fld = list(iter_field(seed=sd))
        rows = {gr: run_light(fld, gr, 5.0) for gr in GROUPS}
        rob_seed[str(sd)] = table(rows, rows[1], 5.0)
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust_seed"] = rob_seed

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def flat(tab, label):
        return [{"variant": label, "groups": r["groups"], "interval_min": r["interval_min"], "last_signal_min": r["last_signal_min"],
                 "peak_mean": r["peak"]["mean"], "peak_q10": r["peak"]["q10"], "peak_q90": r["peak"]["q90"],
                 "last_min_mean": r["last_min"]["mean"], "last_delay_vs_one_mean": r["last_delay_vs_one"]["mean"],
                 "last_delay_vs_one_q10": r["last_delay_vs_one"]["q10"], "last_delay_vs_one_q90": r["last_delay_vs_one"]["q90"],
                 "line_min_mean": r["line_min"]["mean"], "delay_min_mean": r["delay_min"]["mean"],
                 "last_in_last_group_pct": r["last_in_last_group_pct"]} for r in tab]

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    m = flat(main_tab, "5分おき（主な比べ）")
    for r, row in zip(m, main_tab):
        r["ot_mean"] = row["ot"]["mean"]
    wcsv(RES / "by_groups.csv", m)
    rr = flat(rob_iv["2.5"], "2.5分おき") + flat(main_tab, "5分おき（主な比べ）") + flat(rob_iv["10.0"], "10分おき")
    for sd, tab in rob_seed.items():
        rr += flat(tab, f"場の種{sd}・5分おき")
    wcsv(RES / "robust.csv", rr)
    with open(DATA / "runs_by_groups.csv", "w", encoding="utf-8") as fo:
        fo.write("event," + ",".join(f"peak_g{g}" for g in GROUPS) + "," + ",".join(f"last_min_g{g}" for g in GROUPS) + "\n")
        for i in range(len(field)):
            fo.write(f"{i + 1}," + ",".join(str(rows5[g][i]["peak"]) for g in GROUPS) + "," +
                     ",".join(f"{rows5[g][i]['last_min']:.6f}" for g in GROUPS) + "\n")
    with open(DATA / "count_event1.csv", "w", encoding="utf-8") as fo:
        fo.write("groups,t_sec,count\n")
        for g in (1, 3, 6):
            r = rows5[g][0]
            for t, c in zip(r["count_t"], r["count"]):
                fo.write(f"{g},{int(t)},{int(c)}\n")

    # ---- 図1：山と最後の人の遅れ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    gx = np.array(GROUPS)
    pk = [r["peak"]["mean"] for r in main_tab]
    axes[0].bar(gx, pk, color=[GRAY] + [BLUE] * 5, width=0.6)
    for x, v in zip(gx, pk):
        axes[0].text(x, v + 25, f"{round_half_up(v, 1):,.1f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(gx); axes[0].set_xlabel("組の数（1は一斉）"); axes[0].set_ylabel("狭い区間の人数の山（人、200回の平均）")
    axes[0].set_ylim(0, max(pk) * 1.15); axes[0].set_title("山は下がり続ける")
    dl = [r["last_delay_vs_one"]["mean"] for r in main_tab]
    sig = [r["last_signal_min"] for r in main_tab]
    axes[1].plot(gx, sig, color=GRAY, ls="--", marker="o", label="最後の組の合図の遅れ（（組の数−1）×5分）")
    axes[1].plot(gx, dl, color=ORANGE, marker="o", label="最後の人のゴールの遅れ（一斉から、1回ごとの差の平均）")
    for x, v in zip(gx, dl):
        axes[1].text(x + 0.08, v - 0.9, f"{round_half_up(v, 3):.3f}", ha="left", va="top", fontsize=8.5, color=ORANGE)
    axes[1].set_xticks(gx); axes[1].set_xlabel("組の数（1は一斉）"); axes[1].set_ylabel("一斉からの遅れ（分）")
    axes[1].set_ylim(-3, 27); axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[1].set_title("ゴールの遅れは合図の遅れより小さい")
    fig.suptitle("組の数を1から6へ（5分おき・速い組から・人数を均等）", y=1.03)
    save(fig, f"a{NO}_peak_and_finish.png", SRC)

    # ---- 図2：催し1の狭い区間の人数（10秒ごと） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for g, col in ((1, GRAY), (3, BLUE), (6, ORANGE)):
        r = rows5[g][0]
        ax.plot(r["count_t"] / 60, r["count"], color=col, lw=1.4, label=f"{g}組" + ("（一斉）" if g == 1 else ""))
    ax.set_xlabel("最初の合図からの時刻（分）"); ax.set_ylabel("狭い区間（4〜5km）にいる人数（人）")
    ax.set_xlim(0, 90); ax.set_ylim(0, None)
    ax.set_title("催し1回目の、狭い区間にいる人数（10秒ごと）")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_count_event1.png", SRC + "。催し1回目")

    # ---- 図3：間隔を変えた確かめ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for lab, tab, col in (("2.5分おき", rob_iv["2.5"], LIGHT), ("5分おき（主な比べ）", main_tab, BLUE), ("10分おき", rob_iv["10.0"], ORANGE)):
        axes[0].plot(gx, [r["peak"]["mean"] for r in tab], marker="o", color=col, label=lab)
        axes[1].plot(gx, [r["last_delay_vs_one"]["mean"] for r in tab], marker="o", color=col, label=lab)
    axes[0].set_ylim(0, None); axes[0].set_xticks(gx); axes[0].set_xlabel("組の数（1は一斉）"); axes[0].set_ylabel("狭い区間の人数の山（人）")
    axes[1].set_xticks(gx); axes[1].set_xlabel("組の数（1は一斉）"); axes[1].set_ylabel("最後の人のゴールの一斉からの遅れ（分）")
    axes[0].legend(frameon=False, fontsize=9); axes[1].legend(frameon=False, fontsize=9)
    axes[0].set_title("山"); axes[1].set_title("最後の人のゴールの遅れ")
    fig.suptitle("組の間隔を変えた確かめ（200回の平均）", y=1.03)
    save(fig, f"a{NO}_interval_checks.png", SRC)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
