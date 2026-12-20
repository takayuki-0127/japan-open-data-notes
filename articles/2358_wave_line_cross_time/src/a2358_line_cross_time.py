"""2358 合図から全員がスタートの線を越えるまで、一斉では何分かかり、3組ではどうなるのか？
企画130の共通の場（場の種2349）。一斉・3組5分・3組10分・6組5分（速い組から・人数を均等）。
線を越える時刻と、1km 地点で前後の組がどれだけ重なるかを数える（1km 地点までは区間0を自分の速さで走るだけなので、
コースの残りは数えずに T1＝線を越える時刻＋区間0の速さ×60 で出す。simulate の T[:,1] と同じ値）。"""
import json, time
import numpy as np
from common import *

NO = 2358
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の走る催し、共通の場（3,000人・200回、乱数 seed 2349）"
CONFIGS = [("一斉", 1, 0.0), ("3組・5分おき", 3, 5.0), ("3組・10分おき", 3, 10.0), ("6組・5分おき", 6, 5.0)]


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9))}


def one_event(z, e, u, w, groups, iv, rate):
    p, d, pk = paces(z, e, w)
    g = make_groups(d, groups, "count")
    t0 = line_cross(g, u, groups, iv, True, rate)
    T1 = t0 + pk[:, 0] * 60.0
    sig = g * iv * 60.0                      # 速い組から：組 g の合図は g×間隔
    wait = t0 - sig
    grp_done = [float(t0[g == j].max() - j * iv * 60.0) for j in range(groups)]   # 自分の組の合図から越え終わるまで
    pairs = []
    for j in range(groups - 1):
        ea, la = g == j, g == j + 1
        line_gap = float(t0[la].min() - t0[ea].max())       # 線：後ろの組の先頭−前の組の最後
        first_later = T1[la].min()
        km1_gap = float(first_later - T1[ea].max())          # 1km：後ろの組の先頭−前の組の最後の人
        behind = int((T1[ea] > first_later).sum())           # 後ろの組の先頭が1km を通るとき、まだ1km の手前にいる前の組の人
        pairs.append((line_gap, km1_gap, behind))
    return float(t0.max()), float(wait.mean()), float(wait.max()), grp_done, pairs, t0


def run(field, groups, iv, rate=LINE_RATE):
    last, wmean, wmax, done, pr = [], [], [], [], []
    for z, e, u, w in field:
        l, wm, wx, gd, pp, _ = one_event(z, e, u, w, groups, iv, rate)
        last.append(l); wmean.append(wm); wmax.append(wx); done.append(gd); pr.append(pp)
    done = np.array(done); pr = np.array(pr) if groups > 1 else None
    res = {"groups": groups, "interval_min": iv, "line_rate": rate,
           "last_cross_s": summ(last), "wait_mean_s": summ(wmean), "wait_max_s": summ(wmax),
           "group_done_from_own_signal_s_mean": done.mean(axis=0).tolist()}
    if pr is not None:
        res["pairs"] = [{"earlier_group": j, "later_group": j + 1,
                         "line_gap_s": summ(pr[:, j, 0]), "km1_gap_s": summ(pr[:, j, 1]),
                         "km1_overlap_runs_pct": float(100 * np.mean(pr[:, j, 1] < 0)),
                         "km1_earlier_still_behind": summ(pr[:, j, 2])} for j in range(groups - 1)]
    return res


def min_label(sec):
    """秒の値を分にして小数3桁へ四捨五入（秒から出す。小数の足し算の誤差で丸めが変わらないように）"""
    from decimal import Decimal, ROUND_HALF_UP
    return str((Decimal(repr(round(float(sec), 6))) / Decimal(60)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def formula(groups, iv, rate=LINE_RATE):
    n = N // groups
    cross = (n - 1) / rate
    last = (groups - 1) * iv * 60.0 + cross if (groups == 1 or cross <= iv * 60.0) else None
    return {"last_cross_s": last, "wait_mean_s": (n - 1) / 2 / rate, "group_cross_s": cross}


def main():
    t0 = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", round(time.time() - t0, 1))
    field = list(iter_field())

    main_ = []
    for name, gk, iv in CONFIGS:
        r = run(field, gk, iv); r["name"] = name; r["formula"] = formula(gk, iv)
        r["sim_minus_formula_last_s"] = r["last_cross_s"]["mean"] - r["formula"]["last_cross_s"]
        r["sim_minus_formula_wait_s"] = r["wait_mean_s"]["mean"] - r["formula"]["wait_mean_s"]
        main_.append(r); print(name, round(time.time() - t0, 1))
    out["main"] = main_

    rob = []
    for rate in (2.0, 8.0):
        for name, gk, iv in CONFIGS:
            r = run(field, gk, iv, rate); r["name"] = f"{name}・線1秒に{rate:g}人"; r["formula"] = formula(gk, iv, rate)
            rob.append(r)
        print("rate", rate, round(time.time() - t0, 1))
    out["robust_line_rate"] = rob

    # 1回目の線を越える時刻（図2のもと）
    z, e, u, w = field[0]
    ev1 = {}
    for name, gk, iv in CONFIGS[:3]:
        ev1[name] = one_event(z, e, u, w, gk, iv, LINE_RATE)[5]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "line_cross_summary.csv", "w", encoding="utf-8") as f:
        f.write("setting,line_rate,last_cross_s,last_cross_min,formula_last_cross_s,wait_mean_s,formula_wait_mean_s,wait_max_s\n")
        for r in main_ + rob:
            fl = r["formula"]["last_cross_s"]
            f.write(f"{r['name']},{r['line_rate']:g},{r['last_cross_s']['mean']:.6f},{r['last_cross_s']['mean'] / 60:.6f},"
                    f"{'' if fl is None else f'{fl:.6f}'},{r['wait_mean_s']['mean']:.6f},{r['formula']['wait_mean_s']:.6f},{r['wait_max_s']['mean']:.6f}\n")
    with open(RES / "km1_overlap.csv", "w", encoding="utf-8") as f:
        f.write("setting,line_rate,earlier_group,later_group,line_gap_s,km1_gap_s,km1_gap_q10,km1_gap_q90,km1_overlap_runs_pct,earlier_still_behind_mean\n")
        for r in main_ + rob:
            for pq in r.get("pairs", []):
                f.write(f"{r['name']},{r['line_rate']:g},{pq['earlier_group']},{pq['later_group']},{pq['line_gap_s']['mean']:.6f},"
                        f"{pq['km1_gap_s']['mean']:.6f},{pq['km1_gap_s']['q10']:.6f},{pq['km1_gap_s']['q90']:.6f},"
                        f"{pq['km1_overlap_runs_pct']:.6f},{pq['km1_earlier_still_behind']['mean']:.6f}\n")
    grid = np.arange(0, 1500 + 1, 10)
    with open(DATA / "event1_crossed_by_time.csv", "w", encoding="utf-8") as f:
        f.write("t_s," + ",".join(n for n in ev1) + "\n")
        cnt = {n: np.searchsorted(np.sort(v), grid, side="right") for n, v in ev1.items()}
        for i, t in enumerate(grid):
            f.write(f"{t}," + ",".join(str(cnt[n][i]) for n in ev1) + "\n")

    # ---- 図1：全員が越えるまでと、1人の待ち ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    names = [r["name"] for r in main_]
    cols = [GRAY, BLUE, LIGHT, ORANGE]
    for ax, key, yl, tt in [(axes[0], "last_cross_s", "合図から最後の人が線を越えるまで（分）", "全員が越えるまで"),
                            (axes[1], "wait_mean_s", "自分の組の合図から線を越えるまで（分）", "1人が待つ時間の平均")]:
        v = [r[key]["mean"] / 60 for r in main_]
        ax.bar(range(4), v, color=cols, width=0.6)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, f"{min_label(main_[i][key]['mean'])}分", ha="center", fontsize=8.5)
        ax.set_xticks(range(4)); ax.set_xticklabels([n.replace("・", "\n") for n in names], fontsize=9)
        ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel(yl, fontsize=9.5); ax.set_title(tt, fontsize=12)
    fig.suptitle("組に分けると、全員が越えるまでは延び、1人の待ちは縮む（200回の平均）", y=1.02)
    save(fig, f"a{NO}_all_vs_each.png", SRC + "。線は1秒に4人まで、速い組から・人数を均等")

    # ---- 図2：1回目、線を越えた人数の積み上がり ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for (n, v), c, ls in zip(ev1.items(), [GRAY, BLUE, ORANGE], ["-", "-", "--"]):
        ax.step(grid / 60, cnt[n], where="post", color=c, ls=ls, lw=1.8, label=n)
    ax.set_xlabel("最初の合図からの時間（分）"); ax.set_ylabel("線を越えた人数（累計）")
    ax.set_xlim(0, 25); ax.set_ylim(0, 3150)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("線を越える流れは1秒に4人のまま、合図を待つ間だけ止まる（1回目）")
    save(fig, f"a{NO}_crossed_by_time.png", SRC + "。1回目の催し")

    # ---- 図3：線での間と1km 地点での間 ----
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labs, lg, kg = [], [], []
    for r in main_[1:]:
        for pq in r["pairs"]:
            labs.append(r['name'].replace("・", "\n") + f"\n組{pq['earlier_group']}→{pq['later_group']}")
            lg.append(pq["line_gap_s"]["mean"]); kg.append(pq["km1_gap_s"]["mean"])
    x = np.arange(len(labs)); wdt = 0.38
    ax.bar(x - wdt / 2, lg, wdt, color=LIGHT, label="スタートの線")
    ax.bar(x + wdt / 2, kg, wdt, color=BLUE, label="1km 地点")
    ax.axhline(0, color=INK, lw=0.8)
    for xi, a1, a2 in zip(x, lg, kg):
        ax.text(xi - wdt / 2, a1 + (8 if a1 >= 0 else -22), f"{round_half_up(a1, 1):.1f}", ha="center", fontsize=7.5)
        ax.text(xi + wdt / 2, a2 + (8 if a2 >= 0 else -22), f"{round_half_up(a2, 1):.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylabel("後ろの組の先頭 − 前の組の最後の人（秒）")
    lo, hi = min(lg + kg), max(lg + kg)
    ax.set_ylim(min(0, lo) * 1.25 - 10, hi * 1.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("線で空いていた間は、1km 地点では縮むか、0より下（重なり）になる")
    save(fig, f"a{NO}_gap_line_vs_1km.png", SRC + "。200回の平均。0より下は、後ろの組の先頭が\n前の組の最後の人より先に1km を通ったこと")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
