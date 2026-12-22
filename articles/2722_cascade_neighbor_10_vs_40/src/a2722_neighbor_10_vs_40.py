"""2722 隣の1台が全部受け持つ決まりでは、10台と40台とで、1台の止まりから止まる台数は平均何台なのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回）。台を輪に並べ、止まった台の仕事を、番号の大きい方で次に動いている1台が
全部受け持つ決まり（隣の1台）。台10と40。主な値は共通の場の使用の割合の平均85%（問いに使用の割合がないため）。
止まらない線を見るため、使用の割合の平均40〜95%（40台は94%まで）を1ポイント刻みで並べる。
比べる式（作りどおり）：2台目が止まれば輪を一周して全部止まるので、全部止まる割合＝「止まった台＋次の台」が100%を超える割合。
確かめ：残り全部で均等と並べる、場の作り直し5通り（seed 2722×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, cascade_neighbor, n_stopped, field_check,
                    round_half_up, FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2722
D = 0.05
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（ばらつき±5ポイント・20,000回、乱数 seed 2721）"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def stats(F, n, m, rule):
    f0 = first_mask(F, n)
    u = loads(F, n, m, D)
    x = n_stopped(rule(u, f0), f0)
    first = np.argmax(f0, 1)
    ar = np.arange(len(first))
    pair = (u[ar, first] + u[ar, (first + 1) % n]) > 1.0
    return {"n": n, "m_pct": round(m * 100, 1), "mean_stopped": float(x.mean()),
            "stop_ratio_pct": float(x.mean() / (n - 1) * 100), "all_pct": float((x == n - 1).mean() * 100),
            "any_pct": float((x > 0).mean() * 100), "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100),
            "pair_over_pct": float(pair.mean() * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    sweep = []
    for n in (10, 40):
        for mp in range(40, 96):
            if mp / 100 + D >= 1:
                break
            r = stats(F, n, mp / 100, cascade_neighbor)
            r["rule"] = "隣の1台"
            sweep.append(r)
            if mp >= 80:
                e = stats(F, n, mp / 100, cascade_equal)
                e["rule"] = "均等"
                sweep.append(e)
    nb = {(r["n"], r["m_pct"]): r for r in sweep if r["rule"] == "隣の1台"}
    eq = {(r["n"], r["m_pct"]): r for r in sweep if r["rule"] == "均等"}
    main_s = {}
    for n in (10, 40):
        rows = [r for r in sweep if r["rule"] == "隣の1台" and r["n"] == n]
        main_s[f"n{n}"] = {
            "m85": nb[(n, 85.0)], "m50": nb[(n, 50.0)], "m48": nb[(n, 48.0)], "m52": nb[(n, 52.0)],
            "equal_m85": eq[(n, 85.0)],
            "first_any_pct": next(r["m_pct"] for r in rows if r["any_pct"] > 0),
            "first_all100_pct": next(r["m_pct"] for r in rows if r["all_pct"] == 100.0),
            "max_middle_pct": max(r["middle_pct"] for r in rows),
            "all_equals_pair": all(r["all_pct"] == r["pair_over_pct"] for r in rows),
        }
    main_s["max_abs_ratio_diff_10_vs_40_pt"] = max(abs(nb[(10, m)]["stop_ratio_pct"] - nb[(40, m)]["stop_ratio_pct"])
                                                    for m in (float(k) for k in range(40, 95)))
    out["main"] = main_s
    print("main", round(time.time() - t0, 1))

    refield = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk)
        row = {"seed": NO * 100 + kk}
        for n in (10, 40):
            for mp in (85, 50):
                r = stats(Fk, n, mp / 100, cascade_neighbor)
                row[f"n{n}_m{mp}_mean"] = r["mean_stopped"]
                row[f"n{n}_m{mp}_all_pct"] = r["all_pct"]
        refield.append(row)
    out["refield"] = refield
    print("refield", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(DATA / "sweep_1pt.csv", sweep)
    wcsv(RES / "refield.csv", refield)

    # ---- 図1：止まる割合（止まる台数÷(n−1)）と使用の割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for n, col, lw in ((10, BLUE, 2.4), (40, ORANGE, 1.4)):
        rows = [r for r in sweep if r["rule"] == "隣の1台" and r["n"] == n]
        ax.plot([r["m_pct"] for r in rows], [r["stop_ratio_pct"] for r in rows], color=col, lw=lw, marker="o", ms=3,
                label=f"隣の1台・{n}台")
    for n, col in ((10, GREEN), (40, GRAY)):
        rows = [r for r in sweep if r["rule"] == "均等" and r["n"] == n]
        ax.plot([r["m_pct"] for r in rows], [r["stop_ratio_pct"] for r in rows], color=col, lw=1.4, ls="--",
                label=f"残り全部で均等・{n}台")
    ax.axvline(85, color=GRAY, lw=0.8, ls=":")
    ax.text(84.6, 8, "共通の場\n85%", fontsize=8.5, color=INK, ha="right")
    ax.set_xlim(40, 95); ax.set_ylim(0, 105)
    ax.set_xlabel("ふだんの使用の割合の平均（%）"); ax.set_ylabel("止まる台数÷残りの台数（%）")
    ax.set_title("隣の1台では10台と40台の線が重なり、50%前後で全部止まりに変わる")
    ax.legend(loc="center right", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_ratio_by_mean.png", SRC + "。1ポイント刻み。均等は80%から")

    # ---- 図2：85%の止まる台数（隣の1台と均等） ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xx = np.arange(2)
    nbv = [nb[(10, 85.0)]["mean_stopped"], nb[(40, 85.0)]["mean_stopped"]]
    eqv = [eq[(10, 85.0)]["mean_stopped"], eq[(40, 85.0)]["mean_stopped"]]
    ax.bar(xx - 0.18, nbv, width=0.36, color=ORANGE, label="隣の1台が全部受け持つ")
    ax.bar(xx + 0.18, eqv, width=0.36, color=BLUE, label="残り全部で均等に受け持つ")
    for xi, a, b in zip(xx, nbv, eqv):
        ax.text(xi - 0.18, a + 0.6, f"{fmt(a, 3)}台", ha="center", fontsize=9)
        ax.text(xi + 0.18, b + 0.6, f"{fmt(b, 3)}台", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(["10台（残り9台）", "40台（残り39台）"])
    ax.set_ylim(0, 45); ax.set_ylabel("1台の止まりから止まる台数の平均")
    ax.set_title("使用の割合の平均85%：隣の1台では全部止まる")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_m85_bars.png", SRC + "。使用の割合の平均85%")

    # ---- 図3：止まる台数の分かれ方（50%） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, n, col in ((axes[0], 10, BLUE), (axes[1], 40, ORANGE)):
        f0 = first_mask(F, n)
        x = n_stopped(cascade_neighbor(loads(F, n, 0.50, D), f0), f0)
        cnt = np.bincount(x, minlength=n)
        ax.bar(np.arange(n), cnt / len(x) * 100, color=col, width=0.8)
        ax.text(0.6, cnt[0] / len(x) * 100 + 2, f"0台 {fmt(cnt[0] / len(x) * 100, 2)}%", fontsize=8.5)
        ax.text(n - 1.4, cnt[-1] / len(x) * 100 + 2, f"全部 {fmt(cnt[-1] / len(x) * 100, 2)}%", fontsize=8.5, ha="right")
        ax.set_ylim(0, 62); ax.set_xlabel("止まる台数"); ax.set_ylabel("回の割合（%）")
        ax.set_title(f"{n}台（使用の割合の平均50%）")
    fig.suptitle("隣の1台では、止まる台数は0台か全部か（間は0回）", y=1.02)
    save(fig, f"a{NO}_dist_m50.png", SRC + "。使用の割合の平均50%")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
