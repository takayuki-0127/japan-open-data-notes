"""2721 10台で仕事を均等に分け、止まった台の分を残りで均等に受け持つとき、1台の止まりが全部の止まりに広がるのは、
ふだんの使用の割合が何%を超えたときなのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回）。台10・残り全部で均等に受け持つ決まり。
使用の割合の平均 m を0.1ポイント刻みで上げ、「全部止まる回の割合が初めて50%以上になる m」（全部に広がる線）と
「連鎖が起きる回が初めて出る m」（連鎖の出はじめ）を数える。ばらつきなし（d＝0）と既定（±5ポイント）を並べ、
確かめに幅 ±2.5・±10ポイントと、場の作り直し5通り（seed 2721×100＋1〜5）を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2721
N = 10
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（台10・20,000回、乱数 seed 2721）"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def stats(F, m, d, f0):
    x = n_stopped(cascade_equal(loads(F, N, m, d), f0), f0)
    return {"m_pct": round(m * 100, 1), "d_pt": round(d * 100, 1), "mean_stopped": float(x.mean()),
            "all_pct": float((x == N - 1).mean() * 100), "any_pct": float((x > 0).mean() * 100),
            "middle_pct": float(((x > 0) & (x < N - 1)).mean() * 100)}


def sweep(F, d, lo_pm, hi_pm):
    """使用の割合の平均を lo_pm〜hi_pm（0.1ポイント単位の整数）で0.1ポイント刻みに数える"""
    f0 = first_mask(F, N)
    rows = []
    for k in range(lo_pm, hi_pm + 1):
        m = k / 1000
        if m + d >= 1:
            break
        rows.append(stats(F, m, d, f0))
    return rows


def lines(rows):
    start = next((r["m_pct"] for r in rows if r["any_pct"] > 0), None)
    half = next((r["m_pct"] for r in rows if r["all_pct"] >= 50), None)
    return {"start_pct": start, "half_pct": half}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    sw = {}
    sw[0.0] = sweep(F, 0.0, 800, 950)
    sw[0.025] = sweep(F, 0.025, 800, 950)
    sw[0.05] = sweep(F, 0.05, 800, 950)
    sw[0.10] = sweep(F, 0.10, 700, 950)
    by_d = []
    for d, rows in sw.items():
        ln = lines(rows)
        by_d.append({"d_pt": d * 100, "formula_start_pct": (N - 1) / N * 100 - d * 100,
                     "start_pct": ln["start_pct"], "half_pct": ln["half_pct"],
                     "max_middle_pct": max(r["middle_pct"] for r in rows)})
    main_s = {"formula_same_pct": (N - 1) / N * 100}
    d0 = {r["m_pct"]: r for r in sw[0.0]}
    main_s["d0_at"] = {str(k): d0[k] for k in (89.9, 90.0, 90.1)}
    d5 = {r["m_pct"]: r for r in sw[0.05]}
    main_s["d5_at"] = {str(k): d5[k] for k in (85.0, 85.1, 85.5, 86.0, 86.1, 86.2, 87.0, 88.0, 90.0, 94.9)}
    main_s["by_d"] = by_d
    # 均等ではどの回も「0台か全部か」：止まる台数の平均＝9×全部止まる割合 になっているか
    main_s["d5_max_middle_pct"] = max(r["middle_pct"] for r in sw[0.05])
    main_s["d5_max_abs_mean_minus_9all"] = max(abs(r["mean_stopped"] - 9 * r["all_pct"] / 100) for r in sw[0.05])
    out["main"] = main_s
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：場の作り直し（既定の幅±5ポイント） ----
    refield = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk)
        rows = sweep(Fk, 0.05, 840, 900)
        ln = lines(rows)
        r86 = next(r for r in rows if r["m_pct"] == 86.0)
        refield.append({"seed": NO * 100 + kk, "start_pct": ln["start_pct"], "half_pct": ln["half_pct"],
                        "all_pct_at_86": r86["all_pct"]})
    out["refield"] = refield
    print("refield", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join("" if x[k] is None else (f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k])) for k in ks) + "\n")
    wcsv(RES / "lines_by_width.csv", by_d)
    wcsv(RES / "refield.csv", refield)
    allrows = [r for d in sw for r in sw[d]]
    wcsv(DATA / "sweep_01pt.csv", allrows)

    # ---- 図1：全部止まる割合（0.1ポイント刻み） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    cols = {0.0: INK, 0.025: GREEN, 0.05: BLUE, 0.10: ORANGE}
    labs = {0.0: "ばらつきなし", 0.025: "±2.5ポイント", 0.05: "±5ポイント（既定）", 0.10: "±10ポイント"}
    for d in (0.10, 0.05, 0.025, 0.0):
        rows = [r for r in sw[d] if r["m_pct"] >= 78]
        ax.plot([r["m_pct"] for r in rows], [r["all_pct"] for r in rows], color=cols[d],
                lw=2.2 if d == 0.05 else 1.4, label=labs[d], drawstyle="steps-post" if d == 0.0 else "default")
    ax.axhline(50, color=GRAY, lw=0.8, ls=":")
    h5 = lines(sw[0.05])["half_pct"]
    ax.annotate(f"全部に広がる線 {h5:.1f}%", xy=(h5, 50), xytext=(h5 - 6.2, 68), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax.annotate("式どおり 90%を超えたとき", xy=(90.1, 100), xytext=(90.6, 80), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set_xlim(78, 95); ax.set_ylim(0, 105)
    ax.set_xlabel("ふだんの使用の割合の平均（%）"); ax.set_ylabel("全部（9台）止まる回の割合（%）")
    ax.set_title("1台の止まりが全部に広がる回の割合（10台・残り全部で均等）")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_all_share_by_mean.png", SRC + "。0.1ポイント刻み")

    # ---- 図2：幅ごとの出はじめと全部に広がる線 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    yy = np.arange(len(by_d))
    for i, r in enumerate(by_d):
        ax.plot([r["start_pct"], r["half_pct"]], [i, i], color=LIGHT, lw=6, solid_capstyle="butt")
        ax.plot(r["formula_start_pct"], i, marker="|", color=GRAY, ms=16, mew=2)
        ax.plot(r["start_pct"], i, "o", color=GREEN, ms=7)
        ax.plot(r["half_pct"], i, "s", color=BLUE, ms=7)
        ax.text(r["half_pct"] + 0.35, i, f"出はじめ {r['start_pct']:.1f}%・線 {r['half_pct']:.1f}%", va="center", fontsize=8.5)
    ax.plot([], [], "o", color=GREEN, label="連鎖の出はじめ（新しく数えた）")
    ax.plot([], [], "s", color=BLUE, label="全部に広がる線（新しく数えた）")
    ax.plot([], [], marker="|", ls="", color=GRAY, ms=12, mew=2, label="式の出はじめ 90%−幅")
    ax.set_yticks(yy); ax.set_yticklabels([labs[r["d_pt"] / 100] for r in by_d])
    ax.set_xlim(78, 97); ax.set_xlabel("ふだんの使用の割合の平均（%）")
    ax.set_title("ばらつきの幅が大きいほど、線は90%より下に来る")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_ylim(-0.6, len(by_d) - 0.4)
    save(fig, f"a{NO}_lines_by_width.png", SRC + "。ばらつきなしは出はじめと線が同じ")

    # ---- 図3：場の作り直し ----
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    names = ["もとの場\n2721"] + [f"作り直し\n{r['seed']}" for r in refield]
    vals = [h5] + [r["half_pct"] for r in refield]
    st = [lines(sw[0.05])["start_pct"]] + [r["start_pct"] for r in refield]
    xx = np.arange(len(vals))
    ax.plot(xx, st, "o", color=GREEN, ms=8, label="連鎖の出はじめ")
    ax.plot(xx, vals, "s", color=BLUE, ms=8, label="全部に広がる線")
    for xi, a, b in zip(xx, st, vals):
        ax.text(xi + 0.12, a, f"{a:.1f}", va="center", fontsize=8.5)
        ax.text(xi + 0.12, b, f"{b:.1f}", va="center", fontsize=8.5)
    ax.set_ylim(84.5, 87.0); ax.set_xlim(-0.5, len(vals) - 0.3); ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("ふだんの使用の割合の平均（%）")
    ax.set_title("場を作り直しても線は86.2〜86.3%（±5ポイント）")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
    save(fig, f"a{NO}_refield.png", SRC + "。縦軸は84.5%から（点で示す）。作り直しは seed 272101〜272105")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
