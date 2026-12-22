"""2724 使用の割合を70%から90%まで1ポイントずつ上げると、1台の止まりから止まる台数の平均は、どこで跳ね上がるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、20,000回）。台10・残り全部で均等に受け持つ決まり・ばらつき±5ポイント。
使用の割合の平均70〜90%を1ポイント刻み（21通り）で、止まる台数の平均と全部止まる回の割合を数え、
1ポイント上げたときの止まる台数の平均の増え（跳ね上がり）を並べる。
確かめ：幅0（ばらつきなし）・±10ポイント、台20、場の作り直し5通り（seed 2724×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2724
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場（20,000回、乱数 seed 2721）"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def steps(F, n, d, lo=70, hi=90):
    f0 = first_mask(F, n)
    rows, prev = [], None
    for mp in range(lo, hi + 1):
        if mp / 100 + d >= 1:
            break
        x = n_stopped(cascade_equal(loads(F, n, mp / 100, d), f0), f0)
        mean = float(x.mean())
        rows.append({"n": n, "d_pt": round(d * 100, 1), "m_pct": float(mp), "mean_stopped": mean,
                     "stop_ratio_pct": mean / (n - 1) * 100, "all_pct": float((x == n - 1).mean() * 100),
                     "any_pct": float((x > 0).mean() * 100), "middle_pct": float(((x > 0) & (x < n - 1)).mean() * 100),
                     "step_gain": (mean - prev) if prev is not None else 0.0})
        prev = mean
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    base = steps(F, 10, 0.05)
    d0 = steps(F, 10, 0.0, 70, 91)
    d10 = steps(F, 10, 0.10)
    n20 = steps(F, 20, 0.05, 70, 94)

    def jumps(rows):
        g = sorted(rows[1:], key=lambda r: -r["step_gain"])
        return [{"from_pct": r["m_pct"] - 1, "to_pct": r["m_pct"], "gain": r["step_gain"]} for r in g[:3]]

    def last_zero(rows):
        return max(r["m_pct"] for r in rows if r["mean_stopped"] == 0)

    main_s = {"base": base, "top_jumps": jumps(base), "last_zero_pct": last_zero(base),
              "max_middle_pct": max(r["middle_pct"] for r in base),
              "max_abs_mean_minus_9all": max(abs(r["mean_stopped"] - 9 * r["all_pct"] / 100) for r in base),
              "d0_last_zero_pct": last_zero(d0), "d0_top_jumps": jumps(d0),
              "d10_last_zero_pct": last_zero(d10), "d10_top_jumps": jumps(d10),
              "d10_max_middle_pct": max(r["middle_pct"] for r in d10),
              "n20_last_zero_pct": last_zero(n20), "n20_top_jumps": jumps(n20)}
    out["main"] = main_s
    out["d0"] = d0
    out["d10"] = d10
    out["n20"] = n20
    print("main", round(time.time() - t0, 1))

    refield = []
    for kk in range(1, 6):
        rows = steps(make_field(seed=NO * 100 + kk), 10, 0.05, 84, 90)
        refield.append({"seed": NO * 100 + kk, "last_zero_pct": last_zero(rows),
                        **{f"mean_{int(r['m_pct'])}": r["mean_stopped"] for r in rows},
                        "top_jump_to_pct": jumps(rows)[0]["to_pct"], "top_jump_gain": jumps(rows)[0]["gain"]})
    out["refield"] = refield
    print("refield", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "steps_base.csv", base)
    wcsv(RES / "refield.csv", refield)
    wcsv(DATA / "steps_all.csv", base + d0 + d10 + n20)

    # ---- 図1：1ポイントごとの止まる台数の平均 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    xs = [r["m_pct"] for r in base]
    ax.bar(xs, [r["mean_stopped"] for r in base], color=BLUE, width=0.7, label="±5ポイント（既定）")
    ax.plot([r["m_pct"] for r in d0], [r["mean_stopped"] for r in d0], color=INK, marker="o", ms=3, lw=1.2, label="ばらつきなし")
    ax.plot([r["m_pct"] for r in d10], [r["mean_stopped"] for r in d10], color=ORANGE, marker="o", ms=3, lw=1.2, label="±10ポイント")
    for r in base:
        if 85 <= r["m_pct"] <= 90:
            if r["mean_stopped"] > 1:
                ax.text(r["m_pct"], r["mean_stopped"] - 0.15, fmt(r["mean_stopped"], 3), ha="center", va="top", fontsize=7.5,
                        zorder=5, color="white", rotation=90)
            else:
                ax.text(r["m_pct"], r["mean_stopped"] + 0.2, fmt(r["mean_stopped"], 3), ha="center", fontsize=7.5, zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(range(70, 92, 2)); ax.set_xlim(69.3, 91.7); ax.set_ylim(0, 10)
    ax.set_xlabel("ふだんの使用の割合の平均（%、1ポイント刻み）"); ax.set_ylabel("止まる台数の平均（最大9台）")
    ax.set_title("85%までは0台、そこから2ポイントでほぼ全部へ（10台・残り全部で均等）")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_mean_by_step.png", SRC + "。台10。棒は±5ポイント、線は確かめ")

    # ---- 図2：1ポイント上げたときの増え ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    gx = [r["m_pct"] for r in base[1:]]
    gv = [r["step_gain"] for r in base[1:]]
    top = jumps(base)[0]["to_pct"]
    ax.bar(gx, gv, color=[ORANGE if x == top else LIGHT for x in gx], width=0.7)
    for x, v in zip(gx, gv):
        if v > 0.05:
            ax.text(x, v + 0.08, f"+{fmt(v, 3)}", ha="center", fontsize=7.5)
    ax.set_xticks(gx[::2]); ax.set_xticklabels([f"{int(x - 1)}→{int(x)}" for x in gx[::2]], fontsize=8)
    ax.set_ylim(0, 4.5); ax.set_xlabel("使用の割合の平均を1ポイント上げる（%）")
    ax.set_ylabel("止まる台数の平均の増え（台）")
    ax.set_title("1ポイントでいちばん大きく増えるのは86→87%")
    save(fig, f"a{NO}_step_gain.png", SRC + "。台10・±5ポイント")

    # ---- 図3：10台と20台（止まる台数÷残りの台数） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot([r["m_pct"] for r in base], [r["stop_ratio_pct"] for r in base], color=BLUE, marker="o", ms=4, label="10台（÷9台）")
    ax.plot([r["m_pct"] for r in n20], [r["stop_ratio_pct"] for r in n20], color=ORANGE, marker="o", ms=4, label="20台（÷19台）")
    ax.set_xlim(69.5, 94.5); ax.set_ylim(0, 105)
    ax.set_xlabel("ふだんの使用の割合の平均（%、1ポイント刻み）"); ax.set_ylabel("止まる台数÷残りの台数（%）")
    ax.set_title("20台では跳ね上がる所が右へ動く（±5ポイント）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_n10_vs_n20.png", SRC + "。残り全部で均等に受け持つ決まり")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
