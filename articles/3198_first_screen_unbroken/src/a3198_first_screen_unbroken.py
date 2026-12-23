"""3198 最初の1画面（高さ800）に全体が入る枠のうち、並びの先頭から途切れずに続くのは、3つの決まりでそれぞれ何枚なのか？（段違いに並べる画面）

共通の場（場の種3189）の20,000通り×100枚を3つの決まりで3列に置き、枠の下の端が800以下の枠を「全体が入る」と数える。
1枚目から順に見て、初めて入らない枠が出るまでの枚数を並びごとに数える。場面の種（3198）は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, PLACE, RULES, stack, mean_band, q_inv, field_check, rounded, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空の場（段違いに並べる画面、乱数の種 3189）"
JP = {"turn": "順番に入れる", "low": "いちばん低い列へ入れる", "small": "差を小さくする"}
CO = {"turn": ORANGE, "low": BLUE, "small": GREEN}
PALE = {"turn": "#fce6dc", "low": "#e6effa", "small": "#dff0e9"}
ORDER = ("low", "turn", "small")
REMAKE = tuple(range(318901, 318906))


def count(H, k, V=800, c=3):
    """並びごとの、途切れずに続く枚数と、全体が入る枚数"""
    top = stack(H, PLACE[k](H, c), c)[0]; inside = top + H <= V
    return np.cumprod(inside, 1).sum(1), inside.sum(1)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["%.6f" % v if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H = make_field(); B = make_field(bend=2.0)

    R = {k: count(H, k) for k in RULES}; out["main"] = {}
    for k in ORDER:
        run, inn = R[k]
        out["main"][k] = {"run": mean_band(run), "inside": mean_band(inn), "after_break": mean_band(inn - run),
                          "broken_pct": [100 * x for x in mean_band(run < inn)], "run_q10_q50_q90": [int(q_inv(run, q)) for q in (.1, .5, .9)],
                          "run_min_max": [int(run.min()), int(run.max())]}
    pairs = (("low", "turn"), ("turn", "small"), ("low", "small"))
    out["diff"] = {a + "_minus_" + b: {"mean": mean_band(R[a][0] - R[b][0]), "more_pct": float(100 * np.mean(R[a][0] > R[b][0])),
                                       "same_pct": float(100 * np.mean(R[a][0] == R[b][0])), "fewer_pct": float(100 * np.mean(R[a][0] < R[b][0]))} for a, b in pairs}

    var = []
    def add(name, h, V=800, c=3):
        d = {"variant": name}; z = {k: count(h, k, V, c) for k in ORDER}
        for k in ORDER:
            d[k], d[k + "_lo"], d[k + "_hi"] = mean_band(z[k][0]); d[k + "_inside"] = float(z[k][1].mean()); d[k + "_broken_pct"] = float(100 * np.mean(z[k][0] < z[k][1]))
        for a, b in pairs[:2]: _, d[a + "_" + b + "_lo"], d[a + "_" + b + "_hi"] = mean_band(z[a][0] - z[b][0])
        var.append(d)
    for V in (400, 600, 800, 1200, 1600): add("1画面の高さ%d" % V, H, V)
    for n in (10, 30): add("%d枚" % n, H[:, :n])
    for c in (2, 4, 6): add("%d列" % c, H, 800, c)
    add("低い枠が多い", B); out["variants"] = var

    re = []
    for s in REMAKE:
        h = make_field(s); z = {k: count(h, k) for k in ORDER}
        re.append(dict({"seed": s}, **{k: float(z[k][0].mean()) for k in ORDER}, low_minus_turn=float((z["low"][0] - z["turn"][0]).mean()),
                       turn_minus_small=float((z["turn"][0] - z["small"][0]).mean()), **{k + "_broken_pct": float(100 * np.mean(z[k][0] < z[k][1])) for k in ORDER}))
    out["remake"] = re
    with open(RES / "a3198_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", re)
    wcsv(DATA / "run_counts.csv", [dict({"run": r}, **{k: int((R[k][0] == r).sum()) for k in ORDER}) for r in range(0, max(int(R[k][0].max()) for k in ORDER) + 1)])

    # ---- 図1：途切れずに続く枚数と、途切れた後ろにある入った枠 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, k in enumerate(ORDER):
        m = out["main"][k]; a, b = m["run"][0], m["after_break"][0]
        ax.bar(i, a, width=.55, color=CO[k]); ax.bar(i, b, bottom=a, width=.55, fc="white", ec=CO[k], hatch="///", lw=1)
        ax.errorbar(i, a, yerr=[[a - m["run"][1]], [m["run"][2] - a]], color=INK, capsize=3, lw=1)
        ax.text(i, a / 2, "%.2f枚" % a, ha="center", va="center", color="white", fontsize=12); ax.text(i, a + b + .15, "全体が入る枠 %.2f枚" % m["inside"][0], ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([JP[k] for k in ORDER]); ax.set_ylim(0, 11.6); ax.set_ylabel("枠の数（枚）")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=GRAY), Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="///")], labels=["1枚目から途切れずに続く", "途切れた後ろにあるが、全体が入る"], frameon=False, loc="upper right", ncols=2, fontsize=9.5)
    ax.set_title("入る枚数はほぼ同じでも、続きで入る枚数は決まりで違う")
    save(fig, "a3198_run_by_rule.png", SRC + "。1画面の高さ800、3列、100枚、20,000通りの平均")

    # ---- 図2：1つの並びの例（続く枚数がどの決まりでも真ん中の値で、3つとも途切れる、いちばん番号の小さい並び） ----
    i0 = int(np.argmax(np.all([(R[k][0] < R[k][1]) & (R[k][0] == out["main"][k]["run_q10_q50_q90"][1]) for k in ORDER], 0))); out["sample_set"] = i0 + 1
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.6))
    for ax, k in zip(axes, ORDER):
        h = H[i0:i0 + 1]; col = PLACE[k](h); top, _ = stack(h, col)
        run = R[k][0][i0]
        for i in range(100):
            if top[0, i] >= 1200: continue
            inn = top[0, i] + h[0, i] <= 800
            ax.add_patch(Rectangle((col[0, i], top[0, i]), 1, h[0, i], fc=CO[k] if i < run else PALE[k], ec=INK, lw=.8, hatch="//" if inn and i >= run else None, alpha=.75 if i < run else 1))
            if 1200 - top[0, i] < 60: continue
            y = top[0, i] + min(h[0, i], 1200 - top[0, i]) / 2
            ax.text(col[0, i] + .5, y, str(i + 1), ha="center", va="center", fontsize=11, bbox=dict(fc="white", ec="none", pad=1.2))
        ax.axhline(800, color=INK, ls=":", lw=2); ax.set_xlim(0, 3); ax.set_ylim(1200, 0); ax.set_xticks([.5, 1.5, 2.5]); ax.set_xticklabels(["1", "2", "3"]); ax.set_xlabel("左から何番目の列か")
        ax.set_title("%s\n続き %d枚・全体が入る %d枚" % (JP[k], run, R[k][1][i0]), fontsize=11)
    axes[0].set_ylabel("画面の上からの位置（点線＝1画面の下の端 800）")
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=GRAY, ec=INK), Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//"), Rectangle((0, 0), 1, 1, fc="white", ec=INK)],
               labels=["途切れずに続く枠", "途切れた後ろにあるが全体が入る枠", "全体は入らない枠"], loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.5, -.05))
    fig.tight_layout(); save(fig, "a3198_sample.png", SRC + "。%s通り目の並びの例。数字は並びの番号" % format(i0 + 1, ","), y=-.07)

    # ---- 図3：1画面の高さ・列の数を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); mk = {"low": "o", "turn": "s", "small": "^"}; by = {d["variant"]: d for d in var}; by["3列"] = by["1画面の高さ800"]
    for ax, xs, nm, xl in ((axes[0], (400, 600, 800, 1200, 1600), "1画面の高さ%d", "1画面の高さ（3列）"), (axes[1], (2, 3, 4, 6), "%d列", "列の数（1画面の高さ800）")):
        for k in ORDER: ax.plot(xs, [by[nm % x][k] for x in xs], "-", marker=mk[k], color=CO[k], label=JP[k])
        ax.set_xticks(xs); ax.set_xlabel(xl); ax.set_ylim(0, 19); ax.set_ylabel("途切れずに続く枚数")
    axes[0].legend(frameon=False, loc="upper left"); fig.suptitle("1画面の高さや列の数を変えても、並ぶ順は同じ（100枚）", y=1.0)
    fig.tight_layout(); save(fig, "a3198_height_and_columns.png", SRC + "。20,000通りの平均")
    with open(RES / "a3198_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
