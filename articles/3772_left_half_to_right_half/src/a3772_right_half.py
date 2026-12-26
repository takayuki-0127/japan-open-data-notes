"""3772 川の左半分から放した葉のうち、25m・100m・400m先に着くとき右半分にいる葉は、何%ずつなのか？（流れる葉）

左半分から同じ確率で放し、同じ長さに着いたときの横の所を見る。乱数の種は 3772。800m先は別の番号（2）の乱数。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

RULES = [("ゆれ半分（1秒0.045m）", {"sway": 0.045}), ("ゆれ2倍（1秒0.18m）", {"sway": 0.18}),
         ("真ん中が平らな流れ（4乗）", {"shape": 4}), ("止まる割合2倍（1秒0.04）", {"catch": 0.04}),
         ("止まる時間2倍（平均120秒）", {"rest": 120.0}), ("止まらない（割合0）", {"catch": 0.0})]
STEPS = (0.5, 0.125, 0.0625)
MU = mean_flow()


def clean(v):
    """json に書く前に、丸めの端だけを落とす（小数10桁）"""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 10) if isinstance(v, (float, np.floating)) else v


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in keys])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(keys)}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def bars(ax, x, vals, **kw):
    """棒と幅の線。vals は [値, 下, 上] の並び"""
    v = np.array(vals, float)
    b = ax.bar(x, v[:, 0], **kw)
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    return b


SRC = "出典：作成者が置いた架空の小川に流した葉（乱数の種 3772）"


def left_start(seed=3772):
    """左半分（−2〜0m）から同じ確率で放す所"""
    return -np.abs(starts("random", LEAVES, seed))


def run(seed=3772, marks=MARKS, key=1, **kw):
    return drift(left_start(seed), [seed, key], marks, **kw)["side"]


def right(side):
    return [band(lambda s: 100 * (q[s] > 0).mean(), len(q)) for q in side]


def flat(name, side):
    return {"case": name, **{f"right_{L}m_pct": v[0] for L, v in zip(MARKS, right(side))}}


def draw(out):
    """図を描く（results に書いた値から）"""
    R = [[r["right_pct"], r["low"], r["high"]] for r in out["main"]]
    cases, calc_cases = out["cases"], out["calc_cases"]
    # ---- 図1：着いたときの横の所 ----
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), sharey=True); b = np.arange(-2, 2.01, 0.25)
    for ax, h, tt, i in zip(axes, out["hist_25cm_pct"], ("放した所", "25m先", "100m先", "400m先"), (None, 0, 2, 4)):
        h = np.array(h); c = (b[:-1] + b[1:]) / 2
        ax.bar(c[c < 0], h[c < 0], width=0.25, color="white", edgecolor=BROWN, linewidth=1.2, label="左半分にいる葉")
        ax.bar(c[c > 0], h[c > 0], width=0.25, color=BROWN, edgecolor="white", linewidth=0.8, label="右半分にいる葉")
        ax.axvline(0, color=INK, lw=1); ax.plot(np.linspace(-2, 2, 81), 100 * 0.25 * flow(np.linspace(-2, 2, 81)) / (MU * WIDTH), ":", color=INK, lw=1.4,
                label="とても長く流したときの形（式：その所の流れの速さに比例）")
        ax.set_title(tt + ("（右半分0%）" if i is None else f"（右半分{show(R[i][0])}%）"), fontsize=11.5)
        ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_xticklabels(["−2", "−1", "0", "1", "2"]); ax.set_xlabel("真ん中からの横の所（m）")
    axes[0].set_ylabel("25cmごとの葉の割合（%）")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.09), fontsize=10)
    fig.suptitle("左半分から放した葉は、少しずつ右半分へ広がる", y=1.02, fontsize=13)
    save(fig, "a3772_where.png", SRC + "。同じ20,000枚", y=-0.11)
    # ---- 図2：長さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); grid = np.arange(0, 1001, 10)
    ax.plot(grid, [100 * abs(r["right"]) for r in by_length("left", grid)], ":", color=INK, lw=1.5, label="乱数を使わない計算")
    px, pv = list(MARKS) + [800], np.array(R + [out["leaves_800m"]])
    ax.errorbar(px, pv[:, 0], yerr=[pv[:, 0] - pv[:, 1], pv[:, 2] - pv[:, 0]], fmt="o", color=BROWN, ecolor=INK, elinewidth=1, capsize=3, ms=7, label="流した葉（20,000枚）")
    for a, v in zip(px, pv[:, 0]):
        ax.text(a + 14, v - 1.2, show(v) + "%", fontsize=9.5, va="top")
    ax.axhline(50, color=GRAY, lw=1.2); ax.text(1000, 50.6, "半々", ha="right", fontsize=10)
    ax.set_xlim(0, 1010); ax.set_ylim(0, 56); ax.set_xlabel("流す長さ（m）"); ax.set_ylabel("右半分にいる葉の割合（%）")
    ax.set_title("400m先でも、まだ半々には届かない"); ax.legend(frameon=False, loc="lower right", fontsize=10)
    save(fig, "a3772_by_length.png", SRC + "。800m先だけは別の乱数で流した")
    # ---- 図3：決まりを1つ変える ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True); yy = np.arange(len(cases))[::-1]
    for ax, L in zip(axes, (25, 100, 400)):
        k = f"right_{L}m_pct"; ax.axvline(50, color=GRAY, lw=1.2)
        ax.plot([c[k] for c in calc_cases], yy, "|", color=INK, ms=18, mew=1.5, label="乱数を使わない計算")
        ax.plot([c[k] for c in cases], yy, "o", color=BROWN, ms=7, label="流した葉")
        for a, c in zip(yy, cases):
            right_side = c[k] < 40
            ax.text(c[k] + (2 if right_side else -2), a, show(c[k], 1), va="center", ha="left" if right_side else "right", fontsize=9.5)
        ax.set_xlim(0, 58); ax.set_title(f"{L}m先", fontsize=12); ax.set_xlabel("右半分にいる葉の割合（%）")
    axes[0].set_yticks(yy); axes[0].set_yticklabels([c["case"] for c in cases], fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.08), fontsize=10)
    fig.suptitle("割合を大きく動かすのは、ゆれの強さ（灰色の線は半々）", y=1.0, fontsize=13)
    save(fig, "a3772_rules.png", SRC, y=-0.1)


def main():
    t0 = time.time()
    out = {"field_check": check()}
    side = run(); y = left_start(); R = right(side)
    lengths = (5, 10, 25, 50, 100, 200, 300, 400, 500, 600, 800, 1000, 1600)
    calc = [100 * r["right"] for r in by_length("left", lengths)]
    out["main"] = [{"m": L, "right_pct": v[0], "low": v[1], "high": v[2], "calc_pct": calc[lengths.index(L)],
                    "exactly_center": int((q == 0).sum())} for L, v, q in zip(MARKS, R, side)]
    out["calc"] = [{"m": L, "right_pct": v} for L, v in zip(lengths, calc)]
    far = run(marks=(800,), key=2); out["leaves_800m"] = right(far)[0]

    # ---- 放した所（真ん中からの距離）で分ける ----
    out["by_release"] = []
    for lo in (0.0, 0.5, 1.0, 1.5):
        z = (-y >= lo) & (-y < lo + 0.5)
        out["by_release"].append({"from_center_m": f"{lo:g}〜{lo + 0.5:g}", "leaves": int(z.sum()),
                                  **{f"right_{L}m_pct": 100 * (q[z] > 0).mean() for L, q in zip(MARKS, side)}})
    # ---- 着いたときの横の所（50cm ごと） ----
    edges = np.arange(-2, 2.01, 0.5)
    out["where"] = [{"from_center_m": f"{a:+g}〜{a + 0.5:+g}".replace("-", "−"), **{f"at_{L}m_pct": 100 * ((q >= a) & (q < a + 0.5 + (a == 1.5))).mean()
                     for L, q in zip(MARKS, side)},
                     "very_long_formula_pct": 100 * flow(np.linspace(a, a + 0.5, 20001)[:-1] + 0.0000125).mean() * 0.5 / (MU * WIDTH)}
                    for a in edges[:-1]]

    out["hist_25cm_pct"] = [100 * np.histogram(q, np.arange(-2, 2.01, 0.25))[0] / LEAVES for q in (y, side[0], side[2], side[4])]

    cases = [flat("主な場", side)] + [flat(k, run(**kw)) for k, kw in RULES]
    calc_cases = [{"case": k, **{f"right_{L}m_pct": 100 * r["right"] for L, r in zip(MARKS, by_length("left", MARKS, **kw))}}
                  for k, kw in [("主な場", {})] + RULES]
    remake = [flat(f"作り直し{i}", run(377200 + i)) for i in range(1, 6)]
    steps = [flat(f"刻み{d}秒", run(dt=d)) for d in STEPS]
    out["cases"], out["calc_cases"], out["remake"], out["steps"] = cases, calc_cases, remake, steps
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "case"}

    with open(RES / "a3772_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", [{"how": h, **r} for h, rs in (("葉を流す", cases + remake + steps), ("計算", calc_cases)) for r in rs])
    write_csv(RES / "calc_by_length.csv", out["calc"]); write_csv(RES / "where.csv", out["where"])
    write_csv(DATA / "leaves_side.csv", [{"leaf": j + 1, "release_from_center_m": float(y[j]),
              **{f"side_{L}m": float(q[j]) for L, q in zip(MARKS, side)}} for j in range(LEAVES)])

    draw(clean(out))
    print("秒", round(time.time() - t0, 1), "確かめの値", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
