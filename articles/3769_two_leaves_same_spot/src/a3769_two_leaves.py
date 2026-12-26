"""3769 同じ所から同時に放した2枚の葉が着く時刻の差は、25m・100m・400m先で、別々の所から放した2枚の差の何%ずつになるのか？（流れる葉）

放す所は、同じ所の組も別々の組もでたらめ。放したあとは1枚ずつ別にゆれる。1万組ずつ。
主な値は、組ごとの差の真ん中の値どうしの割り算。乱数の種は 3769。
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


SRC = "出典：作成者が置いた架空の小川に流した葉（乱数の種 3769）"
PAIRS = 10000


def two_groups(seed=3769, pairs=PAIRS, **kw):
    """同じ所から放した2枚の組と、別々の所から放した2枚の組を流す。放す所は、始めの pairs 個を2回ずつ（同じ所）・
    2個ずつ組に（別々）。どちらも、放したあとは1枚ずつ別にゆれる"""
    y = starts("random", 2 * pairs, seed)
    return (drift(np.repeat(y[:pairs], 2), [seed, 1], MARKS, **kw), drift(y, [seed, 2], MARKS, **kw), y[:pairs])


def gaps(d, i):
    return np.abs(d["time"][i, 0::2] - d["time"][i, 1::2])


def ratios(same, diff):
    """長さごとの、着く時刻の差（同じ所÷別々の所、%）。真ん中の値どうしと、平均どうし"""
    out = []
    for i, L in enumerate(MARKS):
        p, q = gaps(same, i), gaps(diff, i); n = len(p)
        out.append({"m": L, "same_median_s": np.median(p), "diff_median_s": np.median(q),
                    "same_mean_s": p.mean(), "diff_mean_s": q.mean(),
                    "median_pct": band(lambda s: 100 * np.median(p[s]) / np.median(q[s]), n),
                    "mean_pct": band(lambda s: 100 * p[s].mean() / q[s].mean(), n)})
    return out


def flat(name, r):
    return {"case": name, **{f"median_pct_{x['m']}m": x["median_pct"][0] for x in r},
            **{f"mean_pct_{x['m']}m": x["mean_pct"][0] for x in r}}


def draw(out):
    """図を描く（results に書いた値から）"""
    base, cases = out["main"], out["cases"]
    # ---- 図1：差の真ん中の値（秒） ----
    three = [0, 2, 4]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, i in zip(axes, three):
        r = base[i]
        b = ax.bar([0], [r["same_median_s"]], color="white", edgecolor=GREEN, linewidth=2, width=0.6, label="同じ所から放した2枚")
        c = ax.bar([1], [r["diff_median_s"]], color=GREEN, edgecolor=GREEN, linewidth=2, width=0.6, label="別々の所から放した2枚")
        for x, v in ((0, r["same_median_s"]), (1, r["diff_median_s"])):
            ax.text(x, v + 0.02 * r["diff_median_s"], show(v) + "秒", ha="center", va="bottom", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["同じ所", "別々の所"])
        ax.set_ylim(0, 1.18 * r["diff_median_s"]); ax.set_title(f"{r['m']}m先（{show(r['median_pct'][0])}%）", fontsize=12)
    axes[0].set_ylabel("2枚が着く時刻の差の真ん中の値（秒）")
    fig.legend(handles=[b, c], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=10)
    fig.suptitle("同じ所から放した2枚の差は、流す長さが短いほど、別々の所の2枚より小さい（1万組ずつ。縦の目盛りは図ごとに違う）", y=1.01, fontsize=13)
    save(fig, "a3769_gap_seconds.png", SRC, y=-0.07)

    # ---- 図2：長さと割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(MARKS))
    for key, mk, ls, nm, dx in (("median_pct", "o", "-", "真ん中の値どうしで割る", -0.04), ("mean_pct", "s", "--", "平均どうしで割る", 0.04)):
        v = np.array([r[key] for r in base])
        ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, color=GREEN, ecolor=INK, capsize=3,
                    elinewidth=1, ms=7, mfc=GREEN if mk == "o" else "white", mew=1.5, zorder=3)
        ax.plot(x + dx, v[:, 0], ls, color=GREEN, lw=1.6)
        ax.plot([], [], ls, marker=mk, color=GREEN, mfc=GREEN if mk == "o" else "white", mew=1.5, ms=7, label=nm)
        for a, b_ in zip(x, v):
            low = key == "median_pct"
            ax.text(a + (0.1 if low else -0.02), b_[0] - 5 if low else b_[2] + 2.2, show(b_[0], 1), fontsize=9,
                    ha="left" if low else "center", va="center" if low else "bottom", bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axhline(100, color=INK, ls=":", lw=1.2); ax.text(-0.35, 101, "別々の所の2枚と同じ", fontsize=9, va="bottom")
    ax.set_xticks(x); ax.set_xticklabels([f"{m}m" for m in MARKS]); ax.set_xlim(-0.4, 4.4); ax.set_ylim(0, 116)
    ax.set_xlabel("流す長さ"); ax.set_ylabel("別々の所の2枚の差に対する割合（%）")
    ax.set_title("短いうちは、割り方で値が大きく違う"); ax.legend(frameon=False, loc="lower right", fontsize=10)
    save(fig, "a3769_ratio_by_length.png", SRC + "。細い線は、組を20に分けて出した幅")

    # ---- 図3：決まりを1つ変える ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharey=True)
    for ax, L in zip(axes, (25, 100, 400)):
        k = f"median_pct_{L}m"; yy = np.arange(len(cases))[::-1]
        ax.axvspan(*out["remake_range"][k], color=LIGHT, alpha=0.5, lw=0, label="作り直し5通りの範囲")
        ax.plot([c[k] for c in cases], yy, "o", color=GREEN, ms=7, label="真ん中の値どうしの割合")
        for c, a in zip(cases, yy):
            ax.text(c[k], a + 0.2, show(c[k], 1), fontsize=9, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.6))
        ax.axvline(100, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 115); ax.set_ylim(-0.6, len(cases) - 0.2)
        ax.set_yticks(yy); ax.set_yticklabels([c["case"] for c in cases], fontsize=10)
        ax.set_title(f"{L}m先", fontsize=12); ax.set_xlabel("割合（%）")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.08), fontsize=10)
    fig.suptitle("割合を大きく動かすのは、ゆれの強さ", y=1.0, fontsize=13)
    save(fig, "a3769_rules.png", SRC, y=-0.1)


def main():
    t0 = time.time()
    out = {"field_check": check()}
    same, diff, y = two_groups()
    base = ratios(same, diff); out["main"] = base

    # ---- 2枚とも一度も止まらない組だけ ----
    out["never_caught_pairs"] = []
    for i, L in enumerate(MARKS):
        r = {"m": L}; g = {}
        for k, d in (("same", same), ("diff", diff)):
            ok = ~(d["caught"][i, 0::2] | d["caught"][i, 1::2]); g[k] = gaps(d, i)[ok]
            r[k + "_pairs"] = int(ok.sum()); r[k + "_median_s"] = np.median(g[k]); r[k + "_mean_s"] = g[k].mean()
        r["median_pct"] = 100 * r["same_median_s"] / r["diff_median_s"]
        r["mean_pct"] = 100 * r["same_mean_s"] / r["diff_mean_s"]
        out["never_caught_pairs"].append(r)

    # ---- 同じ所の組を、放した所（岸からの距離）で分ける ----
    out["by_release"] = []
    from_bank = 2 - np.abs(y)
    for lo in (0.0, 0.5, 1.0, 1.5):
        m = (from_bank >= lo) & (from_bank < lo + 0.5)
        r = {"from_bank_m": f"{lo:g}〜{lo + 0.5:g}", "pairs": int(m.sum())}
        for i, L in enumerate(MARKS):
            r[f"same_median_s_{L}m"] = np.median(gaps(same, i)[m])
            r[f"pct_of_diff_median_{L}m"] = 100 * r[f"same_median_s_{L}m"] / base[i]["diff_median_s"]
            r[f"same_mean_s_{L}m"] = gaps(same, i)[m].mean()
            r[f"pct_of_diff_mean_{L}m"] = 100 * r[f"same_mean_s_{L}m"] / base[i]["diff_mean_s"]
        out["by_release"].append(r)

    # ---- 組を3倍（別の種） ----
    out["pairs_30000"] = ratios(*two_groups(376900, 3 * PAIRS)[:2])
    # ---- 決まりを1つ変える・作り直し・刻み ----
    cases = [flat("主な場", base)]
    cases += [flat(k, ratios(*two_groups(**kw)[:2])) for k, kw in RULES]
    remake = [flat(f"作り直し{i}", ratios(*two_groups(376900 + i)[:2])) for i in range(1, 6)]
    steps = [flat("刻み0.25秒（主な場）", base)] + [flat(f"刻み{d}秒", ratios(*two_groups(dt=d)[:2])) for d in STEPS]
    out["cases"], out["remake"], out["steps"] = cases, remake, steps
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "case"}

    with open(RES / "a3769_main.json", "w", encoding="utf-8") as f:
        json.dump(clean(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", cases + remake + steps[1:])
    write_csv(RES / "by_release.csv", out["by_release"])
    write_csv(DATA / "pair_gaps.csv", [{"pair": j + 1, "release_from_center_m": float(y[j]),
              **{f"{k}_{MARKS[i]}m_s": float(gaps(d, i)[j]) for i in (0, 2, 4) for k, d in (("same", same), ("diff", diff))}}
              for j in range(PAIRS)])

    draw(clean(out))
    print("秒", round(time.time() - t0, 1), "確かめの値", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
