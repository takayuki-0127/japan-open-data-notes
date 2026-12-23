"""3492 桁を1つ多く、または少なく間違える人が5%まざると、20人の見当の外れは、平均・端を除いた平均・真ん中の値でそれぞれ何ポイント増えるのか？（みんなの見当）

共通の場（場の種3489）を使う。だれが、どちらの向きに間違えるかは、場面の種3492の乱数で決める。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の見当（乱数の種 3489・3492）"
REMAKES = (348901, 348902, 348903, 348904, 348905)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def mid(g): return miss(middle(g))


def avg(g): return miss(average(g))


def pct(m): return list(mean_band(100. * m))


def band3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}

N, RATE = 20, .05
WAYS = (("average", average), ("trimmed", trimmed), ("middle", middle))
NAMES = {"average": ("平均", ORANGE), "trimmed": ("端を除いた平均", GREEN), "middle": ("真ん中の値", BLUE)}


def draw(seed=3492): return np.random.default_rng([seed, 0]).random((100, RUNS))


def slip(g, u, rate=RATE, many=.5, times=10.):
    """1人ずつ rate の割合で間違える。間違いのうち many は times 倍、残りは times 分の1"""
    u = u[:len(g)]; return g * np.where(u < rate, np.where(u < rate * many, times, 1 / times), 1)


def grow(g, h, ways=WAYS):
    """間違いを足す前と後の外れと、同じ回どうしの差"""
    r = {}
    for k, f in ways:
        a, b = miss(f(g)), miss(f(h)); r[k] = {"before": mean_band(a), "after": mean_band(b), "added": mean_band(b - a)}
    return r


def main():
    out = checked(); own, both = make_noise(); u = draw(); g = guesses(own[:N]); h = slip(g, u); bad = u[:N] < RATE; c = bad.sum(0); up = (u[:N] < RATE / 2).sum(0); down = c - up
    out["main"] = grow(g, h); out["runs_with_no_slip_pct"] = float(100 * (c == 0).mean())
    out["by_slips"] = {str(k): {"runs_pct": float(100 * (c == k).mean()), **{w: mean_band(miss(f(h))[c == k]) for w, f in WAYS}} for k in range(5)}
    out["trimmed_when_same_side_over_2"] = {k: {"runs_pct": float(100 * i.mean()), "trimmed": mean_band(miss(trimmed(h))[i])} for k, i in (("three_slips_all_many", (c == 3) & (up == 3)), ("three_slips_split", (c == 3) & (up > 0) & (up < 3)), ("three_slips_all_few", (c == 3) & (up == 0)), ("over_2_many", up > 2), ("over_2_few", down > 2), ("neither_over_2", (up <= 2) & (down <= 2)))}
    out["by_side"] = {k: grow(g, slip(g, u, many=m)) for k, m in (("many_only", 1.), ("half", .5), ("few_only", 0.))}
    out["average_high_pct"] = {"no_slip": pct(average(g) - 1), **{k: pct(average(slip(g, u, many=m)) - 1) for k, m in (("many_only", 1.), ("half", .5), ("few_only", 0.))}}
    out["by_rate"] = {str(p): grow(g, slip(g, u, p)) for p in (.01, .02, .05, .1, .2)}
    out["by_people"] = {str(n): grow(guesses(own[:n]), slip(guesses(own[:n]), u)) for n in (5, 10, 20, 50, 100)}
    out["cut_each_side_20pct"] = grow(g, h, (("trimmed", lambda x: trimmed(x, .2)),)); out["times_2"] = grow(g, slip(g, u, times=2.)); q = guesses(own[:N], both, .3); out["alike_03"] = grow(q, slip(q, u))
    out["shapes"] = {}
    for s in ("flat", "tails"): q = guesses(make_noise(shape=s)[0][:N]); out["shapes"][s] = grow(q, slip(q, u))
    out["remake"] = {}
    for s in REMAKES:
        q = guesses(make_noise(s)[0][:N]); w = draw(s - FIELD_SEED + 3492); out["remake"][str(s)] = {k: {a: r["added"] for a, r in grow(q, slip(q, w, many=m)).items()} for k, m in (("many_only", 1.), ("half", .5), ("few_only", 0.))}
    dump(out, "a3492_main.json")
    flat = lambda key, d: [{key: k, "way": w, **{a + e: r[w][a][i] for a in ("before", "after", "added") for i, e in enumerate(("", "_low", "_high"))}} for k, r in d.items() for w in r]
    write(RES / "by_side.csv", flat("side", out["by_side"])); write(RES / "by_rate.csv", flat("rate", out["by_rate"])); write(RES / "by_people.csv", flat("people", out["by_people"]))
    write(RES / "by_slips.csv", [{"slips": int(k), "runs_pct": r["runs_pct"], **{a: b for w, _ in WAYS for a, b in band3(w, r[w]).items()}} for k, r in out["by_slips"].items()])
    write(DATA / "first_runs.csv", [{"run": r + 1, "slips_many": int(up[r]), "slips_few": int(down[r]), **{w + e: float(f(x[:, r:r + 1])[0]) for w, f in WAYS for e, x in (("_before", g), ("_after", h))}} for r in range(200)])

    # 図1：間違いを足す前と後
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for i, (w, _) in enumerate(WAYS):
        nm, col = NAMES[w]; r = out["main"][w]
        for j, k in enumerate(("before", "after")): ax.bar(i + (j - .5) * .36, r[k][0], width=.32, color=col if j else "white", edgecolor=col, lw=1.8); ax.vlines(i + (j - .5) * .36, r[k][1], r[k][2], color=INK, lw=1.3); ax.text(i + (j - .5) * .36, r[k][2] + .6, t(r[k][0]) + "%", ha="center", fontsize=10.5)
        ax.text(i, 43.5 if i == 0 else r["after"][0] + 5, f"+{t(r['added'][0], 2)}ポイント", ha="center", fontsize=11.5, weight="bold")
    ax.bar(9, 0, color="white", edgecolor=INK, lw=1.5, label="縁だけ：間違える人がいない"); ax.bar(9, 0, color=INK, label="塗り：5%が桁を1つ間違える（多い・少ないが半々）")
    ax.set(xlim=(-.6, 2.6), ylim=(0, 48), ylabel="20人の見当の平均の外れ（%）"); ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[w][0] for w, _ in WAYS], fontsize=11.5); ax.legend(frameon=False, loc="upper right", fontsize=10); ax.set_title("5%の桁間違いで大きく動くのは平均（向きが半々の場）")
    save(fig, "a3492_before_after.png", SRC + "。20,000回の平均")

    # 図2：間違えた人の数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); k = list(out["by_slips"])
    for ax, ws, ti, top in ((axs[0], ("average",), "平均", 125), (axs[1], ("trimmed", "middle"), "端を除いた平均と真ん中の値（縦軸は左の3分の1）", 125 / 3)):
        for w in ws:
            nm, col = NAMES[w]; y = np.array([out["by_slips"][s][w] for s in k]); ax.plot(range(len(k)), y[:, 0], "o-" if w != "middle" else "s-", color=col, lw=2, ms=7, label=nm); ax.vlines(range(len(k)), y[:, 1], y[:, 2], color=INK, lw=1.3, zorder=3)
            for i, v in enumerate(y): ax.text(i, v[2] + top * .02 if w != "middle" else v[1] - top * .055, t(v[0]), ha="right" if w == "average" else "center", fontsize=10)
        ax.set(xlim=(-.35, 4.35), ylim=(0, top), xlabel="20人のうち、桁を間違えた人の数", ylabel="平均の外れ（%）"); ax.set_xticks(range(len(k))); ax.set_title(ti, fontsize=12); ax.legend(frameon=False, loc="upper left")
    fig.suptitle("端を除いた平均は、間違えた人が3人・4人の回で大きく外れる", fontsize=13.5); fig.tight_layout(); save(fig, "a3492_by_slips.png", SRC + "。端を除いた平均は上と下から2人ずつ除く。細い線は95%の幅")

    # 図3：間違いの向き
    fig, ax = plt.subplots(figsize=(9.6, 5)); y = 0; tick, lab = [], []
    for w, _ in WAYS:
        for s, nm in (("many_only", "多い方だけ"), ("half", "半々（主な場）"), ("few_only", "少ない方だけ")):
            r = out["by_side"][s][w]["added"]; ax.barh(y, r[0], height=.62, color="white", edgecolor=INK, lw=1.5); ax.plot(r[1:], [y, y], color=INK, lw=2.4); ax.text(r[2] + .9 if r[0] > 0 else r[1] - .9, y, f"{'+' if r[0] > 0 else '−'}{t(abs(r[0]), 2)}", va="center", ha="left" if r[0] > 0 else "right", fontsize=10.5); tick.append(y); lab.append(f"{NAMES[w][0]}・{nm}"); y += 1
        y += .6
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(tick); ax.set_yticklabels(lab, fontsize=10); ax.invert_yaxis(); ax.set(xlim=(-60, 60), xlabel="外れの増え方（ポイント。左は減る、右は増える）"); ax.set_title("間違いが少ない方だけなら、平均と端を除いた平均の外れは逆に減る")
    save(fig, "a3492_by_side.png", SRC + "。20人のうち5%が桁を1つ間違える。20,000回の平均")


if __name__ == "__main__":
    main()
