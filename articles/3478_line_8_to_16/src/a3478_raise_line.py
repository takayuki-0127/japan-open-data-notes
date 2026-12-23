"""3478 字の1割を言いかえた使い回し50組で、線を続いて8字から16字に上げると、偶然の組は何組減り、見逃す使い回しは何ポイント増えるのか？（似た文章探し）

共通の場（場の種3477）で、線ごとに、偶然の組の数と見逃す使い回しの割合を数える。
言いかえの割合と続き方の決まりを替え、続き方の決まりから作り直した5通りとも並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の文章（乱数の種 3477）"
REMAKES = tuple(347701 + i for i in range(5))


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


def band(v):
    """平均と幅。数や割合なので、幅の下は0で止める"""
    m, a, b = mean_band(v)
    return [m, max(a, 0.0), b]


def num(x, nd=4):
    """四捨五入して、3桁ごとの区切りを付けた文字（図の中の数字）"""
    s = f"{round_half_up(x, nd):,.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


LINES = (8, 10, 12, 14, 16, 20)


def both(seed=FIELD_SEED, sets=SETS, habit=None, **kw):
    """線ごとの、偶然の組の数と、見逃す使い回しの割合（%）。どちらも集まり×線"""
    h = habit or make_habit(seed); c, m = [], []
    for r in range(sets):
        o, d = split_pairs(one_set(r, seed, h, **kw)); c.append([(o >= x).sum() for x in LINES]); m.append([100 * (d < x).mean() for x in LINES])
    return np.array(c), np.array(m)


def pack(c, m):
    a = {x: i for i, x in enumerate(LINES)}
    r = {"chance": {str(x): band(c[:, i]) for x, i in a.items()}, "missed_pct": {str(x): band(m[:, i]) for x, i in a.items()}}
    for p, q in ((8, 12), (12, 16), (8, 16)):
        r[f"chance_cut_{p}_{q}"] = list(mean_band(c[:, a[p]] - c[:, a[q]])); r[f"missed_up_{p}_{q}"] = list(mean_band(m[:, a[q]] - m[:, a[p]]))
    return r


def main():
    out = checked(); c, m = both(); out["main"] = pack(c, m); f = PAIRS * (1 - m / 100)
    out["main"]["made_found"] = {str(x): float(f[:, i].mean()) for i, x in enumerate(LINES)}; out["main"]["listed"] = {str(x): float((f + c)[:, i].mean()) for i, x in enumerate(LINES)}
    out["main"]["made_share_pct"] = {str(x): float(100 * f[:, i].mean() / (f + c)[:, i].mean()) for i, x in enumerate(LINES)}
    out["main"]["missed_formula_pct"] = {str(x): float(100 * np.mean([no_run(z, x, 1 - CHANGE) for z in range(SHORT, LONG + 1)])) for x in LINES}
    out["remake"] = [{"seed": sd, **pack(*both(sd))} for sd in REMAKES]
    out["change"] = {str(q): pack(*both(sets=100, change=q)) for q in (0., .05, .2, .3)}
    out["steep"] = {str(s): pack(*both(sets=100, habit=make_habit(steep=s))) for s in (1.1, 1.5)}
    dump(out, "a3478_main.json"); M = out["main"]
    write(RES / "a3478_by_line.csv", [{"line": x, "chance": M["chance"][str(x)][0], "missed_pct": M["missed_pct"][str(x)][0], "missed_formula_pct": M["missed_formula_pct"][str(x)], "made_found": M["made_found"][str(x)]} for x in LINES])
    write(DATA / "a3478_sets.csv", [{"set": i + 1, **{f"chance_{x}": int(v) for x, v in zip(LINES, c[i])}, **{f"missed_pct_{x}": int(v) for x, v in zip(LINES, m[i])}} for i in range(SETS)])

    # 図1：線ごとの2つの数
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.2, 4.5)); x = np.arange(6); y = c.mean(0); on = y > 0
    ax.plot(x[on], y[on], "o-", color=ORANGE, ms=8)
    for i, v in enumerate(y):
        if v > 0: ax.annotate(f"{num(v, 2)}組", (i, v), xytext=(8, 5), textcoords="offset points", fontsize=10)
        else: ax.text(i, .13, "0", ha="center", fontsize=11, color=ORANGE)
    ax.set_yscale("log"); ax.set_ylim(.1, 6000); ax.set_yticks((1, 10, 100, 1000), ["1", "10", "100", "1,000"]); ax.minorticks_off(); ax.set_xlim(-.4, 5.5); ax.set_ylabel("1つの集まりの偶然の組（1目盛りで10倍）"); ax.set_title("偶然の組：12字でほぼなくなる", fontsize=12)
    v = m.mean(0); bx.bar(x, v, .6, color="white", ec=BLUE, lw=1.8, label="数えた割合"); bx.plot(x, [M["missed_formula_pct"][str(k)] for k in LINES], "D", color=GRAY, ms=6, label="式の値")
    for i, z in enumerate(v): bx.text(i, max(z, M["missed_formula_pct"][str(LINES[i])]) + .8, f"{num(z, 2)}%", ha="center", fontsize=10)
    bx.set_ylim(0, 28); bx.set_ylabel("見逃す使い回し（50組のうち、%）"); bx.legend(frameon=False, fontsize=9.5, loc="upper left"); bx.set_title("見逃す使い回し：12字から先で大きく増える", fontsize=12)
    for a in (ax, bx): a.set_xticks(x, [f"{k}字" for k in LINES]); a.set_xlabel("線（続いて同じになる字の数）")
    fig.tight_layout(); save(fig, "a3478_by_line.png", SRC + "。使い回し50組（30〜200字、1字ずつ10%を言いかえ）、続き方は1.3乗、200の集まりの平均")

    # 図2：言いかえの割合
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); G = [("0%", out["change"]["0.0"]), ("5%", out["change"]["0.05"]), ("10%（主な場）", M), ("20%", out["change"]["0.2"]), ("30%", out["change"]["0.3"])]
    a, b = [g["missed_up_8_12"][0] for _, g in G], [g["missed_up_12_16"][0] for _, g in G]; plt.rcParams["hatch.color"] = BLUE
    ax.bar(range(5), a, .58, color="white", ec=BLUE, lw=1.6, label="8字から12字に上げた分"); ax.bar(range(5), b, .58, bottom=a, color="white", ec=BLUE, lw=1.6, hatch="///", label="12字から16字に上げた分")
    for i, (_, g) in enumerate(G): ax.text(i, g["missed_up_8_16"][0] + 1.5, f"{num(g['missed_up_8_16'][0], 2)}ポイント", ha="center", fontsize=10)
    ax.set_xticks(range(5), [n for n, _ in G]); ax.set_ylim(0, 88); ax.set(xlabel="言いかえた字の割合", ylabel="見逃しの増え（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("線を8字から16字に上げたときの見逃しの増えは、言いかえの割合で大きく動く", fontsize=12.5)
    save(fig, "a3478_by_change.png", SRC + "。使い回し50組（30〜200字）。10%は200、ほかは100の集まりの平均")

    # 図3：続き方の置き方
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(6)
    for nm, g, st, mk, up in (("1.5乗（次の字が決まりやすい）", out["steep"]["1.5"], "-", "s", 9), ("1.3乗（主な場）", M, "--", "o", 9), ("1.1乗（ばらけやすい）", out["steep"]["1.1"], ":", "^", -14)):
        v = np.array([g["chance"][str(k)][0] for k in LINES]); on = v > 0; ax.plot(x[on], v[on], mk, ls=st, color=ORANGE, ms=8, label=nm)
        for i in x[on]: ax.annotate(num(v[i], 2), (i, v[i]), xytext=(6 if up > 0 else -6, up), textcoords="offset points", fontsize=9, ha="left" if up > 0 else "right")
    ax.set_yscale("log"); ax.set_ylim(.003, 200000); ax.set_yticks((.01, .1, 1, 10, 100, 1000, 10000), ["0.01", "0.1", "1", "10", "100", "1,000", "10,000"]); ax.minorticks_off(); ax.set_xticks(x, [f"{k}字" for k in LINES]); ax.set_xlim(-.4, 5.5)
    ax.set(xlabel="線（続いて同じになる字の数）", ylabel="1つの集まりの偶然の組（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("偶然の組がなくなる線は、続き方の置き方で変わる"); save(fig, "a3478_by_habit.png", SRC + "。主な場は200、ほかは100の集まりの平均。1組も出なかった線には点がない")


if __name__ == "__main__":
    main()
