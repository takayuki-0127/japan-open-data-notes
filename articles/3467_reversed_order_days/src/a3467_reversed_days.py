"""3467 割合25%で1回60秒の行動と、割合10%で1回10秒の行動を「少しでもしたか」で比べると、多い少ないが逆に出る日は、刻み30秒と60秒でそれぞれ何%なのか？（行動の記録の刻み）

行動A（25%・1回平均60秒）と行動B（10%・1回平均10秒）を同じ2,000日で記録し、本当はAが多いのに記録の数はBが多い日を数える。
Bの割合、1回の長さ、記録の仕方、作り直し5通りも比べる。
"""
import json, time
from math import erf, sqrt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, truth, marks, mean_band, any_formula, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, DAYS, DAY, SEC, RES, DATA, ORANGE, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空の行動の記録（記事3467。乱数の種 3465）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
STEPS = (15, 30, 60, 120)


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(v):
    """割合（%）と95%の幅。0と100で止める"""
    return [min(max(100 * a, 0.0), 100.0) for a in mean_band(v)]


def span(rows):
    """作り直し5通りの最小と最大"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def bar(ax, p, b, width, nd=1, unit="", up=0, **kw):
    """棒と95%の幅と値"""
    ax.bar(p, b[0], width, **{"linewidth": 1.2, **kw})
    ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(p, b[2] + ax.get_ylim()[1] * .015 + up, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def plain_check(F, steps, days=10):
    """別の作り：0.01秒ごとの列を1つずつ見て数え直し、食い違いの数を返す"""
    n = bad = 0; T = truth(F)[:days]; G = dict(F, begin=F["begin"][:days], stop=F["stop"][:days])
    M = {(st, w): marks(G, st, w) for st in steps for w in ("any", "whole", "moment")}
    for r in range(days):
        x = np.zeros(DAY + 1, bool)
        for b, s in zip(G["begin"][r], G["stop"][r]):
            x[max(b, 0):max(s, 0)] = True
        n += 1; bad += int(T[r] != x[:DAY].mean())
        for st in steps:
            w = x[:DAY].reshape(-1, st * SEC)
            for way, v in (("any", w.any(1)), ("whole", w.all(1)), ("moment", x[st * SEC::st * SEC])):
                n += 1; bad += int(not np.array_equal(M[st, way][r], v))
    return {"days": days, "compared": n, "mismatch": bad}


def near_reversed(step, share=.1, bout=10, other=60):
    """近い式：「していた」の数の差（A−B）の平均と標準偏差を式で出し、差を左右対称の山の形と見て、Bの方が多い日の割合を見込む（数は整数なので0.5ずらす）"""
    n = DAY / SEC / step; mean = var = 0.0
    for sign, p, b in ((1, .25, other), (-1, share, bout)):
        rest = b * (1 - p) / p; e = np.exp(-step / rest); none = (1 - p) * e; r = np.exp(-step / (b * (1 - p)))
        mean += sign * n * (1 - none); var += n * (none * (1 - none) + 2 * (1 - p) * p * e * e / (1 - r))
    return {"step": step, "count_gap_mean": mean, "count_gap_sd": sqrt(var), "reversed_pct": 50 * (1 + erf((-.5 - mean) / sqrt(2 * var)))}


def compare(name, seed=FIELD_SEED, share=.1, bout=10, other=60, steps=STEPS, way="any"):
    """行動A（25%・1回 other 秒）と行動B（share・1回 bout 秒）。日ごとの本当の割合と記録の数、刻みごとのまとめ"""
    A, B = make_field(seed=seed, bout=other), make_field(seed=seed, share=share, bout=bout, who=1); ta, tb = truth(A), truth(B); up = ta > tb; raw = {}; row = []
    for s in steps:
        a, b = marks(A, s, way).sum(1), marks(B, s, way).sum(1); n = DAY // (s * SEC); raw[s] = (a, b)
        row.append({"name": name, "step": s, "a_more_days_pct": 100 * up.mean(), "reversed_pct": pct(up & (b > a)), "same_count_pct": 100 * (up & (a == b)).mean(), "a_shown_pct": pct(a / n), "b_shown_pct": pct(b / n)})
    return row, raw, ta, tb, (A, B)


def main():
    t0 = time.time(); out = {"field_check": check_field()}; row, raw, ta, tb, (A, B) = compare("主"); R = {("主", r["step"]): r for r in row}
    out["main"] = {"a_true_pct": 100 * ta.mean(), "b_true_pct": 100 * tb.mean(), "true_gap_min_pt": 100 * (ta - tb).min(), "true_gap_mean_pt": 100 * (ta - tb).mean(), "by_step": row}
    out["plain_check"] = {"A": plain_check(A, (30, 60)), "B": plain_check(B, (30, 60))}; del A, B
    out["plain_check_days"] = {s: sum(int((ta[d] > tb[d] and raw[s][1][d] > raw[s][0][d])) for d in range(DAYS)) for s in (30, 60)}
    rev = raw[30][1] > raw[30][0]; g = 100 * (ta - tb)
    out["days30"] = {"reversed_true_gap_pt": list(mean_band(g[rev])), "other_true_gap_pt": list(mean_band(g[~rev])), "count_gap_sd": (raw[30][0] - raw[30][1]).std(ddof=1), "count_gap_mean": (raw[30][0] - raw[30][1]).mean()}
    grid = np.arange(1, 1201) / 10; fa, fb = 100 * any_formula(.25, 60, grid), 100 * any_formula(.1, 10, grid)
    out["formula"] = {"cross_step_sec": float(grid[np.argmax(fb > fa)]), "by_step": {s: [100 * any_formula(.25, 60, s), 100 * any_formula(.1, 10, s)] for s in STEPS}}
    out["near_reversed"] = {n: [near_reversed(s, **kw) for s in STEPS] for n, kw in (("主", {}), ("B8%", dict(share=.08)), ("B11%", dict(share=.11)), ("B12%", dict(share=.12)), ("B15%", dict(share=.15)), ("Bも1回60秒", dict(bout=60)), ("Bが1回20秒", dict(bout=20)), ("Aが1回30秒", dict(other=30)), ("Bが1回5秒", dict(bout=5)), ("Aが1回120秒", dict(other=120)))}
    write_csv(DATA / "per_day.csv", [{"day": d + 1, "a_true_pct": 100 * ta[d], "b_true_pct": 100 * tb[d], **{"%s%d" % (n, s): raw[s][j][d] for s in (30, 60) for j, n in ((0, "a_marks"), (1, "b_marks"))}} for d in range(DAYS)])
    for p in (.08, .11, .12, .15):
        n = "B%d%%" % round(100 * p); R.update({(n, r["step"]): r for r in compare(n, share=p)[0]})
    for n, kw in (("Bが1回5秒", dict(bout=5)), ("Bが1回20秒", dict(bout=20)), ("Bも1回60秒", dict(bout=60)), ("Aが1回30秒", dict(other=30)), ("Aが1回120秒", dict(other=120)), ("その瞬間", dict(way="moment")), ("ずっと", dict(way="whole"))):
        R.update({(n, r["step"]): r for r in compare(n, **kw)[0]})
    out["settings"] = list(R.values()); again = []
    for s in REMAKE:
        q = compare("", seed=s, steps=(30, 60))[0]; again.append({"seed": s, "reversed30_pct": q[0]["reversed_pct"][0], "reversed60_pct": q[1]["reversed_pct"][0], "a_more_days_pct": q[0]["a_more_days_pct"]})
    out["remake"] = span(again)
    with open(RES / "a3467_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [{"name": r["name"], "step": r["step"], "reversed_pct": r["reversed_pct"][0], "low": r["reversed_pct"][1], "high": r["reversed_pct"][2], "same_count_pct": r["same_count_pct"],
                                      "a_shown_pct": r["a_shown_pct"][0], "b_shown_pct": r["b_shown_pct"][0], "a_more_days_pct": r["a_more_days_pct"]} for r in R.values()])
    write_csv(RES / "remake.csv", again)

    fa_kw, fb_kw = dict(color=ORANGE, edgecolor=ORANGE), dict(facecolor="white", edgecolor=ORANGE)
    # 図1：平均と、逆になる日
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5)); ax = axes[0]; ax.set_ylim(0, 92)
    bar(ax, -.2, pct(ta), .37, color=GREEN, edgecolor=GREEN); bar(ax, .2, pct(tb), .37, facecolor="white", edgecolor=GREEN)
    for i, s in enumerate(STEPS):
        bar(ax, i + 1.3, R["主", s]["a_shown_pct"], .37, **fa_kw); bar(ax, i + 1.7, R["主", s]["b_shown_pct"], .37, **fb_kw)
    ax.set_xticks([0, 1.5, 2.5, 3.5, 4.5], ["本当の\n割合", "刻み\n15秒", "刻み\n30秒", "刻み\n60秒", "刻み\n120秒"]); ax.set_ylabel("割合の平均（%）"); ax.set_title("平均が入れかわるのは30秒より広い刻み", fontsize=11.5)
    ax.legend(handles=[Patch(fc=GREEN, label="A・本当"), Patch(fc="white", ec=GREEN, label="B・本当"), Patch(fc=ORANGE, label="A・少しでも"), Patch(fc="white", ec=ORANGE, label="B・少しでも"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper left", ncol=2, frameon=False, fontsize=9)
    ax = axes[1]; ax.set_ylim(0, 115)
    for i, s in enumerate(STEPS):
        bar(ax, i, R["主", s]["reversed_pct"], .6, 2, **fa_kw)
    ax.set_xticks(range(4), ["15秒", "30秒", "60秒", "120秒"]); ax.set_xlabel("刻み"); ax.set_ylabel("本当はAが多いのに、記録はBが多い日（%）"); ax.set_title("平均が入れかわる前の30秒でも、3日に1日は逆になる", fontsize=11.5)
    fig.tight_layout(); save(fig, "a3467_reversed.png", SRC + "。A：25%・1回平均60秒、B：10%・1回平均10秒")

    # 図2：Bの割合
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), gridspec_kw={"width_ratios": [5, 6]}); ax = axes[0]; X = (8, 10, 11, 12, 15); L = ["B8%", "主", "B11%", "B12%", "B15%"]; style = {15: ("^", ":"), 30: ("o", "-"), 60: ("s", "--")}
    for s, (m, l) in style.items():
        y = [R[n, s]["reversed_pct"][0] for n in L]; ax.plot(X, y, marker=m, ls=l, color=ORANGE, mfc=ORANGE if s == 30 else "white", ms=7, lw=1.6, label="刻み%d秒" % s)
        for x, v in zip(X, y):
            if (s, x) in ((30, 10), (30, 11), (60, 8), (15, 12), (15, 15), (15, 11)):
                ax.annotate(show(v), (x, v), xytext=(-8, 9) if v < 5 else (8, -12), textcoords="offset points", fontsize=9)
    ax.set_ylim(0, 108); ax.set_xticks(X); ax.set_xlim(7.5, 15.9); ax.set_xlabel("Bの本当の割合（置いた値、%。Aは25%）"); ax.set_ylabel("逆に出る日（%）"); ax.set_title("Bの割合が8〜12%のどこかで、答えは大きく動く", fontsize=11.5); ax.legend(loc="center right", bbox_to_anchor=(1, .42), frameon=False, fontsize=9)
    ax = axes[1]; ax.set_ylim(0, 128); names = ("主", "Bが1回5秒", "Bが1回20秒", "Bも1回60秒", "Aが1回30秒", "Aが1回120秒")
    for i, n in enumerate(names):
        bar(ax, i - .2, R[n, 30]["reversed_pct"], .37, **fa_kw); bar(ax, i + .2, R[n, 60]["reversed_pct"], .37, facecolor="white", edgecolor=ORANGE, hatch="///")
    ax.set_xticks(range(6), ["主", "Bが\n1回5秒", "Bが\n1回20秒", "Bも\n1回60秒", "Aが\n1回30秒", "Aが\n1回120秒"]); ax.set_ylabel("逆に出る日（%）"); ax.set_title("1回の長さが同じなら、逆の日は1日もない", fontsize=11.5)
    ax.legend(handles=[Patch(fc=ORANGE, label="刻み30秒"), Patch(fc="white", ec=ORANGE, hatch="///", label="刻み60秒"), Line2D([], [], color=INK, lw=1, label="95%の幅")], loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3467_settings.png", SRC)

    # 図3：1日ごとの記録の数の差（30秒）
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), sharey=True)
    for ax, s in zip(axes, (30, 60)):
        n = DAY // (s * SEC); d = 100 * (raw[s][0] - raw[s][1]) / n
        ax.hist(d, bins=np.arange(-20, 20.1, 1), color=ORANGE, edgecolor="white", lw=.5); ax.hist(g, bins=np.arange(-20, 30.1, 1), histtype="step", color=GREEN, lw=1.8); ax.axvline(0, color=INK, ls=":", lw=1.2)
        ax.set_xlim(-20, 27); ax.set_xlabel("1日ごとの、Aの割合−Bの割合（ポイント。1ポイントごと）"); ax.set_title("刻み%d秒：0より左が逆の日（%s%%）" % (s, show(R["主", s]["reversed_pct"][0], 2)), fontsize=11.5)
    axes[0].set_ylabel("日の数（2,000日のうち）"); axes[0].legend(handles=[Patch(fc=ORANGE, label="少しでもしたかの記録"), Line2D([], [], color=GREEN, lw=1.8, label="本当の割合"), Line2D([], [], color=INK, ls=":", lw=1.2, label="差0")], loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3467_daily_gap.png", SRC)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
