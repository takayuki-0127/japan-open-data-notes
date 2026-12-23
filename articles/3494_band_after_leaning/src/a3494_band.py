"""3494 見当の散らばりから付けた「95%の幅」に本当の数が入る割合は、それまでの平均へ6割寄って順に言うと、20人と100人でそれぞれ何%に下がるのか？（みんなの見当）

幅は、小さい順に並べた数の番号で付ける（20人なら6番目から15番目、100人なら40番目から61番目）。
寄らない場、寄る割合、寄る相手、初めから似ている場を替えて、幅に本当の数が入った回の割合・幅の広さ・外れを数える。場面の乱数は使わない。
"""
import json
from math import comb
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_noise, guesses, middle, miss, in_turn, rank_ends, inside, mean_band, field_check, rounded, round_half_up,
                    save, FIELD_EXPECTED, RES, DATA, BLUE, PURPLE, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3494。乱数の種 3489）"
REMAKE = [348901, 348902, 348903, 348904, 348905]
T_LINE = {20: 2.0930, 100: 1.9842}       # 対数の平均に付ける幅の倍率（95%、人数−1 の表の値）


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (bool, np.bool_)):
        return bool(z)
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def wide(bands):
    """作り直し5通りの値の、いちばん小さいものと大きいもの"""
    v = [b[0] if isinstance(b, (tuple, list)) else b for b in bands]
    return [min(v), max(v)]


def bar(ax, x, b, face, edge=None, hatch=None, width=0.6, unit="", nd=2, up=0.0):
    """棒と平均の確かさの幅と値"""
    ax.bar(x, b[0], width, color=face, edgecolor=edge or face, linewidth=1.4, hatch=hatch)
    ax.errorbar(x, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
    ax.text(x, b[2] + up, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def mm(g):
    """真ん中の値の外れ［回］"""
    return miss(middle(g))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

def look(g):
    """幅に本当の数が入った割合・幅の広さ・外れ・外し方・言われた数の散らばり"""
    n = len(g); a = rank_ends(n)[0]; s = np.sort(g, axis=0); i, w = inside(g)
    return {"inside": mean_band(100 * i), "width": mean_band(w), "miss": mean_band(mm(g)), "band_above": float(100 * (s[a - 1] > 1).mean()), "band_below": float(100 * (s[n - a] < 1).mean()),
            "log_sd": float(np.log(g).std(0).mean())}


def log_mean_inside(g):
    """確かめ用：対数の平均±倍率×標準偏差÷√人数 の幅に、本当の数が入った割合"""
    n = len(g); l = np.log(g)
    return float(100 * (np.abs(l.mean(0)) <= T_LINE[n] * l.std(0, ddof=1) / np.sqrt(n)).mean())


def core(own, both):
    g = guesses(own); h = guesses(own, both, .1); r = {}
    for n in (20, 100):
        r[str(n)] = {"apart": look(g[:n]), "lean60": look(in_turn(g[:n], .6)), "lean10": look(in_turn(g[:n], .1)), "alike01": look(h[:n])}
    for w, key in ((.6, "lean60"), (.1, "lean10")):
        r["change_20_to_100_" + key] = mean_band(100. * inside(in_turn(g, w))[0] - 100. * inside(in_turn(g[:20], w))[0])
    return r


def main():
    out = {"field_check": check_field()}
    out["rule"] = {}
    for n in (20, 100):                  # 1つ内側の組だと95%に届かないことも並べる
        a, p = rank_ends(n); out["rule"][str(n)] = {"from": a, "to": n + 1 - a, "inside": 100 * p, "one_step_narrower": 100 * (p - 2 * comb(n, a) / 2 ** n)}
    own, both = make_noise(); g = guesses(own); c = core(own, both); out["main"] = c

    # 寄る割合
    share = []
    for w in (0, .1, .2, .3, .4, .5, .6, .7, .8):
        for n in (20, 100):
            r = look(in_turn(g[:n], w)); share.append({"share": w, "people": n, "inside": r["inside"][0], "inside_low": r["inside"][1], "inside_high": r["inside"][2], "width": r["width"][0], "miss": r["miss"][0]})
    write_csv(DATA / "by_share.csv", share)

    # 寄る相手・見当の形・全員のかたより
    rows = []
    def add(name, h, w=.6, to="mean"):
        for n in (20, 100):
            a, b = look(h[:n]), look(in_turn(h[:n], w, to))
            rows.append({"case": name, "people": n, "apart": a["inside"][0], "apart_low": a["inside"][1], "apart_high": a["inside"][2], "lean": b["inside"][0], "lean_low": b["inside"][1], "lean_high": b["inside"][2],
                         "apart_width": a["width"][0], "lean_width": b["width"][0], "apart_miss": a["miss"][0], "lean_miss": b["miss"][0]})
    add("base", g)
    for to in ("middle", "last", "first"):
        add("to_" + to, g, to=to)
    for s in ("flat", "tails"):
        add(s, guesses(make_noise(shape=s)[0]))
    for s in (.25, 1.):
        add("spread_%g" % s, guesses(own, spread=s))
    for l in (.8, 1.2):
        add("lean_%g" % l, guesses(own, lean=l))
    for a in (.1, .3):
        add("alike_%g" % a, guesses(own, both, a))
    write_csv(RES / "variants.csv", rows)
    out["log_mean_band"] = {str(n): {"apart": log_mean_inside(g[:n]), "lean60": log_mean_inside(in_turn(g[:n], .6))} for n in (20, 100)}

    # 作り直し5通り
    re = [core(*make_noise(seed)) for seed in REMAKE]
    out["remake"] = {str(n): {k: wide([x[str(n)][k]["inside"] for x in re]) for k in ("apart", "lean60", "lean10", "alike01")} for n in (20, 100)}
    for k in ("change_20_to_100_lean60", "change_20_to_100_lean10"):
        out["remake"][k] = wide([x[k] for x in re])
    write_csv(RES / "remake.csv", [dict(seed=s, **{"%s_%d" % (k, n): x[str(n)][k]["inside"][0] for n in (20, 100) for k in ("apart", "lean60", "lean10", "alike01")}) for s, x in zip(REMAKE, re)])
    # 図1：寄る割合と、幅に入る割合
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for n, ls, mk in ((20, "-", "o"), (100, "--", "s")):
        p = [r for r in share if r["people"] == n]
        ax.plot([100 * r["share"] for r in p], [r["inside"] for r in p], ls=ls, marker=mk, color=PURPLE, zorder=2); ax.plot(0, p[0]["inside"], mk, color=BLUE, ms=8, zorder=3)
        v = c[str(n)]["lean60"]["inside"][0]
        ax.annotate("%d人 %s%%" % (n, show(v)), (60, v), (62.5, v + 6) if n == 20 else (43, v - 9), fontsize=10)
    ax.axhline(95, color=INK, ls=":", lw=1); ax.text(80, 95.8, "95%", fontsize=9, ha="right")
    ax.set_ylim(0, 105); ax.set_xlabel("それまでの平均へ寄る割合（%）"); ax.set_ylabel("幅に本当の数が入った回（%）")
    ax.legend(handles=[Line2D([], [], color=PURPLE, marker="o", label="20人・寄る"), Line2D([], [], color=PURPLE, marker="s", ls="--", label="100人・寄る"), Line2D([], [], color=BLUE, marker="o", ls="", label="20人・寄らない"), Line2D([], [], color=BLUE, marker="s", ls="", label="100人・寄らない")], loc="lower left", fontsize=9, frameon=False)
    ax.set_title("寄る割合が大きいほど入りにくい。2割からは100人の方が低い")
    save(fig, "a3494_by_share.png", SRC + "。寄る割合が1割では、100人の方が低いとは言えない")

    # 図2：幅の広さと外れ
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for ax, k, tt, yl, nd, top in ((axes[0], "width", "幅は狭くなる", "幅の広さの平均（本当の数を1とする）", 3, .72), (axes[1], "miss", "外れは大きくなる", "真ん中の値の外れの平均（%）", 2, 20)):
        for i, n in enumerate((20, 100)):
            for j, (w, col) in enumerate((("apart", BLUE), ("lean60", PURPLE))):
                bar(ax, i * 2.4 + j, c[str(n)][w][k], col, width=.85, nd=nd, up=top * .012)
        ax.set_xticks([.5, 2.9]); ax.set_xticklabels(["20人", "100人"]); ax.set_ylim(0, top); ax.set_ylabel(yl); ax.set_title(tt)
    fig.legend(handles=[Patch(color=BLUE, label="寄らずに言う"), Patch(color=PURPLE, label="それまでの平均へ6割寄って順に言う")], loc="upper center", ncol=2, fontsize=9.5, frameon=False, bbox_to_anchor=(.5, 1.05))
    fig.tight_layout(); save(fig, "a3494_width_and_miss.png", SRC + "。細い線は平均の確かさの幅")

    # 図3：最初の30回の幅
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), sharey=True); a = rank_ends(100)[0]; first = []
    for ax, h, col, tt, key in ((axes[0], g, BLUE, "寄らずに言う", "apart"), (axes[1], in_turn(g, .6), PURPLE, "それまでの平均へ6割寄って順に言う", "lean")):
        s = np.sort(h[:, :30], axis=0); lo, hi = s[a - 1], s[100 - a]; ok = (lo <= 1) & (1 <= hi)
        for r in range(30):
            ax.plot([lo[r], hi[r]], [r + 1, r + 1], color=col, lw=3.2 if ok[r] else 1.4, solid_capstyle="butt"); first.append({"run": r + 1, "way": key, "low": lo[r], "high": hi[r], "inside": int(ok[r])})
        ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_title("%s\n30回のうち %d回に入る" % (tt, ok.sum()), fontsize=12); ax.set_xlabel("本当の数を1とした値"); ax.set_xlim(.4, 1.9)
        out.setdefault("first30_inside", {})[key] = int(ok.sum())
    axes[0].set_ylabel("回（1〜30回目）"); axes[0].set_ylim(31, 0); axes[0].set_yticks([1, 5, 10, 15, 20, 25, 30])
    axes[0].legend(handles=[Line2D([], [], color=BLUE, lw=3.2, label="本当の数が入った幅"), Line2D([], [], color=BLUE, lw=1.4, label="入らなかった幅"), Line2D([], [], color=INK, ls=":", label="本当の数")], loc="upper right", fontsize=8.5, frameon=False)
    axes[1].legend(handles=[Line2D([], [], color=PURPLE, lw=3.2, label="本当の数が入った幅"), Line2D([], [], color=PURPLE, lw=1.4, label="入らなかった幅"), Line2D([], [], color=INK, ls=":", label="本当の数")], loc="upper right", fontsize=8.5, frameon=False)
    fig.tight_layout(); save(fig, "a3494_first_30_bands.png", SRC + "。100人の、1〜30回目の幅")
    write_csv(DATA / "first30_bands.csv", first)
    with open(RES / "a3494_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
