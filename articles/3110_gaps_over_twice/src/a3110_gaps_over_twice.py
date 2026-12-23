"""3110 語と語の間を広げて右端をそろえると、間の広さが元の2倍を超える行は、段落全体で決める決め方にすると増えるのか、減るのか、何ポイントか（行の折り返し）

行の余りを、その行の語の間に同じだけ分ける。間の広さ＝1＋余り÷（語の数−1）。最後の行と1語だけの行は除く。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, ratio_band, gap_band, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SHORT, WIDTH, DATA, RES, ORANGE, BLUE, INK)

NO = 3110
TIMES = (1.5, 2, 2.5, 3, 4)                             # 元の間（1字）の何倍を超えるかの線
SPANS = (20, 25, 30, 35, 40, 45, 50, 60)            # 確かめる行の幅
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の段落2万本"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(z) for z in t]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3105）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def wide(T, times=2):
    """語の間が元の times 倍を超える行の数と、語の間のある行の数（段落ごと）"""
    b = body(T) & (T["k"] > 1)
    return ((T["room"] > (times - 1) * (T["k"] - 1)) & b).sum(1), b.sum(1)


def tables(L, w=WIDTH):
    return lines_of(L, wrap_front(L, w), w), lines_of(L, wrap_whole(L, w), w)


def compare(a, b, times=2):
    """前から・全体で・差（全体で−前から）を%とポイントで"""
    x, y = wide(a, times), wide(b, times)
    stop0 = lambda v: [max(0.0, z) for z in v]          # 割合の幅の下は0で止める
    return {"front_pct": stop0(pct(ratio_band(*x))), "whole_pct": stop0(pct(ratio_band(*y))), "gap_pt": pct(gap_band(*y, *x))}


def gaps(T):
    """行ごとの間の広さ（字）"""
    k = body(T) & (T["k"] > 1)
    return 1 + T["room"][k] / (T["k"][k] - 1)


def main():
    out = {"field_check": check_field()}; L, _ = make_field(); M, _ = make_field(share=SHORT)
    out["by_line"] = {}; out["gap_width"] = {}
    a, b = tables(L)
    for t in TIMES:
        out["by_line"][str(t)] = compare(a, b, t)
    out["main"] = out["by_line"]["2"]
    for nm, T in (("front", a), ("whole", b)):
        g = gaps(T); o = body(T)
        out["gap_width"][nm] = {"mean": float(g.mean()), "sd": float(g.std()), "median": float(np.median(g)), "q90": float(q_inv(g, .9)),
                                "one_word_lines_pct": float(100 * ((T["k"] == 1) & o).sum() / o.sum())}
    edges = (1, 1.5, 2, 2.5, 3, 4, np.inf); names = ("1.5倍以下", "1.5〜2倍", "2〜2.5倍", "2.5〜3倍", "3〜4倍", "4倍超")
    bands = []
    for nm, lo, hi in zip(names, edges, edges[1:]):
        f = lambda T: float(100 * np.mean((gaps(T) > lo if lo > 1 else gaps(T) >= 1) & (gaps(T) <= hi)))
        bands.append({"band": nm, "front_pct": f(a), "whole_pct": f(b)})
    out["bands"] = bands
    cases = []
    for nm, X in (("どの長さも同じ割合", L), ("短い語が多い", M)):
        for w in SPANS:
            p, q = tables(X, w); one = [float(100 * ((T["k"] == 1) & body(T)).sum() / body(T).sum()) for T in (p, q)]
            for t in (2, 3):
                cases.append({"words": nm, "width": w, "times": t, **compare(p, q, t), "one_word_front_pct": one[0], "one_word_whole_pct": one[1]})
    out["by_width"] = cases; out["other"] = {}
    for nm, X in (("1本40語", make_field(words=40)[0]), ("1本160語", make_field(words=160)[0])):
        p, q = tables(X); out["other"][nm] = {str(t): compare(p, q, t) for t in (2, 3)}
    c = lines_of(L, wrap_whole(L, tie="back")); out["other"]["同点を逆に決める"] = {str(t): compare(a, c, t) for t in (2, 3)}
    re = []
    for s in REMAKE:
        p, q = tables(make_field(s)[0]); re.append({t: compare(p, q, t)["gap_pt"][0] for t in (2, 3)})
    out["remake"] = {str(t): span([r[t] for r in re]) for t in (2, 3)}
    write_json(out)
    write_csv(RES / "by_width.csv", [{"words": c["words"], "width": c["width"], "times": c["times"], **flat("front_pct", c["front_pct"]), **flat("whole_pct", c["whole_pct"]), **flat("gap_pt", c["gap_pt"])} for c in cases])
    write_csv(RES / "by_line.csv", [{"times": t, **flat("front_pct", c["front_pct"]), **flat("whole_pct", c["whole_pct"]), **flat("gap_pt", c["gap_pt"])} for t, c in out["by_line"].items()])
    write_csv(DATA / "gap_bands.csv", bands)

    # ---- 図1：何倍の線で見るか ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); x = np.arange(len(TIMES)); by = [out["by_line"][str(t)] for t in TIMES]
    for d, k, c, lb in ((-.2, "front_pct", ORANGE, "前から詰める"), (.2, "whole_pct", BLUE, "段落全体で決める")):
        v = [r[k] for r in by]; ax.bar(x + d, [z[0] for z in v], .4, color=c, label=lb)
        ax.errorbar(x + d, [z[0] for z in v], yerr=[[z[0] - z[1] for z in v], [z[2] - z[0] for z in v]], fmt="none", ecolor=INK, elinewidth=1)
        for i, z in enumerate(v):
            ax.text(i + d, z[2] + 1, show(z[0], 1), ha="center", fontsize=8.5)
    for i, r in enumerate(by):
        g = r["gap_pt"][0]; ax.text(i, max(r["front_pct"][2], r["whole_pct"][2]) + 6, ("＋" if g > 0 else "−") + show(abs(g)), ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([f"{t:g}倍を超える" for t in TIMES]); ax.set_ylim(0, 100); ax.set_ylabel("行の割合（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("線を2.5倍から3倍に上げると、増減の向きが逆になる（幅30字）")
    save(fig, "a3110_by_line.png", SRC + "。太字は差（全体で−前から、ポイント）")

    # ---- 図2：幅と語の長さ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, nm in zip(axes, ("どの長さも同じ割合", "短い語が多い")):
        for t, ls, mk, fc in ((2, "-", "o", INK), (3, "--", "s", "white")):
            v = [c["gap_pt"] for c in cases if c["words"] == nm and c["times"] == t]
            ax.errorbar(SPANS, [z[0] for z in v], yerr=[[z[0] - z[1] for z in v], [z[2] - z[0] for z in v]], color=INK, ls=ls, marker=mk, mfc=fc, ms=5.5, lw=1.4, label=f"{t}倍を超える行")
        ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(SPANS); ax.set_xlabel("行の幅（字）"); ax.set_title("語の長さ：" + nm, fontsize=12)
    axes[0].set_ylabel("差（全体で−前から、ポイント）"); axes[0].text(60, .35, "上：全体で決めると増える", ha="right", fontsize=8.5); axes[1].legend(frameon=False, fontsize=9.5)
    fig.suptitle("増えるか減るかは、幅・線・語の長さで変わる", y=1.02, fontsize=13)
    save(fig, "a3110_by_width.png", SRC)

    # ---- 図3：間の広さの分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); x = np.arange(len(bands))
    for d, k, c, lb in ((-.2, "front_pct", ORANGE, "前から詰める"), (.2, "whole_pct", BLUE, "段落全体で決める")):
        v = [r[k] for r in bands]; ax.bar(x + d, v, .4, color=c, label=lb)
        for i, z in enumerate(v):
            ax.text(i + d, z + .5, show(z, 1), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("行の割合（%）"); ax.set_xlabel("語の間の広さ（元の1字の何倍か。上の端はその区分に入れる）"); ax.set_ylim(0, 40)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center"); ax.set_title("間の広さの分かれ方（幅30字）")
    save(fig, "a3110_gap_bands.png", SRC)


if __name__ == "__main__":
    main()
