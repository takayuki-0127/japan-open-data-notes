"""3350 人数を8人から32人に4倍にすると、合計を短く決めた距離の合計は4倍になるのか、1人あたりの距離は何%変わるのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。8人の並びは、32人の並びの頭の8人。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import *

SRC = "出典：作成者が置いた架空の舞台（乱数の種 3345）"
REMAKES = (334501, 334502, 334503, 334504, 334505)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def pct(b): return [100 * z for z in b]


def tx(v, nd=2): return f"{round_half_up(v, nd):.{nd}f}"


def label(ax, x, y, t, **k): ax.text(x, y, t, ha=k.pop("ha", "center"), va=k.pop("va", "bottom"), fontsize=k.pop("fontsize", 9), **k)


def far(S, G, mx=None, decide=shortest_sum):
    """人ごとの距離から、合計といちばん長い人（移り変わりごと）。mx を渡すと、でたらめな行き先"""
    C = table(S, G); w = walk(C, decide(C) if mx is None else mx); return w.sum(1), w.max(1)


def grow(A, B, n0=8, n1=32):
    """人数を n0 から n1 にしたときの、合計の倍率と1人あたりの変わり方（%）"""
    (a, x), (b, y) = A, B; r = ratio_band(b, a)
    return {"total_before": mean_band(a), "total_after": mean_band(b), "times": r, "each_before": float(a.mean() / n0), "each_after": float(b.mean() / n1), "each_change_pct": [100 * (z * n0 / n1 - 1) for z in r],
            "longest_before": float(x.mean()), "longest_after": float(y.mean())}


def wide(n): return SIDE * (n / 8) ** .5


def main():
    out = checked(); F = {n: make_field(n=n) for n in (8, 12, 16, 24, 32)}; W = {n: make_field(n=n, side=wide(n)) for n in (12, 16, 24, 32)}
    T = {"sum": {n: far(S, G) for n, (S, G, _) in F.items()}, "mixed": {n: far(*f) for n, f in F.items()}}; T["wide"] = {8: T["sum"][8], **{n: far(S, G) for n, (S, G, _) in W.items()}}
    m = grow(T["sum"][8], T["sum"][32]); out["main"] = m
    out["steps"] = {"8→16人": grow(T["sum"][8], T["sum"][16], 8, 16), "16→32人": grow(T["sum"][16], T["sum"][32], 16, 32)}
    out["by_people"] = {k: {str(n): {"total": mean_band(a), "each": float(a.mean() / n), "longest": float(x.mean())} for n, (a, x) in v.items()} for k, v in T.items()}
    L = {n: far(F[n][0], F[n][1], decide=shortest_longest) for n in (8, 32)}
    out["other"] = {"でたらめに決める": grow(T["mixed"][8], T["mixed"][32]), "舞台も4倍の広さ": grow(T["wide"][8], T["wide"][32]), "でたらめ→円": grow(*(far(F[n][0], spread(circle(n))) for n in (8, 32))), "最長を短く決める": grow(L[8], L[32])}
    for ap, nm in ((0., "隣との間を決めない"), (.6, "隣との間0.6")):
        A, B = make_field(n=8, apart=ap), make_field(n=32, apart=ap); out["other"][nm] = grow(far(*A[:2]), far(*B[:2]))
    out["every_move"] = {"total_longer_pct": float(100 * (T["sum"][32][0] > T["sum"][8][0]).mean()), "four_times_or_more_pct": float(100 * (T["sum"][32][0] >= 4 * T["sum"][8][0]).mean()), "each_longer_pct": float(100 * (T["sum"][32][0] / 32 > T["sum"][8][0] / 8).mean())}
    out["remake"] = []
    for s in REMAKES:
        A, B, V = make_field(s, n=8), make_field(s, n=32), make_field(s, n=32, side=wide(32)); a = far(*A[:2])
        out["remake"].append({"seed": s, "main": grow(a, far(*B[:2])), "wide": grow(a, far(*V[:2])), "mixed": grow(far(*A), far(*B))})
    dump(out, "a3350_main.json")
    write(RES / "sweeps.csv", [{"setting": k, "total_8": v["total_before"][0], "total_32": v["total_after"][0], "times": v["times"][0], "low": v["times"][1], "high": v["times"][2], "each_change_pct": v["each_change_pct"][0]} for k, v in {"主な場（合計を短く）": m, **out["other"]}.items()])
    write(DATA / "by_people.csv", [{"decide": k, "people": int(n), "total": v["total"][0], "low": v["total"][1], "high": v["total"][2], "each": v["each"], "longest": v["longest"]} for k, z in out["by_people"].items() for n, v in z.items()])

    # 図1・図2：人数ごとの合計と1人あたり
    N = [8, 12, 16, 24, 32]; Z = out["by_people"]; sty = (("mixed", ORANGE, "-", "s", ORANGE, "でたらめに決める・舞台10×10"), ("wide", BLUE, "--", "^", "white", "合計を短く決める・舞台も人数に合わせて広げる"), ("sum", BLUE, "-", "o", BLUE, "合計を短く決める・舞台10×10"))
    for key, name, yl, t, top in (("total", "a3350_total.png", "歩く距離の合計（平均）", "同じ舞台で合計を短く決めると、人数が4倍でも合計は約1.8倍", 185), ("each", "a3350_each.png", "1人あたりの歩く距離（平均）", "同じ舞台なら1人あたりは短くなり、舞台も広げると少し長くなる", 6.6)):
        fig, ax = plt.subplots(figsize=(8.6, 4.8)); f = (lambda v: v[0]) if key == "total" else (lambda v: v)
        base = f(Z["sum"]["8"][key]); ax.plot(N, [base * n / 8 if key == "total" else base for n in N], color=GRAY, lw=1.4, ls=":", label="合計を短く決めた8人の値に、人数の倍率を掛けた線" if key == "total" else "合計を短く決めた8人の値のまま")
        for k, c, ls, mk, fc, lb in sty:
            y = [f(Z[k][str(n)][key]) for n in N]; ax.plot(N, y, color=c, ls=ls, marker=mk, mfc=fc, ms=7, lw=1.8, label=lb)
            label(ax, 32.6, y[-1] + (top * .025 if key == "total" and k == "wide" else 0), tx(y[-1]), ha="left", va="center")
        label(ax, 8, base - top * .035, tx(base), va="top"); label(ax, 8, f(Z["mixed"]["8"][key]) + top * .03, tx(f(Z["mixed"]["8"][key])))
        ax.set_xticks(N); ax.set(xlabel="人数（人）", ylabel=yl, ylim=(0, top), xlim=(6, 35.5)); ax.set_title(t); h, l = ax.get_legend_handles_labels(); o = [1, 2, 3, 0]
        ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=8.5, **(dict(loc="upper left") if key == "total" else dict(loc="lower left"))); save(fig, name, SRC + "。でたらめな並びからでたらめな並びへ、1万通りの平均")

    # 図3：置き方ごとの倍率
    R = [("同じ舞台・合計を短く\n（でたらめ→でたらめ）", m, BLUE), ("最長を短く決める", out["other"]["最長を短く決める"], GREEN), ("隣との間0.6", out["other"]["隣との間0.6"], BLUE), ("隣との間を決めない", out["other"]["隣との間を決めない"], BLUE), ("でたらめ→円", out["other"]["でたらめ→円"], BLUE), ("でたらめに決める", out["other"]["でたらめに決める"], ORANGE), ("舞台も4倍の広さ", out["other"]["舞台も4倍の広さ"], BLUE)]
    fig, ax = plt.subplots(figsize=(9, 4.6)); y = np.arange(len(R))[::-1]; ax.barh(y, [r[1]["times"][0] for r in R], color=[r[2] for r in R], height=.62); ax.hlines(y, [r[1]["times"][1] for r in R], [r[1]["times"][2] for r in R], color=INK, lw=1.4)
    for i, r in zip(y, R): label(ax, r[1]["times"][2] + .06, i, tx(r[1]["times"][0]) + "倍", ha="left", va="center", backgroundcolor="white")
    ax.axvline(4, color=INK, ls=":", lw=1.4, zorder=3); ax.set_yticks(y, [r[0] for r in R]); ax.set(xlabel="32人の合計÷8人の合計", xlim=(0, 5.3), ylim=(-.6, 6.6)); ax.legend(handles=[Patch(fc=BLUE, label="合計を短く決める"), Patch(fc=GREEN, label="最長を短く決める"), Patch(fc=ORANGE, label="でたらめに決める"), Line2D([], [], color=INK, ls=":", label="4倍")], frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.45, -.14), ncol=4)
    ax.set_title("4倍に届くかどうかは、決め方と舞台の広さで変わる"); save(fig, "a3350_times.png", SRC + "。1万通りの平均どうしの割り算", y=-.08)


if __name__ == "__main__":
    main()
