"""3346 合計を短く決めるのと、いちばん長く歩く人を短く決めるのとで、いちばん長く歩く人の距離は何%縮み、合計は何%延びるのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。場面の乱数は使わない。どちらが縮みどちらが延びるかの向きは作りどおり。大きさは数えて出す。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の舞台（乱数の種 3345）"
REMAKES = (334501, 334502, 334503, 334504, 334505)
SHAPES = {"でたらめ": None, "円": circle(), "格子": grid(), "2列": two_rows(), "くさび形": wedge()}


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


def pct(b): return [100 * z for z in b]


def more(b): return [100 * (z - 1) for z in b]


def ends(v): return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def bars(ax, x, bands, **k):
    """平均の棒と、幅の細い線"""
    v = np.array(bands, float); b = ax.bar(x, v[:, 0], **k)
    if v.shape[1] > 1: ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2)
    return b


def label(ax, x, y, s, **k): ax.text(x, y, s, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


def stage(ax, S, E, color, title, thick=None):
    """舞台の見本：白い丸が始め、小さい四角が次、線が歩く道。thick の人だけ太くする"""
    for k in range(len(S)):
        ax.plot([S[k, 0], E[k, 0]], [S[k, 1], E[k, 1]], color=color, lw=4 if k == thick else 1.5, zorder=2)
    ax.plot(E[:, 0], E[:, 1], "s", color=INK, ms=5, zorder=4); ax.plot(S[:, 0], S[:, 1], "o", mfc="white", mec=INK, ms=7, zorder=5)
    ax.set(xlim=(-.3, 10.3), ylim=(-.3, 10.3), aspect="equal", xticks=[0, 5, 10], yticks=[0, 5, 10]); ax.set_title(title, fontsize=11)
    ax.plot([0, 10, 10, 0, 0], [0, 0, 10, 10, 0], color=INK, lw=.8, zorder=1); ax.spines[:].set_visible(False)


def stage_legend(fig, y=0.0, extra=()):
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=7, label="始めの場所"), Line2D([], [], marker="s", ls="", color=INK, ms=5, label="次の場所"), *extra],
               loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(.5, y))


def pick(name, seed=FIELD_SEED, n=PEOPLE, **kw):
    """でたらめな並びから name の形へ：始め・次の並びと、でたらめな行き先"""
    S, G, mx = make_field(seed, n=n, **kw)
    if name == "でたらめ": return S, G, mx
    return S, spread(circle(n) if name == "円" else SHAPES[name], len(S)), mx


PAIRS = (("でたらめ", "でたらめ"), ("でたらめ", "円"), ("でたらめ", "格子"), ("でたらめ", "2列"), ("でたらめ", "くさび形"), ("格子", "円"), ("格子", "2列"), ("2列", "円"), ("円", "くさび形"))


def two(S, G):
    """合計を短くする・最長を短くする決め方の、人ごとの距離"""
    C = table(S, G); return walk(C, shortest_sum(C)), walk(C, shortest_longest(C))


def look(a, b):
    """縮み・延びは平均どうしの割り算から"""
    x, y, u, v = a.max(1), b.max(1), a.sum(1), b.sum(1); r, lo, hi = ratio_band(y, x); same = y >= x - 1e-9
    return {"longest_sum": mean_band(x), "longest_longest": mean_band(y), "shrink_pct": [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)], "total_sum": mean_band(u), "total_longest": mean_band(v), "extend_pct": more(ratio_band(v, u)),
            "moves_same_longest_pct": pct(mean_band(same)), "moves_same_longest_but_other_total": int((same & (v > u + 1e-9)).sum()), "wrong_way": int(((y > x + 1e-9) | (v < u - 1e-9)).sum())}


def shape_to_shape(a, b):
    """形から形へは1つの答え。合計が同じ決め方がいくつもあるので、同点の決め方を200通りに替えて、いちばん長い人が変わるかも見る"""
    C = table(SHAPES[a][None], SHAPES[b][None]); p, q = walk(C, shortest_sum(C)), walk(C, shortest_longest(C)); x, y, u, v = p.max(), q.max(), p.sum(), q.sum()
    D = np.repeat(C, 200, 0); w = walk(D, shortest_sum(D + 1e-7 * np.random.default_rng([FIELD_SEED, 4]).random(D.shape)))
    z = 100 * (1 - y / w.max(1))
    return {"longest_sum": [float(x)], "longest_longest": [float(y)], "shrink_pct": [float(100 * (1 - y / x))], "total_sum": [float(u)], "total_longest": [float(v)], "extend_pct": [float(100 * (v / u - 1))],
            "other_ties": {"tries": 200, "largest_total_gap": float(np.ptp(np.append(w.sum(1), u))), "longest_low_high": [float(w.max(1).min()), float(w.max(1).max())], "shrink_pct_low_high": [float(z.min()), float(z.max())]}}


def main():
    out = checked(); S, G, _ = pick("でたらめ"); a, b = two(S, G); m = out["main"] = look(a, b)
    x, y, u, v = a.max(1), b.max(1), a.sum(1), b.sum(1); shr, ext = 100 * (1 - y / x), 100 * (v / u - 1); moved = y < x - 1e-9
    m.update({"shrink_length": mean_band(x - y), "extend_length": mean_band(v - u), "shrink_per_move_10_50_90": ends(shr), "extend_per_move_10_50_90": ends(ext), "only_changed_moves": look(a[moved], b[moved])})
    s1, s2 = np.sort(a, 1), np.sort(b, 1)
    m["by_rank"] = {"sum": s1.mean(0)[::-1].tolist(), "longest": s2.mean(0)[::-1].tolist()}; m["second_longest"] = [mean_band(s1[:, -2]), mean_band(s2[:, -2])]; m["shortest_person"] = [mean_band(s1[:, 0]), mean_band(s2[:, 0])]
    m["people_farther_nearer_same_pct"] = [pct(mean_band(z.mean(1))) for z in (b > a + 1e-9, b < a - 1e-9, np.abs(a - b) <= 1e-9)]
    out["remake"] = {str(s): look(*two(*pick("でたらめ", s)[:2])) for s in REMAKES}
    out["by_shape"] = {f"{p}→{q}": look(*two(*pick(q)[:2])) if p == "でたらめ" else shape_to_shape(p, q) for p, q in PAIRS}
    out["by_people"] = {str(n): look(*two(*pick("でたらめ", n=n)[:2])) for n in (8, 16, 32)}
    out["by_apart"] = {str(k): look(*two(*pick("でたらめ", apart=k)[:2])) for k in (.6, 1., 1.4)}
    dump(out, "a3346_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": k, "longest_sum": z["longest_sum"][0], "longest_longest": z["longest_longest"][0], "shrink_pct": z["shrink_pct"][0], "total_sum": z["total_sum"][0], "total_longest": z["total_longest"][0], "extend_pct": z["extend_pct"][0]}
                               for nm, key in (("形の組", "by_shape"), ("人数", "by_people"), ("でたらめな並びの間", "by_apart"), ("作り直し", "remake")) for k, z in out[key].items()])
    write(DATA / "by_rank.csv", [{"rank_from_longest": k + 1, "sum": p, "longest": q} for k, (p, q) in enumerate(zip(m["by_rank"]["sum"], m["by_rank"]["longest"]))])

    # 図1：舞台の見本。縮みも延びも、10,000通りの真ん中に近い移り変わりのうち、番号の若いもの
    near_mid = np.abs(shr - q_inv(shr, .5)) / shr.std() + np.abs(ext - q_inv(ext, .5)) / ext.std(); k = int(near_mid.argmin()); C = table(S[k:k + 1], G[k:k + 1]); fig, axs = plt.subplots(1, 2, figsize=(10, 5.4))
    out["example"] = {"move": k + 1, "shrink_pct": float(shr[k]), "extend_pct": float(ext[k])}; dump(out, "a3346_main.json")
    for ax, d, c, nm in ((axs[0], shortest_sum, BLUE, "合計を短く決める"), (axs[1], shortest_longest, GREEN, "最長を短く決める")):
        to = d(C); w = walk(C, to)[0]; stage(ax, S[k], placed(G[k:k + 1], to)[0], c, f"{nm}\nいちばん長い人{t(w.max(), 2)}、合計{t(w.sum(), 2)}", int(w.argmax()))
    stage_legend(fig, -.03, (Line2D([], [], color=BLUE, label="合計を短くするときの道"), Line2D([], [], color=GREEN, label="最長を短くするときの道"), Line2D([], [], color=GRAY, lw=4, label="太い線：いちばん長く歩く人")))
    fig.suptitle("いちばん長い道を短くした例：代わりに合計が少し延びる", fontsize=13, y=1.02); save(fig, "a3346_stage.png", SRC + f"。{k + 1:,}通り目の移り変わり（縮みと延びが真ん中の値に近いもの）。でたらめな並び→でたらめな並び、16人", y=-.05)

    # 図2：形の組ごと
    z = out["by_shape"]; i = np.arange(len(z))[::-1]; fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, key, nm in ((axs[0], "shrink_pct", "いちばん長く歩く人の縮み（%）"), (axs[1], "extend_pct", "合計の延び（%）")):
        for h, q in zip(i, z.values()):
            q = q[key]; ax.barh(h, q[0], height=.62, color="white", edgecolor=INK)
            if len(q) > 1: ax.hlines(h, q[1], q[2], color=INK, lw=2.5)
            ax.text((q[2] if len(q) > 1 else q[0]) + .6, h, t(q[0]) if abs(q[0]) > 1e-9 else "0", va="center", fontsize=9.5)
        ax.set(xlim=(0, 31), xlabel=nm); ax.axhline(3.5, color=INK, ls=":", lw=1)
    axs[0].set_yticks(i, list(z)); fig.suptitle("縮みと延びの釣り合いは形の組で変わり、どちらも0の組もある", fontsize=13); save(fig, "a3346_by_shape.png", SRC + "。最長を短く決めたとき、合計を短く決めたときと比べた値。16人。点線より下は形から形への1回の値で、幅はない")

    # 図3：長い順に並べた人の距離
    r = np.arange(1, PEOPLE + 1); fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(r, m["by_rank"]["sum"], "o-", color=BLUE, label="合計を短く決める"); ax.plot(r, m["by_rank"]["longest"], "s-", color=GREEN, label="最長を短く決める")
    for q, c, dy in ((m["by_rank"]["sum"], BLUE, .14), (m["by_rank"]["longest"], GREEN, -.42)): ax.text(1.2, q[0] + dy, t(q[0], 2), color=INK, fontsize=10)
    ax.set(ylim=(0, 5.3), xlabel="1つの移り変わりの中で、長く歩く方から何番目の人か", ylabel="歩く距離（10,000通りの平均）", xticks=r); ax.legend(frameon=False); ax.set_title("いちばん長い人と2番目の人は短くなり、4番目からは少しずつ長くなる")
    save(fig, "a3346_by_rank.png", SRC + "。でたらめな並び→でたらめな並び。16人")


if __name__ == "__main__":
    main()
