"""3347 でたらめな並びからでたらめな並びへ移るとき、途中で0.5より近づく組が出る移り変わりは、合計を短くする決め方と、いちばん長い人を短くする決め方とで、それぞれ何%なのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。場面の乱数は使わない。合計を短く決めた道が交わらないことは作りどおり。近づく割合は数えて出す。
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


FIXED = (("格子", "円"), ("格子", "2列"), ("2列", "円"), ("2列", "くさび形"), ("円", "くさび形"))
WALKS = {"time": "同じ時間", "speed": "同じ速さ"}


def pairs(S, E, how="time", near=NEAR, cut=2500):
    """近づきすぎた組の数。メモリを抑えるため、移り変わりを分けて数える"""
    return np.concatenate([near_pairs(S[k:k + cut], E[k:k + cut], how, near) for k in range(0, len(S), cut)])


def crossings(S, E):
    """まっすぐの道どうしが交わる組の数"""
    i, j = np.triu_indices(S.shape[1], 1); c = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    p, q, r, s = S[:, i], E[:, i], S[:, j], E[:, j]
    return ((c(q - p, r - p) * c(q - p, s - p) < 0) & (c(s - r, p - r) * c(s - r, q - r) < 0)).sum(1)


def goals(S, G):
    C = table(S, G); return placed(G, shortest_sum(C)), placed(G, shortest_longest(C))


def look(S, two, how="time", near=NEAR):
    """0.5より近づく組が1つでも出る移り変わりの割合。差は同じ移り変わりで対にする"""
    a, b = (pairs(S, E, how, near) for E in two); p, q = (a > 0) * 1., (b > 0) * 1.
    return {"sum_pct": pct(mean_band(p)), "longest_pct": pct(mean_band(q)), "difference_points": pct(mean_band(p - q)), "sum_pairs": mean_band(a), "longest_pairs": mean_band(b),
            "only_sum_only_longest_both_moves": [int(((a > 0) & (b == 0)).sum()), int(((a == 0) & (b > 0)).sum()), int(((a > 0) & (b > 0)).sum())]}


def fixed(a, b):
    """形から形へ。合計が同じ決め方がいくつもあるので、同点の決め方を200通りに替えて数える"""
    S, G = SHAPES[a][None], SHAPES[b][None]; C = np.repeat(table(S, G), 200, 0); C = C + 1e-7 * np.random.default_rng([FIELD_SEED, 4]).random(C.shape); o = {}
    A, B = np.repeat(S, 200, 0), np.repeat(G, 200, 0)
    for nm, d in (("sum", shortest_sum), ("longest", shortest_longest)):
        E = np.concatenate([placed(G, d(table(S, G))), placed(B, d(C))]); z = closest(np.concatenate([S, A]), E).min(1)
        o[nm] = {"near_moves_of_201": int((z < NEAR).sum()), "closest_low_high": [float(z.min()), float(z.max())]}
    return o


def main():
    out = checked(); S, G, mx = pick("でたらめ"); two = goals(S, G); out["main"] = look(S, two); M = placed(G, mx)
    out["mixed"] = {"near_pct": pct(mean_band(pairs(S, M) > 0)), "near_pairs": mean_band(pairs(S, M))}
    cr = [crossings(S, E) for E in (*two, M)]; out["crossing"] = {k: {"pairs": mean_band(z), "moves_pct": pct(mean_band(z > 0)), "pairs_in_all": int(z.sum())} for k, z in zip(("sum", "longest", "mixed"), cr)}
    keep = {k: (S, two) if k == "でたらめ" else (lambda p: (p[0], goals(p[0], p[1])))(pick(k)) for k in SHAPES}
    out["by_shape"] = {how: {k: look(*z, how) for k, z in keep.items()} for how in WALKS}; del keep
    out["shape_to_shape"] = {f"{a}→{b}": fixed(a, b) for a, b in FIXED}
    out["by_line"] = {str(w): look(S, two, near=w) for w in (.3, .4, .5, .6, .7, .8)}
    out["by_people"] = {}
    for n in (8, 16, 32): p = pick("でたらめ", n=n); out["by_people"][str(n)] = look(p[0], goals(p[0], p[1]))
    out["by_apart"] = {}
    for k in (.6, 1., 1.4): p = pick("でたらめ", apart=k); out["by_apart"][str(k)] = look(p[0], goals(p[0], p[1]))
    out["remake"] = {}
    for s in REMAKES:
        r = {}
        for k in ("でたらめ", "円", "くさび形"):
            p = pick(k, s); g = goals(p[0], p[1])
            for how in ("time",) if k != "円" else WALKS: r[f"{k}・{WALKS[how]}"] = look(p[0], g, how)
        out["remake"][str(s)] = r
    # 見本：合計を短くした道は1本も交わらないのに近づく組が1つだけ出て、最長を短くすると出ない移り変わりのうち、番号の若いもの
    a, b = (pairs(S, E) for E in two); k = int(np.flatnonzero((a == 1) & (b == 0))[0]); i, j = np.triu_indices(PEOPLE, 1); c = closest(S[k:k + 1], two[0][k:k + 1])[0]; q = int(c.argmin()); i, j = int(i[q]), int(j[q])
    P, V = S[k, i] - S[k, j], (two[0][k, i] - S[k, i]) - (two[0][k, j] - S[k, j]); when = float(np.clip(-(P * V).sum() / (V * V).sum(), 0, 1))
    out["example"] = {"move": k + 1, "people": [i + 1, j + 1], "closest": float(c[q]), "when_share_of_time": when, "paths_crossing": int(cr[0][k])}
    dump(out, "a3347_main.json")
    rows = [{"changed": f"次の形（{WALKS[h]}）", "value": k, **{n: z[n][0] for n in ("sum_pct", "longest_pct", "difference_points")}, "difference_low": z["difference_points"][1], "difference_high": z["difference_points"][2]} for h, d in out["by_shape"].items() for k, z in d.items()]
    rows += [{"changed": nm, "value": k, **{n: z[n][0] for n in ("sum_pct", "longest_pct", "difference_points")}, "difference_low": z["difference_points"][1], "difference_high": z["difference_points"][2]} for nm, key in (("線", "by_line"), ("人数", "by_people"), ("でたらめな並びの間", "by_apart")) for k, z in out[key].items()]
    write(RES / "sweeps.csv", rows)
    write(DATA / "near_pair_counts.csv", [{"near_pairs": n, "sum_moves": int((a == n).sum()), "longest_moves": int((b == n).sum())} for n in range(int(max(a.max(), b.max())) + 1)])

    # 図1：交わらないのに近づく見本
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, E, col, nm in ((axs[0], two[0][k], BLUE, "合計を短く決める：近づく組が1つ"), (axs[1], two[1][k], GREEN, "最長を短く決める：近づく組なし")): stage(ax, S[k], E, col, nm)
    for w in (i, j): p = S[k, w] + when * (two[0][k, w] - S[k, w]); axs[0].plot(*p, "o", color=INK, ms=6, zorder=6)
    mid = (S[k, i] + S[k, j] + when * (two[0][k, i] - S[k, i] + two[0][k, j] - S[k, j])) / 2; axs[0].add_patch(plt.Circle(mid, .75, fill=False, ec=INK, ls=":", lw=1.5, zorder=6))
    stage_legend(fig, -.03, (Line2D([], [], color=BLUE, label="合計を短くするときの道"), Line2D([], [], color=GREEN, label="最長を短くするときの道"), Line2D([], [], marker="o", ls="", color=INK, ms=6, label=f"最も近い時の2人（間{t(c[q], 2)}）"),))
    fig.suptitle("道が1本も交わらなくても、途中で0.5より近づく組は出る", fontsize=13); save(fig, "a3347_stage.png", SRC + f"。{k + 1:,}通り目の移り変わり。でたらめな並び→でたらめな並び、16人、同じ時間で歩く", y=-.05)

    # 図2：次の形と歩き方
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.9), sharey=True); x = np.arange(len(SHAPES))
    for ax, (h, d) in zip(axs, out["by_shape"].items()):
        for dx, key, col, nm in ((-.2, "sum_pct", BLUE, "合計を短く決める"), (.2, "longest_pct", GREEN, "最長を短く決める")):
            bars(ax, x + dx, [z[key] for z in d.values()], width=.38, color=col, label=nm)
            for n, z in enumerate(d.values()): label(ax, n + dx, z[key][2] + .3, t(z[key][0]))
        ax.set_xticks(x, ["でたらめな\n並び" if s == "でたらめ" else s for s in d]); ax.set_title({"time": "同じ時間で歩く（全員が同時に着く）", "speed": "同じ速さで歩く（着いた人は待つ）"}[h], fontsize=11.5); ax.set_xlabel("次の形"); ax.yaxis.set_tick_params(labelleft=True)
    axs[0].set_ylabel("0.5より近づく組が出る移り変わり（%）"); axs[0].set_ylim(0, 29); axs[0].legend(frameon=False, fontsize=9, loc="upper right"); fig.suptitle("どちらの決め方で多く近づくかは、次の形と歩き方で入れかわる", fontsize=13)
    save(fig, "a3347_by_shape.png", SRC + "。始めはでたらめな並び。16人、10,000通り")

    # 図3：線と人数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    for ax, key, xl, f in ((axs[0], "by_line", "線（2人の間がこれより近いと数える）", float), (axs[1], "by_people", "人数", int)):
        for k2, col, mk, nm in (("sum_pct", BLUE, "o", "合計を短く決める"), ("longest_pct", GREEN, "s", "最長を短く決める")):
            v = [z[k2] for z in out[key].values()]; xs = [f(z) for z in out[key]]; ax.plot(xs, [z[0] for z in v], mk + "-", color=col, label=nm); ax.vlines(xs, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.2)
            for p, z in zip(xs, v): ax.annotate(t(z[0]), (p, z[0]), xytext=(0, 8 if k2 == "sum_pct" else -16), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xlabel(xl); ax.set_xticks(xs); ax.yaxis.set_tick_params(labelleft=True); ax.margins(x=.08)
    axs[0].set_ylim(-3, 40); axs[0].set_ylabel("近づく組が出る移り変わり（%）"); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); axs[0].set_title("線の置き方（16人）", fontsize=11.5); axs[1].set_title("人数（線0.5）", fontsize=11.5)
    fig.suptitle("近づく割合は線で大きく動き、人数を増やすと合計を短く決める方だけがよく増える", fontsize=13); save(fig, "a3347_line_people.png", SRC + "。でたらめな並び→でたらめな並び。同じ時間で歩く。10,000通り")


if __name__ == "__main__":
    main()
