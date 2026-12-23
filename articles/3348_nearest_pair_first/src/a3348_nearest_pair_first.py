"""3348 行き先に近い人から順に決めていくと、合計は最短より何%長く、最後に残った人の距離はいちばん短い決め方の最長の人の何倍になるのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。場面の乱数は使わない。最後に決まった人がいちばん長く歩くことと、合計が最短より短くならないことは作りどおり。大きさは数えて出す。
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


def in_order(C):
    """近い組から1組ずつ決めたときの、決まった順の距離［移り変わり×順］"""
    return np.sort(walk(C, nearest_first(C)[0]), 1)       # 近い順に決めるので、決まった順＝短い順


def by_number(C):
    """1番の人から番号の順に、空いているいちばん近い所を選ぶ。番号の順の距離"""
    D = C.copy(); r = np.arange(len(C)); o = np.empty(C.shape[:2])
    for i in range(C.shape[1]):
        j = D[:, i].argmin(1); o[:, i] = C[r, i, j]; D[r, :, j] = np.inf
    return o


def look(S, G, full=False):
    C = table(S, G); a, b = walk(C, shortest_sum(C)), walk(C, shortest_longest(C)); to, last = nearest_first(C); g = walk(C, to); x = a.max(1)
    o = {"total_sum": mean_band(a.sum(1)), "total_nearest": mean_band(g.sum(1)), "extend_pct": more(ratio_band(g.sum(1), a.sum(1))), "last_person": mean_band(last), "longest_in_sum": mean_band(x), "longest_in_longest": mean_band(b.max(1)),
         "times": ratio_band(last, x), "times_against_longest": ratio_band(last, b.max(1)), "last_is_longest_moves": int((last >= g.max(1) - 1e-9).sum()), "moves_total_below_shortest": int((g.sum(1) < a.sum(1) - 1e-9).sum())}
    return (o, C, a, g, last) if full else o


def main():
    out = checked(); S, G, _ = pick("でたらめ"); m, C, a, g, last = look(S, G, True); out["main"] = m; x, u, v = a.max(1), a.sum(1), g.sum(1)
    m["extend_length"] = mean_band(v - u); m["extend_per_move_10_50_90"] = ends(100 * (v / u - 1)); m["times_per_move_10_50_90"] = ends(last / x); m["same_total_pct"] = pct(mean_band(np.abs(u - v) < 1e-9))
    m["last_shorter_same_longer_than_longest_in_sum_pct"] = [pct(mean_band(z)) for z in (last < x - 1e-9, np.abs(last - x) <= 1e-9, last > x + 1e-9)]
    m["people_nearer_same_farther_pct"] = [pct(mean_band(z.mean(1))) for z in (g < a - 1e-9, np.abs(g - a) <= 1e-9, g > a + 1e-9)]
    p, q = np.sort(g, 1), np.sort(a, 1); m["by_order"] = {"nearest": p.mean(0).tolist(), "sum": q.mean(0).tolist()}; m["first12_minus_sum"] = mean_band(p[:, :12].sum(1) - q[:, :12].sum(1)); m["last4_minus_sum"] = mean_band(p[:, 12:].sum(1) - q[:, 12:].sum(1)); m["last1_minus_sum"] = mean_band(p[:, 15] - q[:, 15])
    n = by_number(C); out["by_number"] = {"total": mean_band(n.sum(1)), "extend_pct": more(ratio_band(n.sum(1), u)), "last_person": mean_band(n[:, -1]), "times_last": ratio_band(n[:, -1], x), "longest": mean_band(n.max(1)), "times_longest": ratio_band(n.max(1), x), "last_is_longest_pct": pct(mean_band(n[:, -1] >= n.max(1) - 1e-9)), "by_order": n.mean(0).tolist()}
    out["remake"] = {str(s): look(*pick("でたらめ", s)[:2]) for s in REMAKES}
    out["by_shape"] = {k: look(*pick(k)[:2]) for k in SHAPES}; out["by_people"] = {str(k): look(*pick("でたらめ", n=k)[:2]) for k in (8, 16, 32)}
    near_mid = np.abs(v / u - 1 - q_inv(v / u - 1, .5)) / (v / u).std() + np.abs(last / x - q_inv(last / x, .5)) / (last / x).std(); k = int(near_mid.argmin()); out["example"] = {"move": k + 1, "extend_pct": float(100 * (v[k] / u[k] - 1)), "times": float(last[k] / x[k])}
    dump(out, "a3348_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": w, "total_sum": z["total_sum"][0], "total_nearest": z["total_nearest"][0], "extend_pct": z["extend_pct"][0], "last_person": z["last_person"][0], "longest_in_sum": z["longest_in_sum"][0], "times": z["times"][0], "times_low": z["times"][1], "times_high": z["times"][2], "times_against_longest": z["times_against_longest"][0]}
                               for nm, key in (("次の形", "by_shape"), ("人数", "by_people"), ("作り直し", "remake")) for w, z in out[key].items()])
    write(DATA / "by_order.csv", [{"order": i + 1, "nearest_pair_first": e, "sum_short_to_long": f, "by_number": h} for i, (e, f, h) in enumerate(zip(m["by_order"]["nearest"], m["by_order"]["sum"], out["by_number"]["by_order"]))])

    # 図1：舞台の見本。延びも倍率も、10,000通りの真ん中に近い移り変わり
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4)); D = C[k:k + 1]
    for ax, to, c, nm, w0 in ((axs[0], shortest_sum(D), BLUE, "合計を短く決める", "いちばん長い人"), (axs[1], nearest_first(D)[0], PURPLE, "近い組から決める", "最後に決まった人")):
        w = walk(D, to)[0]; stage(ax, S[k], placed(G[k:k + 1], to)[0], c, f"{nm}\n合計{t(w.sum(), 2)}、{w0}{t(w.max(), 2)}", int(w.argmax()))
    stage_legend(fig, -.03, (Line2D([], [], color=BLUE, label="合計を短くするときの道"), Line2D([], [], color=PURPLE, label="近い組からのときの道"), Line2D([], [], color=GRAY, lw=4, label="太い線：いちばん長く歩く人")))
    fig.suptitle("近い組から決めると、最後に決まる人に遠い所が残る", fontsize=13, y=1.02); save(fig, "a3348_stage.png", SRC + f"。{k + 1:,}通り目の移り変わり（延びと倍率が真ん中の値に近いもの）。でたらめな並び→でたらめな並び、16人", y=-.05)

    # 図2：決まった順の距離
    r = np.arange(1, PEOPLE + 1); fig, ax = plt.subplots(figsize=(9, 4.9)); ax.plot(r, m["by_order"]["nearest"], "o-", color=PURPLE, label="近い組から決める（決まった順）"); ax.plot(r, m["by_order"]["sum"], "s--", color=BLUE, label="合計を短く決める（短い順に並べた）")
    ax.text(15.8, m["by_order"]["nearest"][-1] + .05, t(m["by_order"]["nearest"][-1], 2), ha="right", fontsize=10); ax.text(16, m["by_order"]["sum"][-1] - .65, t(m["by_order"]["sum"][-1], 2), ha="center", fontsize=10)
    ax.set(ylim=(0, 9.5), xlabel="何番目に決まった人か（合計を短く決める方は、短い方から何番目の人か）", ylabel="歩く距離（10,000通りの平均）", xticks=r); ax.legend(frameon=False, loc="upper left"); ax.set_title("延びた分は、最後に決まる数人に集まる"); save(fig, "a3348_by_order.png", SRC + "。でたらめな並び→でたらめな並び。16人")

    # 図3：次の形と人数。差と倍率なので白抜き
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), sharey="row", gridspec_kw={"width_ratios": (5, 3)})
    for col, (key, xl) in enumerate((("by_shape", "次の形（16人）"), ("by_people", "人数（でたらめな並びへ）"))):
        z = out[key]; x = np.arange(len(z))
        for ax, k2, nd, pad in ((axs[0, col], "extend_pct", 1, .4), (axs[1, col], "times", 2, .04)):
            bars(ax, x, [e[k2] for e in z.values()], width=.55, color="white", edgecolor=INK)
            for i, e in enumerate(z.values()): label(ax, i, e[k2][2] + pad, t(e[k2][0], nd))
            ax.set_xticks(x, ["でたらめな\n並び" if e == "でたらめ" else e + ("人" if key == "by_people" else "") for e in z]); ax.yaxis.set_tick_params(labelleft=True)
        axs[1, col].axhline(1, color=INK, ls=":", lw=1); axs[1, col].set_xlabel(xl)
    axs[0, 0].set(ylabel="合計が最短より長い分（%）", ylim=(0, 26)); axs[1, 0].set(ylabel="最後の人は、合計を短くしたときの\nいちばん長い人の何倍か", ylim=(0, 3)); fig.suptitle("合計の延びも最後の人の倍率も、人数が多いほど大きい", fontsize=13); fig.tight_layout()
    save(fig, "a3348_shape_people.png", SRC + "。始めはでたらめな並び。近い組から決めたとき。10,000通り。点線は1倍")


if __name__ == "__main__":
    main()
