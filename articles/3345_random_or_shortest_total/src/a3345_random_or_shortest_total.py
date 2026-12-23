"""3345 でたらめな立ち位置の16人が円に並びかわるとき、行き先をでたらめに決めると、距離の合計をいちばん短く決めるより合計は何倍長いのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。場面の乱数は使わない。どう決めても割れない下の限り（真ん中どうしの距離×人数）は式で決まる。ほかは数えて出す。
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


def one(S, G, mx, detail=False):
    """でたらめと、合計を短くするときの合計。何倍は平均どうしの割り算"""
    C = table(S, G); a, b = walk(C, mx), walk(C, shortest_sum(C)); u, v = a.sum(1), b.sum(1)
    floor = S.shape[1] * np.sqrt(((S.mean(1) - G.mean(1)) ** 2).sum(-1))      # 式：どう割り振っても合計はこれより短くならない
    o = {"mixed_total": mean_band(u), "sum_total": mean_band(v), "times": ratio_band(u, v), "difference": mean_band(u - v), "per_person": [float(u.mean() / S.shape[1]), float(v.mean() / S.shape[1])], "floor_total": float(floor.mean()), "total_below_floor": int((v < floor - 1e-9).sum())}
    if detail:
        o["times_per_move_10_50_90"] = ends(u / v); o["moves_mixed_shorter"] = int((u < v - 1e-9).sum())
        o["people_farther_under_sum_pct"] = pct(mean_band((b > a + 1e-9).mean(1))); o["people_at_nearest_place_pct"] = pct(mean_band((b <= C.min(2) + 1e-9).mean(1)))
        o["all_pairs_mean_times_people"] = mean_band(S.shape[1] * C.mean((1, 2)))
        return o, u, v
    return o


def main():
    out = checked(); S, G, mx = pick("円"); out["main"], u, v = one(S, G, mx, True)
    out["remake"] = {str(s): one(*pick("円", s)) for s in REMAKES}
    out["by_shape"] = {k: one(*pick(k)) for k in SHAPES}
    out["by_people"] = {str(n): one(*pick("円", n=n)) for n in (8, 16, 32)}
    out["by_radius"] = {str(r): one(S, spread(circle(r=r)), mx) for r in (2., 3., 4.)}
    out["by_shift"] = {str(x): one(S - np.array([x, 0]), G, mx) for x in (0., 5., 10., 20.)}
    dump(out, "a3345_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": k, "mixed_total": z["mixed_total"][0], "sum_total": z["sum_total"][0], "times": z["times"][0], "times_low": z["times"][1], "times_high": z["times"][2], "floor_total": z["floor_total"]}
                               for nm, key in (("次の形", "by_shape"), ("人数", "by_people"), ("円の半径", "by_radius"), ("始めの並びを横にずらす", "by_shift"), ("作り直し", "remake")) for k, z in out[key].items()])
    e = np.arange(0, 140.1, 2); h, g = np.histogram(u, e)[0], np.histogram(v, e)[0]
    write(DATA / "histogram.csv", [{"from": float(x), "to": float(x + 2), "mixed_moves": int(p), "sum_moves": int(q)} for x, p, q in zip(e, h, g)])

    # 図1：舞台の見本（1通り目）
    C = table(S[:1], G[:1]); fig, axs = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, to, c, nm in ((axs[0], mx[:1], ORANGE, "行き先をでたらめに決める"), (axs[1], shortest_sum(C), BLUE, "合計を短く決める")):
        stage(ax, S[0], placed(G[:1], to)[0], c, f"{nm}：合計{t(walk(C, to).sum())}")
    write(DATA / "first_move.csv", [{"person": k + 1, "start_x": float(S[0, k, 0]), "start_y": float(S[0, k, 1]), "mixed_place": int(mx[0, k]) + 1, "sum_place": int(shortest_sum(C)[0, k]) + 1} for k in range(PEOPLE)])
    stage_legend(fig, -.02, (Line2D([], [], color=ORANGE, label="でたらめのときの道"), Line2D([], [], color=BLUE, label="合計を短くするときの道")))
    fig.suptitle("同じ始めの並びと同じ円でも、行き先の決め方で歩く道が変わる", fontsize=13); save(fig, "a3345_stage.png", SRC + "。1通り目の移り変わり。でたらめな並び→円、16人", y=-.04)

    # 図2：次の形ごと
    z = out["by_shape"]; x = np.arange(len(z)); fig, ax = plt.subplots(figsize=(9, 4.8))
    bars(ax, x - .2, [q["mixed_total"] for q in z.values()], width=.38, color=ORANGE, label="行き先をでたらめに決める"); bars(ax, x + .2, [q["sum_total"] for q in z.values()], width=.38, color=BLUE, label="合計を短く決める")
    for i, q in enumerate(z.values()):
        label(ax, i - .2, q["mixed_total"][2] + 1, t(q["mixed_total"][0])); label(ax, i + .2, q["sum_total"][2] + 1, t(q["sum_total"][0])); label(ax, i, 94, t(q["times"][0], 2) + "倍", fontsize=11)
    ax.set_xticks(x, ["でたらめな並び" if k == "でたらめ" else k for k in z]); ax.set(ylim=(0, 118), ylabel="16人の歩く距離の合計（平均）", xlabel="次の形"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("何倍長いかは、次の形で2.21倍から3.15倍まで変わる"); save(fig, "a3345_by_shape.png", SRC + "。始めはでたらめな並び。16人、10,000通り")

    # 図3：全員が同じ方へ遠くへ動くとき
    z = out["by_shift"]; x = np.arange(len(z)); fig, ax = plt.subplots(figsize=(9, 4.8))
    bars(ax, x - .2, [q["mixed_total"] for q in z.values()], width=.38, color=ORANGE, label="行き先をでたらめに決める"); bars(ax, x + .2, [q["sum_total"] for q in z.values()], width=.38, color=BLUE, label="合計を短く決める")
    ax.plot(x, [q["floor_total"] for q in z.values()], "D", color=GRAY, mec=INK, ms=7, zorder=5, label="どう決めてもこれより短くならない合計（式）")
    for i, q in enumerate(z.values()):
        label(ax, i - .2, q["mixed_total"][2] + 4, t(q["mixed_total"][0])); label(ax, i + .2, q["sum_total"][2] + 4, t(q["sum_total"][0])); label(ax, i, q["mixed_total"][0] + 28, t(q["times"][0], 2) + "倍", fontsize=11)
    ax.set_xticks(x, ["ずらさない", "5ずらす", "10ずらす", "20ずらす"]); ax.set(ylim=(0, 400), ylabel="16人の歩く距離の合計（平均）", xlabel="始めの並びを、横へどれだけずらすか"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("全員が同じ方へ遠くへ動くほど、決め方の差は小さくなる"); save(fig, "a3345_shift.png", SRC + "。でたらめな並び→円。16人、10,000通り。舞台の1辺は10")


if __name__ == "__main__":
    main()
