"""3351 格子・2列・円など4つの形を続けるとき、移り変わりごとに合計を短く決めると、4回分をいちばん多く歩いた人はいちばん少ない人の何倍歩くのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。でたらめな並びから、格子→2列→円→くさび形の順に4回移る。場面の乱数は使わない。
"""
from itertools import permutations, product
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


FOUR = {"格子": grid(), "2列": two_rows(), "円": circle(), "くさび形": wedge()}


def far(t):
    """人ごとの距離 t［移り変わり×人］の、いちばん多い人・いちばん少ない人と、その平均どうしの割り算"""
    a, b = t.max(1), t.min(1)
    return {"times": ratio_band(a, b), "most": mean_band(a), "least": mean_band(b), "gap": mean_band(a - b), "each": float(t.mean()), "times_10_50_90": [float(q_inv(a / b, q)) for q in (.1, .5, .9)]}


def follow(S, shapes, decide, rng):
    """形を順にたどり、人ごとの距離を足す。decide には、距離の表とそれまでに歩いた距離を渡す"""
    at, t = S, np.zeros(S.shape[:2])
    for g in shapes:
        Q = np.broadcast_to(g, S.shape); C = table(at, Q) + 1e-7 * rng.random((len(S), PEOPLE, PEOPLE)); to = decide(C, t); t = t + walk(C, to); at = placed(Q, to)
    return t


def always_same(S, sh, tries=200):
    """合計の同じ割り振りが2つ以上ある回で、どの移り変わりでもいつも同じ1つを使うとき。選び方の組み合わせごとに数える"""
    rng = np.random.default_rng([FIELD_SEED, 4]); P = []
    for a, b in zip(sh, sh[1:]):
        C = table(a[None], b[None])[0]; to = np.unique(shortest_sum(C + 1e-7 * rng.random((tries,) + C.shape)), axis=0); P.append([(C[np.arange(PEOPLE), z], z) for z in to])
    C = table(S, spread(sh[0], len(S))); first = shortest_sum(C); start = walk(C, first); ways = []
    for c in product(*P):
        at, t = first, start
        for far_to, z in c: t = t + far_to[at]; at = z[at]
        ways.append({k: v for k, v in far(t).items() if k in ("times", "most", "least")})
    return {"ways_each_move": [len(p) for p in P], "ways": ways, "times_range": [f(w["times"][0] for w in ways) for f in (min, max)]}


def main():
    out = checked(); S, _, _ = make_field(); sh = list(FOUR.values()); L, _ = tour(S, sh); T = L.sum(0); out["main"] = far(T)
    out["main"]["one_move_each"] = L.mean((1, 2)).tolist(); out["main"]["most_people_share"] = np.bincount(T.argmax(1), minlength=PEOPLE).tolist()
    out["after"] = {str(k): far(L[:k].sum(0)) for k in (1, 2, 3, 4)}
    rng = np.random.default_rng([FIELD_SEED, 6]); mixed = lambda g: (lambda C, t: g.random(C.shape[:2]).argsort(1))
    W = {"合計を短く": T, "最長を短く": tour(S, sh, shortest_longest)[0].sum(0), "でたらめ": follow(S, sh, mixed(rng), rng), "それまでの距離を足して最長を短く": follow(S, sh, lambda C, t: shortest_longest(C + t[:, :, None]), rng)}
    out["by_way"] = {k: far(v) for k, v in W.items()}
    fair = W["それまでの距離を足して最長を短く"]; out["add_so_far"] = {"each_longer_pct": [100 * (z - 1) for z in ratio_band(fair.sum(1), T.sum(1))], "most_shorter_pct": (lambda r: [100 * (1 - r[k]) for k in (0, 2, 1)])(ratio_band(fair.max(1), T.max(1)))}
    out["mixed_least_minus_sum_most"] = mean_band(W["でたらめ"].min(1) - T.max(1))
    fr = [scatter(np.random.default_rng([FIELD_SEED, 8, k]), n=PEOPLE) for k in range(4)]
    out["other"] = {"次の形もでたらめな並び": far(follow(S, fr, lambda C, t: shortest_sum(C), rng)), "円を半か所分だけ回す": far(tour(S, [sh[0], sh[1], circle(turn=.5), sh[3]])[0].sum(0)), "同点の決め方を替える": far(tour(S, sh, seed=7)[0].sum(0))}
    out["always_same_tie"] = always_same(S, sh)
    od = [{"order": "→".join(p), **{k: v for k, v in far(tour(S[:2000], [FOUR[z] for z in p])[0].sum(0)).items() if k in ("times", "most", "least", "each")}} for p in permutations(FOUR)]
    od.sort(key=lambda z: z["times"][0]); out["orders_2000_moves"] = od; out["remake"] = []
    for s in REMAKES:
        A, _, _ = make_field(s); g = np.random.default_rng([s, 6]); out["remake"].append({"seed": s, "main": far(tour(A, sh, seed=s)[0].sum(0)), "mixed": far(follow(A, sh, mixed(g), g))})
    dump(out, "a3351_main.json")
    write(RES / "sweeps.csv", [{"changed": a, "value": k, "times": v["times"][0], "low": v["times"][1], "high": v["times"][2], "most": v["most"][0], "least": v["least"][0], "each": v["each"]}
                               for a, z in (("決め方", out["by_way"]), ("何回目まで", out["after"]), ("置き方", out["other"]), ("形の順（2,000通り）", {o["order"]: o for o in od})) for k, v in z.items()])
    r = np.sort(T, 1); write(DATA / "by_rank.csv", [{"rank_from_most": i + 1, **{k: float(np.sort(v, 1)[:, ::-1][:, i].mean()) for k, v in W.items()}} for i in range(PEOPLE)])

    # 図1：決め方ごとの、いちばん多い人と少ない人
    ks = list(W); st = {"合計を短く": (BLUE, BLUE, "o", "-"), "最長を短く": (GREEN, GREEN, "s", "-"), "でたらめ": (ORANGE, ORANGE, "^", "-"), "それまでの距離を足して最長を短く": ("white", GREEN, "D", "--")}
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for i, k in enumerate(ks):
        v = out["by_way"][k]; fc, ec, _, _ = st[k]
        for d, key in ((-.2, "most"), (.2, "least")):
            ax.bar(i + d, v[key][0], width=.37, color=fc, edgecolor=ec, linewidth=1.8); ax.vlines(i + d, v[key][1], v[key][2], color=INK, lw=1.2); inside = i == 3 and key == "most"; label(ax, i + d, v[key][2] + (-.6 if inside else .3), ("多い人\n" if key == "most" else "少ない人\n") + tx(v[key][0]), va="top" if inside else "bottom")
    ax.axhline(out["by_way"]["合計を短く"]["most"][0], color=BLUE, lw=1.1, ls="--", label="合計を短く決めたときの、いちばん多い人"); ax.set_xticks(range(4), [f"{n}\n{tx(out['by_way'][k]['times'][0])}倍" for n, k in zip(["合計を短く", "最長を短く", "でたらめ", "それまでの距離を\n足して最長を短く"], ks)])
    ax.set(ylabel="4回分の歩く距離（平均）", ylim=(0, 31)); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("倍率の小さい「でたらめ」は、少ない人でも長く歩く"); save(fig, "a3351_by_way.png", SRC + "。16人、でたらめ→格子→2列→円→くさび形。1万通りの平均。「倍」は、いちばん多い人÷いちばん少ない人", y=-.06)

    # 図2：続ける回数
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4)); x = np.arange(4); A = [out["after"][str(k)] for k in (1, 2, 3, 4)]; nm = ["1回目\n格子", "2回目\n2列", "3回目\n円", "4回目\nくさび形"]
    for d, key, fc, lb in ((-.2, "most", BLUE, "いちばん多い人"), (.2, "least", "white", "いちばん少ない人")):
        axs[0].bar(x + d, [a[key][0] for a in A], width=.37, color=fc, edgecolor=BLUE, linewidth=1.6, label=lb)
        for i, a in enumerate(A): label(axs[0], i + d, a[key][0] + .15, tx(a[key][0]))
    axs[0].legend(frameon=False, fontsize=9, loc="upper left"); axs[0].set(ylabel="そこまでの距離（平均）", ylim=(0, 12.5)); axs[1].plot(x, [a["times"][0] for a in A], color=BLUE, marker="o", lw=1.8, label="いちばん多い人÷いちばん少ない人")
    axs[1].vlines(x, [a["times"][1] for a in A], [a["times"][2] for a in A], color=INK, lw=1.4)
    for i, a in enumerate(A): label(axs[1], i + .1, a["times"][2] + .15, tx(a["times"][0]) + "倍", ha="left")
    axs[1].set(ylabel="何倍か", ylim=(0, 12.5), xlim=(-.4, 3.7)); axs[1].legend(frameon=False, fontsize=9, loc="lower left")
    for ax in axs: ax.set_xticks(x, nm)
    fig.suptitle("続けるほど倍率は下がるが、この順では多い人と少ない人の差は残る", fontsize=13); save(fig, "a3351_after.png", SRC + "。16人、合計を短く決める。1万通りの平均")

    # 図3：形の順
    fig, ax = plt.subplots(figsize=(8.8, 6.8)); y = np.arange(24)[::-1]; me = "→".join(FOUR); c = [BLUE if o["order"] == me else "white" for o in od]
    ax.hlines(y, [o["times"][1] for o in od], [o["times"][2] for o in od], color=INK, lw=1.2); ax.scatter([o["times"][0] for o in od], y, s=48, c=c, edgecolors=BLUE, linewidths=1.6, zorder=3)
    for i, o in zip(y, od): label(ax, o["times"][2] + .06, i, tx(o["times"][0]), ha="left", va="center", fontsize=8.5)
    ax.set_yticks(y, [o["order"] for o in od], fontsize=9); ax.set(xlabel="いちばん多い人÷いちばん少ない人（倍）", xlim=(0, 6), ylim=(-.8, 23.8)); ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=BLUE, mec=BLUE, label="主な順"), Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.6, label="ほかの23通りの順")], frameon=False, fontsize=9, loc="lower left")
    ax.set_title("同じ4つの形でも、続ける順で倍率は変わる"); save(fig, "a3351_by_order.png", SRC + "。16人、合計を短く決める。どの順も同じ2,000通りの平均", y=.02)


if __name__ == "__main__":
    main()
