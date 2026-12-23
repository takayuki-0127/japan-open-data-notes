"""3352 4つの形のあと始めの並びへ戻るとき、合計を短く決めると自分の始めの場所へ戻れる人は何%で、全員を自分の場所へ戻すと最後の移動は何倍に延びるのか？（隊形の移り変わり）

共通の場（場の種3345）を使う。でたらめな並びから格子→2列→円→くさび形の順に4回移り、5回目に始めの並びへ戻る。場面の乱数は使わない。
"""
import csv, json
from itertools import product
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


FOUR = [grid(), two_rows(), circle(), wedge()]


def home(at, S, before=None, decide=shortest_sum):
    """立ち位置 at から始めの並び S へ戻る。合計を短く決めた戻り方と、全員が自分の場所へ戻る戻り方を比べる"""
    C = table(at, S); to = decide(C); me = np.broadcast_to(np.arange(PEOPLE), to.shape); a, b = walk(C, me), walk(C, to); own = to == me; k = own.sum(1)
    o = {"own_place_pct": pct(mean_band(own.mean(1))), "total_short": mean_band(b.sum(1)), "total_own": mean_band(a.sum(1)), "times": ratio_band(a.sum(1), b.sum(1)), "longest_short": float(b.max(1).mean()), "longest_own": float(a.max(1).mean()),
         "nobody_pct": float(100 * (k == 0).mean()), "everybody_pct": float(100 * (k == PEOPLE).mean())}
    if before is not None:
        o["all_moves_short"], o["all_moves_own"], o["all_moves_times"] = mean_band(before + b.sum(1)), mean_band(before + a.sum(1)), ratio_band(before + a.sum(1), before + b.sum(1))
    return o, to, k


def always_same(S, tries=200):
    """合計の同じ割り振りが2つ以上ある回で、どの移り変わりでもいつも同じ1つを使うとき。選び方の組み合わせごとに数える"""
    rng = np.random.default_rng([FIELD_SEED, 4]); P = []
    for a, b in zip(FOUR, FOUR[1:]):
        C = np.repeat(table(a[None], b[None]), tries, 0); P.append(np.unique(shortest_sum(C + 1e-7 * rng.random(C.shape)), axis=0))
    first = shortest_sum(table(S, spread(FOUR[0], len(S)))); ways = []
    for c in product(*P):
        to = first
        for p in c: to = p[to]
        h = home(FOUR[3][to], S)[0]; ways.append({k: h[k] for k in ("own_place_pct", "total_short", "total_own", "times")})
    return {"ways_each_move": [len(p) for p in P], "ways": ways, "own_place_pct_range": [f(w["own_place_pct"][0] for w in ways) for f in (min, max)], "times_range": [f(w["times"][0] for w in ways) for f in (min, max)]}


def main():
    out = checked(); S, _, mx = make_field(); L, at = tour(S, FOUR); m, to, k = home(at, S, L.sum((0, 2))); out["main"] = m
    m["people_back_counts"] = np.bincount(k, minlength=PEOPLE + 1).tolist(); m["people_back_mean"] = float(k.mean())
    out["by_count"] = {}
    for n in (1, 2, 3, 4, 8):
        Q = (FOUR * 2)[:n]; l, p = tour(S, Q); out["by_count"][str(n)] = home(p, S, l.sum((0, 2)))[0]
    fr = [scatter(np.random.default_rng([FIELD_SEED, 8, j]), n=PEOPLE) for j in range(4)]
    out["free_shapes"] = {str(n): home(tour(S, fr[:n])[1], S)[0] for n in (1, 2, 4)}
    out["other"] = {"行き先をでたらめに決めてきた": home(placed(spread(FOUR[3]), mx), S)[0], "形の順を逆にする": home(tour(S, FOUR[::-1])[1], S)[0], "毎回、最長を短く決める": home(tour(S, FOUR, shortest_longest)[1], S, decide=shortest_longest)[0],
                    "円を半か所分だけ回す": home(tour(S, [FOUR[0], FOUR[1], circle(turn=.5), FOUR[3]])[1], S)[0], "同点の決め方を替える": home(tour(S, FOUR, seed=7)[1], S)[0]}
    out["always_same_tie"] = always_same(S)
    out["remake"] = []
    for s in REMAKES:
        A = make_field(s)[0]; out["remake"].append({"seed": s, "main": home(tour(A, FOUR, seed=s)[1], A)[0], "three": home(tour(A, FOUR[:3], seed=s)[1], A)[0]})
    dump(out, "a3352_main.json")
    write(RES / "sweeps.csv", [{"changed": a, "value": n, "own_place_pct": v["own_place_pct"][0], "total_short": v["total_short"][0], "total_own": v["total_own"][0], "times": v["times"][0], "low": v["times"][1], "high": v["times"][2], "longest_short": v["longest_short"], "longest_own": v["longest_own"]}
                               for a, z in (("途中の形の数", out["by_count"]), ("途中の形がでたらめな並び（形の数）", out["free_shapes"]), ("置き方", out["other"])) for n, v in z.items()])
    write(DATA / "people_back.csv", [{"people_back": i, "moves": c} for i, c in enumerate(m["people_back_counts"])])

    # 図1：途中の形の数
    ks = ["1", "2", "3", "4", "8"]; Z = out["by_count"]; x = np.arange(5); nm = ["1つ\n格子", "2つ\n→2列", "3つ\n→円", "4つ\n→くさび形", "8つ\n4つを2周"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6)); y = [Z[n]["own_place_pct"][0] for n in ks]; axs[0].bar(x, y, width=.6, color=BLUE, label="合計を短く決めたとき")
    axs[0].vlines(x, [Z[n]["own_place_pct"][1] for n in ks], [Z[n]["own_place_pct"][2] for n in ks], color=INK, lw=1.4); axs[0].axhline(6.25, color=GRAY, lw=1.4, label="でたらめに決めるとき（式：6.25%）")
    for i, v in enumerate(y): label(axs[0], i, v + 2, tx(v) + "%")
    axs[0].set(ylabel="自分の始めの場所へ戻る人（%）", ylim=(0, 115)); axs[0].legend(frameon=False, fontsize=9, loc="upper right")
    for d, key, fc, lb in ((-.2, "total_short", BLUE, "合計を短く決めて戻る"), (.2, "total_own", "white", "全員が自分の場所へ戻る")):
        axs[1].bar(x + d, [Z[n][key][0] for n in ks], width=.37, color=fc, edgecolor=BLUE, linewidth=1.6, label=lb); axs[1].vlines(x + d, [Z[n][key][1] for n in ks], [Z[n][key][2] for n in ks], color=INK, lw=1.2)
    for i, n in enumerate(ks): label(axs[1], i, Z[n]["total_own"][2] + 1, tx(Z[n]["times"][0]) + "倍")
    axs[1].set(ylabel="最後の移動の距離の合計（平均）", ylim=(0, 62)); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axs: ax.set_xticks(x, nm, fontsize=9.5); ax.set_xlabel("始めの並びへ戻る前に通る形の数と、最後に足した形", fontsize=9.5)
    fig.suptitle("間に入る形が2つ以上になると、合計の短い戻り方では多くの人が別の場所に着く", fontsize=13); save(fig, "a3352_by_count.png", SRC + "。16人、始めはでたらめな並び。1万通りの平均", y=-.06)

    # 図2：1通り目の最後の移動
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.4)); C = table(at[:1], S[:1])
    for ax, t, st, tl in ((axs[0], to[0], "-", "合計を短く決めて戻る"), (axs[1], np.arange(PEOPLE), "--", "全員が自分の場所へ戻る")):
        for i in range(PEOPLE): ax.plot([at[0, i, 0], S[0, t[i], 0]], [at[0, i, 1], S[0, t[i], 1]], color=BLUE, ls=st, lw=1.6, zorder=1)
        ax.scatter(*at[0].T, s=46, fc="white", ec=INK, zorder=3); ax.scatter(*S[0].T, s=30, marker="s", color=INK, zorder=2)
        for i in range(PEOPLE): ax.annotate("ABCDEFGHIJKLMNOP"[i], at[0, i], xytext=(5, 5), textcoords="offset points", fontsize=8); ax.annotate("abcdefghijklmnop"[i], S[0, i], xytext=(5, -10), textcoords="offset points", fontsize=8.5)
        ax.set(xlim=(0, 10), ylim=(0, 10), aspect="equal"); ax.spines[["top", "right"]].set_visible(True); ax.set_xticks(range(0, 11, 2)); ax.set_yticks(range(0, 11, 2)); ax.set_title(f"{tl}：合計 {tx(C[0, np.arange(PEOPLE), t].sum())}、自分の場所 {int((t == np.arange(PEOPLE)).sum())}人", fontsize=11)
    out["first_move"] = {"total_short": float(C[0, np.arange(PEOPLE), to[0]].sum()), "total_own": float(C[0, np.arange(PEOPLE), np.arange(PEOPLE)].sum()), "own_place": int(k[0])}; dump(out, "a3352_main.json")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="くさび形での立ち位置（大文字）"), Line2D([], [], marker="s", ls="", color=INK, label="始めの並び（小文字：始めにそこにいた人）"), Line2D([], [], color=BLUE, lw=1.6, label="合計を短く決めて戻る道"), Line2D([], [], color=BLUE, ls="--", lw=1.6, label="自分の場所へ戻る道")], frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.04))
    fig.suptitle("1通り目の最後の移動（くさび形→始めの並び）：同じ立ち位置からの2つの戻り方", fontsize=13, y=.95); save(fig, "a3352_last_move.png", SRC + "。16人（A〜P）", y=-.06)

    # 図3：戻れた人数の分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); h = np.array(m["people_back_counts"]) / 100; ax.bar(range(17), h, width=.75, color=BLUE, label="合計を短く決めたとき")
    for i, v in enumerate(h):
        if v > 0: label(ax, i, v + .4, tx(v), fontsize=8.5)
    ax.set_xticks(range(17)); ax.set(xlabel="自分の始めの場所へ戻った人数（16人のうち）", ylabel="移り変わりの割合（%）", ylim=(0, 29)); ax.legend(frameon=False, fontsize=9); ax.set_title("4つの形のあと、自分の場所へ戻る人は16人のうち平均2.75人"); save(fig, "a3352_people_back.png", SRC + "。16人、でたらめ→格子→2列→円→くさび形→始めの並び。1万通り")


if __name__ == "__main__":
    main()
