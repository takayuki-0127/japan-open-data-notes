"""3907 板の長さを2マスから3マス・4マスに伸ばすと、4×12の枠の敷き方は何分の1ずつに減り、でたらめに置いたときに残るマスは何%ずつになるのか？（板の敷き詰め方）

縦1マス×横2・3・4マスの板で、4×12の枠の敷き方を全部数え、同じ枠にでたらめに置けなくなるまで置いて残るマスを数える。
"""
import csv, json
from common import *

R4 = lambda x: round_half_up(x, 4)


def gen(*a):
    return np.random.default_rng(list(a))


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def band(x):
    m, a, b = mean_band(x)
    return {"mean": R4(m), "low95": R4(a), "high95": R4(b), "n": len(x)}


def filled(K):
    return K[left_over(K) == 0]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        w.writerows([r.values() for r in rows])


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

NO, SRC = 3907, "出典：作成者が置いた架空のデータ（記事3907）。"
LENS = (2, 3, 4)


def stat(x, cells):
    f = x == 0
    return {"left_pct": band(x / cells * 100), "left_cells_mean": R4(x.mean()), "full_pct": band(f * 100), "full_runs": int(f.sum())}


def in_turn(h, w, size, runs, rng, p_flat=.5):
    """左上から順に、横か縦かを選んで置く。乱数は1回の枠ごとに、マスの数だけ引く"""
    out = np.zeros(runs, int)
    for t in range(runs):
        m = np.zeros((h, w), bool); u = rng.random(h * w)
        for i in range(h * w):
            y, x = divmod(i, w)
            if m[y, x]:
                continue
            a = x + size <= w and not m[y, x:x + size].any(); b = y + size <= h
            if a and (not b or u[i] < p_flat):
                m[y, x:x + size] = True
            elif b:
                m[y:y + size, x] = True
            else:
                m[y, x] = True; out[t] += 1
    return out


def cell_first(h, w, size, runs, rng):
    """マスをでたらめな順に1つずつ選び、そのマスを使う置き方のうち、置けるものから同じ割合で1つ選んで置く"""
    P, _ = places(h, w, size); n = h * w; by = [[i for i, p in enumerate(P) if c in p] for c in range(n)]
    T = np.array([b + [-1] * (2 * size - len(b)) for b in by]); o = np.argsort(rng.random((runs, n)), 1); u = rng.random((runs, n, 2 * size)); E = np.ones((runs, n), bool); r = np.arange(runs)
    for k in range(n):
        j = T[o[:, k]]; ok = E[r[:, None, None], P[j]].all(2) & (j >= 0); d = np.where(ok, u[:, k], -1).argmax(1); g = ok.any(1)
        E[r[g][:, None], P[j[g, d[g]]]] = False
    return E.sum(1)


def replay(h, w, size, runs, rng, i):
    """at_random と同じ乱数の i 回目について、置いた板の場所を出す"""
    P, flats = places(h, w, size); o = np.argsort(rng.random((runs, len(P)))[i]); E = np.ones(h * w, bool); got = []
    for k in o:
        if E[P[k]].all():
            E[P[k]] = False; got.append((*divmod(int(P[k][0]), w), bool(k < flats)))
    return got, E.reshape(h, w)


def main():
    out = {"field_check": checked(), "ways": {}, "random": {}, "remake_4x12": {}, "order_4x12": {}, "cell_first_4x12": {}, "left_cells_dist_4x12": {}}; rows, res = [], []
    for h, w in ((4, 12), (3, 12), (6, 12), (8, 12), (12, 12)):
        c = [count_long(h, w, L) for L in LENS]; nm = f"{h}x{w}"; assert c[0] == count(h, w)
        out["ways"][nm] = {"long2": c[0], "long3": c[1], "long4": c[2], "one_in_2to3": R4(c[0] / c[1]), "one_in_3to4": R4(c[1] / c[2]), "per_cell": [R4(v ** (1 / h / w)) for v in c]}
        rows.append({"frame": nm, **{k: v for k, v in out["ways"][nm].items() if k != "per_cell"}, **{f"per_cell_long{L}": v for L, v in zip(LENS, out["ways"][nm]["per_cell"])}})
    write_csv(RES / "ways.csv", rows); show = {}; dist = []
    for h, w, r in ((4, 12, 20000), (12, 12, 5000), (24, 24, 1000)):
        for L in LENS:
            x = left_over(at_random(h, w, r, gen(NO, h, w, L), L)); nm = f"{h}x{w}"; s = stat(x, h * w); out["random"].setdefault(nm, {})[str(L)] = {"runs": r, **s}
            res.append({"frame": nm, "length": L, "way": "random", "runs": r, "left_pct": s["left_pct"]["mean"], "left_low95": s["left_pct"]["low95"], "left_high95": s["left_pct"]["high95"], "full_pct": s["full_pct"]["mean"], "full_low95": s["full_pct"]["low95"], "full_high95": s["full_pct"]["high95"]})
            if nm == "4x12":
                assert (x % L == 0).all(); c = np.bincount(x); out["left_cells_dist_4x12"][str(L)] = {str(k): int(v) for k, v in enumerate(c) if v}
                dist += [{"length": L, "left_cells": k, "boards_short": k // L, "runs": int(v)} for k, v in enumerate(c) if v]
                near = np.unique(x)[np.abs(np.unique(x) - x.mean()).argmin()]; i = int(np.nonzero(x == near)[0][0]); show[L] = (i, *replay(h, w, L, r, gen(NO, h, w, L), i)); assert show[L][2].sum() == near
                v = [stat(left_over(at_random(h, w, r, gen(NO * 100 + q, h, w, L), L)), 48) for q in range(1, 6)]
                out["remake_4x12"][str(L)] = {"left_pct": [q["left_pct"]["mean"] for q in v], "full_pct": [q["full_pct"]["mean"] for q in v], **{f"{a}_{b}": f([q[a]["mean"] for q in v]) for a in ("left_pct", "full_pct") for b, f in (("min", min), ("max", max))}}
    for L in LENS:
        o = out["order_4x12"][str(L)] = {}
        for k, z in (("half", (L, 1)), ("flat30", (L, 1, 3)), ("flat70", (L, 1, 7))):
            x = in_turn(4, 12, L, 20000, gen(NO, 4, 12, *z), {"half": .5, "flat30": .3, "flat70": .7}[k]); o[k] = stat(x, 48)
        out["cell_first_4x12"][str(L)] = stat(cell_first(4, 12, L, 20000, gen(NO, 4, 12, L, 3)), 48)
        for k, s in ((("order_" + k), v) for k, v in (*o.items(), ("cell", out["cell_first_4x12"][str(L)]))):
            res.append({"frame": "4x12", "length": L, "way": k.replace("order_cell", "cell_first"), "runs": 20000, "left_pct": s["left_pct"]["mean"], "left_low95": s["left_pct"]["low95"], "left_high95": s["left_pct"]["high95"], "full_pct": s["full_pct"]["mean"], "full_low95": s["full_pct"]["low95"], "full_high95": s["full_pct"]["high95"]})
    out["shown_run"] = {str(L): {"run": show[L][0] + 1, "left_cells": int(show[L][2].sum())} for L in LENS}
    write_csv(RES / "left_cells.csv", res); write_csv(DATA / "left_dist_4x12.csv", dist); dump(out, "a3907_main.json")

    # 図1：絵
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 8.2))
    for q, L in zip(ax, LENS):
        i, got, E = show[L]
        for y, x, flat in got:
            a, b = (L, 1) if flat else (1, L); q.add_patch(plt.Rectangle((x + .04, y + .04), a - .08, b - .08, fc=LIGHT if flat else "white", ec=INK, lw=1))
        for y, x in zip(*np.nonzero(E)):
            q.add_patch(plt.Rectangle((x + .04, y + .04), .92, .92, fc="white", ec=INK, lw=1, hatch="////"))
        q.set_xlim(-.05, 12.05); q.set_ylim(4.05, -.05); q.set_aspect("equal"); q.axis("off"); q.set_title(f"長さ{L}マスの板：残り{int(E.sum())}マス（平均{out['random']['4x12'][str(L)]['left_cells_mean']:.2f}マス）", fontsize=12)
    fig.suptitle("4×12の枠に、置けなくなるまででたらめに置いた例", y=.96)
    save(fig, "a3907_examples.png", SRC + "斜線＝残ったマス。残りの数が平均にいちばん近い回のうち、初めに出た回", y=.09)
    # 図2：敷き方の数
    fig, ax = plt.subplots(figsize=(13, 4.8)); fr = ["3x12", "4x12", "6x12", "8x12", "12x12"]
    for g, n in enumerate(fr):
        z = [out["ways"][n][f"long{L}"] for L in LENS]; ax.bar(g + (np.arange(3) - 1) * .27, z, .24, color=BLUE)
        for j, v0 in enumerate(z):
            ax.text(g + (j - 1) * .27, v0 * 1.4, f"長さ{LENS[j]}\n" + (f"{v0:,}" if v0 < 10 ** 6 else f"約{v0 / (10 ** 16 if v0 >= 10 ** 16 else 10 ** 8):.3g}{'京' if v0 >= 10 ** 16 else '億'}"), ha="center", va="bottom", fontsize=8.5)
    ax.set_yscale("log"); ax.set_ylim(.5, 1e19); ax.set_xticks(range(5)); ax.set_xticklabels([n.replace("x", "×") for n in fr]); ax.set_ylabel("敷き方の数（通り。目盛り1つで100倍）"); ax.set_yticks([10.0 ** k for k in range(0, 19, 2)]); ax.minorticks_off(); ax.set_title("板を長くすると敷き方は減る。減り方は枠しだい")
    save(fig, "a3907_ways.png", SRC + "全部の敷き方を数え上げた値")
    # 図3：残るマスと全部埋まる回
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for q, key, yl, top in ((ax[0], "left_pct", "残るマス（枠のマスのうち、%）", 23), (ax[1], "full_pct", "全部埋まった回（%）", 9)):
        z = [out["random"]["4x12"][str(L)][key] for L in LENS]; m = [k["mean"] for k in z]
        q.bar(range(3), m, .55, color=GREEN, yerr=[[a["mean"] - a["low95"] for a in z], [a["high95"] - a["mean"] for a in z]], ecolor=INK, capsize=4)
        for i, a in enumerate(z):
            q.text(i, a["high95"] + top * .015, f"{a['mean']:.2f}%" if key == "left_pct" else f"{a['mean']:.3f}%", ha="center", va="bottom", fontsize=10)
        q.set_xticks(range(3)); q.set_xticklabels([f"長さ{L}マス" for L in LENS]); q.set_ylabel(yl); q.set_ylim(0, top)
    fig.suptitle("でたらめに置いた4×12の枠：残りは長い板ほど多いのに、全部埋まる回は4マスの板が最多")
    save(fig, "a3907_left_and_full.png", SRC + "長さごとに20,000回。線は平均±1.96×標準誤差")


if __name__ == "__main__":
    main()
