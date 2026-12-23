"""3170 色を3色に減らすと、隣り合う組のうち、同じ色になってしまう組は何%まで減らせるのか？（塗り分けの色の数）

区画を1つずつ塗りかえていく手順でどこまで減るかと、正しく求めた最少とを並べて数える。
手順の始めの塗りと、同じ少なさのときの選び方に、場面の乱数（種 3170）を使う。
"""
import csv, itertools, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3170
EXACT = 1000                               # 正しい最少と並べる図の枚数（初めから）
SRC = "出典：作成者が置いた架空の場（乱数の種 3165）。"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
KINDS = (("空き地2割", dict(kind="blank")), ("形のそろった区画", dict(kind="even")), ("短い境は隣としない", dict(shortest=0.02)))
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}


def check_field():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def neighbor_mean(F): return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))
def show(x, nd=2): return f"{round_half_up(x, nd):.{nd}f}"
def dist(u): return {str(int(a)): float(100 * (np.asarray(u) == a).mean()) for a in np.unique(u)}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def draw_map(ax, F, i, c, title, bold=(), ring=()):
    """図 i を色番号 c で塗った絵。0は塗れずに残った区画（白にハッチ）。bold の組の境は太い線、ring の区画は番号を四角で囲む"""
    P, n = F["P"][i], F["n"]; t = (np.arange(500) + .5) / 500
    who = ((t[:, None, None] - P[None, None, :, 1]) ** 2 + (t[None, :, None] - P[None, None, :, 0]) ** 2).argmin(2); c = np.asarray(c)
    rgb = np.array([matplotlib.colors.to_rgb(PALE.get(int(k), "#ffffff")) for k in c]); ax.imshow(rgb[who], extent=(0, 1, 0, 1), origin="lower", interpolation="nearest")
    for v in np.nonzero(c == 0)[0]: ax.contourf(t, t, (who == v).astype(float), levels=[.5, 1.5], colors="none", hatches=["////"])
    for e, s in zip(F["E"][i].tolist(), F["S"][i]):
        thick = tuple(e) in bold; ax.plot(s[[0, 2]], s[[1, 3]], color=INK, lw=3.4 if thick else .9, ls="-" if thick else ":", solid_capstyle="butt")
    s = (np.arange(140) + .5) / 140; X = np.stack(np.meshgrid(s, s), 2).reshape(-1, 2); D = ((X[:, None] - P[None]) ** 2).sum(2); w = D.argmin(1)      # 番号は、区画の境からいちばん遠い所に書く
    L = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2)); L[np.arange(n), np.arange(n)] = np.inf; G = (D - D[np.arange(len(X)), w][:, None]) / (2 * L[w]); G[np.arange(len(X)), w] = np.inf
    room = np.minimum(G.min(1), np.minimum(X, 1 - X).min(1)); P = np.array([X[np.where(w == v, room, -1).argmax()] for v in range(n)])
    for v in range(n):
        if c[v] or v in ring: ax.text(P[v, 0], P[v, 1], str(int(c[v])) if c[v] else "×", ha="center", va="center", fontsize=9, color=INK, bbox=dict(boxstyle="square,pad=.18", fc="white", ec=INK, lw=1.3) if v in ring else None)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([]); ax.spines[["top", "right"]].set_visible(True); ax.set_title(title, fontsize=11.5)


def few_same(F, k=3, starts=5, rounds=30, marks=()):
    """この手順：でたらめな塗りから始め、区画を番号の順に、隣に同じ色がいちばん少ない色へ塗りかえる（同じ少なさならでたらめ）。
    返すもの：周ごとの、同じ色の隣り合う組の数［図×始め］、終わりの色［図×始め×区画］（0から）、1通り目の始めの色"""
    M, n = len(F["nb"]), F["n"]; g = np.random.default_rng([NO, 0]); top = max(len(x) for nb in F["nb"] for x in nb)
    N = np.full((M, n, top), n)
    for i, nb in enumerate(F["nb"]):
        for j, x in enumerate(nb): N[i, j, :len(x)] = x
    c = np.concatenate([g.integers(0, k, (M, starts, n)), np.full((M, starts, 1), -1)], 2).astype(np.int8); first = c[:, 0, :n].copy(); flat = c.reshape(-1)
    # at[j]：区画 j の隣の色が、flat の何番目にあるか［図×始め×隣］
    at = [((np.arange(M * starts) * (n + 1)).reshape(M, starts, 1) + N[:, j, :len_][:, None, :]) for j, len_ in ((j, max(len(nb[j]) for nb in F["nb"])) for j in range(n))]
    def same(): return sum((flat[at[j]] == c[:, :, j, None]).sum(2) for j in range(n)) // 2
    out = {0: same()}
    for t in range(1, rounds + 1):
        for j in range(n):
            q = flat[at[j]]; v = g.random((M, starts, k)); v *= .5
            for x in range(k): v[:, :, x] += np.count_nonzero(q == x, axis=2)
            c[:, :, j] = v.argmin(2)
        if t in marks or t == rounds: out[t] = same()
    return out, c[:, :, :n], first


def least_same(nb, k=3, want=False):
    """同じ色の組のいちばん少ない数（正しく求める）。区画を1つずつ消し、残る隣の色の組み合わせごとに最小の組の数を持って進む。
    消す順は、消したときに新しくつながる隣の組がいちばん少ない区画から（同じなら番号の小さい方）。want=True なら、その塗り方も返す"""
    n = len(nb); near = [set(x) for x in nb]; left = set(range(n)); T = []; back = []
    for i, x in enumerate(nb):
        for j in x:
            if i < j: T.append(((i, j), np.eye(k, dtype=np.uint8)))
    cost = lambda v: (sum(b not in near[a] for a, b in itertools.combinations(near[v], 2)), v)
    score = {v: cost(v) for v in left}; total = 0
    while left:
        v = min(left, key=score.__getitem__); left.remove(v); f = tuple(sorted(near[v])) + (v,)
        S = np.zeros((k,) * len(f), np.uint8); rest = []
        for vs, t in T:
            if v not in vs: rest.append((vs, t)); continue
            p = [f.index(x) for x in vs]; q = sorted(range(len(p)), key=p.__getitem__); sh = [1] * len(f)
            for x in p: sh[x] = k
            S += t.transpose(q).reshape(sh)
        if want: back.append((v, f[:-1], S.argmin(-1)))
        S = S.min(-1); T = rest
        if f[:-1]: T.append((f[:-1], S))
        else: total += int(S)
        again = set(near[v])
        for a in near[v]: near[a] |= near[v]; near[a] -= {a, v}
        for a in near[v]: again |= near[a]
        for a in again & left: score[a] = cost(a)
    if not want: return total
    c = [0] * n
    for v, f, A in reversed(back): c[v] = int(A[tuple(c[x] for x in f)])
    return total, [x + 1 for x in c]


def once(nb, order, k=3):
    """順に1回だけ、隣に同じ色のいちばん少ない色（同じなら番号の小さい色）で塗る"""
    c = [-1] * len(nb)
    for i in order:
        q = [c[j] for j in nb[i]]; c[i] = min(range(k), key=lambda x: (q.count(x), x))
    return c


def pct(a, m): return [100 * x for x in ratio_band(a, m)]
def pairs(F, k=None): return np.array([len(e) for e in F["E"][:k]])
def clash(F, i, c): return {tuple(e) for e in F["E"][i].tolist() if c[e[0]] == c[e[1]]}


def both(F, exact=EXACT):
    """手順の値と、正しい最少（初めの exact 枚）。exact=0 なら手順だけ"""
    m = pairs(F); b = few_same(F)[0][30].min(1); v = {"neighbors": neighbor_mean(F), "steps_pct": pct(b, m)}
    if exact:
        z = np.array([least_same(nb) for nb in F["nb"][:exact]]); q = b[:len(z)]
        v.update(least_pct=pct(z, m[:len(z)]), least_maps=len(z), steps_pct_same_maps=pct(q, m[:len(z)]), reached_pct=float(100 * (q == z).mean()), below=int((q < z).sum()), zero_least_pct=float(100 * (z == 0).mean()))
    return v


def main():
    t0 = time.time(); out = {"field_check": check_field()}; F = make_field(); m = pairs(F); R, c, first = few_same(F, marks=(1, 3, 10)); b = R[30].min(1)
    z = np.array([least_same(nb) for nb in F["nb"]]); h = EXACT; o1 = [once(nb, order_random(nb, r)) for nb, r in zip(F["nb"], F["rank"])]; g = np.array([len(clash(F, i, q)) for i, q in enumerate(o1)])
    out["main"] = {"neighbors": neighbor_mean(F), "pairs_per_map": mean_band(m), "least_pct": pct(z[:h], m[:h]), "least_per_map": mean_band(z[:h]), "steps_pct": pct(b, m), "steps_per_map": mean_band(b),
                   "steps_pct_same_maps": pct(b[:h], m[:h]), "steps_minus_least_points": [100 * x for x in gap_band(b[:h], m[:h], z[:h], m[:h])], "reached_pct": float(100 * (b[:h] == z[:h]).mean()), "over_by": dist(b[:h] - z[:h]), "below_least": int((b < z).sum()),
                   "zero_least_maps": int((z[:h] == 0).sum()), "least_pairs": dist(z[:h]), "all_maps_least_pct": pct(z, m), "all_maps_reached_pct": float(100 * (b == z).mean()), "all_maps_zero_least": int((z == 0).sum()),
                   "random_paint_pct": pct(R[0].mean(1), m), "once_pct": pct(g, m)}
    out["rounds"] = {str(t): {"one_start_pct": pct(R[t][:, 0], m), "best_of_5_pct": pct(R[t].min(1), m)} for t in (0, 1, 3, 10, 30)}
    out["colors"] = {}
    for k in (2, 4):
        q = few_same(F, k)[0][30].min(1); out["colors"][str(k)] = {"steps_pct": pct(q, m), "zero_maps_pct": float(100 * (q == 0).mean())}
    q = np.array([least_same(nb, 2) for nb in F["nb"][:h]]); out["colors"]["2"]["least_pct"] = pct(q, m[:h])
    out["by_field"] = {"主な場（50区画）": {"neighbors": neighbor_mean(F), "steps_pct": out["main"]["steps_pct"], "least_pct": out["main"]["least_pct"], "least_maps": h}, "20区画": both(make_field(20)), "100区画": both(make_field(100, 1000), 200),
                       "200区画": both(make_field(200), 0), **{k: both(make_field(**kw)) for k, kw in KINDS}}
    out["remake"] = {str(s): both(make_field(seed=s)) for s in REMAKE}
    # 見本：手順が正しい最少に届かない初めの1枚
    i = int(np.nonzero(b > z)[0][0]); n0, best = least_same(F["nb"][i], want=True); mine = c[i, R[30][i].argmin()] + 1; start = first[i] + 1
    small = [e for e in (tuple(sorted(x)) for x in itertools.combinations(range(8), 2))]; g8 = np.random.default_rng(1); ok = 0        # 8区画の小さなつながりで、全部の塗りを試した答えと照らす
    for _ in range(60):
        nb = neighbors([e for e in small if g8.random() < .55], 8); E = np.array([(x, y) for x in range(8) for y in nb[x] if x < y]); A = np.array(list(itertools.product(range(3), repeat=8)))
        ok += least_same(nb) == (A[:, E[:, 0]] == A[:, E[:, 1]]).sum(1).min()
    out["check"] = {"small_all_paintings_equal_of_60": int(ok), "sample_map": i + 1, "sample_least": n0, "sample_recount": len(clash(F, i, best)), "sample_steps": len(clash(F, i, mine)), "sample_start": len(clash(F, i, start)), "sample_pairs": int(m[i])}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["setting", "neighbors", "steps_pct", "steps_lo", "steps_hi", "least_pct", "least_lo", "least_hi", "least_maps"], [[k, x["neighbors"], *x["steps_pct"], *x.get("least_pct", ["", "", ""]), x.get("least_maps", "")] for k, x in list(out["by_field"].items()) + [("作り直し " + k, x) for k, x in out["remake"].items()]])
    write_csv(DATA / "maps_same_color_pairs.csv", ["map", "pairs", "random_paint_mean_of_5", "once", "steps", "least"], [[j + 1, int(m[j]), float(R[0][j].mean()), int(g[j]), int(b[j]), int(z[j])] for j in range(len(m))])

    # ---- 図1：見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5)); k = out["check"]
    for ax, q, nm in zip(axes, (start, mine, best), ("始めのでたらめな塗り", "30周の手順", "正しい最少")): draw_map(ax, F, i, q, f"{nm}：同じ色の隣は{len(clash(F, i, q))}組", bold=clash(F, i, q))
    fig.tight_layout(); save(fig, f"a{NO}_sample_map.png", SRC + f"{i + 1}枚目の図（50区画・隣り合う組{k['sample_pairs']}）を3色で塗ったもの。太い線は、同じ色どうしの境", y=-.01)

    # ---- 図2：塗り方ごと ----
    M = out["main"]; rows = [("でたらめな塗り\n（式どおり約3分の1）", M["random_paint_pct"], ORANGE), ("でたらめな順に\n1回塗るだけ", M["once_pct"], ORANGE), ("30周の手順\n（5通りの始め）", M["steps_pct"], PURPLE), ("正しい最少", M["least_pct"], GRAY)]
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    for j, (nm, v, col) in enumerate(rows): ax.bar(j, v[0], .6, color=col); ax.plot([j, j], v[1:], color=INK, lw=1.4); ax.text(j, v[2] + .6, show(v[0]) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels([x[0] for x in rows]); ax.set_ylim(0, 39); ax.set_ylabel("同じ色になった隣り合う組（%）"); ax.set_title("塗りかえの手順で止まった所は、正しい最少より多い")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=x) for x in (ORANGE, PURPLE, GRAY)], ["塗り直しのない塗り方", "塗りかえの手順", "正しい最少"], frameon=False); save(fig, f"a{NO}_by_method.png", SRC + "50区画の図4,000枚（正しい最少は初めの1,000枚）。細い縦線は95%の幅", y=-.05)

    # ---- 図3：置き方ごと ----
    rows = list(out["by_field"].items()); fig, ax = plt.subplots(figsize=(9.4, 5.6))
    for j, (nm, x) in enumerate(rows):
        for d, key, col, lab in ((-.2, "steps_pct", PURPLE, "塗りかえの手順"), (.2, "least_pct", GRAY, "正しい最少")):
            if key not in x: ax.text(.1, j + d, "数えていない", va="center", fontsize=9.5); continue
            v = x[key]; ax.barh(j + d, v[0], .38, color=col, label=lab if j == 0 else None); ax.plot(v[1:], [j + d] * 2, color=INK, lw=1.3); ax.text(v[2] + .1, j + d, show(v[0]), va="center", fontsize=9.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{k}\n隣は平均{show(x['neighbors'])}" for k, x in rows], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 10); ax.set_xlabel("3色で塗って、同じ色になった隣り合う組（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("何%まで減るかは、図の作り方で変わる"); save(fig, f"a{NO}_by_field.png", SRC + "正しい最少は1,000枚（100区画は200枚）。細い横線は95%の幅", y=-.02)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
