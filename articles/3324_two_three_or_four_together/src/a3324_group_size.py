"""3324 向かい合わせの2枚組と、3枚組・4枚組で等しい間隔に付けるのとで、24枚のかたよりは何倍違うのか？（羽根の並べ順）

どの付け方も重さの順に組にし、組の中は等しい間隔に付ける。組の大きさのほかに、組の中の順（重い方の側）の決め方を変えて、向きが変わる所を数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（乱数の種 3321）"
REMAKE = tuple(332101 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(v):
    """割合（%）と幅"""
    return mean_band(100.0 * v)


def ends(v):
    """組ごとの値の10%点・真ん中・90%点"""
    return [float(x) for x in np.quantile(v, (.1, .5, .9))]


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def pairs_side(A, seed=FIELD_SEED, side="same"):
    """似た2枚を向かい合わせ。side：same＝重い方をいつも同じ半分に、turn＝付ける場所1つごとに逆の側に"""
    S, n = A.shape; h = n // 2; D = np.sort(A, 1).reshape(S, h, 2); q = np.arange(S)[:, None]; P = np.empty_like(A)
    where = np.argsort(np.random.default_rng([seed, 1]).random((S, MOST))[:, :h], 1)
    up = where + h * ((where % 2) if side == "turn" else 0)
    P[q, up] = D[:, :, 1]; P[q, (up + h) % n] = D[:, :, 0]
    return P


def quads_near(A, seed=FIELD_SEED):
    """4枚組。組の中で軽い2枚どうし・重い2枚どうしを向かい合わせに置く。どちら側に置くかはでたらめ"""
    S, n = A.shape; h = n // 4; D = np.sort(A, 1).reshape(S, h, 4); q = np.arange(S)[:, None]; P = np.empty_like(A)
    where = np.argsort(np.random.default_rng([seed, 1]).random((S, MOST))[:, :h], 1); f = np.random.default_rng([seed, 2]).random((S, MOST))
    light, heavy = (f[:, :h] < .5) * 2, (f[:, h:2 * h] < .5) * 2
    for k, turn in ((0, light), (1, light + 2), (2, heavy + 1), (3, heavy + 3)):
        P[q, where + h * (turn % 4)] = D[:, :, k]
    return P


def groups_fixed(A, size, turn=False, seed=FIELD_SEED):
    """size 枚組を、でたらめな場所に、中の順はいつも同じ（軽い→重い）で付ける。turn なら組1つごとに1か所ずつ回す"""
    S, n = A.shape; h = n // size; D = np.sort(A, 1).reshape(S, h, size); q = np.arange(S)[:, None]; P = np.empty_like(A)
    where = np.argsort(np.random.default_rng([seed, 1]).random((S, MOST))[:, :h], 1)
    for k in range(size):
        P[q, where + h * ((k + (np.arange(h) if turn else 0)) % size)] = D[:, :, k]
    return P


def root_from_inside(A, size):
    """照らす式：組の場所と中の順がでたらめのとき、かたよりの2乗の平均＝組の中の散らばりの2乗（枚数−1で割る）×組の枚数を、全部の組で足したもの"""
    D = np.sort(A, 1).reshape(len(A), -1, size)
    return math.sqrt((D.var(2, ddof=1) * size).sum(1).mean())


def main():
    out = {"field_check": checked()}
    W = make_blades(); A = W[:, :BLADES]; v = {k: offset(alike_groups(A, k)) for k in (2, 3, 4, 6, 8, 12)}; v[24] = offset(A); base = v[2]
    out["main"] = {"pairs": mean_band(v[2]), "threes": mean_band(v[3]), "fours": mean_band(v[4]), "threes_times": ratio_band(v[3], base), "fours_times": ratio_band(v[4], base),
                   "threes_smaller_sets_pct": pct(v[3] < base), "fours_smaller_sets_pct": pct(v[4] < base), "ends": {str(k): ends(v[k]) for k in (2, 3, 4)}}
    # ---- 組の大きさ（24枚で1つの組＝でたらめ） ----
    sizes = []
    for k, x in v.items():
        m, r = mean_band(x), ratio_band(x, base)
        sizes.append({"size": k, "mean": m[0], "low": m[1], "high": m[2], "times": r[0], "times_low": r[1], "times_high": r[2], "root_mean_square": math.sqrt((x ** 2).mean()), "root_from_inside": root_from_inside(A, k)})
    out["sizes"] = sizes
    # ---- 組の中の順の決め方 ----
    same = offset(pairs_side(A)); ways = []
    for k, nm, x in ((2, "側はでたらめ", v[2]), (2, "場所1つごとに逆の側", offset(pairs_side(A, side="turn"))), (2, "重い方をいつも同じ半分", same), (3, "中の順はでたらめ", v[3]), (3, "中の順は同じ・1か所ずつ回す", offset(groups_fixed(A, 3, True))),
                     (3, "中の順はいつも同じ", offset(groups_fixed(A, 3))), (4, "中の順はでたらめ", v[4]), (4, "近い2枚を向かい合わせ", offset(quads_near(A))), (4, "中の順は同じ・1か所ずつ回す", offset(groups_fixed(A, 4, True))),
                     (4, "中の順はいつも同じ", offset(groups_fixed(A, 4)))):
        m, r, s = mean_band(x), ratio_band(x, base), ratio_band(x, same)
        ways.append({"size": k, "way": nm, "mean": m[0], "low": m[1], "high": m[2], "times": r[0], "times_low": r[1], "times_high": r[2], "over_same_half": s[0], "over_same_half_low": s[1], "over_same_half_high": s[2]})
    out["ways"] = ways
    # ---- 枚数・重さの形 ----
    cond = []
    for nm, B in (("12枚", W[:, :12]), ("24枚", A), ("48枚", W), ("24枚・均しい形", make_blades(shape="flat")[:, :24]), ("24枚・重い側に長い形", make_blades(shape="tail")[:, :24])):
        u = offset(alike_groups(B)); r, t = ratio_band(offset(alike_groups(B, 3)), u), ratio_band(offset(alike_groups(B, 4)), u)
        cond.append({"case": nm, "threes_times": r[0], "threes_low": r[1], "threes_high": r[2], "fours_times": t[0], "fours_low": t[1], "fours_high": t[2]})
    out["cases"] = cond
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        V = make_blades(s)[:, :24]; x = {k: float(offset(alike_groups(V, k, s)).mean()) for k in (2, 3, 4)}; z = float(offset(pairs_side(V, s)).mean())
        remake.append({"seed": s, "pairs": x[2], "threes": x[3], "fours": x[4], "threes_times": x[3] / x[2], "fours_times": x[4] / x[2], "pairs_same_half": z,
                       "threes_over_same_half": x[3] / z, "fours_over_same_half": x[4] / z, "fours_near_times": float(offset(quads_near(V, s)).mean()) / x[2]})
    out["remake"] = remake
    json.dump(out, open(RES / "a3324_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "sizes.csv", sizes); write_csv(RES / "ways.csv", ways); write_csv(RES / "cases.csv", cond); write_csv(RES / "remake.csv", remake)
    edge = np.arange(0, 6.01, .1); h = {k: np.histogram(v[k], edge)[0] / SETS * 100 for k in (2, 3, 4)}
    write_csv(DATA / "set_by_set.csv", [{"from": float(edge[i]), "to": float(edge[i + 1])} | {f"pct_{k}": float(h[k][i]) for k in h} for i in range(len(edge) - 1)])

    # ---- 図1：組の大きさ ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, r in enumerate(sizes):
        ax.bar(i, r["mean"], .62, color=BLUE if r["size"] == 2 else ORANGE if r["size"] == 24 else GREEN); ax.errorbar(i, r["mean"], yerr=err((r["mean"], r["low"], r["high"])), fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.text(i, r["high"] + .07, two(r["mean"]) + (f"\n（{two(r['times'])}倍）" if i else ""), ha="center", fontsize=9.5)
    ax.set_xticks(range(len(sizes))); ax.set_xticklabels([f"{r['size']}枚組" if r["size"] < 24 else "でたらめ" for r in sizes]); ax.set_ylim(0, 5.3); ax.set_ylabel("24枚のかたよりの平均（1枚の散らばりが1）")
    ax.set_title("中の順をでたらめに決めると、組を大きくするほどかたよりは増える"); save(fig, "a3324_by_size.png", SRC + "。かっこの中は2枚組の何倍か、細い線は95%の幅", y=-.01)

    # ---- 図2：組の中の順の決め方 ----
    fig, ax = plt.subplots(figsize=(8.8, 5)); y = 0; ticks = []
    for i, r in enumerate(ways):
        y -= 1 + (.6 if i and ways[i - 1]["size"] != r["size"] else 0); c = BLUE if r["size"] == 2 else GREEN
        look = dict(color=c) if "でたらめ" in r["way"] else dict(fc="white", ec=c, hatch="....") if "近い" in r["way"] else dict(fc="white", ec=c, hatch="////") if "逆" in r["way"] or "回す" in r["way"] else dict(fc="white", ec=c, lw=1.6)
        ax.barh(y, r["mean"], height=.68, **look); ax.errorbar(r["mean"], y, xerr=err((r["mean"], r["low"], r["high"])), fmt="none", ecolor=INK, lw=1, capsize=2)
        ax.text(r["high"] + .04, y, two(r["mean"]), va="center", fontsize=9.5); ticks.append((y, f"{r['size']}枚組・{r['way']}"))
    ax.axvline(base.mean(), color=INK, lw=1, ls=":"); ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=9.5); ax.set_xlim(0, 3.1); ax.set_xlabel("24枚のかたよりの平均（1枚の散らばりが1）")
    ax.set_title("2枚組でも、重い方を同じ半分に寄せると3枚組・4枚組より大きい"); save(fig, "a3324_inside_order.png", SRC + "。点線は2枚組・側はでたらめの平均、細い線は95%の幅", y=-.01)

    # ---- 図3：1組ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, c, ls in ((2, BLUE, "-"), (3, GREEN, "-"), (4, GREEN, "--")):
        ax.plot(edge[:-1] + .05, h[k], color=c, ls=ls, lw=2, label=f"{k}枚組（平均 {two(v[k].mean())}）")
    ax.set_xlim(0, 4); ax.set_ylim(0, None); ax.set_xlabel("24枚の組1つごとのかたより（0.1きざみ）"); ax.set_ylabel("24枚の組の割合（%）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("組ごとに見ると、2枚組・3枚組・4枚組のかたよりは大きく重なる"); save(fig, "a3324_set_by_set.png", SRC, y=-.01)


if __name__ == "__main__":
    main()
