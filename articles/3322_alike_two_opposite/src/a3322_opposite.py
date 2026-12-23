"""3322 似た重さの2枚を向かい合わせに付けると、24枚のかたよりは、でたらめに付けたときの何分の1になるのか？（羽根の並べ順）

重い方の側の決め方、向かい合わせにしない置き方、枚数と重さの形を変え、残りがどの2枚組の差から出るかも数える。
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


def pairs_next(A, seed=FIELD_SEED):
    """似た2枚を、向かい合わせでなく隣どうしに付ける"""
    S, n = A.shape; h = n // 2; D = np.sort(A, 1).reshape(S, h, 2); q = np.arange(S)[:, None]; P = np.empty_like(A)
    where = np.argsort(np.random.default_rng([seed, 1]).random((S, MOST))[:, :h], 1)
    P[q, 2 * where] = D[:, :, 0]; P[q, 2 * where + 1] = D[:, :, 1]
    return P


def wheel(ax, p, color, title, turned=None, full=8.0):
    """1組の羽根を円の上に描く。丸の大きさと数字が重さ、矢印が残るかたより（外の円の半径が full）。turned の場所はハッチ"""
    n = len(p); e = seats(n); R = complex((p * e).sum()); t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=GRAY, lw=.8, zorder=1)
    for i, w in enumerate(p):
        r = .078 + .017 * (w - MEAN); x, y = e[i].real, e[i].imag
        ax.add_patch(plt.Circle((x, y), r, fc="white" if turned is not None and turned[i] else color, ec=color, lw=1.2,
                                hatch="//////" if turned is not None and turned[i] else None, zorder=2))
        ax.text(1.24 * x, 1.24 * y, two(w - MEAN, 1).replace("-0.0", "0.0").replace("-", "−"), ha="center", va="center", fontsize=8)
    ax.annotate("", (R.real / full, R.imag / full), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=11), zorder=3)
    ax.plot(0, 0, "o", color=INK, ms=3); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{title}\nかたより {two(abs(R))}", fontsize=11)


def main():
    out = {"field_check": checked()}
    W = make_blades(); A = W[:, :BLADES]; P = alike_groups(A); a, b = offset(A), offset(P)
    out["main"] = {"mixed": mean_band(a), "alike": mean_band(b), "one_over": ratio_band(a, b), "alike_larger_pct": pct(b > a), "mixed_ends": ends(a), "alike_ends": ends(b)}
    # ---- 付け方を変える ----
    ways = []
    for nm, v in (("向かい合わせ・重い方の側はでたらめ", b), ("向かい合わせ・場所1つごとに逆の側", offset(pairs_side(A, side="turn"))),
                  ("向かい合わせ・いつも同じ半分", offset(pairs_side(A, side="same"))), ("隣どうし", offset(pairs_next(A))), ("でたらめ（組にしない）", a)):
        m, r, s = mean_band(v), ratio_band(a, v), ratio_band(v, a)
        ways.append({"way": nm, "mean": m[0], "low": m[1], "high": m[2], "one_over": r[0], "one_over_low": r[1], "one_over_high": r[2], "times": s[0], "times_low": s[1], "times_high": s[2]})
    out["ways"] = ways
    # ---- 残りはどの2枚組の差から出るか ----
    D = np.sort(A, 1).reshape(SETS, 12, 2); d = D[:, :, 1] - D[:, :, 0]; sq = (d ** 2).mean(0)
    pairs = [{"pair_from_light": k + 1, "gap_mean": float(d[:, k].mean()), "share_of_squares_pct": float(100 * sq[k] / sq.sum())} for k in range(12)]
    out["pairs"] = pairs
    out["end_two_pairs_share_pct"] = float(100 * (sq[0] + sq[11]) / sq.sum())
    out["root_mean_square"] = {"counted": math.sqrt((b ** 2).mean()), "from_gaps": math.sqrt(sq.sum())}
    # ---- 枚数・重さの形 ----
    cond = []
    for nm, B in [(f"{n}枚", W[:, :n]) for n in (6, 12, 24, 48)] + [("24枚・均しい形", make_blades(shape="flat")[:, :24]), ("24枚・重い側に長い形", make_blades(shape="tail")[:, :24])]:
        u, v = offset(B), offset(alike_groups(B)); m, r = mean_band(v), ratio_band(u, v)
        cond.append({"case": nm, "mixed": float(u.mean()), "alike": m[0], "low": m[1], "high": m[2], "one_over": r[0], "one_over_low": r[1], "one_over_high": r[2]})
    out["cases"] = cond
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        V = make_blades(s)[:, :24]; u = offset(V); f = lambda Q: float(offset(Q).mean())
        al, tu, sa, ne = f(alike_groups(V, 2, s)), f(pairs_side(V, s, "turn")), f(pairs_side(V, s, "same")), f(pairs_next(V, s)); mu = float(u.mean())
        remake.append({"seed": s, "mixed": mu, "alike": al, "one_over": mu / al, "turn_one_over": mu / tu, "same_one_over": mu / sa, "next_times": ne / mu})
    out["remake"] = remake
    json.dump(out, open(RES / "a3322_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "ways.csv", ways); write_csv(RES / "cases.csv", cond); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "pair_gaps.csv", pairs)
    write_csv(DATA / "first_set.csv", [{"spot": i + 1, "mixed": float(A[0, i]), "alike": float(P[0, i])} for i in range(24)])

    # ---- 図1：1組目を円の上に並べる ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9)); wheel(axes[0], A[0], ORANGE, "でたらめに付ける"); wheel(axes[1], P[0], BLUE, "似た2枚を向かい合わせ")
    fig.suptitle("同じ24枚でも、付け方で残るかたよりが変わる（1組目）", y=1.05, fontsize=13); fig.tight_layout()
    save(fig, "a3322_first_set.png", SRC + "。数字は重さ−100、丸の大きさも重さ。矢印が残るかたよりで、外の円の半径が8", y=0.0)

    # ---- 図2：付け方ごとのかたより ----
    fig, ax = plt.subplots(figsize=(8.4, 4)); q = ways[::-1]
    look = {"向かい合わせ・重い方の側はでたらめ": dict(color=BLUE), "向かい合わせ・場所1つごとに逆の側": dict(fc="white", ec=BLUE, hatch="////"),
            "向かい合わせ・いつも同じ半分": dict(fc="white", ec=BLUE, lw=1.6), "隣どうし": dict(fc="white", ec=BLUE, hatch="...."), "でたらめ（組にしない）": dict(color=ORANGE)}
    for i, r in enumerate(q):
        ax.barh(i, r["mean"], height=.6, **look[r["way"]]); ax.errorbar(r["mean"], i, xerr=err((r["mean"], r["low"], r["high"])), fmt="none", ecolor=INK, lw=1, capsize=2)
        t = "" if r["way"].startswith("でたらめ") else f"（{two(r['one_over'])}分の1）" if r["one_over"] > 1 else f"（{two(r['times'])}倍）"
        ax.text(r["high"] + .1, i, two(r["mean"]) + t, va="center", fontsize=9.5)
    ax.axvline(out["main"]["mixed"][0], color=INK, lw=1, ls=":", zorder=0); ax.set_yticks(range(5)); ax.set_yticklabels([("似た2枚を" if not r["way"].startswith("でたらめ") else "") + r["way"].replace("・", "\n") for r in q], fontsize=9)
    ax.set_xlim(0, 7.9); ax.set_xlabel("24枚のかたよりの平均（1枚の散らばりが1）"); ax.set_title("似た2枚でも、隣どうしに付けるとでたらめより大きい")
    save(fig, "a3322_ways.png", SRC + "。かっこの中はでたらめと比べた値、点線はでたらめの平均", y=-.04)

    # ---- 図3：2枚組ごとの重さの差 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4)); x = np.arange(1, 13)
    for ax, k, yl, tt, top in ((axes[0], "gap_mean", "2枚の重さの差の平均", "2枚組の中の重さの差", .53), (axes[1], "share_of_squares_pct", "差の2乗の合計に占める割合（%）", "差の2乗で見た分け前", 40)):
        v = [r[k] for r in pairs]; ax.bar(x, v, .68, fc="white", ec=INK, lw=1.1); ax.set_ylim(0, top); ax.set_xticks(x); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
        for i in (0, 11): ax.text(i + 1, v[i] + top * .015, two(v[i], 2 if k == "gap_mean" else 1) + ("" if k == "gap_mean" else "%"), ha="center", fontsize=9.5)
        ax.set_xlabel("2枚組の番号（軽い方から）")
    fig.suptitle("差が大きいのは、いちばん軽い2枚組といちばん重い2枚組", y=.97); fig.tight_layout()
    save(fig, "a3322_pair_gaps.png", SRC + "。24枚を重さの順に2枚ずつ12の2枚組にした", y=-.01)


if __name__ == "__main__":
    main()
