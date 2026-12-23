"""3323 重い順に向かい合わせの位置へ振っていく付け方と、似た2枚を組にして組の場所はでたらめに決める付け方とで、24枚のかたよりはどちらが何割小さいのか？（羽根の並べ順）

どちらも同じ12の2枚組を使う。重い方をどちらの側に付けるか、2枚組をどの順の場所に付けるかを変えて、向きが変わる所を数える。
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


AXES = {"隣へ順に": tuple(range(12)), "1つ飛び": (0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11), "5つ飛び": tuple(5 * k % 12 for k in range(12)),
        "90度ずつ離して": (0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11)}      # 2枚組を重い方から付けていく場所（向かいの場所と組）


def heavy_first_any_side(A, seed=FIELD_SEED):
    """重い順に隣へ順に付けるが、重い方をどちらの側に置くかだけは、でたらめに決める"""
    S, n = A.shape; h = n // 2; P = heavy_first(A)
    turn = np.random.default_rng([seed, 2]).random((S, MOST))[:, :h] < .5
    return np.concatenate([np.where(turn, P[:, h:], P[:, :h]), np.where(turn, P[:, :h], P[:, h:])], 1)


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
    W = make_blades(); A = W[:, :BLADES]; Q, H, F = alike_groups(A), heavy_first(A), heavy_first(A, flip=True); b, a, c = offset(Q), offset(H), offset(F)
    less = lambda x, y: (lambda r: [100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])])(ratio_band(x, y))      # x は y より何%小さいか
    out["main"] = {"heavy_first": mean_band(a), "any_spot": mean_band(b), "any_spot_smaller_pct": less(b, a), "heavy_first_turned": mean_band(c), "turned_smaller_pct": less(c, b),
                   "heavy_first_larger_sets_pct": pct(a > b), "turned_larger_sets_pct": pct(c > b), "heavy_first_ends": ends(a), "any_spot_ends": ends(b), "turned_ends": ends(c)}
    # ---- 場所の順と、重い方の側 ----
    ways = []
    for nm, ax_ in AXES.items():
        for f in (False, True):
            v = offset(heavy_first(A, ax_, f)); m, r = mean_band(v), ratio_band(v, b)
            ways.append({"order": nm, "side": "2枚組1つごとに逆の側" if f else "いつも同じ半分", "mean": m[0], "low": m[1], "high": m[2], "times": r[0], "times_low": r[1], "times_high": r[2]})
    for nm, sd, v in (("でたらめな場所", "いつも同じ半分", offset(pairs_side(A))), ("隣へ順に", "でたらめ", offset(heavy_first_any_side(A))), ("でたらめな場所", "でたらめ", b)):
        m, r = mean_band(v), ratio_band(v, b)
        ways.append({"order": nm, "side": sd, "mean": m[0], "low": m[1], "high": m[2], "times": r[0], "times_low": r[1], "times_high": r[2]})
    out["ways"] = ways
    # ---- 枚数・重さの形 ----
    cond = []
    for nm, B in (("12枚", W[:, :12]), ("24枚", A), ("48枚", W), ("24枚・均しい形", make_blades(shape="flat")[:, :24]), ("24枚・重い側に長い形", make_blades(shape="tail")[:, :24])):
        u = offset(alike_groups(B)); r, t = ratio_band(offset(heavy_first(B)), u), ratio_band(offset(heavy_first(B, flip=True)), u)
        cond.append({"case": nm, "same_side_times": r[0], "same_low": r[1], "same_high": r[2], "turned_times": t[0], "turned_low": t[1], "turned_high": t[2]})
    out["cases"] = cond
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        V = make_blades(s)[:, :24]; u, x, y = offset(alike_groups(V, 2, s)).mean(), offset(heavy_first(V)).mean(), offset(heavy_first(V, flip=True)).mean()
        remake.append({"seed": s, "heavy_first": float(x), "any_spot": float(u), "heavy_first_turned": float(y), "any_spot_smaller_pct": float(100 * (1 - u / x)), "turned_smaller_pct": float(100 * (1 - y / u)),
                       "next_any_side_times": float(offset(heavy_first_any_side(V, s)).mean() / u), "skip1_turned_times": float(offset(heavy_first(V, AXES["1つ飛び"], True)).mean() / u), "quarter_turned_times": float(offset(heavy_first(V, AXES["90度ずつ離して"], True)).mean() / u)})
    out["remake"] = remake
    json.dump(out, open(RES / "a3323_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "ways.csv", ways); write_csv(RES / "cases.csv", cond); write_csv(RES / "remake.csv", remake)
    edge = np.arange(0, 4.81, .1); h = {k: np.histogram(v, edge)[0] / SETS * 100 for k, v in (("heavy_first", a), ("any_spot", b), ("turned", c))}
    write_csv(DATA / "set_by_set.csv", [{"from": float(edge[i]), "to": float(edge[i + 1])} | {f"pct_{k}": float(h[k][i]) for k in h} for i in range(len(edge) - 1)])
    write_csv(DATA / "first_set.csv", [{"spot": i + 1, "any_spot": float(Q[0, i]), "heavy_first": float(H[0, i]), "heavy_first_turned": float(F[0, i])} for i in range(24)])

    # ---- 図1：1組目の3つの付け方 ----
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.9))
    wheel(axes[0], Q[0], BLUE, "組の場所も側もでたらめ", full=4); wheel(axes[1], H[0], PURPLE, "重い順・重い方はいつも同じ半分", full=4)
    wheel(axes[2], F[0], PURPLE, "重い順・2枚組1つごとに逆の側", turned=np.ones(24, bool), full=4)
    fig.suptitle("3つとも同じ12の2枚組。違うのは場所と、重い方の側だけ（1組目）", y=1.05, fontsize=13); fig.tight_layout()
    save(fig, "a3323_first_set.png", SRC + "。数字は重さ−100、丸の大きさも重さ。矢印が残るかたよりで、外の円の半径が4", y=0.0)

    # ---- 図2：場所の順×重い方の側 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); w = .36; at = {(r["order"], r["side"]): r for r in ways}
    for j, (sd, look, lab) in enumerate((("いつも同じ半分", dict(color=PURPLE), "重い方はいつも同じ半分"), ("2枚組1つごとに逆の側", dict(fc="white", ec=PURPLE, hatch="////"), "2枚組1つごとに逆の側"))):
        for i, nm in enumerate(AXES):
            r = at[nm, sd]; x = i + (j - .5) * w; ax.bar(x, r["mean"], w, label=lab if i == 0 else None, **look)
            ax.errorbar(x, r["mean"], yerr=err((r["mean"], r["low"], r["high"])), fmt="none", ecolor=INK, lw=1, capsize=2)
            ax.text(x, r["high"] + .025, two(r["mean"]), ha="center", fontsize=9.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.8))
    m = out["main"]["any_spot"][0]; ax.bar(4, m, w, color=BLUE, label="組の場所も側もでたらめ"); ax.errorbar(4, m, yerr=err(out["main"]["any_spot"]), fmt="none", ecolor=INK, lw=1, capsize=2)
    ax.text(4, out["main"]["any_spot"][2] + .025, two(m), ha="center", fontsize=9.5); ax.axhline(m, color=INK, lw=1, ls=":", zorder=0)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"重い順\n{k}" for k in AXES] + ["似た2枚\nでたらめな場所"], fontsize=9.5); ax.set_ylim(0, 2.25); ax.set_ylabel("24枚のかたよりの平均（1枚の散らばりが1）")
    ax.set_title("重い方をどちらの側に付けるかで、大小の向きが変わる"); ax.legend(loc="upper left", fontsize=9, frameon=False, ncol=2)
    save(fig, "a3323_order_and_side.png", SRC + "。点線は似た2枚・でたらめな場所の平均、細い線は95%の幅", y=-.01)

    # ---- 図3：1組ごとの振れ ----
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, sharey=True)
    for ax, k, e, look, nm, mm in ((axes[0], "any_spot", ends(b), dict(color=BLUE, ec="white", lw=.4), "似た2枚・でたらめな場所", b.mean()), (axes[1], "heavy_first", ends(a), dict(color=PURPLE, ec="white", lw=.4), "重い順・いつも同じ半分", a.mean()),
                                   (axes[2], "turned", ends(c), dict(fc="white", ec=PURPLE, hatch="////", lw=.8), "重い順・2枚組1つごとに逆の側", c.mean())):
        ax.bar(edge[:-1], h[k], .1, align="edge", **look); ax.axvline(mm, color=INK, lw=1.4); ax.plot([e[0], e[2]], [14.6] * 2, color=INK, lw=1.2, marker="|", ms=8)
        ax.text(3.75, 8, f"{nm}\n平均 {two(mm)}　10%点 {two(e[0])}〜90%点 {two(e[2])}", ha="right", va="center", fontsize=10); ax.set_xlim(0, 3.8); ax.set_ylim(0, 16.5); ax.set_ylabel("組の割合（%）")
    axes[2].set_xlabel("1組ごとのかたより（0.1きざみ）"); axes[0].set_title("重い方を同じ半分に寄せると、平均は大きいが振れは狭い")
    save(fig, "a3323_set_by_set.png", SRC + "。縦の線は平均、横の線は10%点から90%点", y=.02)


if __name__ == "__main__":
    main()
