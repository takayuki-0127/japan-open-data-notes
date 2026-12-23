"""3333 きれいに並べたときの割合（約91%）で粒の数を見込むと、幅が粒の直径の5倍の容器に±20%ばらつく粒を落として詰めたとき、何%多く見込むのか？（粒の詰まり方）

高さ20の容器に入った個数を数え、きれいな並びの割合からの見込みと比べる。容器の幅と高さ、粒のばらつき、置き方も変える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3333）。平らな容器に円い粒を並べた値"
REMAKE = tuple(333301 + i for i in range(5))
SAFE = 1e-6                                # 食い込みがこれより小さければ重なりなしとみなす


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


def grains_of(kind, n, seed=FIELD_SEED, reps=REPS, spread=SPREAD, small=0.5):
    """粒の直径と、横の場所用の乱数。kind：spread＝ばらつく、same＝そろった、mixed＝大小"""
    u, v, x = draws(seed, reps, n)
    return {"spread": lambda: spread_size(u, spread), "same": lambda: same_size(u),
            "mixed": lambda: mixed_size(v, 0.25, small)}[kind](), x


def round_overlap(X, Y, D, W):
    """回ごとの、いちばん大きい食い込み"""
    return np.array([worst_overlap(X[i:i + 1], Y[i:i + 1], D[i:i + 1], W) for i in range(len(D))])


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def draw_box(ax, X, Y, D, W, color, high, lid=None, cut=None):
    """詰めた粒の見本：容器の壁と床は INK。縦横の目盛りの長さはそろえる"""
    for a, b, d in zip(X, Y, D):
        if b - d / 2 < high:
            ax.add_patch(plt.Circle((a, b), d / 2, fc=color, ec="white", lw=0.6))
    ax.plot([0, 0, W, W], [high, 0, 0, high], color=INK, lw=1.4)
    if lid:
        ax.plot([0, W], [lid, lid], color=INK, lw=1, ls=":")
    ax.set_xlim(-0.15, W + 0.15); ax.set_ylim(-0.15, high); ax.set_aspect("equal"); ax.axis("off")


def mean_area(spread=SPREAD):
    """粒1個の面積の平均（式）"""
    return math.pi / 4 * (1 + spread ** 2 / 3)


def packed(W=WIDTH, lid=LID, mode=LOWEST, seed=FIELD_SEED, spread=SPREAD):
    n = int(W * lid * 1.45) + 12 if (W, lid) != (WIDTH, LID) else 160
    D, x = grains_of("spread" if spread else "same", n, seed, spread=spread)
    X, Y = pack(D, x, W, mode)
    assert worst_overlap(X, Y, D, W) < SAFE     # どの置き方・大きさでも、粒は重なっていない
    return D, X, Y


def compare(name, n, est):
    """入った個数の列 n と見込み est：何%多く見込むか（平均どうしの比）"""
    m, b = mean_band(n), boot_band(lambda a: 100 * (est / a.mean() - 1), n)
    return {"case": name, "estimate": float(est), "count": m[0], "count_low": m[1], "count_high": m[2],
            "over_pct": b[0], "over_low": b[1], "over_high": b[2], "count_max": int(n.max())}


def case(name, W=WIDTH, lid=LID, mode=LOWEST, seed=FIELD_SEED, spread=SPREAD):
    D, X, Y = packed(W, lid, mode, seed, spread)
    return compare(name, count_in(Y, D, lid), NEAT * W * lid / mean_area(spread))


def main():
    out = {"field_check": checked()}
    D, X, Y = packed(); n = count_in(Y, D); est = NEAT * WIDTH * LID / mean_area()
    top = compare("主", n, est); area = np.cumsum(math.pi / 4 * D ** 2, 1)[np.arange(REPS), n - 1]
    over = worst_overlap(X, Y, D, WIDTH); assert over < SAFE
    big = NEAT * WIDTH * LID / (math.pi / 4)
    out["main"] = {**top, "count_min": int(n.min()), "count_sway": float(n.std(ddof=1)), "rounds_at_or_over_estimate": int((n >= est).sum()),
                   "neat_pct": 100 * NEAT, "mean_grain_area": mean_area(), "grain_area_in_box_pct": float(100 * area.mean() / (WIDTH * LID)),
                   "estimate_by_diameter_1": big, "over_pct_by_diameter_1": float(100 * (big / n.mean() - 1)), "worst_overlap": over}

    # 直径1の粒を、左の壁から1段おきに5個と4個で並べたときに、幅5・高さ20へ入る個数（式と、置いて数えた値）
    rows_n = int(math.floor((LID - 1) / (math.sqrt(3) / 2))) + 1; neat_n = 5 * ((rows_n + 1) // 2) + 4 * (rows_n // 2)
    E = np.ones((1, 160)); a, b = pack(E, np.zeros((1, 160))); seen = int(count_in(b, E)[0]); assert seen == neat_n
    out["neat_in_box"] = {"rows": rows_n, "count": neat_n, "count_by_placing": seen, "estimate": big, "over_pct": 100 * (big / neat_n - 1)}

    shape = [case(f"幅{W:g}・高さ{lid:g}", W, lid) | {"width": W, "height": lid} for lid in (10.0, 20.0) for W in WIDTHS]
    kinds = [case("そろった粒", spread=0), case("±10%", spread=0.1), top, case("±30%", spread=0.3),
             case("上から届く所だけ", mode=ABOVE), case("落とした所の近くで止まる", mode=ROLL)]
    kinds[2] = {**top, "case": "±20%（主）"}
    again = [case(f"種{s}", seed=s) for s in REMAKE]; ov = [r["over_pct"] for r in again]
    out["shape"], out["kinds"], out["remake"] = shape, kinds, {"rows": again, "over_min": min(ov), "over_max": max(ov)}
    write_csv(RES / "shape.csv", shape); write_csv(RES / "kinds.csv", kinds); write_csv(RES / "remake.csv", again)
    write_csv(DATA / "count_per_round.csv", [{"round": i + 1, "count": int(k), "grain_area": float(s)} for i, (k, s) in enumerate(zip(n, area))])
    with open(RES / "a3333_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：詰めた粒の見本（少ない回・真ん中の回・多い回） ----
    order = np.argsort(n, kind="stable"); pick = [order[0], order[REPS // 2], order[-1]]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 8.6))
    for ax, i, t in zip(axes, pick, ("いちばん少ない回", "真ん中の回", "いちばん多い回")):
        k = n[i]; draw_box(ax, X[i, :k], Y[i, :k], D[i, :k], WIDTH, BLUE, LID); ax.plot([0, WIDTH], [LID, LID], color=INK, lw=1, ls=":")
        ax.set_ylim(-0.15, LID + 0.15); ax.set_title(f"{t}\n{k}個", fontsize=12)
    fig.suptitle(f"幅5・高さ20の容器に入った±20%の粒（見込みは{two(est, 1)}個）", y=0.98)
    save(fig, "a3333_three_rounds.png", SRC, y=0.07)

    # ---- 図2：入った個数の散らばりと見込み ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); k = np.arange(n.min(), n.max() + 1)
    ax.bar(k, [(n == j).sum() for j in k], color=BLUE, width=0.85, label="入った個数（1,000回）")
    ax.axvline(est, color=GRAY, lw=2.5, label=f"きれいに並べた割合からの見込み {two(est, 1)}個")
    ax.axvline(n.mean(), color=INK, lw=1.2, ls="--", label=f"入った個数の平均 {two(n.mean(), 1)}個")
    ax.set_xlabel("高さ20の容器に入った個数"); ax.set_ylabel("回の数"); ax.set_ylim(0, 260); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.42, 1.0))
    ax.set_title("この場では、どの回も見込みに届かない")
    save(fig, "a3333_counts.png", SRC + "。幅5・±20%の粒", y=-0.03)

    # ---- 図3：幅と高さ ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lid, ls, mk in ((10.0, "--", "s"), (20.0, "-", "o")):
        q = [r for r in shape if r["height"] == lid]
        ax.plot([r["width"] for r in q], [r["over_pct"] for r in q], color=BLUE, ls=ls, marker=mk, label=f"高さ{lid:g}")
        for r in q:
            ax.errorbar(r["width"], r["over_pct"], err((r["over_pct"], r["over_low"], r["over_high"])), color=INK, lw=1, capsize=3)
            ax.annotate(two(r["over_pct"], 1), (r["width"], r["over_pct"]), textcoords="offset points", xytext=(0, 9 if lid == 10 else -17), ha="center", fontsize=9)
    ax.set_xticks(WIDTHS); ax.set_xlabel("容器の幅（粒の直径の平均の何倍か）"); ax.set_ylabel("何%多く見込むか"); ax.set_ylim(0, 34)
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("狭くて低い容器ほど、見込みは多い方へ外れる（数えた8通り）")
    save(fig, "a3333_by_shape.png", SRC + "。±20%の粒・1,000回ずつ。細い線は平均の幅", y=-0.03)


if __name__ == "__main__":
    main()
