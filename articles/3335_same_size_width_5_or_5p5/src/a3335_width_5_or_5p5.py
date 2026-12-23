"""3335 大きさのそろった粒では、容器の幅が直径の5倍と5.5倍とで粒の占める割合は何ポイント違い、広い方がよく詰まるのか？（粒の詰まり方）

最初の1個を床のでたらめな場所に置く始め方と、左の壁に付ける始め方で、幅ごとの占める割合を数える。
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


FINE = (3.5, 4.0, 4.5, 5.0, 5.05, 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5)


def packed(W, kind="same", mode=LOWEST, seed=FIELD_SEED, wall=False, uneven=0.0):
    """uneven：大きさのわずかなずれ（0.001 なら直径が 0.999〜1.001）。wall：最初の1個を左の壁に付ける。あとはどの粒も同じ決まりで置くので、詰め直しても同じになる（1回だけ流す）"""
    D, x = grains_of(kind, int(26 * W), seed)
    if uneven:
        D = spread_size(draws(seed, REPS, D.shape[1])[0], uneven)
    if wall:
        D, x = (D if uneven else D[:1]), 0 * (x if uneven else x[:1])
    X, Y = pack(D, x, W, mode)
    return D, X, Y


def fill(W, **k):
    D, X, Y = packed(W, **k)
    return fill_share(Y, D, W)


def pair(name, a, b):
    m = mean_band(b - a); s = share_band(b < a)
    return {"case": name, "w5": float(a.mean()), "w5.5": float(b.mean()), "diff": m[0], "low": m[1], "high": m[2],
            "wider_lower_pct": s[0], "wider_lower_low": s[1], "wider_lower_high": s[2]}


def main():
    out = {"field_check": checked()}; share, wall, wall_top, rows, over = {}, {}, {}, [], []
    for W in FINE:
        D, X, Y = packed(W); share[W] = s = fill_share(Y, D, W); m = mean_band(s); over.append(worst_overlap(X, Y, D, W))
        D, X, Y = packed(W, wall=True); wall[W] = float(fill_share(Y, D, W)[0]); wall_top[W] = float(fill_share(Y, D, W, 1)[0]); over.append(worst_overlap(X, Y, D, W))
        rows.append({"width": W, "grains": D.shape[1], "random_start": m[0], "low": m[1], "high": m[2], "sway": float(s.std(ddof=1)), "random_max": float(s.max()),
                     "wall_start": wall[W], "wall_start_to_top": wall_top[W]})
    assert max(over) < SAFE
    d = pair("主", share[5.0], share[5.5])
    neat = {f"{W:g}": 100 * math.pi / 4 * k / (W * math.sqrt(3) / 2) for k, W in ((4.5, 5.0), (5.0, 5.5))}
    low = min((w for w in FINE if 5 <= w <= 5.5), key=lambda w: wall[w])
    out["main"] = {**d, "sway_w5": rows[FINE.index(5.0)]["sway"], "sway_w5.5": rows[FINE.index(5.5)]["sway"], "worst_overlap": max(over)}
    out["neat_formula"] = neat
    out["wall_start"] = {"w5": wall[5.0], "w5.5": wall[5.5], "diff_5_to_5.5": wall[5.5] - wall[5.0], "lowest_width": low, "lowest": wall[low], "diff_5_to_lowest": wall[low] - wall[5.0],
                         "w5_wall_minus_random": wall[5.0] - d["w5"], "w5.5_wall_minus_random": wall[5.5] - d["w5.5"], "random_max_w5": float(share[5.0].max())}
    m54 = mean_band(share[5.4] - share[5.0]); out["random_5_to_5.4"] = m54
    out["random_dips"] = [f"{a:g}→{b:g}" for a, b in zip(FINE, FINE[1:]) if share[b].mean() < share[a].mean()]
    # 上から届く所だけの置き方。そろった粒では、ちょうど触れ合う所の丸めで、置き方の計算が粒を重ねてしまう回が少しある。その回は両方の幅から外す
    q = [packed(W, mode=ABOVE) for W in (5.0, 5.5)]; good = np.all([round_overlap(X, Y, D, W) < SAFE for (D, X, Y), W in zip(q, (5.0, 5.5))], 0)
    above = pair("上から届く所だけ", *(fill_share(Y, D, W)[good] for (D, X, Y), W in zip(q, (5.0, 5.5)))); left = {}
    for W in (5.0, 5.1, 5.2, 5.3, 5.4, 5.5):
        D, X, Y = packed(W, mode=ABOVE, wall=True); left[f"{W:g}"] = float(fill_share(Y, D, W)[0]) if worst_overlap(X, Y, D, W) < SAFE else None
    out["above"] = {**above, "rounds_used": int(good.sum()), "rounds_dropped": int((~good).sum()), "main_same_rounds": pair("", share[5.0][good], share[5.5][good])["diff"], "wall_start": left}
    # 大きさがわずかにずれているとき
    out["uneven"] = []
    for e, t in ((1e-6, "±0.0001%"), (1e-3, "±0.1%"), (1e-2, "±1%"), (0.05, "±5%")):
        r = pair(t, fill(5.0, uneven=e), fill(5.5, uneven=e)); a, b, c = (fill(W, uneven=e, wall=True) for W in (5.0, low, 5.5)); m = mean_band(b - a)
        out["uneven"].append({**r, "wall_w5": float(a.mean()), "wall_lowest_width": float(b.mean()), "wall_w5.5": float(c.mean()), "wall_diff": m[0], "wall_diff_low": m[1], "wall_diff_high": m[2]})
    write_csv(RES / "uneven.csv", out["uneven"])
    out["spread20"] = pair("±20%の粒", fill(5.0, kind="spread"), fill(5.5, kind="spread"))
    again = [pair(f"種{s}", fill(5.0, seed=s), fill(5.5, seed=s)) for s in REMAKE]; v = [r["diff"] for r in again]
    out["by_width"], out["remake"] = rows, {"rows": again, "diff_min": min(v), "diff_max": max(v)}
    write_csv(RES / "by_width.csv", rows); write_csv(RES / "remake.csv", again)
    write_csv(DATA / "fill_per_round.csv", [{"round": i + 1, "w5": float(share[5.0][i]), "w5.5": float(share[5.5][i])} for i in range(REPS)])
    with open(RES / "a3335_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：見本 ----
    fig, axes = plt.subplots(1, 4, figsize=(10, 5.2))
    for ax, (W, w, t) in zip(axes, ((5.0, False, "幅5\nでたらめな場所から"), (5.5, False, "幅5.5\nでたらめな場所から"), (5.0, True, "幅5\n左の壁から"), (low, True, f"幅{low:g}\n左の壁から"))):
        D, X, Y = packed(W, wall=w); draw_box(ax, X[0], Y[0], D[0], W, ORANGE, 12)
        ax.set_title(f"{t}\n{two(fill_share(Y, D, W)[0])}%", fontsize=11); ax.set_xlim(-0.15, 5.65)
    fig.suptitle("そろった粒の詰まり方（高さ12まで。でたらめな場所からは1回目）", y=1.03)
    save(fig, "a3335_four_boxes.png", SRC + "。数字は、その1回の占める割合", y=0.08)

    # ---- 図2：幅ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(FINE, [share[w].mean() for w in FINE], color=ORANGE, marker="o", ms=4.5, label="最初の1個はでたらめな場所（1,000回の平均）")
    ax.plot(FINE, [wall[w] for w in FINE], color=ORANGE, marker="s", ms=4.5, mfc="white", ls="--", label="最初の1個を左の壁に付ける")
    e = out["uneven"][1]
    ax.plot([5, low, 5.5], [e["wall_w5"], e["wall_lowest_width"], e["wall_w5.5"]], "v", color=ORANGE, mfc="white", ms=7, label="左の壁に付けるが、直径に±0.1%のずれがある（1,000回の平均）")
    ax.plot([5, 5.5], list(neat.values()), "D", color=GRAY, ms=8, zorder=1.5, label="きれいに並ぶときの式（幅5と5.5だけ）")
    for w in (5.0, 5.5):
        ax.axvline(w, color=INK, lw=0.8, ls=":")
    ax.text(5.03, 87.0, "5", fontsize=10); ax.text(5.53, 87.0, "5.5", fontsize=10)
    ax.set_xlabel("容器の幅（粒の直径の何倍か）"); ax.set_ylabel("占める割合（%）"); ax.set_ylim(71, 88); ax.text(0.01, 0.95, "縦の軸は71%から", transform=ax.transAxes, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("寸分たがわずそろった粒を左の壁から始めると、広げて下がる所がある")
    save(fig, "a3335_by_width.png", SRC, y=-0.02)

    # ---- 図3：回ごとの差 ----
    fig, ax = plt.subplots(figsize=(8, 4.2)); q = share[5.5] - share[5.0]; bins = np.arange(math.floor(q.min() * 4) / 4, q.max() + 0.25, 0.25)
    ax.hist(q, bins, color="white", ec=INK, label="でたらめな場所から始めた1,000回")
    ax.axvline(0, color=INK, lw=1.4, ls=":", label="差0（左は、広い方が低い回）"); ax.axvline(wall[low] - wall[5.0], color=ORANGE, lw=2, ls="--", label=f"左の壁から始めて、幅5を{low:g}に広げたとき")
    ax.set_xlabel("幅5.5の割合−幅5の割合（ポイント）"); ax.set_ylabel("回の数"); ax.set_ylim(0, 140); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    ax.set_title("平均では広い方が高いが、低い回もある")
    save(fig, "a3335_diff_per_round.png", SRC, y=-0.09)


if __name__ == "__main__":
    main()
