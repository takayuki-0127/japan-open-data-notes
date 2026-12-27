"""記事3893：4本の線が集まる点でいつもまっすぐ進む人と、でたらめに曲がる人の、描き切る割合を比べる。
一筆で描けて、4本集まる点のある図を全部使い、なぞり方を全部たどる（乱数は場の確かめだけ）。
描き切る割合は、図ごとに2つの端から始めた値を平均し、そのあと図で平均する。"""
import csv, json
from common import *

SRC = "作成者が置いた架空の図（記事3893。図は全部並べ上げ、なぞり方は全部たどった）"
B34, B44, T34 = grid_board(3, 4), grid_board(4, 4), grid_board(3, 4, "triangle")
SETS = [("12点12線", B34, 12), ("12点13線", B34, 13), ("12点14線", B34, 14), ("12点15線", B34, 15),
        ("16点17線", B44, 17), ("16点18線", B44, 18), ("16点19線", B44, 19), ("16点20線", B44, 20)]
SHARES = [0, .2, .4, .6, .8, 1]


def r4(x):
    return round_half_up(x, 4)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1      # 読み直して、全行の列の数が同じかを見る


def check_field():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def cross_figures(board, use):
    """一筆で描けて（奇数の点が2つ）、4本集まる点のある図と、2つの端"""
    f, s, t = two_ends(board, all_figures(board, use))
    keep = (degrees(board, f) == 4).any(axis=1)
    return f[keep], s[keep], t[keep]


def both_ends(board, f, s, t, rule):
    """残る線の数ごとの割合の表。2つの端の平均。図を小分けにして、使うメモリを抑える"""
    out = np.zeros((len(f), int(ones(f).max()) + 1))
    for i in range(0, len(f), 500):
        j = slice(i, i + 500)
        run = (lambda a: trace_share(board, f[j], a[j], rule)) if not isinstance(rule, str) else (lambda a: trace_all(board, f[j], a[j], rule))
        out[j] = (run(s) + run(t)) / 2
    return out


def trace_share(board, figs, start, share):
    """4本集まる点に来たとき、share の割合でまっすぐ先の線を選び、残りの割合ではでたらめに選ぶ人。
    まっすぐ先に線が残っていなければ、でたらめに選ぶ。share が0ならでたらめな人と同じ"""
    size = board.size; out = np.zeros((len(figs), int(ones(figs).max()) + 1))
    who, at, rest = np.arange(len(figs)), np.array(start, dtype=np.int64), figs.copy()
    came, weight = np.full(len(figs), -1), np.ones(len(figs))
    while len(who):
        ok = choices(board, rest, at, came, "random", figs[who]); n = ok.sum(axis=1); end = n == 0
        np.add.at(out, (who[end], ones(rest[end])), weight[end])
        cross = (came >= 0) & (ones(figs[who] & board.touch[at]) == 4)
        front = ok & cross[:, None] & (board.slot[at] == board.ahead[at, np.maximum(came, 0)][:, None])
        has = front.any(axis=1)[:, None]
        part = np.where(has, share * front + (1 - share) * ok / np.maximum(n, 1)[:, None], ok / np.maximum(n, 1)[:, None])
        i, j = np.nonzero(part > 0)
        if not len(i):
            break
        line = board.slot[at[i], j]; w = weight[i] * part[i, j]
        who, rest, at, came = who[i], rest[i] ^ (np.int64(1) << line), board.goal[at[i], j], line
        key = ((who * board.n + at) * (size + 1) + came + 1) << size | rest
        key, first, back = np.unique(key, return_index=True, return_inverse=True)
        weight = np.bincount(back, weights=w, minlength=len(key))
        who, at, rest, came = who[first], at[first], rest[first], came[first]
    return out


def summary(t):
    """描き切る割合・残る線の平均・描き切れない回だけの残り（合わせた平均と、図ごとの平均の平均）"""
    p, left = t[:, 0], left_mean(t); miss = p < 1 - 1e-12
    return {"finish_pct": r4(100 * p.mean()), "left_mean": r4(left.mean()),
            "left_when_failed_pooled": r4(left.sum() / (1 - p).sum()) if miss.any() else None,
            "left_when_failed_by_figure": r4((left[miss] / (1 - p[miss])).mean()) if miss.any() else None}


def draw(ax, board, fig, ends, title):
    for i, (a, b) in enumerate(board.lines):
        if fig >> i & 1:
            ax.plot(*zip(board.xy[a], board.xy[b]), color=INK, lw=2.2, zorder=1)
    deg = degrees(board, [fig])[0]
    for v, (x, y) in enumerate(board.xy):
        big = v in ends
        ax.scatter(x, y, s=190 if big else 34, color=GREEN if big else INK, zorder=3)
        if deg[v] == 4:
            ax.scatter(x, y, s=170, facecolor="white", edgecolor=ORANGE, lw=2.5, zorder=2.5, marker="s")
    ax.set_aspect("equal"); ax.axis("off"); ax.margins(.12); ax.set_title(title, fontsize=10)


def main():
    out = {"field_check": check_field()}; rows, keep = [], {}
    for name, b, k in SETS:
        f, s, t = cross_figures(b, k)
        tab = {r: both_ends(b, f, s, t, r) for r in ("random", "straight", "turn", "ahead")}
        d = 100 * (tab["straight"] - tab["random"])[:, 0]; keep[name] = (f, s, t, tab, d)
        shape = same_shape(3 if b is B34 else 4, 4, f)
        by_shape = lambda r: r4(np.mean([100 * tab[r][shape == z, 0].mean() for z in range(shape.max() + 1)]))
        a, c = summary(tab["random"]), summary(tab["straight"])
        rows.append({"figure": name, "figures": len(f), "shapes": int(shape.max() + 1),
                     "random_finish_pct": a["finish_pct"], "straight_finish_pct": c["finish_pct"], "gain_points": r4(d.mean()),
                     "gain_min": r4(d.min()), "gain_max": r4(d.max()),
                     "figures_up": int((d > 1e-9).sum()), "figures_same": int((abs(d) <= 1e-9).sum()), "figures_down": int((d < -1e-9).sum()),
                     "random_finish_pct_by_shape": by_shape("random"), "straight_finish_pct_by_shape": by_shape("straight"),
                     "random_left_mean": a["left_mean"], "straight_left_mean": c["left_mean"],
                     "random_left_failed_pooled": a["left_when_failed_pooled"], "straight_left_failed_pooled": c["left_when_failed_pooled"],
                     "random_left_failed_by_figure": a["left_when_failed_by_figure"], "straight_left_failed_by_figure": c["left_when_failed_by_figure"],
                     "turn_finish_pct": r4(100 * tab["turn"][:, 0].mean()), "ahead_everywhere_finish_pct": r4(100 * tab["ahead"][:, 0].mean())})
        print(rows[-1], flush=True)
    out["figures"] = rows
    # ---- 図ごとの値（12点14線と16点18線） ----
    per = []
    for name in ("12点14線", "16点18線"):
        f, s, t, tab, d = keep[name]; b = B34 if name[:2] == "12" else B44; sh = same_shape(b.n // 4, 4, f); cr = (degrees(b, f) == 4).sum(axis=1)
        for i in range(len(f)):
            per.append({"figure": name, "number": int(f[i]), "end_1": int(s[i]), "end_2": int(t[i]), "shape": int(sh[i]), "points_with_4_lines": int(cr[i]),
                        "random_finish_pct": r4(100 * tab["random"][i, 0]), "straight_finish_pct": r4(100 * tab["straight"][i, 0]), "gain_points": r4(d[i])})
    write_csv(DATA / "gain_per_figure.csv", per)
    f, s, t, tab, d = keep["16点18線"]; cr = (degrees(B44, f) == 4).sum(axis=1)
    out["by_points_with_4_lines_16p18"] = [{"points_with_4_lines": int(c), "figures": int((cr == c).sum()), "random_finish_pct": r4(100 * tab["random"][cr == c, 0].mean()),
                                            "straight_finish_pct": r4(100 * tab["straight"][cr == c, 0].mean()), "gain_points": r4(d[cr == c].mean()),
                                            "figures_down": int((d[cr == c] < -1e-9).sum())} for c in np.unique(cr)]
    sh = same_shape(4, 4, f); down = d < -1e-9
    out["down_16p18"] = {"figures": int(down.sum()), "shapes": len(np.unique(sh[down])), "random_finish_pct": [r4(100 * v) for v in tab["random"][down, 0]],
                         "straight_finish_pct": [r4(100 * v) for v in tab["straight"][down, 0]]}
    out["straight_finish_pct_figures"] = {n: {str(r4(100 * v)): int(c) for v, c in zip(*np.unique(keep[n][3]["straight"][:, 0].round(9), return_counts=True))} for n in ("12点14線", "16点18線")}
    out["left_distribution_12p14"] = {r: {str(i): r4(100 * v) for i, v in enumerate(keep["12点14線"][3][r].mean(axis=0)) if v > 0} for r in ("random", "straight")}
    # ---- まっすぐ進む割合を変える ----
    share = []
    for name in ("12点14線", "16点18線"):
        f, s, t, tab, d = keep[name]; b = B34 if name[:2] == "12" else B44
        for q in SHARES:
            u = both_ends(b, f, s, t, float(q)); g = 100 * (u - tab["random"])[:, 0]
            if q in (0, 1):
                assert np.allclose(u, tab["random" if q == 0 else "straight"])
            share.append({"figure": name, "straight_share_pct": int(100 * q), "finish_pct": r4(100 * u[:, 0].mean()), "gain_points": r4(g.mean()), "figures_down": int((g < -1e-9).sum())})
    out["straight_share"] = share; write_csv(RES / "straight_share.csv", share)
    # ---- 斜めの線も引ける土台 ----
    f, s, t = cross_figures(T34, 14); a, c, e = (both_ends(T34, f, s, t, r) for r in ("random", "straight", 1.0))
    out["with_diagonals_12p14"] = {"figures": len(f), "random_finish_pct": r4(100 * a[:, 0].mean()), "straight_or_stop_finish_pct": r4(100 * c[:, 0].mean()),
                                   "straight_or_any_finish_pct": r4(100 * e[:, 0].mean()), "gain_points_or_any": r4(100 * (e - a)[:, 0].mean()),
                                   "figures_down_or_any": int(((e - a)[:, 0] < -1e-11).sum()), "figures_up_or_any": int(((e - a)[:, 0] > 1e-11).sum())}
    # 4本集まる点のない図も入れた、一筆で描ける図の全部（図の選び方で値がどう動くか）
    g, u, v = two_ends(T34, all_figures(T34, 14)); no = ~(degrees(T34, g) == 4).any(axis=1)
    h, w = (both_ends(T34, g[no], u[no], v[no], r) for r in ("random", "straight")); every = lambda x, y: r4(100 * np.concatenate([x[:, 0], y[:, 0]]).mean())
    out["with_diagonals_12p14_every_one_stroke_figure"] = {"figures": len(g), "figures_without_4_line_points": int(no.sum()), "random_finish_pct": every(a, h), "straight_or_stop_finish_pct": every(c, w),
                                                           "without_4_line_points_random_finish_pct": r4(100 * h[:, 0].mean()), "without_4_line_points_straight_or_stop_finish_pct": r4(100 * w[:, 0].mean())}
    print(out["with_diagonals_12p14"], out["with_diagonals_12p14_every_one_stroke_figure"], flush=True)
    write_csv(RES / "by_figure_size.csv", rows)
    json.dump(out, open(RES / "a3893_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- 図1：見本 ----
    f, s, t, tab, d = keep["12点14線"]; sh = same_shape(3, 4, f)
    first = sorted(int(np.nonzero(sh == z)[0][np.argmin(f[sh == z])]) for z in range(sh.max() + 1)); first.sort(key=lambda i: f[i])
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6))
    for ax, i in zip(axes, first):
        draw(ax, B34, f[i], (s[i], t[i]), f"12点14線（この形は{(sh == sh[i]).sum()}枚）\nでたらめ {r4(100 * tab['random'][i, 0]):.1f}%\nまっすぐ {r4(100 * tab['straight'][i, 0]):.1f}%")
    f, s, t, tab, d = keep["16点18線"]; i = int(np.lexsort((f, d.round(9)))[0])
    draw(axes[3], B44, f[i], (s[i], t[i]), f"16点18線で、いちばん下がる図\nでたらめ {r4(100 * tab['random'][i, 0]):.1f}%\nまっすぐ {r4(100 * tab['straight'][i, 0]):.1f}%")
    fig.suptitle("描き切る割合は図で違う（緑の丸＝始めの点になる端、四角＝4本集まる点）", y=1.02); fig.tight_layout()
    save(fig, "a3893_sample_figures.png", SRC + "。左の3枚は、3つの形から番号の若い図を1枚ずつ")
    # ---- 図2：図の大きさごと ----
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = np.arange(len(rows))
    for dx, k, c, l in ((-.2, "random_finish_pct", BLUE, "でたらめになぞる人"), (.2, "straight_finish_pct", ORANGE, "4本集まる点ではまっすぐ進む人")):
        ax.bar(x + dx, [r[k] for r in rows], .38, color=c, label=l)
        for i, r in enumerate(rows):
            ax.text(i + dx, r[k] + 1.2, f"{round_half_up(r[k], 1):.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['figure']}\n{r['figures']}枚" for r in rows], fontsize=9)
    ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("描き切る割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.5)
    ax.set_title("まっすぐの癖の差は図で動き、12点15線（1枚だけ）では差がない")
    save(fig, "a3893_by_figure_size.png", SRC + "。一筆で描けて、4本集まる点のある図だけ")
    # ---- 図3：図ごとの差と、まっすぐ進む割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4)); ax = axes[0]
    v, c = np.unique(d.round(4), return_counts=True)
    ax.bar(v, c, width=1.7, color=LIGHT, label="まっすぐが高いか、同じ図"); ax.bar(v[v < 0], c[v < 0], width=1.7, color=BLUE, label="でたらめのほうが高い図")
    ax.axvline(0, color=INK, lw=1); ax.axvline(d.mean(), color=INK, ls="--", lw=1.3, label=f"平均 +{round_half_up(d.mean(), 1):.1f}ポイント")
    ax.set_xlabel("まっすぐ − でたらめ（ポイント）"); ax.set_ylabel("図の枚数"); ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_ylim(0, c.max() * 1.45); ax.set_title("16点18線の264枚の、図ごとの差", fontsize=12)
    ax = axes[1]
    for name, m, ls in (("12点14線", "o", "-"), ("16点18線", "s", "--")):
        w = [r for r in share if r["figure"] == name]; ax.plot([r["straight_share_pct"] for r in w], [r["finish_pct"] for r in w], ls, marker=m, color=ORANGE, label=name)
    ax.set_ylim(0, 100); ax.set_xlabel("4本集まる点でまっすぐ進む割合（%。残りはでたらめ）"); ax.set_ylabel("描き切る割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("まっすぐ進む割合を変える", fontsize=12)
    fig.tight_layout(); save(fig, "a3893_gain_spread.png", SRC)


if __name__ == "__main__":
    main()
