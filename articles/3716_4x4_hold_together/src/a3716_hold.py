"""3716 4目×4段の柄のうち、1枚の布につながるのは何%で、どの糸の浮きも2目までの柄は何種類か（織り柄の糸の浮き）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた4目×4段のくり返しの柄65,536通りの数え上げ（記事3716）"


def all_patterns(n):
    x = np.arange(1 << n * n); return ((x[:, None] >> np.arange(n * n)) & 1).astype(bool).reshape(-1, n, n)


def number(g):
    return int((np.asarray(g, bool).ravel() * (1 << np.arange(g.size))).sum())


def loop_longest(c):
    """くり返しの柄（端をつなぐ）の、いちばん長い浮き。ずっと同じ側の糸があれば99"""
    best = np.zeros(len(c), int)
    for x in (c, c.transpose(0, 2, 1)):
        n = x.shape[2]; y = np.concatenate([x, x], 2); run = np.ones(x.shape[:2], int); m = run.copy()
        for k in range(1, 2 * n):
            run = np.where(y[:, :, k] == y[:, :, k - 1], run + 1, 1); m = np.maximum(m, run)
        best = np.maximum(best, np.where(m >= 2 * n, 99, m).max(1))
    return best


def smallest(n, sides=False):
    """ずらし・左右の逆・上下の逆（sides なら表と裏の入れかえも）で動かした柄の番号のうち、いちばん小さいもの"""
    x = np.arange(1 << n * n, dtype=np.int64); pos = np.arange(n * n).reshape(n, n); best = x.copy()
    for a in range(n):
        for b in range(n):
            for f in (1, -1):
                for u in (1, -1):
                    y = np.zeros_like(x)
                    for i, q in enumerate(np.roll(pos, (a, b), (0, 1))[::u, ::f].ravel()):
                        y |= ((x >> int(q)) & 1) << i
                    best = np.minimum(best, np.minimum(y, (1 << n * n) - 1 - y) if sides else y)
    return best


def groups(g):
    """別の作り：上に乗る糸から下の糸へ1本ずつたどる。互いに行き来できる糸の組を、上から順に返す（縦糸は0〜、横糸は n〜）"""
    n = len(g); below = [[n + i for i in range(n) if g[i][j]] for j in range(n)] + [[j for j in range(n) if not g[i][j]] for i in range(n)]
    reach = []
    for s in range(2 * n):
        seen = {s}; todo = [s]
        while todo:
            for t in below[todo.pop()]:
                if t not in seen:
                    seen.add(t); todo.append(t)
        reach.append(seen)
    parts = {tuple(sorted(b for b in reach[a] if a in reach[b])) for a in range(2 * n)}
    return sorted(parts, key=lambda p: (-len(reach[p[0]]), p))


def hand_longest(g):
    """別の作り：端をつないで1目ずつたどる"""
    n = len(g); best = 0
    for x in [list(r) for r in g] + [list(r) for r in zip(*g)]:
        if len(set(x)) == 1:
            return 99
        for s in range(n):
            k = 1
            while x[(s + k) % n] == x[s]:
                k += 1
            best = max(best, k)
    return best


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def draw(ax, g, lines=True):
    ax.imshow(np.where(g[..., None], matplotlib.colors.to_rgb(INK), (1, 1, 1)), interpolation="nearest"); r, c = g.shape
    for k in range(r + 1): ax.plot([-.5, c - .5], [k - .5] * 2, color=GRAY, lw=.8)
    for k in range(c + 1): ax.plot([k - .5] * 2, [-.5, r - .5], color=GRAY, lw=.8)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    c = all_patterns(4); ok = holds_together(c); far = loop_longest(c); code = smallest(4); kinds, first, many = np.unique(code, return_index=True, return_counts=True)
    stuck = far == 99; odd = ~ok & ~stuck; N = len(c)
    out["main"] = {"patterns": N, "hold": int(ok.sum()), "pct_hold": float(100 * ok.mean()), "apart": int((~ok).sum()), "always_one_side": int(stuck.sum()),
                   "pct_always_one_side": float(100 * stuck.mean()), "always_one_side_but_hold": int((stuck & ok).sum()), "apart_without_that": int(odd.sum()), "pct_apart_without_that": float(100 * odd.mean()),
                   "pct_hold_without_always": float(100 * ok[~stuck].mean())}
    out["kinds"] = {"kinds": len(kinds), "hold": int(ok[first].sum()), "pct_hold": float(100 * ok[first].mean()), "always_one_side": int(stuck[first].sum()), "apart_without_that": int(odd[first].sum())}
    s = smallest(4, True); u, f2 = np.unique(s, return_index=True)
    out["kinds_swap_sides"] = {"kinds": len(u), "hold": int(ok[f2].sum()), "pct_hold": float(100 * ok[f2].mean()), "longest_2": int((far[f2] <= 2).sum())}
    out["longest"] = {L: {"patterns": int((far <= L).sum()), "hold": int((ok & (far <= L)).sum()), "kinds": int((far[first] <= L).sum()), "kinds_hold": int((ok & (far <= L))[first].sum())} for L in (1, 2, 3)}
    known = {int(code[number(g)]): n for n, g in {
        "平織り": plain(4, 4)[0], "綾織り": twill(4, 4)[0], "2段ずつ平織りの形": np.repeat(plain(4, 2)[0], 2, 0),
        "2本ずつ平織りの形": np.repeat(plain(2, 4)[0], 2, 1), "2本2段の市松の形": np.repeat(np.repeat(plain(2, 2)[0], 2, 0), 2, 1)}.items()}
    assert len(known) == 5
    order = sorted((int(k) for k in kinds[far[first] <= 2]), key=lambda k: (k not in known, list(known).index(k) if k in known else 0, -int((code == k).sum())))
    out["eight"] = [{"number": k, "name": known.get(k, ""), "members": int((code == k).sum()), "holds": bool(ok[k]), "warp_up": int(c[k].sum()),
                     "rows": " / ".join("".join("■" if z else "□" for z in r) for r in c[k])} for k in order]
    half = (c.sum(2) == 2).all(1); out["two_up_each_row"] = {"patterns": int(half.sum()), "hold": int(ok[half].sum()), "pct_hold": float(100 * ok[half].mean())}
    parts = [groups(c[k].tolist()) for k in np.flatnonzero(odd)]
    shape = {}
    for p in parts:
        key = "・".join(f"縦{sum(z < 4 for z in q)}横{sum(z >= 4 for z in q)}" for q in p); shape[key] = shape.get(key, 0) + 1
    out["apart_shape"] = shape
    out["other_way"] = {"hold_same": all((len(groups(g)) == 1) == bool(o) for g, o in zip(c.tolist(), ok)), "longest_same": all(hand_longest(g) == q for g, q in zip(c.tolist(), far.tolist()))}
    sizes = []
    for n in (2, 3):
        h = holds_together(all_patterns(n)); sizes.append({"n": n, "patterns": len(h), "all": True, "hold": int(h.sum()), "pct": float(100 * h.mean())})
    sizes.append({"n": 4, "patterns": N, "all": True, "hold": int(ok.sum()), "pct": float(100 * ok.mean())})
    for n, k in ((5, 1), (8, 2)):
        h = holds_together(np.random.default_rng([3716, k]).random((20000, n, n)) < .5); b = mean_band(100. * h)
        sizes.append({"n": n, "patterns": len(h), "all": False, "hold": int(h.sum()), "pct": b[0], "low": b[1], "high": b[2]})
    out["sizes"] = sizes
    q = np.random.default_rng([3716, 3]).integers(0, N, 1000); q = np.concatenate([q, np.flatnonzero(odd), np.flatnonzero(far <= 2)])
    out["three_repeats"] = {"checked": len(q), "same": bool((holds_together(np.tile(c[q], (1, 3, 3))) == ok[q]).all())}
    json.dump(out, open(RES / "a3716_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "eight_kinds.csv", ["pattern_number", "name", "members", "rows"], [(r["number"], r["name"], r["members"], r["rows"]) for r in out["eight"]])
    write(RES / "sizes.csv", ["n", "patterns_checked", "all_patterns", "hold", "pct_hold", "band_low", "band_high"],
          [(r["n"], r["patterns"], "yes" if r["all"] else "no", r["hold"], f"{r['pct']:.6f}", *(f"{r[k]:.6f}" if k in r else "" for k in ("low", "high"))) for r in sizes])
    write(DATA / "kinds.csv", ["smallest_pattern_number", "members", "holds_together", "longest_float"], [(int(k), int(m), int(ok[k]), "always" if stuck[k] else int(far[k])) for k, m in zip(kinds, many)])

    # 図1：8種類
    P = matplotlib.patches.Patch
    fig, ax = plt.subplots(2, 4, figsize=(9.6, 5.9)); spare = iter("ABC")
    for a, r in zip(ax.ravel(), out["eight"]):
        draw(a, np.tile(c[r["number"]], (2, 2))); a.add_patch(plt.Rectangle((-.5, -.5), 4, 4, fill=False, ec=BLUE, lw=3))
        a.set_title((r["name"] or f"形{next(spare)}") + f"\n（{r['members']}通り）", fontsize=10.5)
    fig.legend(handles=[P(fc=INK, label="縦糸が表"), P(fc="white", ec=GRAY, label="横糸が表"), P(fc="white", ec=BLUE, lw=3, label="くり返しの1つ分（4目×4段）")], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, .015))
    fig.suptitle("どの糸の浮きも2目までの8種類（縦横2回ずつ並べた図）", fontsize=13)
    save(fig, "a3716_eight.png", SRC, y=.01)

    # 図2：割る数を変える
    fig, ax = plt.subplots(figsize=(9, 4)); K = out["kinds"]; M = out["main"]
    R = [("65,536通りで数える", M["hold"], M["always_one_side"], M["apart_without_that"], N), ("1,459種類で数える", K["hold"], K["always_one_side"], K["apart_without_that"], K["kinds"])]
    for i, (n, h, st, od, t) in enumerate(R):
        y = 1 - i; ax.barh(y, 100 * h / t, .5, color=BLUE); ax.barh(y, 100 * st / t, .5, left=100 * h / t, color=ORANGE, hatch="///", ec="white", lw=0)
        ax.barh(y, 100 * od / t, .5, left=100 * (h + st) / t, color=ORANGE)
        ax.text(50 * h / t, y, f"{round_half_up(100 * h / t, 2):.2f}%", ha="center", va="center", color="white", fontsize=11.5)
        ax.text(100 * h / t + 50 * st / t, y, f"{round_half_up(100 * st / t, 2):.2f}%", ha="center", va="center", fontsize=11.5, bbox=dict(fc="white", ec="none", pad=2))
        ax.text(101, y, f"{round_half_up(100 * od / t, 2):.2f}%", va="center", fontsize=11)
    ax.set_yticks([1, 0]); ax.set_yticklabels([r[0] for r in R]); ax.set_xlim(0, 109); ax.set_ylim(-.45, 1.45); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("割合（%）")
    fig.legend(handles=[P(fc=BLUE, label="1枚の布につながる"), P(fc=ORANGE, ec="white", hatch="///", label="離れる：ずっと表か裏の糸がある"), P(fc=ORANGE, label="離れる：それがない（右端の細い分）")], loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.09))
    ax.set_title("4目×4段の柄で、1枚の布につながる割合")
    save(fig, "a3716_share.png", SRC, y=-.09)

    # 図3：ずっと同じ側の糸がないのに離れる柄
    k = int(np.flatnonzero(odd)[0]); g = c[k]; top, low = groups(g.tolist()); out_order = lambda p: ([z for z in p if z < 4], [z - 4 for z in p if z >= 4])
    (tw, tr), (lw, lr) = out_order(top), out_order(low)
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.8))
    for a, cols, rows, t in ((ax[0], range(4), range(4), "もとの並び"), (ax[1], tw + lw, tr + lr, "上の組と下の組に並べかえる")):
        cols, rows = list(cols), list(rows); draw(a, g[np.ix_(rows, cols)]); a.set_title(t, fontsize=12, pad=26)
        a.set_xticks(range(4)); a.set_yticks(range(4)); a.xaxis.tick_top(); a.tick_params(length=0)
        a.set_xticklabels([f"縦{j + 1}" for j in cols]); a.set_yticklabels([f"横{i + 1}" for i in rows])
        for lab, z in zip(a.get_xticklabels(), cols): lab.set_color(ORANGE if z in tw else INK); lab.set_fontweight("bold" if z in tw else "normal")
        for lab, z in zip(a.get_yticklabels(), rows): lab.set_color(ORANGE if z in tr else INK); lab.set_fontweight("bold" if z in tr else "normal")
    ax[1].plot([1.5, 1.5], [-.5, 3.5], color=ORANGE, lw=3); ax[1].plot([-.5, 3.5], [1.5, 1.5], color=ORANGE, lw=3)
    fig.legend(handles=[P(fc=INK, label="縦糸が表"), P(fc="white", ec=GRAY, label="横糸が表"), P(fc=ORANGE, label="上に乗ったままの組（橙の太字の糸）")], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.02))
    fig.suptitle("ずっと表・ずっと裏の糸がないのに、2枚に離れる柄の例", fontsize=13, y=1.04)
    save(fig, "a3716_apart.png", SRC, y=-.03)

    # 図4：柄の大きさ
    fig, ax = plt.subplots(figsize=(8, 4.2)); v = [r["pct"] for r in sizes]; ax.bar(range(5), v, .55, color=[GRAY, GRAY, BLUE, GRAY, GRAY])
    for i, r in enumerate(sizes): ax.text(i, r["pct"] + 2.5, f"{round_half_up(r['pct'], 2):.2f}%", ha="center", fontsize=10.5)
    ax.errorbar([3, 4], v[3:], yerr=[[r["pct"] - r["low"] for r in sizes[3:]], [r["high"] - r["pct"] for r in sizes[3:]]], fmt="none", ecolor=INK, capsize=3, lw=1.2, label="幅（2万通りをでたらめに引いた2つ）")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{r['n']}目×{r['n']}段\n" + ("（全部）" if r["all"] else "（2万通り）") for r in sizes]); ax.set_ylim(0, 105); ax.set_ylabel("1枚の布につながる柄（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("数えた5つの大きさでは、大きい柄ほどつながる割合が大きい")
    save(fig, "a3716_sizes.png", "出典：作成者が置いた2〜8目のくり返しの柄の数え上げ（5目と8目は乱数の種 3716。記事3716）", y=-.04)


if __name__ == "__main__":
    main()
