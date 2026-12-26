"""3709 隣り合う縦糸2本の通し方を入れ違えると、表裏の変わる目は何%ずつで、いちばん長い浮きが伸びる布は何%あるのか？

共通の場（場の種3705）の布10,000枚で、39か所の隣どうしから1か所をでたらめに選んで通し方を入れ違える。
綾織りは39か所を全部試す。確かめに、離れた2本の入れ違え、1本だけの通し違え、決まりを1つ変えた場、作り直し5通りを数える。
"""
import csv, json, time
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from common import *

SRC = "出典：作成者が置いた架空の布（記事3709。布の乱数の種 3705、入れ違える所は 3709）"
MODES = {"①隣の縦糸も同じ枠でよい": dict(end="free"), "②続けて同じ踏み方でよい": dict(pick="free"),
         "③枠に順に通す": dict(end="straight"), "④上げる枠を1〜3つから": dict(sizes=(1, 2, 3)), "⑤80本×80段": dict(ends=80, picks=80)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
WARP, WEFT = KINDS[:2], KINDS[2:]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def lo_hi(v):
    return [float(min(v)), float(max(v))]


def boxes(ax, c, warp=True, weft=True, least=LONG):
    """長い浮きを囲む"""
    def runs(line):
        s = 0
        for i in range(1, len(line) + 1):
            if i == len(line) or line[i] != line[s]:
                if i - s >= least: yield s, i - s
                s = i
    if warp:
        for j in range(c.shape[1]):
            for s, n in runs(c[:, j]): ax.add_patch(Rectangle((j - .4, s - .4), .8, n - .2, fill=False, ec=BROWN, lw=1.6))
    if weft:
        for i in range(c.shape[0]):
            for s, n in runs(c[i]): ax.add_patch(Rectangle((s - .4, i - .4), n - .2, .8, fill=False, ec=BROWN, lw=1.6, ls=(0, (2, 1))))


def cloth_ax(ax, c, title):
    ax.imshow(c, cmap=ListedColormap(["white", INK]), vmin=0, vmax=1, interpolation="nearest")
    n, m = c.shape
    ax.vlines(np.arange(-.5, m), -.5, n - .5, color=GRAY, lw=.3); ax.hlines(np.arange(-.5, n), -.5, m - .5, color=GRAY, lw=.3)
    ax.add_patch(Rectangle((-.5, -.5), m, n, fill=False, ec=GRAY, lw=1))
    ax.set_xticks([k for k in range(4, c.shape[1], 5)]); ax.set_xticklabels([k + 1 for k in range(4, c.shape[1], 5)], fontsize=8)
    ax.set_yticks([k for k in range(4, c.shape[0], 5)]); ax.set_yticklabels([k + 1 for k in range(4, c.shape[0], 5)], fontsize=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=10.5)


def parts(seed=FIELD_SEED, ends=ENDS, picks=PICKS, sizes=(2,), end="no", pick="no"):
    """通し方 [布, 縦糸] と、段ごとの枠の上げ下げ [布, 段, 枠]"""
    u, v = draw_field(seed); t = lift_table(4, sizes)
    th = np.repeat((np.arange(ends) % 4)[None], RUNS, 0) if end == "straight" else (pick_free if end == "free" else pick_no_repeat)(u[:, :ends], 4)
    return th, t[(pick_free if pick == "free" else pick_no_repeat)(v[:, :picks], len(t))]


def swap_threads(th, j, gap=1):
    out = th.copy(); r = np.arange(len(th)); out[r, j] = th[r, j + gap]; out[r, j + gap] = th[r, j]
    return out


def compare(a, b):
    """入れ違える前の布 a と後の布 b の、布ごとの違い"""
    ha, hb = float_hist(a), float_hist(b)
    return {"changed": 100 * (a != b).mean((1, 2)), "top_a": longest(ha), "top_b": longest(hb),
            "weft_a": longest(ha, WEFT), "weft_b": longest(hb, WEFT),
            "warp_same": all(np.array_equal(ha[k], hb[k]) for k in WARP),
            "more": {L: count_long(hb, L) - count_long(ha, L) for L in (3, 4, 5, 6, 7)}, "before": {L: count_long(ha, L) for L in (3, 4, 5, 6, 7)}}


def swapped(seed=FIELD_SEED, seed2=(3709, 1), **m):
    th, L = parts(seed, **m); j = np.random.default_rng(list(seed2)).integers(0, th.shape[1] - 1, RUNS)
    return compare(weave(th, L), weave(swap_threads(th, j), L)), j


def expect_weft(least, at=None, wrong=False, ends=ENDS, picks=PICKS):
    """横糸の least 目以上の浮きの数の見込み（1枚分）。枠1・2を上げた1段で、縦糸を1本ずつ進めて割合を足す。
    at 本目（0始まり）と次を入れ違える。wrong なら at 本目だけを別の3つの枠のどれかに通す。at がなければ間違いなし"""
    P = {}; total = 0                                  # (もとの枠, いまの側, 続いた目数) の割合
    def step(P, moves):
        """moves(もとの枠) は、（割合、続けて出る枠の並び、次のもとの枠）の並び"""
        Q = {}; got = 0
        for (last, side, run), w in P.items():
            for q, shown, nxt in moves(last):
                s, r = side, run
                for x in shown:
                    up = x < 2; r = r + 1 if up == s else 1; s = up; got += w * q * (r == least)
                key = (nxt, s, min(r, least + 1)); Q[key] = Q.get(key, 0) + w * q
        return Q, got
    def pick(last): return [(1 / 4, x) for x in range(4)] if last is None else [(1 / 3, x) for x in range(4) if x != last]
    P = {(None, None, 0): 1.0}; k = 0
    while k < ends:
        if k == at and wrong: moves = lambda l: [(q / 3, (y,), x) for q, x in pick(l) for y in range(4) if y != x]; k += 1
        elif k == at: moves = lambda l: [(q * v, (y, x), y) for q, x in pick(l) for v, y in pick(x)]; k += 2
        else: moves = lambda l: [(q, (x,), x) for q, x in pick(l)]; k += 1
        P, g = step(P, moves); total += g
    return picks * total


def expect_more(least, wrong=False):
    """1か所の間違いで増える、横糸の least 目以上の浮きの数の見込み"""
    n = ENDS if wrong else ENDS - 1
    return float(np.mean([expect_weft(least, a, wrong) for a in range(n)]) - expect_weft(least))


def rates(d):
    up, dn = d["top_b"] > d["top_a"], d["top_b"] < d["top_a"]
    return {"changed_pct": mean_band(d["changed"]), "longer_pct": mean_band(100 * up), "shorter_pct": mean_band(100 * dn)}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    d, j = swapped(); g = d["top_b"] - d["top_a"]; w = d["weft_b"] - d["weft_a"]
    out["main"] = {**rates(d), "formula_changed_pct": 100 * 2 / 40 * 2 / 3, "warp_floats_unchanged_all": d["warp_same"],
                   "mean_longest_before": float(d["top_a"].mean()), "mean_longest_after": float(d["top_b"].mean()),
                   "step_counts": {str(int(k)): int((g == k).sum()) for k in np.unique(g)},
                   "weft_only": {"longer_pct": mean_band(100 * (w > 0)), "shorter_pct": mean_band(100 * (w < 0)),
                                 "mean_before": float(d["weft_a"].mean()), "mean_after": float(d["weft_b"].mean())},
                   "same_shafts_two_apart": None}
    lines = [{"least": L, "before_mean": float(d["before"][L].mean()), **dict(zip(("change_mean", "change_band_low", "change_band_high"), mean_band(d["more"][L]))), "formula_change": expect_more(L)} for L in d["more"]]
    out["by_least"] = lines; del out["main"]["same_shafts_two_apart"]

    # 綾織り：全部の入れ違えと、1本だけの通し違え
    base = twill(); tw = {}
    i, jj = np.arange(PICKS)[:, None], np.arange(ENDS)
    for gap in (1, 2, 3):
        c = []
        for a in range(ENDS - gap):
            sh = jj % 4; sh = sh.copy(); sh[[a, a + gap]] = sh[[a + gap, a]]; c.append((sh - i) % 4 < 2)
        c = np.array(c); tw[f"swap_gap{gap}"] = {"places": len(c), "changed_pct": sorted(set(np.round(100 * (c != base).mean((1, 2)), 4).tolist())),
                                                 "longest_counts": {str(int(k)): int(n) for k, n in zip(*np.unique(longest(float_hist(c)), return_counts=True))}}
    c = np.array([((jj % 4 + (jj == a) * k) - i) % 4 < 2 for a in range(ENDS) for k in (1, 2, 3)])
    tops = longest(float_hist(c)); tw["one_wrong"] = {"places": len(c), "changed_pct": sorted(set(np.round(100 * (c != base).mean((1, 2)), 4).tolist())),
        "longest_counts": {str(int(k)): int(n) for k, n in zip(*np.unique(tops, return_counts=True))},
        "kept_at_ends": sorted({int(q // 3) + 1 for q in np.flatnonzero(tops == 2)})}
    out["twill"] = tw

    # でたらめな柄：1本だけ別の枠に通し違える
    th, L = parts(); rng = np.random.default_rng([3709, 2]); a = rng.integers(0, ENDS, RUNS); k = rng.integers(1, 4, RUNS); r = np.arange(RUNS)
    th2 = th.copy(); th2[r, a] = (th[r, a] + k) % 4; e = compare(weave(th, L), weave(th2, L))
    twin = ((a > 0) & (th2[r, a] == th[r, np.maximum(a - 1, 0)])) | ((a < ENDS - 1) & (th2[r, a] == th[r, np.minimum(a + 1, ENDS - 1)]))
    up = e["top_b"] > e["top_a"]
    out["one_wrong"] = {**rates(e), "formula_changed_pct": 100 / 40 * 2 / 3, "more_long": mean_band(e["more"][5]), "formula_more_long": expect_more(5, True), "same_as_neighbor_pct": float(100 * twin.mean()),
                        "longer_pct_same_as_neighbor": mean_band(100 * up[twin]), "longer_pct_not_same": mean_band(100 * up[~twin])}
    # 順に通した柄：入れ違える39か所×上げ方6通りの、横糸の最長（布の枚数によらない確かめ）
    t = lift_table(); st = np.arange(ENDS) % 4
    rows = np.array([t[:, swap_threads(st[None], np.array([p]))[0]] for p in range(ENDS - 1)])      # [39, 6, 40]
    out["straight_all_rows_weft_longest"] = int(longest(float_hist(rows.reshape(-1, 1, ENDS)), WEFT).max())
    print("main", round(time.time() - t0, 1), flush=True)

    # 決まりを1つ変える・作り直し
    cases = [{"case": "主な場", **{k: v[0] for k, v in rates(d).items()}, "more_long": float(d["more"][5].mean())}]
    for name, m in MODES.items():
        x = swapped(**m)[0]; cases.append({"case": name, **{k: v[0] for k, v in rates(x).items()}, "more_long": float(x["more"][5].mean())})
    diff_free = swapped(end="free")[0]; s = np.sign(diff_free["top_b"] - diff_free["top_a"])
    out["free_neighbor_shorter_minus_longer"] = mean_band(-100 * s)
    out["cases"] = cases
    rm = []; zero = 0
    for q, seed in enumerate(REMAKE):
        x = swapped(seed, (370901 + q, 1))[0]; rm.append({"seed": seed, **{k: v[0] for k, v in rates(x).items()}, "more_long": float(x["more"][5].mean())})
        y = swapped(seed, (370901 + q, 1), end="straight")[0]; zero += int((y["top_b"] != y["top_a"]).sum())
    out["remake"] = {"runs": rm, "range": {k: lo_hi([x[k] for x in rm]) for k in ("changed_pct", "longer_pct", "shorter_pct", "more_long")},
                     "straight_50000_changed_longest": zero}
    print("cases", round(time.time() - t0, 1), flush=True)

    json.dump(out, open(RES / "a3709_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "cases.csv", cases); wcsv(RES / "remake.csv", rm); wcsv(RES / "by_least.csv", lines)
    wcsv(DATA / "cloths.csv", [{"cloth": n + 1, "swap_from": int(j[n]) + 1, "changed_pct": float(d["changed"][n]), "longest_before": int(d["top_a"][n]), "longest_after": int(d["top_b"][n]),
                               "long_before": int(d["before"][5][n]), "long_after": int(d["before"][5][n] + d["more"][5][n])} for n in range(RUNS)])

    # 図1：布の目。綾織りの20・21本目と、でたらめな柄（1枚目。入れ違えて長い浮きが見える所は選ばない）
    n = 0; p = int(j[n]); lo = min(max(p - 9, 0), ENDS - 20)
    A = weave(th[n:n + 1], L[n:n + 1])[0]; B = weave(swap_threads(th[n:n + 1], j[n:n + 1]), L[n:n + 1])[0]
    sh = jj % 4; sh = sh.copy(); sh[[9, 10]] = sh[[10, 9]]; T1 = (sh - i) % 4 < 2
    fig, ax = plt.subplots(2, 2, figsize=(9, 10))
    for (row, x0, y0, q, lab) in ((0, base[0], T1, 9, "綾織り"), (1, A[:, lo:], B[:, lo:], p - lo, "でたらめな柄（1枚目）")):
        for col, (z, w_) in enumerate(((x0, "入れ違える前"), (y0, "入れ違えた後"))):
            z = z[:20, :20]; cloth_ax(ax[row, col], z, f"{lab}：{w_}"); boxes(ax[row, col], z)
            for yy, xx in zip(*np.nonzero(x0[:20, :20] != y0[:20, :20])):
                if col: ax[row, col].add_patch(Rectangle((xx - .5, yy - .5), 1, 1, fill=False, ec=ORANGE, lw=1.8))
            if row: ax[row, col].set_xticks(range(4, 20, 5)); ax[row, col].set_xticklabels([lo + v for v in range(5, 21, 5)], fontsize=8)
            ax[row, col].set_xlabel("縦糸（本目）", fontsize=9); ax[row, col].set_ylabel("段（段目）", fontsize=9)
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"), Patch(fc="white", ec=ORANGE, lw=1.8, label="表裏の変わった目"),
                        Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の浮き（実線は縦糸、点線は横糸）")], loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, -.005))
    fig.suptitle(f"隣り合う2本の入れ違え（綾織りは10・11本目、でたらめな柄は{p + 1}・{p + 2}本目。20本×20段だけを描く）", fontsize=11.5, y=.99)
    fig.tight_layout(rect=(0, .03, 1, .985), h_pad=2.2); save(fig, "a3709_cloth.png", SRC)

    # 図2：変わる目と、伸びる・縮む布
    m, o = out["main"], out["one_wrong"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    lab = ["でたらめな柄\n隣の2本を\n入れ違え", "でたらめな柄\n1本だけ\n通し違え", "綾織り\n隣の2本を\n入れ違え"]
    v = [m["changed_pct"][0], o["changed_pct"][0], 2.5]
    ax[0].bar(range(3), v, color=[ORANGE, ORANGE, GREEN], width=.55)
    for x, y in enumerate(v): ax[0].text(x, y + .06, f"{y:.2f}%", ha="center", fontsize=9)
    ax[0].plot([-.3, .3], [10 / 3] * 2, ls=":", color=INK, label="式の値"); ax[0].plot([.7, 1.3], [5 / 3] * 2, ls=":", color=INK)
    ax[0].set_ylim(0, 4); ax[0].set_ylabel("表裏の変わる目（%）"); ax[0].set_title("変わる目", fontsize=12); ax[0].legend(frameon=False, fontsize=9)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels(lab, fontsize=9)
    for q, (k, hat, l_) in enumerate((("longer_pct", None, "いちばん長い浮きが伸びる布"), ("shorter_pct", "///", "縮む布"))):
        b = [m[k], o[k]]; x = np.arange(2) + (q - .5) * .34
        ax[1].bar(x, [z[0] for z in b], .32, color=ORANGE if not hat else "white", edgecolor=ORANGE, hatch=hat, label=l_)
        ax[1].errorbar(x, [z[0] for z in b], [[z[0] - z[1] for z in b], [z[2] - z[0] for z in b]], fmt="none", ecolor=INK, capsize=3, lw=1)
        for xx, z in zip(x, b): ax[1].text(xx, z[2] + .12, f"{z[0]:.2f}%", ha="center", fontsize=9)
    ax[1].text(2, .15, "0%\n（39か所とも\n2目のまま）", ha="center", fontsize=9, color=GREEN)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(lab, fontsize=9); ax[1].set_xlim(-.5, 2.5); ax[1].set_ylim(0, 7.5)
    ax[1].set_ylabel("布の割合（%）"); ax[1].set_title("いちばん長い浮きの伸び縮み", fontsize=12); ax[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3709_changed_and_longer.png", SRC + "。縦の線は平均±1.96×標準誤差")

    # 図3：決まりを1つ変えたとき
    fig, ax = plt.subplots(figsize=(9, 4.4)); y = np.arange(len(cases))[::-1]
    for q, (k, hat, l_) in enumerate((("longer_pct", None, "伸びる布"), ("shorter_pct", "///", "縮む布"))):
        col = [ORANGE] + [GRAY] * (len(cases) - 1)
        ax.barh(y + (.5 - q) * .38, [c_[k] for c_ in cases], .36, color=col if not hat else "white", edgecolor=col, hatch=hat)
        for yy, c_ in zip(y, cases): ax.text(c_[k] + .06, yy + (.5 - q) * .38, f"{c_[k]:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([c_["case"] for c_ in cases], fontsize=9.5); ax.set_xlim(0, 6.3); ax.set_xlabel("10,000枚のうちの割合（%）")
    ax.legend(handles=[Patch(fc=ORANGE, label="伸びる布（主な場）"), Patch(fc="white", ec=ORANGE, hatch="///", label="縮む布（主な場）"), Patch(fc=GRAY, label="伸びる布（決まりを変えた場）"),
                       Patch(fc="white", ec=GRAY, hatch="///", label="縮む布（決まりを変えた場）")], frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("①では伸びる布と縮む布がほぼ同じ、③ではどちらも0枚", fontsize=12); save(fig, "a3709_cases.png", SRC)
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1))


if __name__ == "__main__":
    main()
