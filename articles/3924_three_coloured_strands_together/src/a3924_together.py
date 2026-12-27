"""3924 色違いの3本が、となり合ってひとかたまりになっている手の割合（組みひも）

7本を決まりどおりに1回り（14手）組み、始めの並べ方35通りの全部で、色違いの3本が続いた3つの場所にいる手を数える。
でたらめな組み方の分は、並びの全部を持って割合を足し進める。乱数は確かめにだけ使う。
"""
import csv
import json
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (rule_lines, back_to_start, AllLines, make_field, field_check, rounded, places, round_half_up, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, PURPLE, INK, LIGHT, GRAY)

SRC = "出典：作成者が置いた架空のデータ（記事3924）"


def f(v, nd=4):
    return round_half_up(float(v), nd)


def together(w, c, need=None):
    """手ごとに、糸 c がひとかたまりか。need を渡すと、c のうち need 本以上が続いた場所にいるか"""
    x = np.sort(w[..., list(c)].astype(int), axis=-1); k = len(c); need = need or k
    return np.any([x[..., i + need - 1] - x[..., i] == need - 1 for i in range(k - need + 1)], axis=0)


def table(n, k, ahead, need=None):
    m = back_to_start(n, ahead); w = places(rule_lines(n, m, ahead)[1:])
    return m, [(c, int(together(w, c, need).sum())) for c in combinations(range(n), k)]


def longest(w, c):
    """1回りをつないでくり返したとき、かたまりが続くいちばん長い手数"""
    t = np.concatenate([together(w, c)] * 2); best = run = 0
    for x in t:
        run = run + 1 if x else 0; best = max(best, run)
    return min(best, len(t) // 2)


def by_text(n, c, m):
    """別の作り：色の文字の並びを組んで、続いた文字を探す"""
    line = ["x" if i in c else "." for i in range(n)]; hit = 0
    for t in range(m):
        if t % 2 == 0:
            line.insert(n // 2, line.pop(0))
        else:
            line.insert((n - 1) // 2, line.pop())
        hit += "x" * len(c) in "".join(line)
    return hit


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as h:
        assert len({len(r) for r in csv.reader(h)}) == 1


def summary(n, k, ahead, need=None):
    m, v = table(n, k, ahead, need); h = np.array([x for _, x in v]); u, c = np.unique(h, return_counts=True)
    side = [f(100 * x / m) for c, x in v if c[-1] - c[0] == k - 1]
    return {"strands": n, "coloured": k, "way": "1つ先へ移す" if ahead else "真ん中へ移す", "at_least_together": need or k, "moves": m, "starts": len(v),
            "least_pct": f(100 * h.min() / m), "most_pct": f(100 * h.max() / m), "never": int((h == 0).sum()), "starts_at_most": int((h == h.max()).sum()),
            "mean_pct": f(100 * h.mean() / m), "moves_and_starts": " ".join(f"{int(a)}手:{int(b)}通り" for a, b in zip(u, c)),
            "side_by_side_starts": " ".join(map(str, side))}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    rows = [summary(n, k, a) for n, k in ((7, 3), (5, 3), (9, 3), (11, 3), (7, 2), (7, 4), (9, 4)) for a in (0, 1)]
    rows += [summary(n, 3, a, 2) for n in (7, 9) for a in (0, 1)]
    out["summary"] = rows; wcsv(RES / "summary.csv", rows)
    for r in rows:
        print(r)
    out["other_way_mismatch"] = sum(by_text(n, c, back_to_start(n)) != x for n, k in ((7, 3), (9, 3), (7, 2), (9, 4)) for c, x in table(n, k, 0)[1])

    # ---- 7本3本：35通りの一覧と、でたらめ60手 ----
    m0, v0 = table(7, 3, 0); m1, v1 = table(7, 3, 1); w0 = places(rule_lines(7, 14)[1:])
    a = AllLines(7); W = places(a.lines); tot = np.zeros(len(a.lines))
    for t, p in enumerate(a.spread(60)):
        if t:
            tot += p / 60
    h = places(make_field()[1][:, 1:61])
    each = []
    for (c, x), (_, y) in zip(v0, v1):
        sim = together(h, c).mean(axis=1) * 100; e = 1.96 * sim.std(ddof=1) / len(sim) ** .5
        each.append({"start": "".join("1" if i in c else "0" for i in range(7)), "places": "・".join(map(str, c)), "rule_moves": x, "rule_pct": f(100 * x / m0),
                     "rule_longest_run": longest(w0, c), "further_moves": y, "further_pct": f(100 * y / m1), "random60_pct": f(100 * tot @ together(W, c)),
                     "random60_field_pct": f(sim.mean()), "random60_field_low": f(sim.mean() - e), "random60_field_high": f(sim.mean() + e),
                     "random60_never_together_pct": f(100 * (sim == 0).mean())})
    out["each_start"] = each; wcsv(DATA / "each_start.csv", each)
    r = np.array([q["random60_pct"] for q in each])
    out["random60"] = {"least_pct": f(r.min()), "most_pct": f(r.max()), "mean_pct": f(r.mean()),
                       "least_starts": [q["places"] for q in each if q["random60_pct"] == r.min()], "most_starts": [q["places"] for q in each if q["random60_pct"] == r.max()],
                       "field_low_high_contains_exact": int(sum(q["random60_field_low"] <= q["random60_pct"] <= q["random60_field_high"] for q in each))}
    out["at_rule"] = {str(k): [q["places"] for q in each if q["rule_moves"] == k] for k in (0, 2, 6)}
    out["together_moves"] = {q["places"]: [int(i) + 1 for i in np.flatnonzero(together(w0, tuple(map(int, q["places"].split("・")))))] for q in each if q["rule_moves"]}
    out["never_in_both"] = [q["places"] for q in each if q["rule_moves"] == 0 and q["further_moves"] == 0]
    out["starts_together_at_0"] = "始めの並びは数えず、1手目〜14手目を数えた。14手目の並びは始めと同じ"
    print(out["random60"], out["at_rule"], out["together_moves"], out["never_in_both"], out["other_way_mismatch"], sep="\n")
    for q in each:
        print(list(q.values()))
    (RES / "a3924_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：4つの並べ方の糸の道 ----
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 4.6), sharey=True); H = places(rule_lines(7, 14)).astype(int)
    for ax, c in zip(axes, ((0, 1, 2), (0, 1, 4), (2, 3, 4), (0, 2, 4))):
        g = together(H, c)
        for t in range(1, 15):
            if g[t]:
                ax.axhspan(t - .5, t + .5, color=ORANGE, alpha=.25, lw=0)
        for s in sorted(range(7), key=lambda s: s in c):
            ax.plot(H[:, s], range(15), color=INK if s in c else LIGHT, lw=3 if s in c else 1.8)
        ax.set_ylim(14.6, -.4); ax.set_xticks(range(7)); ax.set_yticks(range(15)); ax.set_xlabel("場所（左から）")
        ax.set_title(f"始めが場所{c[0]}・{c[1]}・{c[2]}\nかたまる手は{int(g[1:].sum())}手", fontsize=11.5)
    axes[0].set_ylabel("手数")
    fig.legend(handles=[Line2D([], [], color=INK, lw=3, label="色違いの糸"), Line2D([], [], color=LIGHT, lw=2, label="ほかの糸"),
                        plt.Rectangle((0, 0), 1, 1, color=ORANGE, alpha=.25, label="3本がかたまっている手")], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.06))
    fig.tight_layout(); save(fig, "a3924_paths.png", SRC + "。7本を決まりどおりに14手", y=-.08)

    # ---- 図2：35通り ----
    fig, ax = plt.subplots(figsize=(11, 4.6)); o = sorted(each, key=lambda q: (-q["rule_pct"], q["places"])); x = np.arange(35)
    ax.bar(x, [q["rule_pct"] for q in o], color=ORANGE, width=.7, label="決まりどおり（真ん中へ移す、14手）")
    ax.plot(x, [q["further_pct"] for q in o], "D", ms=5, color=PURPLE, clip_on=False, zorder=4, label="1つ先へ移す（10手）")
    ax.plot(x, [q["random60_pct"] for q in o], "o", ms=5, color=BLUE, label="でたらめ（60手）")
    ax.set_xticks(x); ax.set_xticklabels(["\n".join(q["places"].split("・")) for q in o], fontsize=8); ax.set_xlabel("色違いの3本が始めにいた場所")
    ax.set_ylabel("かたまっている手の割合（%）"); ax.set_ylim(0, 56); ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9.5)
    ax.set_title("7本のうち3本：始めの並べ方35通り"); ax.set_xlim(-.7, 34.7); save(fig, "a3924_35_starts.png", SRC, y=-.09)

    # ---- 図3：となり合わせて始めた並べ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    for ax, n in zip(axes, (7, 9)):
        x = np.arange(n - 2)
        for off, way, col in ((-.2, "真ん中へ移す", ORANGE), (.2, "1つ先へ移す", PURPLE)):
            q = next(r for r in rows if (r["strands"], r["coloured"], r["way"], r["at_least_together"]) == (n, 3, way, 3)); v = [float(z) for z in q["side_by_side_starts"].split()]
            ax.bar(x + off, v, .38, color=col, label=way + ("（決まりどおり）" if col == ORANGE else ""))
            for i, z in zip(x, v):
                ax.text(i + off, z + 1, f"{f(z, 1):g}", ha="center", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{i}〜{i + 2}" for i in x]); ax.set_xlabel("となり合わせて始めた場所"); ax.set_title(f"{n}本のうち3本"); ax.set_ylim(0, 74); ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    axes[0].set_ylabel("かたまっている手の割合（%）"); fig.tight_layout(); save(fig, "a3924_side_by_side.png", SRC)


if __name__ == "__main__":
    main()
