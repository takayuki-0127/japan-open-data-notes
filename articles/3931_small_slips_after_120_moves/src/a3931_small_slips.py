"""3931 1手ごとに小さな割合で移す場所を間違えたひもで、120手のあとに正しい場所にいる糸の割合"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
R = lambda *k: np.random.default_rng(list(k))


def band(x, k=1.0):
    """平均と、平均±1.96×標準誤差"""
    x = np.asarray(x, float) * k; e = 1.96 * x.std(ddof=1) / len(x) ** 0.5
    return [r4(x.mean()), r4(x.mean() - e), r4(x.mean() + e)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(no, obj):
    got = rounded(field_check())
    obj = {"no": no, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{no}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
NO, NS, L = 3931, (5, 7, 9), 120
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
WAYS = {"1つ手前と1つ先が半々（主な場）": (-1, 1), "1つ手前だけ": (-1,), "1つ先だけ": (1,), "1手飛ばす": (None,)}


def perm(n, side, k):
    """side の端の糸を k だけずらして移す1手。k が None なら移さない"""
    return np.arange(n) if k is None else carry(n, *goal(n, side, k))


def by_strand(n, rate, moves, kinds):
    """足し算：糸1本ずつの場所を追う。moves 手目に、間違えないひもと同じ場所にいる糸の割合（%）"""
    p, ref = np.eye(n), np.eye(n)                           # [場所, 糸]
    for t in range(moves):
        p = (1 - rate) * p[perm(n, t % 2, 0)] + sum(rate / len(kinds) * p[perm(n, t % 2, k)] for k in kinds); ref = ref[perm(n, t % 2, 0)]
    return float(100 * (p * ref).sum() / n)


def whole(A, rate, moves, kinds):
    """足し算：全部の並びを追う。返り値：正しい場所の糸の割合（%）と、全部の糸が正しい場所のひもの割合（%）"""
    n = A.n; ref = rule_lines(n, moves)[-1]; p = A.start(); mv = {(s, k): A.move(perm(n, s, k)) for s in (0, 1) for k in (0,) + tuple(kinds)}
    for t in range(moves):
        q = np.zeros_like(p)
        for k, w in [(0, 1 - rate)] + [(k, rate / len(kinds)) for k in kinds]: q[mv[t % 2, k]] += w * p
        p = q
    ok = A.lines == ref
    return [r4(100 * p @ ok.mean(axis=1)), r4(100 * p @ ok.all(axis=1))]


def draw(n, seed, rate, runs=4000):
    """くり返し：1本ずつ、間違える手と向きを引く。ひもごとの正しい場所の糸の割合"""
    rng = R(*seed); ref = rule_lines(n, L)[-1]; o = []
    for _ in range(runs):
        e = {int(k): int(rng.choice((-1, 1))) for k in np.flatnonzero(rng.random(L) < rate)}; o.append((rule_lines(n, L, slips=e)[-1] == ref).mean())
    return np.array(o)


def draw_all(n, seed, rate, runs, kinds):
    """くり返しの別の作り：runs 本を1手ずつまとめて進める。返り値：正しい場所の糸の割合と、間違いの回数（ひもごと）"""
    rng = R(*seed); line = np.tile(np.arange(n), (runs, 1)); ref = rule_lines(n, L)[-1]; c = np.zeros(runs, int)
    for t in range(L):
        bad = rng.random(runs) < rate; which = rng.integers(0, len(kinds), runs); new = line[:, perm(n, t % 2, 0)]
        for j, k in enumerate(kinds):
            x = bad & (which == j); new[x] = line[x][:, perm(n, t % 2, k)]
        line = new; c += bad
    return (line == ref).mean(axis=1), c


def one_slip(n, kinds):
    """1回だけ間違えたときに、120手目で場所のずれる糸の本数（間違える手の全部と、間違え方の全部）"""
    ref = rule_lines(n, L)[-1]; o = []
    for t in range(L):
        for k in kinds: o.append(int((rule_lines(n, L, slips=None if k is None else {t: k}, skips=(t,) if k is None else ())[-1] != ref).sum()))
    return sorted(set(o))


def main():
    AL = {n: AllLines(n) for n in NS}; half, skip = WAYS["1つ手前と1つ先が半々（主な場）"], WAYS["1手飛ばす"]
    main_ = {n: {f"{i}%": dict(zip(("strand_pct", "whole_pct"), whole(AL[n], i / 100, L, half))) for i in (1, 2)} for n in NS}
    skip_ = {n: {f"{i}%": dict(zip(("strand_pct", "whole_pct"), whole(AL[n], i / 100, L, skip))) for i in (1, 2)} for n in NS}
    same = all(main_[n][f"{i}%"]["strand_pct"] == r4(by_strand(n, i / 100, L, half)) and skip_[n][f"{i}%"]["strand_pct"] == r4(by_strand(n, i / 100, L, skip)) for n in NS for i in (1, 2))
    drawn = {}
    for n in NS:
        drawn[n] = {}
        for i in (1, 2):
            x = draw(n, (NO, n, i), i / 100); big = [draw_all(n, (393100 + s, n, i), i / 100, 4000, half) for s in range(1, 6)]; y, c = (np.concatenate(z) for z in zip(*big))
            drawn[n][f"{i}%"] = {"strand_pct": band(x, 100), "whole_pct": band(x == 1, 100), "redo_strand_pct": [r4(100 * z[0].mean()) for z in big], "pooled_20000_strand_pct": band(y, 100), "pooled_20000_whole_pct": band(y == 1, 100),
                                 "slip_but_all_right_pct": band((y == 1) & (c > 0), 100), "mean_slips": r4(c.mean())}
    drawn_skip = {n: {f"{i}%": band(draw_all(n, (NO, n, i, 7), i / 100, 20_000, skip)[0], 100) for i in (1, 2)} for n in NS}
    ways = {k: {f"{i}%": {n: r4(by_strand(n, i / 100, L, v)) for n in NS} for i in (1, 2)} for k, v in WAYS.items()}
    more = {k: {f"{i}%": {n: r4(by_strand(n, i / 100, L, WAYS[k])) for n in (11, 15)} for i in (1, 2)} for k in (list(WAYS)[0], "1手飛ばす")}
    rates = {f"{i}%": {n: r4(by_strand(n, i / 100, L, half)) for n in NS} for i in (.5, 1, 2, 5)}
    moves = {m: {n: r4(by_strand(n, .01, m, half)) for n in NS} for m in (60, 120, 240)}
    slip1 = {"移す場所のずれ": {n: one_slip(n, half) for n in NS}, "1手飛ばす": {n: one_slip(n, skip) for n in NS}}
    dump(NO, {"main": main_, "skip_a_move": skip_, "two_sums_equal": same, "drawn_4000": drawn, "drawn_skip_20000": drawn_skip, "no_slip_pct": {f"{i}%": r4(100 * (1 - i / 100) ** L) for i in (1, 2)}, "ways": ways, "more_strands": more, "rates": rates, "moves_at_1pct": moves,
              "strands_moved_by_one_slip": slip1, "limit_pct": {n: r4(100 / n) for n in NS}})
    write_csv(RES / "by_way.csv", ["間違え方", "割合", "手数", "5本：正しい場所の糸の%", "7本：正しい場所の糸の%", "9本：正しい場所の糸の%"],
              [[k, i, L, *v[i].values()] for k, v in ways.items() for i in v] + [["1つ手前と1つ先が半々", i, L, *v.values()] for i, v in rates.items() if i in ("0.5%", "5%")] + [["1つ手前と1つ先が半々", "1%", m, *v.values()] for m, v in moves.items() if m != L])
    write_csv(DATA / "strand_or_whole.csv", ["間違え方", "割合", "糸の本数", "正しい場所の糸の%", "全部の糸が正しい場所のひもの%"], [[k, i, n, *d[n][i].values()] for k, d in (("1つ手前と1つ先が半々", main_), ("1手飛ばす", skip_)) for i in ("1%", "2%") for n in NS])

    # 図1：間違え方で向きが変わる
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); p = np.arange(3)
    for ax, d, c, name in ((axs[0], main_, ORANGE, "移す場所が1つずれる"), (axs[1], skip_, PURPLE, "1手飛ばす")):
        for j, i in enumerate(("1%", "2%")):
            v = [d[n][i]["strand_pct"] for n in NS]; ax.bar(p + (j - .5) * .38, v, .36, color=c, alpha=1 if j == 0 else .5, label=f"1手ごとに{i}")
            for q, u in zip(p, v): ax.text(q + (j - .5) * .38, u + 1.2, t1(u), ha="center", fontsize=10.5)
        ax.set_xticks(p); ax.set_xticklabels([f"{n}本" for n in NS]); ax.set_ylim(0, 100); ax.set_title(name); ax.legend(frameon=False, loc="upper left", ncol=2); ax.set_xlabel("ひもの糸の本数")
    axs[0].set_ylabel("120手のあとに正しい場所にいる糸（%）"); fig.suptitle("糸が多いほど高いか低いかは、間違え方で変わる", y=.97, fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_two_kinds.png", SRC + "。決まりどおりの組み方（1手で越すのは5本2回・7本3回・9本4回）。足し算の値で、散らばりの幅はない")

    # 図2：糸で割るか、ひもで割るか
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); w = .2
    for j, (i, key, lab) in enumerate((("1%", "strand_pct", "1%：正しい場所の糸"), ("1%", "whole_pct", "1%：全部の糸が正しいひも"), ("2%", "strand_pct", "2%：正しい場所の糸"), ("2%", "whole_pct", "2%：全部の糸が正しいひも"))):
        v = [main_[n][i][key] for n in NS]; ax.bar(p + (j - 1.5) * w, v, w * .93, color=ORANGE if key == "strand_pct" else "white", edgecolor=ORANGE, hatch=None if key == "strand_pct" else "//", alpha=1 if i == "1%" else .55, label=lab)
        for q, u in zip(p, v): ax.text(q + (j - 1.5) * w, u + 1, t1(u), ha="center", fontsize=9.5)
    ax.set_xticks(p); ax.set_xticklabels([f"{n}本のひも" for n in NS]); ax.set_ylim(0, 108); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper left")
    ax.set_title("糸で割ると本数で変わり、ひもで割るとほとんど変わらない"); save(fig, f"a{NO}_strand_or_whole.png", SRC + "。移す場所が1つずれる間違い、120手。足し算の値")

    # 図3：間違いの割合と手数
    ts = list(range(0, 241, 10)); fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, i in zip(axs, (1, 2)):
        for n, ls in ((9, "--"), (7, "-"), (5, ":")):
            v = [by_strand(n, i / 100, t, half) for t in ts]; ax.plot(ts, v, color=ORANGE, ls=ls, lw=2.6, label=f"{n}本"); ax.plot(120, v[12], "o", color=ORANGE, ms=6)
        ax.axvline(120, color=GRAY, lw=.8); ax.set_title(f"1手ごとに{i}%で場所がずれる"); ax.set_xlabel("手数"); ax.set_ylim(0, 104); ax.set_xlim(0, 242); ax.legend(frameon=False)
    axs[0].set_ylabel("正しい場所にいる糸（%）"); fig.tight_layout(); save(fig, f"a{NO}_by_moves.png", SRC + "。足し算の値。丸は120手")


if __name__ == "__main__":
    main()
