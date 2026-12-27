"""記事3925：ひもの始めと終わりの端を同じ場所どうしでつないだとき、糸が1つの長い輪になる割合"""
import csv, json
from itertools import product
from common import *
SRC = "作成者が置いた架空の組みひも（記事3925。決まりどおりは1回り分の数え上げ、でたらめは並びごとの足し算で、乱数なし）"
r4 = lambda v: round_half_up(float(v), 4)
R = lambda *k: np.random.default_rng(list(k))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def band(x, k=1.0):
    """平均と、平均±1.96×標準誤差"""
    x = np.asarray(x, float) * k; e = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [r4(x.mean()), r4(x.mean() - e), r4(x.mean() + e)]


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return dict(expected=FIELD_EXPECTED, got=got, all_equal=got == FIELD_EXPECTED)


def loops(line):
    """別の作り：1本の並びを、場所から場所へ1つずつたどって輪に分ける"""
    seen, out = set(), []
    for s in range(len(line)):
        if s in seen: continue
        o, k = [], s
        while k not in seen: seen.add(k); o.append(k); k = int(line[k])
        out.append(o)
    return out


def lines_to(n, a, b):
    """左端の糸を場所 a へ、右端の糸を場所 b へ、を交互にくり返し、偶数の手で始めの並びに戻るまでの記録"""
    line, out = np.arange(n), []
    for t in range(10 ** 5):
        line = line[carry(n, t % 2, b if t % 2 else a)]; out.append(line)
        if t % 2 and (line == np.arange(n)).all(): return np.array(out)


def rule_row(n, ahead):
    L = back_to_start(n, ahead); r = rings(rule_lines(n, L, ahead)[1:])
    assert r.tolist() == [len(loops(x)) for x in rule_lines(n, L, ahead)[1:]]
    cross = goal(n, 0, ahead)[1]; assert cross == n - 1 - goal(n, 1, ahead)[1]
    return dict(n=n, ahead=ahead, moves=L, cross=cross, one=int((r == 1).sum()), pct=r4(100 * (r == 1).mean()), mean_rings=r4(r.mean()), rings=r.tolist())


def main():
    fc = check()
    rule = [rule_row(n, k) for k in (0, 1) for n in (5, 7, 8, 9, 11)]
    get = lambda n, k=0: next(x for x in rule if x["n"] == n and x["ahead"] == k)
    # 移す先を全部試す（1本につながる組だけ）
    allto = []
    for n in (7, 9):
        for a in range(1, n):
            for b in range(0, min(a, n - 2) + 1):
                r = rings(lines_to(n, a, b)); allto.append((n, a, n - 1 - b, len(r), int((r == 1).sum()), r4(100 * (r == 1).mean())))
    alls = {n: dict(ways=len(v), low=min(v), high=max(v), median=r4(np.median(v)), zero=sum(x == 0 for x in v)) for n in (7, 9) for v in [[x[5] for x in allto if x[0] == n]]}
    # でたらめ：足し算
    M = (10, 20, 30, 60, 120, 240); rnd, curve, same = [], {}, {}
    for n in (5, 7, 8, 9):
        A = AllLines(n); g = rings(A.lines); one, mean = [], []
        for p in A.spread(241): one.append(100 * float(p @ (g == 1))); mean.append(float(p @ g))
        curve[n] = one
        rnd += [dict(n=n, moves=m, both=r4((one[m] + one[m + 1]) / 2), even=r4(one[m]), odd=r4(one[m + 1]), mean_rings=r4((mean[m] + mean[m + 1]) / 2), far=r4(100 / n)) for m in M]
        # 決まりどおり1回りと、越す回数を1手ずつそろえる
        x = get(n); same[n] = dict(cross_each=x["cross"], last=x["cross"] * x["moves"], pct=r4(np.mean([one[x["cross"] * t] for t in range(1, x["moves"] + 1)])))
    # 別の作り：5本で8手・9手の選び方を全部並べる
    hand = {}
    for m in (8, 9):
        s = np.array(list(product(range(4), repeat=m)), dtype=np.int8); e = weave(s, 5)[:, -1]
        c = sum(len(loops(x)) == 1 for x in e); hand[m] = dict(ways=len(s), one=c, pct=r4(100 * c / len(s)), added=r4(curve[5][m])); assert hand[m]["pct"] == hand[m]["added"]
    # 手数でそろえる：決まりどおりを60手・61手で止めたときの輪の数
    at60 = {n: [int(rings(rule_lines(n, m)[-1:])[0]) for m in (60, 61)] for n in (7, 9)}
    # 場で数えた値・作り直し・同じ場所を続けない
    cnt = lambda h: np.concatenate([rings(h[:, t]) == 1 for t in (60, 61)])
    field = band(cnt(make_field()[1]), 100)
    redo = [band(cnt(make_field((3925, s), moves=61)[1]), 100)[0] for s in range(1, 6)]
    norep = {n: band(cnt(weave(draw_spots(R(3925, 9, n), n, 20000, 61, True), n)), 100) for n in (7, 9)}
    ex = {m: loops(rule_lines(7, m)[-1]) for m in range(1, 15)}

    out = dict(field_check=fc, rule=rule, random=rnd, same_crossings=same, rule_rings_at_60_61=at60, all_targets=alls, field_7_60_61=field, redraw_7=redo, redraw_range=[min(redo), max(redo)], no_repeat=norep, by_hand_5=hand, rings_7_rule={k: ["→".join(map(str, o + o[:1])) for o in v] for k, v in ex.items()})
    json.dump(out, open(RES / "a3925_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "random_by_moves.csv", list(rnd[0]), [list(r.values()) for r in rnd])
    write(RES / "all_targets.csv", ["strands", "left_crosses", "right_crosses", "moves", "one_ring_stops", "one_ring_pct"], allto)
    write(DATA / "rule_rings_by_stop.csv", ["stop_at", "strands7_rings", "strands9_rings"], [(t + 1, get(7)["rings"][t] if t < 14 else "", get(9)["rings"][t]) for t in range(18)])

    # 図1：糸の道と輪
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.8), gridspec_kw=dict(width_ratios=(3, 6)))
    for a, m in zip(ax, (3, 6)):
        w = places(rule_lines(7, m)); mine = set(ex[m][0])
        for k in sorted(range(7), key=lambda k: k in mine):
            a.plot(range(m + 1), w[:, k], color=INK if k in mine else LIGHT, lw=2.4, marker="o", ms=3)
        for i in range(7):
            a.text(-0.12, i, str(i), ha="right", va="center"); a.text(m + 0.12, i, str(i), ha="left", va="center")
        a.set_xlim(-0.6, m + 0.6); a.invert_yaxis(); a.set_xticks(range(m + 1)); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("手数")
        a.set_title(f"{m}手で止める：輪は{len(ex[m])}つ", fontsize=12)
    fig.suptitle("決まりどおり7本。左右の同じ番号の場所をつなぐ（太線は、場所0を通る輪の糸）", fontsize=12.5, y=1.0)
    save(fig, "a3925_paths.png", SRC)

    # 図2：本数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); x = np.arange(3); W = .27; ns = (7, 8, 9)
    for d, col, lab, v in ((-W, ORANGE, "決まりどおり（1回りのどこかで止める）", [get(n)["pct"] for n in ns]), (0, PURPLE, "1つ先に移す（1回りのどこかで止める）", [get(n, 1)["pct"] for n in ns]), (W, BLUE, "でたらめ（60手と61手を半分ずつ）", [next(r["both"] for r in rnd if r["n"] == n and r["moves"] == 60) for n in ns])):
        ax.bar(x + d, v, W, color=col, label=lab)
        for i, q in enumerate(v): ax.text(i + d, q + 1, f"{round_half_up(q, 1):.1f}", ha="center", fontsize=9.5, zorder=6, bbox=dict(fc="white", ec="none", pad=.8))
    ax.plot([], [], color=INK, ls=":", label="100÷本数（でたらめの手数を増やした先）")
    for i, n in enumerate(ns): ax.plot([i - .42, i + .42], [100 / n] * 2, color=INK, ls=":")
    ax.set_xticks(x, [f"{n}本" for n in ns]); ax.set_ylim(0, 100); ax.set_ylabel("1つの輪になる割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title("決まりどおりが高いのは7本と9本。8本や、1つ先に移す9本では0%"); save(fig, "a3925_by_strands.png", SRC)

    # 図3：越す回数ごと
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for a, n in zip(ax, (7, 9)):
        g = get(n); K = 120; ev = range(0, K + 1, 2)
        a.plot(ev, [curve[n][t] for t in ev], color=BLUE, label="でたらめ（越す回数が偶数）")
        a.plot(range(1, K, 2), [curve[n][t] for t in range(1, K, 2)], color=BLUE, ls=":", label="でたらめ（奇数。いつも0%）")
        c = [g["cross"] * (t + 1) for t in range(g["moves"])]; yes = [q == 1 for q in g["rings"]]
        a.plot([p for p, y in zip(c, yes) if y], [100] * sum(yes), "o", color=ORANGE, label="決まりどおり：1つの輪になる手"); a.plot([p for p, y in zip(c, yes) if not y], [0] * (len(c) - sum(yes)), "o", mfc="white", color=ORANGE, label="決まりどおり：ならない手", zorder=5)
        a.set_title(f"{n}本"); a.set_xlabel("越した回数"); a.set_ylim(-4, 108)
    ax[0].set_ylabel("1つの輪になる割合（%）"); ax[0].legend(frameon=False, fontsize=9, loc="center right")
    fig.suptitle("越した回数でそろえて並べる（決まりどおりの1手は、7本で3回・9本で4回越す）", fontsize=12.5, y=1.0); save(fig, "a3925_by_crossings.png", SRC)


if __name__ == "__main__":
    main()
