"""記事3926：でたらめに組んだひもで、いちばん多く使った糸は平均より何%長く要るか"""
import csv, json
from collections import Counter
from common import *
SRC = "作成者が置いた架空の組みひも（記事3926。乱数の種 3921、20,000本）"
CS = (.5, 1, 2)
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


def crossed(h, spots, stops):
    """ひもごと・糸ごとの、越したか越された回数。返り値 {手数: [ひも, 糸]}"""
    runs, n = h.shape[0], h.shape[2]; c = np.zeros((runs, n), dtype=np.int32); r = np.arange(runs); out = {}
    for t in range(max(stops)):
        i = spots[:, t].astype(int)
        for d in (0, 1): c[r, h[r, t, i + d]] += 1
        if t + 1 in stops: out[t + 1] = c.copy()
    return out


def extra(x, m, c):
    """糸の長さ＝手数＋c×越した回数 として、いちばん長い糸が7本の平均より何%長いか"""
    u = m + c * x; return 100 * (u.max(axis=1) / u.mean(axis=1) - 1)


def short(x, m, c):
    u = m + c * x; return 100 * (1 - u.min(axis=1) / u.mean(axis=1))


def one_side(h, spots, m, seed):
    """上に越す糸だけが長さを使うとき：どちらが上かは1回ごとに半々"""
    runs, n = h.shape[0], h.shape[2]; c = np.zeros((runs, n), dtype=np.int32); r = np.arange(runs); up = np.random.default_rng(list(seed)).integers(0, 2, size=(runs, m))
    for t in range(m): c[r, h[r, t, spots[:, t].astype(int) + up[:, t]]] += 1
    return c


def main():
    fc = check(); MS = (30, 60, 120, 240); s0, h0 = make_field(); X = crossed(h0, s0, MS)
    # 別の作り：始めの200本を、リストと Counter だけで数え直す
    bad = 0
    for k in range(200):
        line, cnt = list(range(7)), Counter()
        for t, i in enumerate(s0[k, :60].tolist()): cnt.update(line[i:i + 2]); line[i], line[i + 1] = line[i + 1], line[i]
        bad += [cnt[q] for q in range(7)] != X[60][k].tolist()
    assert bad == 0
    redo = {}
    for s in range(1, 6):
        a, b = make_field((3926, s), runs=5000); y = crossed(b, a, (60, 240))
        for m in (60, 240):
            for c in CS: redo.setdefault((m, c), []).append(r4(extra(y[m], m, c).mean()))
    s, b = make_field((3926, 6), runs=100_000, moves=60); y = crossed(b, s, (60,))[60]     # 60手だけ、別の種で本数を増やす
    big = {c: band(extra(y, 60, c)) for c in CS}
    main_ = []
    for m in (60, 240):
        for c in CS:
            v = band(extra(X[m], m, c)); f = c / (1 + 2 * c / 7) / (1 / (1 + 2 / 7)); q = extra(X[m], m, c)
            main_.append(dict(moves=m, per_cross=c, longer_pct=v[0], low=v[1], high=v[2], redraw_min=min(redo[m, c]), redraw_max=max(redo[m, c]), q10=r4(q_inv(q, .1)), q90=r4(q_inv(q, .9)), from_formula=r4(extra(X[m], m, 1).mean() * f), shorter_pct=r4(short(X[m], m, c).mean())))
    by_moves = [dict(moves=m, longer_pct=r4(extra(X[m], m, 1).mean()), most_crossed=r4(X[m].max(axis=1).mean()), mean_crossed=r4(2 * m / 7), least_crossed=r4(X[m].min(axis=1).mean())) for m in MS]
    start = [dict(start=k, crossed_60=r4(X[60][:, k].mean()), crossed_240=r4(X[240][:, k].mean())) for k in range(7)]
    ways = [dict(way="主な場（7本）", moves=m, longer_pct=r4(extra(X[m], m, 1).mean())) for m in (60, 240)]
    for name, n, seed, nr in (("同じ場所を続けない（7本）", 7, 9, True), ("5本", 5, 5, False), ("9本", 9, 9, False)):
        s = draw_spots(R(3926, seed), n, 5000, 240, nr); y = crossed(weave(s, n), s, (60, 240)); ways += [dict(way=name, moves=m, longer_pct=r4(extra(y[m], m, 1).mean())) for m in (60, 240)]
    for m in (60, 240):
        y = one_side(h0, s0, m, (3926, 70 + (m == 240)))
        ways += [dict(way="上に越す糸だけが1使う", moves=m, longer_pct=r4(extra(y, m, 1).mean())), dict(way="上に越す糸だけが2使う", moves=m, longer_pct=r4(extra(y, m, 2).mean()))]
    # 決まりどおり：手数でそろえる・越す回数でそろえる
    k = np.abs(np.diff(places(rule_lines(7, 240)).astype(int), axis=0)); rule = []
    for m in (10, 14, 20, 40, 60, 80, 240): x = k[:m].sum(axis=0)[None]; rule.append(dict(moves=m, crossings=3 * m, **{f"longer_{c}": r4(extra(x, m, c)[0]) for c in CS}))
    out = dict(field_check=fc, main=main_, by_moves=by_moves, by_start=start, moves60_100000=big, ways=ways, rule=rule, by_hand=dict(strands_checked=200, different=bad))
    json.dump(out, open(RES / "a3926_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, d in (("main", main_), ("by_moves", by_moves), ("ways", ways), ("rule", rule)): write(RES / f"{name}.csv", list(d[0]), [list(r.values()) for r in d])
    top = {m: np.bincount(X[m].max(axis=1)) for m in (60, 240)}
    write(DATA / "most_crossed_counts.csv", ["most_crossed", "braids_60", "braids_240"], [(i, *(int(top[m][i]) if i < len(top[m]) else 0 for m in (60, 240))) for i in range(len(top[240])) if any(i < len(top[m]) and top[m][i] for m in (60, 240))])

    # 図1：越す分と手数
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(3)
    for d, m, hatch in ((-.2, 60, ""), (.2, 240, "//")):
        g = [r for r in main_ if r["moves"] == m]; y = [r["longer_pct"] for r in g]; ax.bar(x + d, y, .38, color=BLUE, alpha=1 if m == 60 else .55, hatch=hatch, edgecolor="white", label=f"{m}手")
        for a, r in zip(x + d, g): ax.text(a, r["longer_pct"] + .35, f"{round_half_up(r['longer_pct'], 1):.1f}%", ha="center", fontsize=10)
    ax.set_xticks(x, ["半分（0.5）", "主な置き方（1）", "2倍（2）"]); ax.set_xlabel("越す1回に使う長さ（1手で使う長さを1とする）"); ax.set_ylabel("いちばん長い糸が平均より長い分（%）"); ax.set_ylim(0, 15); ax.legend(frameon=False, loc="upper left")
    ax.set_title("でたらめに組んだ7本：手数を4倍にすると、長い分は約半分"); save(fig, "a3926_by_use.png", SRC)

    # 図2：ひもごとの分布
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4), sharey=True, sharex=True); W = 100 / (60 * 9 / 7)   # 60手では回数1つ分、240手では4つ分
    for a, m in zip(axs, (60, 240)):
        q = extra(X[m], m, 1); cnt, e = np.histogram(q, bins=np.arange(100 * (18 - 120 / 7) * 7 / 540 - 1.5 * W if m == 60 else -.0231, 28.5, W)); a.bar(e[:-1], 100 * cnt / len(q), W * .92, align="edge", color=LIGHT); a.axvline(q.mean(), color=BLUE, lw=1.8)
        a.set_title(f"{m}手（青線は平均{round_half_up(q.mean(), 1):.1f}%）", fontsize=12); a.set_xlabel("いちばん長い糸が平均より長い分（%）")
    axs[0].set_ylabel("ひもの割合（%）"); fig.suptitle("ひも1本ごとの散らばり（越す1回に使う長さは1）", fontsize=12.5, y=1.0); save(fig, "a3926_per_braid.png", SRC)

    # 図3：越した回数でそろえる
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); ax.plot(MS, [r["longer_pct"] for r in by_moves], color=BLUE, marker="o", label="でたらめ（1手で1回越す）")
    g = [r for r in rule if r["crossings"] <= 240]; ax.plot([r["crossings"] for r in g], [r["longer_1"] for r in g], color=ORANGE, marker="s", ls=":", label="決まりどおり（1手で3回越す）")
    for r in by_moves: ax.text(r["moves"] + 3, r["longer_pct"] + .35, f"{round_half_up(r['longer_pct'], 1):.1f}%", color=BLUE)
    for r in g: ax.text(r["crossings"] + (3 if r["longer_1"] else -21), r["longer_1"] + .35, f"{round_half_up(r['longer_1'], 1):.1f}%", color=ORANGE)
    ax.set_xlim(0, 262); ax.set_ylim(0, 12.5); ax.set_xticks([0, 30, 60, 120, 180, 240]); ax.set_xlabel("越した回数"); ax.set_ylabel("いちばん長い糸が平均より長い分（%）"); ax.legend(frameon=False); ax.set_title("越した回数をそろえても、決まりどおりのほうが小さい"); save(fig, "a3926_by_crossings.png", SRC)


if __name__ == "__main__":
    main()
