"""記事3928：でたらめに組んだひもで、一度も越し合っていない糸の組の数"""
import csv, json
from itertools import product
from common import *
SRC = "作成者が置いた架空の組みひも（記事3928。2本の場所の足し算で、乱数なし）"
SRC2 = "作成者が置いた架空の組みひも（記事3928。乱数の種 3921、20,000本）"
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


def unmet_exact(n, last):
    """2本の場所の組だけを追う足し算。となりどうしの2本が入れかわったら外す。返り値 [手数]→ 始めの場所の組ごとの、まだ越し合わない割合"""
    p = np.zeros((n, n, n, n)); out = []
    for i in range(n):
        for j in range(i + 1, n): p[i, j, i, j] = 1
    for t in range(last + 1):
        out.append(p.sum(axis=(2, 3))); q = np.zeros_like(p)
        for i in range(n):
            for j in range(i + 1, n):
                for s in range(n - 1):
                    a = s + 1 if i == s else s if i == s + 1 else i; b = s + 1 if j == s else s if j == s + 1 else j
                    if a < b: q[:, :, a, b] += p[:, :, i, j] / (n - 1)
        p = q
    return out


def unmet(h, m):
    """ひもごとに、m 手までに一度も左右が入れかわらなかった糸の組の数"""
    w = places(h[:, :m + 1]); n = w.shape[2]
    return sum((w[:, :, i] < w[:, :, j]).all(axis=1).astype(int) for i in range(n) for j in range(i + 1, n))


def main():
    fc = check(); MS = (20, 40, 80); E = {n: unmet_exact(n, 240) for n in (5, 7, 9)}; tot = {n: np.array([e.sum() for e in E[n]]) for n in E}; pairs = {n: n * (n - 1) // 2 for n in E}
    h = make_field()[1]; main_, field = [], {m: unmet(h, m) for m in (*MS, 120, 160, 240)}
    redo = {m: [] for m in MS}
    for s in range(1, 6):
        g = make_field((3928, s), runs=5000, moves=80)[1]
        for m in MS: redo[m].append(r4(unmet(g, m).mean()))
    for m in MS:
        v = field[m]; b = band(v); main_.append(dict(moves=m, left=r4(tot[7][m]), pct=r4(100 * tot[7][m] / 21), field=b[0], low=b[1], high=b[2], redraw_min=min(redo[m]), redraw_max=max(redo[m]), q10=int(q_inv(v, .1)), q90=int(q_inv(v, .9)), none_left_pct=r4(100 * (v == 0).mean())))
    later = [dict(moves=m, left=r4(tot[7][m]), none_left_pct=r4(100 * (field[m] == 0).mean())) for m in (120, 160, 240)]
    gap = [dict(gap=g, pairs=7 - g, **{f"pct_{m}": r4(100 * np.mean([E[7][m][i, i + g] for i in range(7 - g)])) for m in MS}) for g in range(1, 7)]
    nr = weave(draw_spots(R(3928, 9), 7, 20000, 80, True), 7); norep = {m: band(unmet(nr, m)) for m in MS}
    strands = [dict(strands=n, pairs=pairs[n], **{k: v for m in MS for k, v in ((f"left_{m}", r4(tot[n][m])), (f"pct_{m}", r4(100 * tot[n][m] / pairs[n])))}) for n in (5, 7, 9)]
    # 決まりどおり：1手で3回越す。越す回数と手数の両方で並べる
    rl = rule_lines(7, 14)[None]; rule = [dict(moves=m, crossings=3 * m, rule_left=int(unmet(rl, m)[0]), random_same_crossings=r4(tot[7][3 * m]), random_same_moves=r4(tot[7][m])) for m in range(0, 8)]
    need = {n: next(m for m in range(1, 50) if unmet(rule_lines(n, m)[None], m)[0] == 0) for n in (5, 7, 9)}
    # 別の作り：7本で6手の選び方46,656通りを全部並べる
    s = list(product(range(6), repeat=6)); c = 0
    for w in s:
        line, met = list(range(7)), set()
        for i in w: met.add(frozenset(line[i:i + 2])); line[i], line[i + 1] = line[i + 1], line[i]
        c += 21 - len(met)
    hand = dict(ways=len(s), mean=r4(c / len(s)), added=r4(tot[7][6])); assert hand["mean"] == hand["added"]

    out = dict(field_check=fc, main=main_, later=later, by_gap=gap, no_repeat=norep, by_strands=strands, rule=rule, rule_moves_until_none={str(k): v for k, v in need.items()}, by_hand=hand)
    json.dump(out, open(RES / "a3928_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, d in (("main", main_), ("by_gap", gap), ("by_strands", strands), ("rule_vs_random", rule)): write(RES / f"{name}.csv", list(d[0]), [list(r.values()) for r in d])
    cnt = {m: np.bincount(field[m], minlength=22) for m in MS}
    write(DATA / "left_pairs_counts.csv", ["pairs_left"] + [f"braids_{m}" for m in MS], [(k, *(int(cnt[m][k]) for m in MS)) for k in range(22)])

    # 図1：越した回数ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); ax.plot(range(121), tot[7][:121], color=BLUE, label="でたらめ（1手で1回越す）")
    ax.plot([r["crossings"] for r in rule], [r["rule_left"] for r in rule], color=ORANGE, marker="o", label="決まりどおり（1手で3回越す。7手で0組）")
    ax.plot(MS, [norep[m][0] for m in MS], "s", color=GREEN, label="でたらめ（同じ場所を続けない）")
    for m in MS: ax.plot(m, tot[7][m], "o", color=BLUE); ax.text(m + 1.5, tot[7][m] + .5, f"{round_half_up(tot[7][m], 1):.1f}組", color=BLUE)
    ax.set_xlim(0, 121); ax.set_ylim(0, 22); ax.set_xlabel("越した回数"); ax.set_ylabel("一度も越し合っていない組（21組のうち）"); ax.legend(frameon=False)
    ax.set_title("7本のひも：でたらめに80回越しても、平均2.3組が残る"); save(fig, "a3928_by_crossings.png", "作成者が置いた架空の組みひも（記事3928。線は足し算、四角は乱数の種 3928 の20,000本）")

    # 図2：始めの離れ方
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = np.arange(1, 7)
    for m, mk, ls in zip(MS, "os^", ("-", "--", ":")):
        y = [g[f"pct_{m}"] for g in gap]; ax.plot(x, y, color=BLUE, marker=mk, ls=ls, label=f"{m}手")
        for a, b in zip(x, y): ax.text(a, b + 2.5, f"{round_half_up(b, 1):.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["1つ\n（隣どうし）", "2つ", "3つ", "4つ", "5つ", "6つ\n（両端）"]); ax.set_ylim(0, 100); ax.set_xlabel("始めに何場所離れていたか"); ax.set_ylabel("まだ越し合っていない割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("離れて始めた2本ほど、越し合わないまま残りやすい（でたらめ、7本）"); save(fig, "a3928_by_gap.png", SRC, y=-0.09)

    # 図3：ひもごとの分布
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.7), sharey=True)
    for a, m, r in zip(ax, MS, main_):
        a.bar(range(22), 100 * cnt[m] / 20000, color=LIGHT); a.axvline(r["field"], color=BLUE, lw=1.8); a.set_title(f"{m}手（青線は平均{round_half_up(r['field'], 1):.1f}組）", fontsize=11.5); a.set_xlabel("残っている組の数"); a.set_xticks(range(0, 22, 5))
    ax[0].set_ylabel("ひもの割合（%）"); fig.suptitle("ひも1本ごとの、一度も越し合っていない組の数", fontsize=12.5, y=1.02); save(fig, "a3928_per_braid.png", SRC2, y=-0.07)


if __name__ == "__main__":
    main()
