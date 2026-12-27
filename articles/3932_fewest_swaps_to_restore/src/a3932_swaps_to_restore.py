"""3932 でたらめに組んだ7本を、もとの並びに戻す最少の入れかえの回数"""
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
NO, MS = 3932, (10, 20, 40, 80)
SRC = f"作成者が置いた架空のデータ（記事{NO}、共通の場の乱数の種 {FIELD_SEED}）"


def pairs_reversed(n, moves, no_repeat=False):
    """足し算の別の作り：2本の組ごとに場所だけを追い、左右が逆になっている割合を全部の組で足す。返り値は 0〜moves 手の平均の回数"""
    P = [(a, b) for a in range(n) for b in range(n) if a != b]; no = {q: k for k, q in enumerate(P)}
    mv = lambda x, s: s + 1 if x == s else s if x == s + 1 else x
    to = np.array([[no[mv(a, s), mv(b, s)] for a, b in P] for s in range(n - 1)]); rev = np.array([a > b for a, b in P])
    p = np.zeros(len(P)); p[~rev] = 1.0                      # 左右が正しい組を1つずつ置く
    out = [0.0]; by = None                                   # by[s]：前の手の場所が s だった分
    for t in range(moves):
        if by is None or not no_repeat:
            new = np.array([p[to[s]] / (n - 1) for s in range(n - 1)])
        else:
            tot = by.sum(axis=0); new = np.array([(tot - by[s])[to[s]] / (n - 2) for s in range(n - 1)])
        by, p = new, new.sum(axis=0); out.append(float(p[rev].sum()))
    return out


def sort_count(line):
    """実際に、となりどうしで逆の所を入れかえていき、もとに戻るまでの回数"""
    v, c = list(line), 0
    while True:
        bad = [i for i in range(len(v) - 1) if v[i] > v[i + 1]]
        if not bad: return c
        i = bad[0]; v[i], v[i + 1] = v[i + 1], v[i]; c += 1


def fewest_by_search(A):
    """もとの並びから1回ずつ入れかえて広げ、全部の並びに何回で着くかを調べる（最少の回数を探して確かめる）"""
    d = np.full(len(A.lines), -1); d[0] = 0; now = np.array([0]); k = 0
    while len(now):
        k += 1; nxt = np.unique(np.concatenate([a[now] for a in A.after])); now = nxt[d[nxt] < 0]; d[now] = k
    return d


def main():
    h = make_field()[1]; A = AllLines(7); b = swaps_back(A.lines); anyb = 7 - rings(A.lines); L = 200
    P = list(A.spread(L)); mean = np.array([p @ b for p in P])

    def ends(p):
        c = np.cumsum(np.bincount(b, p)); return [int(np.argmax(c >= q - 1e-12)) for q in (.1, .9)]
    main_ = {m: {"swaps": r4(mean[m]), "pct_of_moves": r4(100 * mean[m] / m), "p10_p90": ends(P[m]), "drawn": band(swaps_back(h[:, m])),
                 "any_two": r4(P[m] @ anyb), "any_two_pct_of_moves": r4(100 * (P[m] @ anyb) / m)} for m in MS}
    dist = {m: np.bincount(b, P[m], minlength=22) * 100 for m in MS}
    redo = {m: [] for m in MS}
    for s in range(1, 6):
        g = make_field((NO, s), runs=5000, moves=80)[1]
        for m in MS: redo[m].append(r4(swaps_back(g[:, m]).mean()))
    f = {m: swaps_back(h[:, m]) for m in MS}
    same = {"80_fewer_than_40_pct": band(f[80] < f[40], 100), "80_equal_40_pct": band(f[80] == f[40], 100), "40_fewer_than_20_pct": band(f[40] < f[20], 100),
            "80_at_most_6_pct": band(f[80] <= 6, 100), "80_at_most_6_count_pct": r4(dist[80][:7].sum())}
    size = {}
    for n in (5, 9):
        v = pairs_reversed(n, 80); B = AllLines(n); c = n - rings(B.lines); o = {t: float(p @ c) for t, p in enumerate(B.spread(80)) if t in MS}
        size[n] = {"swaps": {m: r4(v[m]) for m in MS}, "pct_of_moves": {m: r4(100 * v[m] / m) for m in MS}, "limit": n * (n - 1) / 4, "any_two": {m: r4(o[m]) for m in MS}}
    g = weave(draw_spots(R(NO, 9), 7, 20_000, 80, True), 7); nr = pairs_reversed(7, 80, True)
    norep = {m: {"swaps": r4(nr[m]), "pct_of_moves": r4(100 * nr[m] / m), "drawn": band(swaps_back(g[:, m]))} for m in MS}
    rule = swaps_back(rule_lines(7, 80)).tolist()
    pr = np.array(pairs_reversed(7, L)); srch = fewest_by_search(A)
    check = {"pair_sum_equal_9_digits": bool((np.abs(pr - mean) < 1e-9).all()), "search_equal_all_5040": bool((srch == b).all()),
             "sorted_2000_equal": bool(all(sort_count(x) == y for x, y in zip(h[:2000, 80].tolist(), swaps_back(h[:2000, 80]).tolist()))), "farthest": int(b.max())}
    dump(NO, {"main": main_, "redo_5000": redo, "same_string": same, "size": size, "no_repeat": norep, "rule_swaps_by_move": rule[:15], "rule_at": {m: rule[m] for m in MS},
              "limit": 10.5, "moves_to_95pct": int(np.argmax(mean >= .95 * 10.5)), "moves_to_99pct": int(np.argmax(mean >= .99 * 10.5)), "check": check,
              "same_60_crossings": {"rule_20_moves": rule[20], "random_60_moves": r4(mean[60])}})
    write_csv(RES / "by_way.csv", ["組み方", "手数", "戻す最少の回数（平均）", "手数の何%"],
              [["7本・でたらめ（主な場）", m, main_[m]["swaps"], main_[m]["pct_of_moves"]] for m in MS] + [["7本・離れた2本も入れかえてよい", m, main_[m]["any_two"], main_[m]["any_two_pct_of_moves"]] for m in MS] +
              [["7本・同じ場所を続けない", m, norep[m]["swaps"], norep[m]["pct_of_moves"]] for m in MS] + [[f"{n}本・でたらめ", m, v["swaps"][m], v["pct_of_moves"][m]] for n, v in size.items() for m in MS] +
              [["7本・決まりどおり（1手で3回越す）", m, rule[m], r4(100 * rule[m] / m)] for m in MS])
    write_csv(DATA / "swaps_distribution.csv", ["戻す回数", "10手の割合（%）", "20手の割合（%）", "40手の割合（%）", "80手の割合（%）"], [[k] + [r4(dist[m][k]) for m in MS] for k in range(22)])
    write_csv(DATA / "swaps_by_moves.csv", ["手数", "でたらめ（平均の回数）", "決まりどおり（回数）"], [[t, r4(mean[t]), rule[t]] for t in range(81)])

    # 図1：手数と戻す回数
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); x = np.arange(81)
    ax.plot(x, rule, color=ORANGE, lw=1.4, label="決まりどおり（1手で3回越す）"); ax.plot(x, mean[:81], color=BLUE, lw=3, label="でたらめ（1手で1回越す。平均）")
    ax.plot(x[:22], x[:22], color=INK, ls=":", label="手数と同じ回数")
    for m in MS: ax.plot(m, mean[m], "o", color=BLUE, ms=7); ax.text(m + .6, mean[m] - 1.45, f"{t1(mean[m])}回", fontsize=11, bbox=dict(fc="white", ec="none", pad=.6, alpha=.85))
    ax.set_xlim(0, 86); ax.set_ylim(0, 25); ax.set_xlabel("組んだ手数"); ax.set_ylabel("もとの並びに戻す最少の回数"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=3, columnspacing=1.2, handlelength=1.6)
    ax.set_title("でたらめに組むと、戻す回数は手数ほどには増えない"); save(fig, f"a{NO}_swaps_by_moves.png", SRC + "。でたらめの線は足し算の値。戻すときは、となりどうしを1回入れかえるごとに1回と数える")

    # 図2：分かれ方
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.7), sharey=True)
    for ax, m in zip(axs, MS):
        ax.bar(range(22), dist[m], .9, color=LIGHT); ax.axvline(mean[m], color=BLUE, lw=2.5); q = main_[m]["p10_p90"]
        ax.set_title(f"{m}手\n平均{t1(mean[m])}回・10〜90%点{q[0]}〜{q[1]}回", fontsize=11.5); ax.set_xlim(-.8, 21.8); ax.set_ylim(0, 45); ax.set_xticks(range(0, 22, 4)); ax.set_xlabel("戻す最少の回数")
    axs[0].set_ylabel("ひもの割合（%）"); fig.tight_layout(); save(fig, f"a{NO}_distribution.png", SRC + "。足し算の値。手数が偶数なので、戻す回数も偶数だけになる（作りどおり）")

    # 図3：本数と入れかえ方
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); p = np.arange(4)
    rows = (("5本", [size[5]["swaps"][m] for m in MS], ".."), ("7本（主な場）", [main_[m]["swaps"] for m in MS], None), ("9本", [size[9]["swaps"][m] for m in MS], "xx"), ("7本・離れた2本も入れかえてよい", [main_[m]["any_two"] for m in MS], "//"))
    for k, (name, v, ht) in enumerate(rows):
        ax.bar(p + (k - 1.5) * .21, v, .2, color="white" if ht else BLUE, edgecolor=BLUE, hatch=ht, label=name)
        for q, u in zip(p, v): ax.text(q + (k - 1.5) * .21, u + .2, t1(u), ha="center", fontsize=8.5)
    ax.set_xticks(p); ax.set_xticklabels([f"{m}手" for m in MS]); ax.set_ylim(0, 17); ax.set_ylabel("戻す最少の回数（平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("5本は40手からほぼ増えず、9本は80手でもまだ増える"); save(fig, f"a{NO}_by_size.png", SRC + "。どれもでたらめな組み方で、足し算の値。散らばりの幅はない")


if __name__ == "__main__":
    main()
