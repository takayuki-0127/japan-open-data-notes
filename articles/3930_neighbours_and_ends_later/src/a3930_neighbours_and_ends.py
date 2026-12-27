"""3930 隣どうしで始めた2本と、両端で始めた2本とで、隣り合っている割合の差が、何手まで残るか"""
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
NO, MS, L = 3930, (10, 20, 40, 80), 400
SRC = f"作成者が置いた架空のデータ（記事{NO}、共通の場の乱数の種 {FIELD_SEED}）"


def beside(n, moves, no_repeat=False):
    """足し算：2本の場所の組だけを追う。返り値 [手, 始めの組の番号]＝隣り合っている割合（%）。始めの組は、場所 i と i＋1 が n−1 組、最後が両端"""
    P = [(a, b) for a in range(n) for b in range(n) if a != b]; no = {q: k for k, q in enumerate(P)}
    mv = lambda x, s: s + 1 if x == s else s if x == s + 1 else x
    to = np.array([[no[mv(a, s), mv(b, s)] for a, b in P] for s in range(n - 1)]); near = np.array([abs(a - b) == 1 for a, b in P])
    start = [no[i, i + 1] for i in range(n - 1)] + [no[0, n - 1]]
    p = np.zeros((len(P), n)); p[start, range(n)] = 1.0; out = [100 * near @ p]; by = None   # by[s]：前の手の場所が s だった分
    for _ in range(moves):
        if by is None or not no_repeat: new = np.array([p[to[s]] / (n - 1) for s in range(n - 1)])
        else:
            tot = by.sum(axis=0); new = np.array([(tot - by[s])[to[s]] / (n - 2) for s in range(n - 1)])
        by, p = new, new.sum(axis=0); out.append(100 * near @ p)
    return np.array(out)


def two(v):
    """隣どうしの組の平均と、両端の組"""
    return v[:, :-1].mean(axis=1), v[:, -1]


def under(d, line):
    """差（ポイント）が、ここから先ずっと line 未満になる手数"""
    bad = np.flatnonzero(np.abs(d) >= line)
    assert bad[-1] < len(d) - 1
    return int(bad[-1]) + 1


def touch(h, i, j):
    """[ひも, 手]：場所 i と j で始めた2本が、隣り合っているか"""
    w = places(h).astype(int); return np.abs(w[:, :, i] - w[:, :, j]) == 1


def main():
    h = make_field()[1][:, :81]; v7 = beside(7, L); a, b = two(v7)
    ns = np.stack([touch(h, i, i + 1) for i in range(6)]); en = touch(h, 0, 6)
    main_ = {}
    for m in MS:
        near = ns[:, :, m].mean(axis=0); stay = ns[:, :, :m + 1].all(axis=2).mean(axis=0)
        main_[m] = {"near_pct": r4(a[m]), "ends_pct": r4(b[m]), "gap_points": r4(a[m] - b[m]), "near_drawn": band(near, 100), "ends_drawn": band(en[:, m], 100), "gap_drawn": band(near - en[:, m], 100),
                    "never_apart_drawn": band(stay, 100), "came_back_drawn": band(near - stay, 100), "by_start": [r4(x) for x in v7[m]]}
    redo = []
    for s in range(1, 6):
        g = make_field((NO, s), runs=20_000, moves=80)[1]; x = np.mean([touch(g, i, i + 1).mean(axis=0) for i in range(6)], axis=0) * 100; y = touch(g, 0, 6).mean(axis=0) * 100
        redo.append({m: [r4(x[m]), r4(y[m]), r4(x[m] - y[m])] for m in MS})
    size, gaps = {}, {}
    for name, n, nr in (("5本", 5, False), ("7本", 7, False), ("9本", 9, False), ("7本・同じ場所を続けない", 7, True)):
        x, y = two(beside(n, L * 3 if n == 9 else L, nr)); d = x - y; gaps[name] = d
        size[name] = {"at": {m: [r4(x[m]), r4(y[m]), r4(d[m])] for m in MS}, "level_pct": r4(200 / n), "smallest_gap_points": r4(d.min()),
                      "moves_until_gap_under": {k: under(d, k) for k in (5, 2, 1, .5)}, "moves_until_both_within_1_of_level": max(under(x - 200 / n, 1), under(y - 200 / n, 1))}
    g = weave(draw_spots(R(NO, 9), 7, 20_000, 40, True), 7)
    norep = {m: [r4(100 * np.mean([touch(g, i, i + 1)[:, m].mean() for i in range(6)])), r4(100 * touch(g, 0, 6)[:, m].mean())] for m in (10, 20, 40)}
    r = rule_lines(7, 14)[None]; rule = [r4(100 * touch(r, i, i + 1)[0, 1:].mean()) for i in range(6)] + [r4(100 * touch(r, 0, 6)[0, 1:].mean())]
    A = AllLines(7); W = places(A.lines).astype(int); Q = list(A.spread(80))
    full = np.array([[100 * p @ (np.abs(W[:, i] - W[:, j]) == 1) for i, j in [(k, k + 1) for k in range(6)] + [(0, 6)]] for p in Q])
    dump(NO, {"main": main_, "redo_20000": redo, "size": size, "no_repeat_drawn": norep, "rule_14_moves": {"by_start": rule, "near_mean": r4(np.mean(rule[:6])), "ends": rule[6], "gap_points": r4(np.mean(rule[:6]) - rule[6])},
              "check": {"all_5040_lines_equal_9_digits": bool((np.abs(full - v7[:81]) < 1e-9).all())}})
    write_csv(RES / "by_way.csv", ["組み方", "手数", "隣どうしで始めた2本が隣り合う%", "両端で始めた2本が隣り合う%", "差（ポイント）"], [[k, m, *v["at"][m]] for k, v in size.items() for m in MS])
    write_csv(RES / "moves_until_close.csv", ["組み方", "差が5ポイントを切る手数", "差が2ポイントを切る手数", "差が1ポイントを切る手数", "差が0.5ポイントを切る手数"], [[k, *v["moves_until_gap_under"].values()] for k, v in size.items()])
    write_csv(DATA / "beside_by_moves.csv", ["手数"] + [f"場所{i}と{i + 1}で始めた（%）" for i in range(6)] + ["両端で始めた（%）"], [[t] + [r4(x) for x in v7[t]] for t in range(201)])

    # 図1：近づき方
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(121)
    ax.plot(x, a[:121], color=BLUE, lw=2.8, label="隣どうしで始めた2本（6組の平均）"); ax.plot(x, b[:121], color=BLUE, lw=2.8, ls="--", label="両端で始めた2本"); ax.axhline(200 / 7, color=INK, ls=":", label="始めの場所と関わりがなければ28.6%")
    for m in MS[:3]:
        ax.plot(m, a[m], "o", color=BLUE, ms=7); ax.plot(m, b[m], "^", color=BLUE, ms=8)
        ax.text(m + 1.2, a[m] + 2.2, f"{t1(a[m])}%", fontsize=10.5); ax.text(m + 1.2, b[m] - 5, f"{t1(b[m])}%", fontsize=10.5)
    ax.set_xlim(0, 121); ax.set_ylim(0, 103); ax.set_xlabel("手数（1手＝となりどうしを1回越す）"); ax.set_ylabel("2本が隣り合っているひも（%）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("隣どうしの割合は下がり、両端の割合は上がって、近づいていく"); save(fig, f"a{NO}_two_starts.png", SRC + "。7本のひも。線は足し算の値で、散らばりの幅はない")

    # 図2：差と本数
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); x = np.arange(201)
    for name, c, ls, lab in (("9本", BLUE, "--", "9本"), ("7本", BLUE, "-", "7本"), ("5本", BLUE, ":", "5本"), ("7本・同じ場所を続けない", GREEN, "-", "7本・同じ場所を続けて選ばない")):
        k = size[name]["moves_until_gap_under"][1]; ax.plot(x, gaps[name][:201], color=c, ls=ls, lw=2.5, label=f"{lab}：{k}手で1ポイントを切る"); ax.plot(k, gaps[name][k], "o", color=c, ms=7)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.text(196, 1.6, "1ポイント", ha="right", fontsize=10); ax.set_xlim(0, 200); ax.set_ylim(-1, 60); ax.set_xlabel("手数（1手＝となりどうしを1回越す）"); ax.set_ylabel("隣り合う割合の差（ポイント）"); ax.legend(frameon=False)
    ax.set_title("差が消えていく手数は、糸の本数で大きく違う"); save(fig, f"a{NO}_gap_by_size.png", SRC + "。差＝隣どうしで始めた2本の割合−両端で始めた2本の割合。縦は60ポイントまで（始めは100ポイント）")

    # 図3：どこの隣どうしか
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True); names = [f"{i}と{i + 1}" for i in range(6)] + ["両端"]
    for ax, m in zip(axs, MS):
        bar = ax.bar(range(7), v7[m], .75, color=BLUE); bar[6].set_facecolor("white"); bar[6].set_edgecolor(BLUE); bar[6].set_hatch("//")
        for k, u in enumerate(v7[m]): ax.text(k, u + 1.2, t1(u), ha="center", fontsize=9.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.4))
        ax.axhline(200 / 7, color=INK, ls=":", zorder=1.5); ax.set_xticks(range(7)); ax.set_xticklabels(names, fontsize=9.5); ax.set_xlabel("始めの場所"); ax.set_title(f"{m}手"); ax.set_ylim(0, 58)
    axs[0].set_ylabel("2本が隣り合っているひも（%）"); fig.tight_layout(); save(fig, f"a{NO}_by_start.png", SRC + "。7本のひも。足し算の値。点線は関わりがないときの28.6%")


if __name__ == "__main__":
    main()
