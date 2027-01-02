"""4104 番号が前後逆の隣どうしの数だけを数えると、動かすべき冊数を何%の回で少なく見るか"""
import csv, json, time
from common import *

NO = 4104
SRC = "作成者が置いた架空の本棚の1段（乱数の種 4104）"
R4 = lambda x: round_half_up(x, 4)


def stat(x, scale=1.0):
    """平均と幅（±1.96×標準誤差）"""
    x = np.asarray(x, dtype=float) * scale
    return {"mean": R4(x.mean()), "pm": R4(half_width(x))}


def fresh():
    return np.random.default_rng([NO, 1])


def remake_seeds():
    return [np.random.default_rng([NO * 100 + k, 1]) for k in range(1, 6)]


def span(v):
    return {"min": R4(min(v)), "max": R4(max(v)), "values": [R4(x) for x in v]}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def near_home(wide):
    """10冊を1冊ずつ、元の所の左右 wide 冊以内のどこかへ戻した段（5,000段）"""
    g = fresh(); out = []
    for _ in range(5000):
        row = list(range(1, 41))
        for x in (g.permutation(40)[:10] + 1).tolist():
            i = row.index(x); row.pop(i); row.insert(min(39, max(0, i + int(g.integers(-wide, wide + 1)))), x)
        out.append(row)
    return np.array(out)


def in_one_lump():
    """10冊をでたらめな順のまま、1か所へまとめて戻した段（5,000段）"""
    g = fresh(); out = []
    for _ in range(5000):
        gone = (g.permutation(40)[:10] + 1).tolist(); away = set(gone); row = [x for x in range(1, 41) if x not in away]
        c = int(g.integers(31)); out.append(row[:c] + gone + row[c:])
    return np.array(out)


def compare(z):
    f, r = fewest_moves(z), reversed_neighbours(z)
    return {"shelves": len(z), "short_percent": stat(r < f, 100), "short_by_2_or_more_percent": R4((r <= f - 2).mean() * 100), "equal_percent": R4((r == f).mean() * 100),
            "over_percent": R4((r > f).mean() * 100), "to_move": stat(f), "reversed": stat(r), "gap": stat(f - r),
            "not_joined": stat((np.abs(np.diff(z, axis=1)) != 1).sum(1)), "not_in_place": stat((z != np.arange(1, z.shape[1] + 1)).sum(1))}, f, r


def slow(row):
    """別の作り：動かさなくてよい本の最多を、右へ1冊ずつ見て足していく。逆の隣も1か所ずつ見る"""
    best = []
    for i, x in enumerate(row):
        best.append(1 + max([best[j] for j in range(i) if row[j] < x], default=0))
    return len(row) - max(best), sum(1 for a, b in zip(row, row[1:]) if a > b)


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    z = take_and_scatter(fresh(), RUNS); out["main"], f, r = compare(z)
    re = [compare(take_and_scatter(g, RUNS))[0] for g in remake_seeds()]
    out["remake_short_percent"] = span([q["short_percent"]["mean"] for q in re]); out["remake_gap"] = span([q["gap"]["mean"] for q in re])
    out["bigger_100000"] = compare(take_and_scatter(np.random.default_rng([NO, 2]), 100000))[0]

    # 戻し方・冊数を変える（5,000段）
    rows = []
    def add(name, z):
        q = compare(z)[0]
        rows.append({"case": name, "short_percent": q["short_percent"]["mean"], "short_pm": q["short_percent"]["pm"], "short_by_2_or_more_percent": q["short_by_2_or_more_percent"],
                     "to_move": q["to_move"]["mean"], "reversed": q["reversed"]["mean"], "gap": q["gap"]["mean"], "not_in_place": q["not_in_place"]["mean"], "over_percent": q["over_percent"]})
    for k in (3, 5, 7, 15, 20): add(f"40冊の段から{k}冊", take_and_scatter(fresh(), 5000, 40, k))
    for n in (20, 80, 160): add(f"{n}冊の段から10冊", take_and_scatter(fresh(), 5000, n, 10))
    for w in (2, 5, 10): add(f"10冊を元の所の±{w}冊へ", near_home(w))
    add("10冊をひとまとめに1か所へ", in_one_lump()); add("でたらめな40冊", shelves(fresh(), 5000))
    wcsv(RES / "by_way.csv", rows); out["by_way"] = rows

    # 戻した本どうしが隣り合う所の数と、少なく見る割合（数え足し）
    pick = fresh().random((RUNS, 40)).argsort(axis=1, kind="stable")[:, :10] + 1
    gone = np.zeros((RUNS, 41), dtype=bool); gone[np.arange(RUNS)[:, None], pick] = True
    was = np.take_along_axis(gone, z, axis=1); side = (was[:, :-1] & was[:, 1:]).sum(1); short = r < f
    up = (was[:, :-1] & was[:, 1:] & (z[:, :-1] < z[:, 1:])).sum(1)
    out["side_by_side"] = {"short_shelves_with_any_percent": stat(side[short] > 0, 100), "equal_shelves_with_any_percent": stat(side[~short] > 0, 100),
                           "short_shelves_with_any_rising_percent": stat(up[short] > 0, 100), "equal_shelves_with_any_rising_percent": stat(up[~short] > 0, 100),
                           "by_count": [{"side_by_side": f"{k}か所" if k < 4 else "4か所以上", "shelves_percent": R4(m.mean() * 100), "short_percent": R4(short[m].mean() * 100), "gap": R4((f - r)[m].mean())}
                                        for k in range(5) for m in [side == k if k < 4 else side >= 4]]}
    wcsv(DATA / "side_by_side.csv", out["side_by_side"]["by_count"])
    h = np.bincount(f - r); wcsv(DATA / "gap_distribution.csv", [{"short_by": i, "shelves_percent": R4(c / RUNS * 100)} for i, c in enumerate(h)])

    # 小さい例：逆の隣は1か所なのに、2冊・3冊動かす
    out["small"] = [{"row": q, "to_move": slow(q)[0], "reversed": slow(q)[1]} for q in ([1, 5, 2, 3, 4, 6], [4, 5, 1, 2, 3, 6], [4, 5, 6, 1, 2, 3])]
    chk = np.array([slow(q) for q in z[:2000].tolist()])
    out["check"] = {"shelves": 2000, "to_move_not_equal": int((chk[:, 0] != f[:2000]).sum()), "reversed_not_equal": int((chk[:, 1] != r[:2000]).sum())}
    dump(out)

    # 図1：4つの見方
    m = out["main"]; fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, (n, k, c) in enumerate((("動かすべき冊数（最少）", "to_move", BLUE), ("逆の隣", "reversed", BROWN), ("番号がつながらない隣", "not_joined", GRAY), ("正しい番目にない本", "not_in_place", LIGHT))):
        v = m[k]["mean"]; ax.barh(i, v, color=c); ax.text(max(v, m["to_move"]["mean"]) + .4, i, f"{n} {round_half_up(v, 1)}", va="center", fontsize=11)
    ax.axvline(m["to_move"]["mean"], color=INK, ls=":", lw=1.2); ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(0, 46); ax.spines["left"].set_visible(True)
    ax.set_xlabel("1段あたりの数（平均。冊またはか所）"); ax.set_title("逆の隣は少なく、ほかの2つの見方は多く出る")
    save(fig, "a4104_four_counts.png", SRC + "。並んだ40冊から10冊を抜いて戻した10,000段")

    # 図2：何冊少なく見るか
    fig, ax = plt.subplots(figsize=(8, 4.3)); v = h / RUNS * 100
    ax.bar(range(len(v)), v, color=[LIGHT] + [BROWN] * (len(v) - 1))
    for i, x in enumerate(v): ax.text(i, x + .7, f"{round_half_up(x, 1)}%", ha="center", fontsize=10)
    ax.set_xticks(range(len(v)), ["0\n（合う）"] + [str(i) for i in range(1, len(v))]); ax.set_ylim(0, max(v) * 1.15)
    ax.set_xlabel("動かすべき冊数 − 逆の隣の数"); ax.set_ylabel("段の割合（%）"); ax.set_title("逆の隣の数は、約7割の段で動かすべき冊数より少ない")
    save(fig, "a4104_short_by.png", SRC + "。並んだ40冊から10冊を抜いて戻した10,000段", y=-.08)

    # 図3：戻し方ごと
    fig, ax = plt.subplots(figsize=(9.2, 5.4)); d = {q["case"]: q for q in rows}
    show = [("10冊をひとまとめに1か所へ", None), ("40冊の段から20冊", None), ("主", "10冊をでたらめな所へ（主な場）"), ("10冊を元の所の±5冊へ", None), ("80冊の段から10冊", None), ("160冊の段から10冊", None), ("10冊を元の所の±2冊へ", None), ("40冊の段から3冊", None)]
    for i, (c, l) in enumerate(show):
        x = m["short_percent"]["mean"] if c == "主" else d[c]["short_percent"]
        ax.barh(i, x, color=BROWN if c == "主" else GRAY); ax.text(x + 1, i, f"{round_half_up(x, 2 if x > 99 else 1)}%", va="center", fontsize=10)
    ax.set_yticks(range(len(show)), [l or c for c, l in show]); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("逆の隣の数が、動かすべき冊数より少ない段の割合（%）"); ax.set_title("少なく見る割合は、戻し方と冊数で大きく動く")
    save(fig, "a4104_short_by_way.png", SRC + "。主な場は10,000段、ほかは5,000段")
    out.pop("field_check"); print("done", round(time.time() - t0, 1)); print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
