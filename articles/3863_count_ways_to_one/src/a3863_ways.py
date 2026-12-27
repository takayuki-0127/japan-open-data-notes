"""記事3863：1個だけ残す解き方の数を、始めに空ける穴ごとに数える"""
import csv, json
from common import *

NO = 3863
SRC = "出典：作成者が置いた架空の盤（全部の局面の数え上げ"
COL = dict(zip(STARTS, (BLUE, ORANGE, GREEN, PURPLE)))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def forward(bd, start):
    """別の数え方：始めの盤から前へ1手ずつ進め、同じ盤に着く道を足す。返り値は、1個だけ残した道の数と、通りうる盤の集まり"""
    now, seen, one = {start: 1}, {start}, 0
    while now:
        nxt = {}
        for s, c in now.items():
            if s.bit_count() == 1:
                one += c
            for j in np.flatnonzero(can_jump(bd, [s])[0]):
                t = s ^ int(bd.look[j]); nxt[t] = nxt.get(t, 0) + c
        seen |= set(nxt); now = nxt
    return one, seen


def by_jump_set(bd, start, solvable):
    """解き方を、使った跳び方の集まり（どの駒がどれを跳び越してどこへ、を順を問わずに集めたもの）でまとめる。返り値は集まりごとの順の数"""
    now = {(start, 0): 1}
    for _ in range(start.bit_count() - 1):
        nxt = {}
        for (s, m), c in now.items():
            for j in np.flatnonzero(can_jump(bd, [s])[0]):
                t = s ^ int(bd.look[j])
                if solvable[t]:
                    key = (t, m + (1 << (5 * int(j)))); nxt[key] = nxt.get(key, 0) + c
        now = nxt
    return np.array(sorted(c for (s, _), c in now.items() if s.bit_count() == 1))


def symmetries(bd):
    """盤を回すか裏返して自分に重なる6通りの、穴の番号の入れかえ"""
    at = {p: i for i, p in enumerate(bd.holes)}; side = max(r for r, _ in bd.holes) + 1
    out = []
    for q in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        perm = []
        for r, c in bd.holes:
            t = (side - 1 - r, r - c, c); u = [t[k] for k in q]; perm.append(at[(side - 1 - u[0], u[2])])
        out.append(perm)
    return out


def one_by_one(bd, start, solvable):
    """別の数え方：解き方を1本ずつたどって数える"""
    mv = [(int(l), int(n)) for l, n in zip(bd.look, bd.need)]
    def go(s):
        return 1 if s.bit_count() == 1 else sum(go(s ^ l) for l, n in mv if s & l == n and solvable[s ^ l])
    return go(start)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = triangle(); st = {n: bd.start(h) for n, h in STARTS.items()}
    w = route_table(bd); v = left_table(bd); solvable = w[:, 1] > 0; sym = symmetries(bd); res = {}
    jump_id = {(int(a), int(b), int(c)): j for j, (a, b, c) in enumerate(zip(bd.a, bd.b, bd.c))}
    fixed_jumps = [sum(jump_id[p[int(a)], p[int(b)], p[int(c)]] == j for (a, b, c), j in jump_id.items()) for p in sym]
    for n, s in st.items():
        ways, total = int(w[s, 1]), int(w[s].sum()); one, seen = forward(bd, s); sets = by_jump_set(bd, s, solvable)
        keep = sum(p[STARTS[n]] == STARTS[n] for p in sym)      # 始めの空きを動かさない、回し・裏返し（そのままも1つ）
        res[n] = {"ways": ways, "ways_forward": one, "ways_mirror_as_one": ways // keep, "symmetries_keeping_start": keep,
                  "jump_sets": len(sets), "orders_per_set_min": int(sets.min()), "orders_per_set_median": float(np.median(sets)),
                  "orders_per_set_mean": float(sets.mean()), "orders_per_set_max": int(sets.max()), "orders_total": int(sets.sum()),
                  "routes_all": total, "share_of_routes_pct": ways / total * 100, "random_one_pct": float(v[s, 1] * 100),
                  "chance_per_way_pct_e4": float(v[s, 1] * 100 / ways * 1e4),
                  "boards_reached": len(seen), "boards_reached_solvable": sum(bool(solvable[b]) for b in seen), "_sets": sets}
    out["main"] = {n: {k: x for k, x in d.items() if k != "_sets"} for n, d in res.items()}
    ratio = lambda key: max(d[key] for d in res.values()) / min(d[key] for d in res.values())
    out["ratios_max_over_min"] = {k: ratio(k) for k in ("ways", "ways_mirror_as_one", "jump_sets", "share_of_routes_pct", "random_one_pct", "chance_per_way_pct_e4", "boards_reached", "routes_all")}
    out["ratio_corner_over_next"] = res["角"]["ways"] / res["角のとなり"]["ways"]
    out["jumps_unmoved_by_symmetry"] = fixed_jumps
    out["corner_one_by_one"] = one_by_one(bd, st["角"], solvable)
    holes = [int(w[bd.start(h), 1]) for h in range(15)]; out["ways_by_hole"] = holes; out["ways_all_holes"] = sum(holes)
    out["forward_same"] = all(d["ways"] == d["ways_forward"] == d["orders_total"] for d in res.values())
    # 角のとなり：始めの1手ごとの解き方の数
    s = st["角のとなり"]
    out["next_to_corner_first_jump"] = [{"from": int(bd.a[j]), "over": int(bd.b[j]), "to": int(bd.c[j]), "ways": int(w[s ^ int(bd.look[j]), 1])} for j in np.flatnonzero(can_jump(bd, [s])[0])]
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keys = [("ways", "解き方の数"), ("ways_mirror_as_one", "裏返しを同じと見た数"), ("jump_sets", "跳び方の集まりの数"), ("orders_per_set_min", "集まり1つの順の数_最小"),
            ("orders_per_set_median", "同_真ん中"), ("orders_per_set_mean", "同_平均"), ("orders_per_set_max", "同_最大"), ("routes_all", "終わりまでの道の数"),
            ("share_of_routes_pct", "道のうち解き方の割合_%"), ("random_one_pct", "でたらめに動かして1個になる割合_%"), ("boards_reached", "通りうる盤"), ("boards_reached_solvable", "うち1個にできる盤")]
    wcsv(RES / "ways_by_start.csv", ["始めの空き"] + [b for _, b in keys], [[n] + [d[a] for a, _ in keys] for n, d in res.items()])
    kind = {h: n for n, h in STARTS.items()}
    wcsv(DATA / "ways_by_hole.csv", ["始めに空ける穴", "穴の種類", "解き方の数"], [[h, kind[SAME[h]], c] for h, c in enumerate(holes)])
    wcsv(DATA / "orders_per_jump_set.csv", ["始めの空き", "集まりの番号_順の数の少ない方から", "順の数"], [[n, i + 1, int(c)] for n, d in res.items() for i, c in enumerate(d["_sets"])])

    # 図1：始めに空ける穴ごとの解き方の数（穴の場所と、種類ごとの棒）
    names = list(STARTS); fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.8), width_ratios=[1.15, 1])
    for h, (r, c) in enumerate(bd.holes):
        x, y = c - r / 2, -r * np.sqrt(3) / 2; a.scatter([x], [y], s=1500, color="white", edgecolor=COL[kind[SAME[h]]], linewidth=2.2)
        a.text(x, y + 0.1, str(h), ha="center", va="center", fontsize=11, color=INK); a.text(x, y - 0.16, f"{holes[h]:,}", ha="center", va="center", fontsize=8, color=INK)
    a.set_aspect("equal"); a.axis("off"); a.margins(0.13); a.set_title("上：穴の番号　下：その穴を空けて始めたときの解き方の数", fontsize=10.5)
    val = [res[n]["ways"] for n in names]; b.bar(range(4), val, color=[COL[n] for n in names], width=0.62)
    for i, x in enumerate(val):
        b.text(i, x + 1300, f"{x:,}", ha="center", fontsize=10)
    b.set(ylim=(0, 96000), ylabel="1個だけ残す解き方の数（通り）"); b.set_xticks(range(4), names, fontsize=9.5); b.yaxis.set_major_formatter(lambda x, _: f"{int(x):,}")
    b.set_title("辺の真ん中がいちばん多く、内側がいちばん少ない", fontsize=11); fig.tight_layout()
    save(fig, f"a{NO}_ways_by_hole.png", SRC + f"。記事{NO}）")

    # 図2：いちばん多い始めは、いちばん少ない始めの何倍か（物差しごと）
    fig, ax = plt.subplots(figsize=(9, 4)); R = out["ratios_max_over_min"]
    rows = [("解き方の数（跳ぶ順まで分ける）", R["ways"], INK), ("解き方の数（跳び方の集まりでまとめる）", R["jump_sets"], GRAY),
            ("終わりまでの道に占める、解き方の割合", R["share_of_routes_pct"], GRAY), ("でたらめに動かして1個になる割合", R["random_one_pct"], GRAY)]
    y = np.arange(4)[::-1]; ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for i, r in zip(y, rows):
        ax.text(r[1] + 0.7, i, f"{round_half_up(r[1], 2):.2f}倍", va="center", fontsize=10)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10); ax.set(xlim=(0, 63), xlabel="辺の真ん中の値÷真ん中の内側の値（倍）"); ax.set_title("数え方と物差しで、開きは55倍にも4倍にもなる")
    save(fig, f"a{NO}_which_ratio.png", SRC + f"。記事{NO}）", y=-0.04)

    # 図3：跳び方の集まり1つに、順が何通りあるか
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for n in names:
        s = res[n]["_sets"]; ax.plot(np.arange(1, len(s) + 1), s[::-1], color=COL[n], marker="o", ms=3.5, lw=1.5, label=f"{n}（{len(s)}の集まり）")
    ax.set_yscale("log"); ax.set(xlabel="跳び方の集まり（順の数の多い方から並べた番号）", ylabel="その集まりを並べる順の数（通り）", xlim=(0, 150)); ax.set_ylim(10, 10000)
    ax.set_yticks([10, 100, 1000, 10000], ["10", "100", "1,000", "10,000"]); ax.legend(frameon=False, fontsize=9.5); ax.set_title("同じ跳び方の集まりでも、順の数は大きく違う（縦は10倍ごとの目盛り）", fontsize=11.5)
    save(fig, f"a{NO}_orders_per_set.png", SRC + f"。記事{NO}）")
    print(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
