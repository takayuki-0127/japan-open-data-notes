"""3713 4目×4段のくり返しの柄65,536通りは、ずらした柄・左右を逆にした柄・上下を逆さにした柄を同じと数えると何種類か（織り柄の糸の浮き）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた4目×4段のくり返しの柄65,536通りの数え上げ（乱数は使っていない。記事3713）"


def motions(n):
    """n目×n段の動かし方。（左右を逆にするか、上下を逆さにするか、動かした後の各目が、もとのどの目か）"""
    pos = np.arange(n * n).reshape(n, n); out = []
    for a in range(n):
        for b in range(n):
            for flip in (0, 1):
                for upside in (0, 1):
                    p = np.roll(pos, (a, b), (0, 1))
                    p = p[:, ::-1] if flip else p
                    out.append((flip, upside, (p[::-1] if upside else p).ravel()))
    return out


def move(x, p):
    """柄の番号 x（目の表裏を2進数で並べた数）を、p のとおりに動かした柄の番号"""
    y = np.zeros_like(x)
    for i, q in enumerate(p):
        y |= ((x >> int(q)) & 1) << i
    return y


def cycles(p):
    """動かし方 p で、互いに入れかわる目の組の大きさ"""
    seen, sizes = set(), []
    for i in range(len(p)):
        k = 0
        while i not in seen:
            seen.add(i); i = int(p[i]); k += 1
        if k:
            sizes.append(k)
    return sizes


def by_formula(n):
    """動かしても変わらない柄の数の平均。（主な数え方、表と裏の入れかえも同じとする数え方、左右・上下の逆ごとの合計）"""
    group = {(f, u): 0 for f in (0, 1) for u in (0, 1)}; swap = 0
    ms = motions(n)
    for f, u, p in ms:
        c = cycles(p); group[(f, u)] += 2 ** len(c)
        if all(s % 2 == 0 for s in c):
            swap += 2 ** len(c)
    total = sum(group.values())
    assert total % len(ms) == 0 and (total + swap) % (2 * len(ms)) == 0
    return total // len(ms), (total + swap) // (2 * len(ms)), group


def by_count(n):
    """全部の柄を動かし、いちばん小さい番号にそろえて数える"""
    N = n * n; x = np.arange(1 << N, dtype=np.int64); full = (1 << N) - 1
    main = x.copy(); shift = x.copy(); swap = x.copy()
    for f, u, p in motions(n):
        y = move(x, p); main = np.minimum(main, y); swap = np.minimum(swap, np.minimum(y, full - y))
        if not f and not u:
            shift = np.minimum(shift, y)
    turn = main[full - move(x, np.arange(N).reshape(n, n).T.ravel())]       # 縦糸と横糸を入れかえると、表裏も入れかわる
    kinds = lambda v: int(len(np.unique(v)))
    return main, {"shift": kinds(shift), "main": kinds(main), "swap_sides": kinds(swap), "swap_threads": kinds(np.minimum(main, turn))}


def by_walk(n):
    """別の作り：1目ずらす・1段ずらす・左右を逆・上下を逆の4つだけを、行き先がなくなるまでたどって組を作る"""
    N = n * n; seen = bytearray(1 << N); sizes = []
    cell = [(i, j) for i in range(n) for j in range(n)]
    steps = [[((i + 1) % n) * n + j for i, j in cell], [i * n + (j + 1) % n for i, j in cell],
             [i * n + n - 1 - j for i, j in cell], [(n - 1 - i) * n + j for i, j in cell]]
    for s in range(1 << N):
        if seen[s]:
            continue
        seen[s] = 1; todo = [s]; size = 0
        while todo:
            x = todo.pop(); size += 1
            for p in steps:
                y = sum(((x >> q) & 1) << i for i, q in enumerate(p))
                if not seen[y]:
                    seen[y] = 1; todo.append(y)
        sizes.append(size)
    return sizes


def grid(x, n=4):
    return ((x >> np.arange(n * n)) & 1).reshape(n, n)


def draw(ax, g, title):
    ax.imshow(np.where(g[..., None] > 0, matplotlib.colors.to_rgb(INK), (1, 1, 1)), interpolation="nearest")
    n = g.shape[0]
    for k in range(n + 1):
        ax.axhline(k - .5, color=GRAY, lw=.8); ax.axvline(k - .5, color=GRAY, lw=.8)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    sizes = []
    for n in range(1, 7):
        m, s, group = by_formula(n); row = {"n": n, "patterns": 2 ** (n * n), "motions": 4 * n * n, "simple_division": 2 ** (n * n) / (4 * n * n),
                                           "formula_main": m, "formula_swap_sides": s, "over_division": m / (2 ** (n * n) / (4 * n * n))}
        if n <= 4:
            code, c = by_count(n); row["count"] = c
            assert c["main"] == m and c["swap_sides"] == s
        sizes.append(row)
        if n == 4:
            out["unchanged_by_motion"] = {"none": group[(0, 0)], "left_right": group[(1, 0)], "upside_down": group[(0, 1)], "both": group[(1, 1)],
                                          "no_motion_only": 2 ** 16, "total": sum(group.values()), "total_over_64": sum(group.values()) / 64}
    out["sizes"] = sizes
    kinds, first, many = np.unique(code, return_index=True, return_counts=True)
    member = {int(k): int((many == k).sum()) for k in np.unique(many)}
    out["members"] = {"kinds_by_member": member, "patterns_by_member": {k: k * v for k, v in member.items()},
                      "kinds_total": len(kinds), "pct_kinds_64": 100 * member[64] / len(kinds)}
    walk = {n: by_walk(n) for n in (2, 3, 4)}
    out["other_way"] = {"kinds": {n: len(v) for n, v in walk.items()}, "same_members": sorted(walk[4]) == sorted(many.tolist())}
    tabby = int((plain(4, 4)[0].ravel() * (1 << np.arange(16))).sum()); tw = int((twill(4, 4)[0].ravel() * (1 << np.arange(16))).sum())
    out["known"] = {"plain_members": int((code == code[tabby]).sum()), "twill_members": int((code == code[tw]).sum())}
    json.dump(out, open(RES / "a3713_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    c4 = sizes[3]["count"]
    write(RES / "ways_of_counting.csv", ["same_kind_if", "kinds"], [("ずらしだけ", c4["shift"]), ("ずらし・左右・上下", c4["main"]),
          ("さらに表と裏の入れかえ", c4["swap_sides"]), ("さらに縦糸と横糸の入れかえ", c4["swap_threads"])])
    write(RES / "sizes.csv", ["n", "patterns", "motions", "simple_division", "kinds", "kinds_swap_sides", "times_of_division"],
          [(r["n"], r["patterns"], r["motions"], f"{r['simple_division']:.6f}", r["formula_main"], r["formula_swap_sides"], f"{r['over_division']:.6f}") for r in sizes])
    write(DATA / "members.csv", ["members_in_kind", "kinds", "patterns"], [(k, v, k * v) for k, v in member.items()])
    write(DATA / "kinds.csv", ["smallest_pattern_number", "members", "warp_up_cells"], [(int(k), int(m), int(bin(int(k)).count("1"))) for k, m in zip(kinds, many)])

    # 図1：数え方ごとの種類の数
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    lab = ["ずらしだけ\n同じ", "ずらし・左右・上下\n（主な数え方）", "主＋表と裏の\n入れかえも同じ", "主＋縦糸と横糸の\n入れかえも同じ"]
    val = [c4[k] for k in ("shift", "main", "swap_sides", "swap_threads")]
    ax.bar(range(4), val, color=[GRAY, BLUE, GRAY, GRAY], width=.58)
    for i, v in enumerate(val):
        ax.text(i, v + 60, f"{v:,}種類", ha="center", fontsize=10.5)
    ax.plot([.62, 1.38], [1024, 1024], color=INK, ls=":", lw=1.8, label="65,536÷64＝1,024（主な数え方の動かし方で割っただけの値）")
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylabel("種類の数"); ax.set_ylim(0, 4700)
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("4目×4段の柄65,536通りの、種類の数")
    save(fig, "a3713_ways.png", SRC)

    # 図2：動かした柄の例
    g = grid(int(kinds[np.flatnonzero(many == 64)[0]])); p = plain(4, 4)[0].astype(int)
    fig, ax = plt.subplots(2, 4, figsize=(8.6, 5))
    names = ["もとの柄", "右へ1目ずらす", "左右を逆にする", "上下を逆さにする"]
    act = [lambda z: z, lambda z: np.roll(z, 1, 1), lambda z: z[:, ::-1], lambda z: z[::-1]]
    for r, z in enumerate((g, p)):
        for k in range(4):
            draw(ax[r, k], act[k](z), names[k])
    ax[0, 0].set_ylabel("64通りに\n動く柄", rotation=0, ha="right", va="center", fontsize=10.5)
    ax[1, 0].set_ylabel("平織り\n（2通りだけ）", rotation=0, ha="right", va="center", fontsize=10.5)
    h = [matplotlib.patches.Patch(fc=INK, ec=GRAY, label="縦糸が表"), matplotlib.patches.Patch(fc="white", ec=GRAY, label="横糸が表")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=9.5, bbox_to_anchor=(.55, -.01))
    fig.suptitle("横に並んだ4つは、どれも同じ1種類と数える", fontsize=13)
    save(fig, "a3713_moves.png", SRC, y=-.04)

    # 図3：1種類に入る柄の数
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(range(len(member)), list(member.values()), color=BLUE, width=.6)
    for i, v in enumerate(member.values()):
        ax.text(i, v + 10, f"{v}", ha="center", fontsize=10.5)
    ax.set_xticks(range(len(member))); ax.set_xticklabels([f"{k}通り" for k in member]); ax.set_ylim(0, 830)
    ax.set_xlabel("1種類に入る柄の数"); ax.set_ylabel("種類の数"); ax.set_title("64通りに動く種類は、1,459種類のうち734種類")
    save(fig, "a3713_members.png", SRC, y=-.04)


if __name__ == "__main__":
    main()
