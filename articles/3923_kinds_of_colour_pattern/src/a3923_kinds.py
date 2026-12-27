"""3923 色違いの糸の並べ方から、組んでできる柄は何種類か（組みひも）

始めの色の並べ方を全部作り、始めの並びに戻るまで組んだ色の並びを柄とする。
始まりを何手ずらした柄も、同じ面のまま上下をさかさに置いた柄も、同じと数える。乱数は使わない。
"""
import csv
import json
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (carry, goal, field_check, rounded, places, round_half_up, FIELD_EXPECTED, RES, DATA, save,
                    ORANGE, PURPLE, INK, LIGHT, GRAY)

SRC = "出典：作成者が置いた架空のデータ（記事3923）。並べ方の全部の数え上げ"
SAME = ("始まりを偶数の手だけずらす", "始まりを何手ずらしてもよい", "何手でもずらす・上下をさかさに置く", "何手でもずらす・さかさ・裏返す")


def f(v, nd=4):
    return round_half_up(float(v), nd)


def one_round(n, a, b):
    """左端の糸を場所 a へ、右端の糸を場所 b へ移す組み方の、始めに戻るまでの並び"""
    line, out = np.arange(n), []
    while True:
        out.append(line); line = line[carry(n, len(out) % 2 ^ 1, b if len(out) % 2 == 0 else a)]
        if len(out) % 2 == 0 and (line == np.arange(n)).all():
            return np.array(out)


def starts(n, k):
    return [tuple(int(i in c) for i in range(n)) for c in combinations(range(n), k)]


def group(n, k, a, b, same):
    """同じ柄になる始めの並べ方をまとめる。same は SAME の番号"""
    H = one_round(n, a, b); m = len(H); seen = {}
    for c in starts(n, k):
        o = np.array(c, dtype=np.int8)[H]
        form = [o] + ([o[::-1, ::-1]] if same >= 2 else []) + ([o[:, ::-1], o[::-1]] if same >= 3 else [])
        v = [np.roll(q, -s, 0) for q in form for s in range(0, m, 2 if same == 0 else 1)]   # 偶数だけは same 0 のとき
        seen.setdefault(min(x.tobytes() for x in v), []).append(c)
    return list(seen.values())


def turned(n, k, ahead):
    """動かした柄が、もとの並べ方の柄（どこから見始めてもよい）に重なる並べ方の数：上下さかさ、左右だけ逆、上下だけ逆"""
    H = one_round(n, goal(n, 0, ahead)[1], goal(n, 1, ahead)[1]); m = len(H)
    every = {np.roll(np.array(c, dtype=np.int8)[H], -s, 0).tobytes(): c for c in starts(n, k) for s in range(m)}
    out = {"starts": len(starts(n, k))}
    for name, way in (("upside_down", lambda o: o[::-1, ::-1]), ("left_right", lambda o: o[:, ::-1]), ("top_bottom", lambda o: o[::-1])):
        q = [np.ascontiguousarray(way(np.array(c, dtype=np.int8)[H])).tobytes() for c in starts(n, k)]
        out[name + "_meets_some_start"] = sum(x in every for x in q)
        out[name + "_meets_itself"] = sum(any(np.roll(np.array(c, dtype=np.int8)[H], -s, 0).tobytes() == x for s in range(m)) for c, x in zip(starts(n, k), q))
    return out


def by_walk(n, k, a, b):
    """別の作り：並べ方を2手ずつ組んでたどり、着いた並べ方どうしを同じ仲間にする（ずらしだけ）"""
    left, kinds = set(starts(n, k)), 0
    while left:
        c = x = min(left); kinds += 1
        while x in left:
            left.remove(x)
            y = list(x); y.insert(a, y.pop(0)); y.insert(b, y.pop()); x = tuple(y)
        assert x == c
    return kinds


def by_link(n, k, a, b):
    """別の作り：見始める所と裏返しで重なる並べ方を1組ずつ線で結び、つながったかたまりを数える"""
    H = one_round(n, a, b); m = len(H); cs = starts(n, k); at = {}
    for i, c in enumerate(cs):
        for s in range(m):
            at.setdefault(np.roll(np.array(c, dtype=np.int8)[H], -s, 0).tobytes(), set()).add(i)
    boss = list(range(len(cs)))
    def top(i):
        while boss[i] != i:
            i = boss[i]
        return i
    for i, c in enumerate(cs):
        o = np.array(c, dtype=np.int8)[H]
        for q in (o, o[:, ::-1], o[::-1], o[::-1, ::-1]):
            for j in at.get(np.ascontiguousarray(q).tobytes(), ()):
                boss[top(j)] = top(i)
    return len({top(i) for i in range(len(cs))})


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as h:
        assert len({len(r) for r in csv.reader(h)}) == 1


def members(g):
    v, c = np.unique([len(x) for x in g], return_counts=True)
    return "・".join(f"{int(a)}通り×{int(b)}種類" for a, b in zip(v, c))


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    rows = []
    for n, k in ((7, 3), (9, 3), (5, 2), (7, 2), (9, 2), (9, 4), (11, 3)):
        for ahead, name in ((0, "真ん中へ移す"), (1, "1つ先へ移す")):
            a, b = goal(n, 0, ahead)[1], goal(n, 1, ahead)[1]
            g = [group(n, k, a, b, s) for s in range(4)]; line = one_round(n, a, b); m = len(line)
            pair = line[2]; at, turn = np.arange(n), 0   # 2手ごとの場所の移り方：どの輪にも入らない（動かない）場所の数
            rows.append({"strands": n, "coloured": k, "way": name, "moves_back": m, "starts": len(starts(n, k)),
                         **{f"kinds_same{s}": len(g[s]) for s in range(4)}, "members": members(g[2]), "walk_kinds": by_walk(n, k, a, b), "link_kinds": by_link(n, k, a, b),
                         "fixed_places": int((pair == at).sum())})
            print(rows[-1], flush=True)
    out["kinds"] = rows; out["same_rules"] = list(SAME); wcsv(RES / "kinds.csv", rows)
    out["link_mismatch"] = sum(r["link_kinds"] != r["kinds_same3"] for r in rows)
    out["walk_mismatch"] = sum(r["walk_kinds"] != r["kinds_same0"] for r in rows)

    out["turned"] = [{"strands": n, "way": "1つ先へ移す" if a else "真ん中へ移す", **turned(n, 3, a)} for n in (7, 9) for a in (0, 1)]
    for t in out["turned"]:
        print(t)
    dest = []
    for n in (7, 9):
        for a in range(1, n):
            for b in range(a + 1):
                if b <= n - 2:
                    dest.append({"strands": n, "left_passes": a, "right_passes": n - 1 - b, "moves_back": len(one_round(n, a, b)), "kinds": len(group(n, 3, a, b, 2))})
    wcsv(DATA / "all_destinations.csv", dest)
    out["all_destinations"] = []
    for n in (7, 9):
        v = np.array([r["kinds"] for r in dest if r["strands"] == n])
        u, c = np.unique(v, return_counts=True)
        out["all_destinations"].append({"strands": n, "ways": len(v), "least": int(v.min()), "ways_at_least": int((v == v.min()).sum()), "most": int(v.max()),
                                        "median": f(np.median(v)), "spread": {int(x): int(y) for x, y in zip(u, c)}})
    print(out["all_destinations"])
    five = group(7, 3, 3, 3, 2); ten = group(9, 3, 4, 4, 2)
    lead = [max(g) for g in five]
    out["five_patterns"] = [["".join(map(str, c)) for c in g] for g in five]
    out["small_family_9"] = [["".join(map(str, c)) for c in g] for g in ten if len(g) < 9]
    wcsv(DATA / "families_7_3.csv", [{"pattern": i + 1, "start": "".join(map(str, c))} for i, g in enumerate(five) for c in g])
    (RES / "a3923_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：5種類の柄 ----
    H = one_round(7, 3, 3); H = np.vstack([H, H, H[:1]]); w = places(H).astype(int)
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 5.2), sharey=True)
    for i, (ax, c) in enumerate(zip(axes, lead)):
        for s in sorted(range(7), key=lambda s: c[s]):
            ax.plot(w[:, s], range(29), color=INK if c[s] else LIGHT, lw=3 if c[s] else 1.8)
        ax.set_ylim(28.3, -.3); ax.set_xticks(range(7)); ax.set_xticklabels(["●" if x else "○" for x in c], fontsize=9)
        ax.xaxis.tick_top(); ax.tick_params(length=0); ax.set_title(f"柄{i + 1}", pad=8); ax.set_yticks(range(0, 29, 7))
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("手数")
    fig.legend(handles=[Line2D([], [], color=INK, lw=3, label="色違いの糸（始めの●）"), Line2D([], [], color=LIGHT, lw=2, label="ほかの糸（○）")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.05))
    fig.suptitle("7本のうち3本が色違いのひもの柄は、5種類（28手分）", y=1.02); save(fig, "a3923_five_patterns.png", SRC, y=-.06)

    # ---- 図2：移す場所の全部 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, n in zip(axes, (7, 9)):
        v = [r["kinds"] for r in dest if r["strands"] == n]; u, c = np.unique(v, return_counts=True)
        k0 = next(r["kinds_same2"] for r in rows if (r["strands"], r["coloured"], r["way"]) == (n, 3, "真ん中へ移す"))
        k1 = next(r["kinds_same2"] for r in rows if (r["strands"], r["coloured"], r["way"]) == (n, 3, "1つ先へ移す"))
        x = np.arange(len(u)); ax.bar(x, c, color=[ORANGE if q == k0 else PURPLE if q == k1 else GRAY for q in u], width=.7)
        for i, q in zip(x, c):
            ax.text(i, q + .15, str(q), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(u); ax.set_xlabel("柄の種類"); ax.set_ylabel("移す場所の決め方（通り）")
        ax.set_title(f"{n}本のうち3本が色違い（{len(v)}通り）"); ax.set_ylim(0, max(c) * 1.45)
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE, label=f"真ん中へ移すと{k0}種類"), plt.Rectangle((0, 0), 1, 1, color=PURPLE, label=f"1つ先へ移すと{k1}種類"),
                           plt.Rectangle((0, 0), 1, 1, color=GRAY, label="ほかの移す場所だけ")], frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); save(fig, "a3923_all_destinations.png", SRC + "。棒の色は種類の数ごとで、同じ種類の数になるほかの移す場所も入る")

    # ---- 図3：何を同じと見るか ----
    fig, ax = plt.subplots(figsize=(9, 4.2)); x = np.arange(4)
    for off, n, way, col, hat in ((-.3, 7, "真ん中へ移す", ORANGE, ""), (-.1, 7, "1つ先へ移す", PURPLE, ""), (.1, 9, "真ん中へ移す", ORANGE, "//"), (.3, 9, "1つ先へ移す", PURPLE, "//")):
        r = next(q for q in rows if (q["strands"], q["coloured"], q["way"]) == (n, 3, way)); v = [r[f"kinds_same{s}"] for s in range(4)]
        ax.bar(x + off, v, .18, color=col, hatch=hat, edgecolor="white", label=f"{n}本・{way}")
        for i, q in zip(x, v):
            ax.text(i + off, q + .2, str(q), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["始まりを\n偶数の手だけずらす", "始まりを\n何手ずらしてもよい", "何手でもずらす・\n上下をさかさに置く", "何手でもずらす・\nさかさ・裏返す"], fontsize=9.5)
    ax.set_ylabel("柄の種類"); ax.set_ylim(0, 17); ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper center"); ax.set_title("何を同じと見るか（色違いは3本）")
    save(fig, "a3923_what_is_same.png", SRC, y=-.06)


if __name__ == "__main__":
    main()
