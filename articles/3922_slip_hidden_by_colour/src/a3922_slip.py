"""3922 組み違いが、色の並びに出ない割合（組みひも）

7本を決まりどおりに120手組む。1つ手前で止める組み違いと、1手飛ばす組み違いを、起きる手の全部で試し、
色違いの1〜3本の選び方の全部について、間違えないひもと色の並びが同じかを数える。
"""
import csv
import json
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from common import (carry, goal, rule_lines, field_check, rounded, round_half_up, FIELD_EXPECTED,
                    RES, DATA, save, BROWN, PURPLE, INK, GRAY, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3922）"
KINDS = (("1つ手前", -1), ("1手飛ばす", None))
L = 120


def f(v, nd=4):
    return round_half_up(float(v), nd)


def colours(n, a):
    return np.array([[1 if i in c else 0 for i in range(n)] for c in combinations(range(n), a)], dtype=np.int8)


def weave_slips(n, moves, kind, sets):
    """間違いの手の組 sets（[回, 間違いの数]）ごとの、終わりの並び。kind は移す先のずらし（−1・1）、None は飛ばす"""
    line = np.tile(np.arange(n), (len(sets), 1))
    for t in range(moves):
        bad = (sets == t).any(axis=1)
        q = line[:, carry(n, *goal(n, t))]
        if bad.any():
            q[bad] = line[bad] if kind is None else line[bad][:, carry(n, *goal(n, t, kind))]
        line = q
    return line


def same(ref, err, n, a):
    """[色違いの選び方, 回]：終わりの色の並びが同じか"""
    cs = colours(n, a)
    return (cs[:, ref][:, None] == cs[:, err]).all(axis=2)


def one(n, moves, kind, m):
    sets = np.array(list(combinations(range(moves), m)))
    ref = rule_lines(n, moves)[-1]; err = weave_slips(n, moves, kind, sets)
    return sets, ref, err


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as h:
        assert len({len(r) for r in csv.reader(h)}) == 1


def by_list(n, slips, kind):
    """別の作り：リストの出し入れだけで、間違いの入ったひもの終わりの並び"""
    line = list(range(n))
    for t in range(L):
        if t in slips and kind is None:
            continue
        less = 1 if t in slips else 0
        if t % 2 == 0:
            line.insert(n // 2 - less, line.pop(0))
        else:
            line.insert((n - 1) // 2 + less, line.pop())
    return line


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    # ---- 主な値：7本、120手、間違い1回・2回 ----
    main_rows, gaps, never_rows, pairs = [], [], [], []
    for name, kind in KINDS:
        s1, ref, e1 = one(7, L, kind, 1)
        s2, _, e2 = one(7, L, kind, 2)
        for m, s, e in ((1, s1, e1), (2, s2, e2)):
            off = (e != ref).sum(axis=1)
            r = {"slip": name, "times": m, "ways": len(s), "all_back_pct": f(100 * (off == 0).mean())}
            for a in (1, 2, 3):
                h = same(ref, e, 7, a); r[f"hidden_pct_{a}"] = f(100 * h.mean())
                r[f"hidden_pct_{a}_not_back"] = f(100 * h[:, off > 0].mean())
            r["strands_off"] = {int(k): int((off == k).sum()) for k in np.unique(off)}
            main_rows.append(r)
        # 1回目の間違いのあと（2回目の前）にも出ていないか
        r = {"slip": name}; d = s2[:, 1] - s2[:, 0]
        cell = {}
        for a in (1, 2, 3):
            h1, h2 = same(ref, e1, 7, a), same(ref, e2, 7, a)
            r[f"never_seen_pct_{a}"] = f(100 * (h1[:, s2[:, 0]] & h2).mean())
            cell[a] = h2.mean(axis=0)
        never_rows.append(r)
        off = (e2 != ref).sum(axis=1)
        cnt = {a: same(ref, e2, 7, a).sum(axis=0) for a in (1, 2, 3)}
        pairs += [{"slip": name, "first_move": int(x) + 1, "second_move": int(y) + 1, "strands_off": int(off[i]),
                   **{f"hidden_ways_{a}": int(cnt[a][i]) for a in (1, 2, 3)}} for i, (x, y) in enumerate(s2)]
        for g in range(1, 15):
            k = (d - g) % 14 == 0
            gaps.append({"slip": name, "gap_mod14": g, "ways": int(k.sum()), **{f"hidden_pct_{a}": f(100 * cell[a][k].mean()) for a in (1, 2, 3)},
                         "all_back_pct": f(100 * (off[k] == 0).mean()), "strands_off": "・".join(f"{int(x)}本" for x in np.unique(off[k])),
                         "each_gap_same": bool(all(np.ptp([cell[a][d == x].mean() for x in np.unique(d[k])]) < 1e-12 for a in (1, 2, 3)))})
    out["main"] = main_rows; out["never_seen_two_slips"] = never_rows; out["by_gap"] = gaps
    wcsv(RES / "one_and_two_slips.csv", [{k: v for k, v in r.items() if k != "strands_off"} for r in main_rows])
    wcsv(RES / "by_gap.csv", gaps); wcsv(DATA / "two_slips.csv", pairs)
    # 別の作りとの照らし合わせ
    bad = 0
    for name, kind in KINDS:
        s, ref, e = one(7, L, kind, 2)
        for i in range(0, len(s), 7):
            bad += by_list(7, set(s[i].tolist()), kind) != e[i].tolist()
    out["other_way_mismatch"] = {"checked": 2 * len(range(0, len(s), 7)), "mismatch": bad}

    # ---- 間違い3〜8回（4,000通りずつ） ----
    more = []
    for name, kind in KINDS:
        ref = rule_lines(7, L)[-1]
        for m in (3, 4, 5, 6, 8):
            def run(*seed):
                rng = np.random.default_rng(list(seed))
                draw = lambda: np.array([rng.choice(L, m, replace=False) for _ in range(4000)])   # 色違いの本数ごとに引き直す
                return [f(100 * same(ref, weave_slips(7, L, kind, draw()), 7, a).mean()) for a in (1, 2, 3)]
            v = run(3922, m); w = np.array([run(392200 + s, m) for s in range(1, 6)])
            r = {"slip": name, "times": m}
            for a in (1, 2, 3):
                r[f"hidden_pct_{a}"] = v[a - 1]; r[f"remade_least_{a}"] = f(w[:, a - 1].min()); r[f"remade_most_{a}"] = f(w[:, a - 1].max())
            more.append(r); print(r, flush=True)
    out["more_slips"] = more; wcsv(RES / "more_slips.csv", more)

    # ---- 決まりを変える ----
    vary = []
    for label, n, mv, kinds in (("7本・60手", 7, 60, KINDS), ("7本・121手", 7, 121, KINDS), ("7本・1つ先へ行きすぎる", 7, L, (("1つ先", 1),)),
                                ("5本・120手", 5, L, KINDS), ("9本・120手", 9, L, KINDS)):
        for name, kind in kinds:
            for m in (1, 2):
                _, ref, e = one(n, mv, kind, m)
                vary.append({"setting": label, "slip": name, "times": m, **{f"hidden_pct_{a}": f(100 * same(ref, e, n, a).mean()) for a in (1, 2, 3)}})
    out["vary"] = vary; wcsv(RES / "vary.csv", vary)
    (RES / "a3922_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：間違いの1手 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    base = rule_lines(7, 4); cut = rule_lines(7, 4, slips={2: -1}); skip = rule_lines(7, 4, skips=(2,))
    for ax, w, tt, col in zip(axes, (base, cut, skip), ("間違えない", "3手目を1つ手前で止める", "3手目を飛ばす"), (INK, BROWN, PURPLE)):
        ax.set_title(tt, color=col, fontsize=12)
        for t in range(5):
            ax.text(-1.0, t, "始め" if t == 0 else f"{t}手目", ha="right", va="center", fontsize=9)
            for i, s in enumerate(w[t]):
                off = s != base[t][i]
                ax.text(i, t, str(s), ha="center", va="center", fontsize=11, color="white" if off else INK,
                        bbox=dict(boxstyle="circle,pad=0.25", fc=col if off else "white", ec=col if off else LIGHT))
        ax.set_xlim(-2.4, 6.6); ax.set_ylim(4.6, -.6); ax.axis("off")
    fig.tight_layout(); save(fig, "a3922_slip_picture.png", SRC + "。数字は糸の番号。塗った丸は、間違えないひもと糸が違う場所")

    # ---- 図2：1回と2回 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); x = np.arange(3)
    for ax, (name, _), col in zip(axes, KINDS, (BROWN, PURPLE)):
        for off, m, al in ((-.2, 1, 1), (.2, 2, .5)):
            r = next(q for q in main_rows if q["slip"] == name and q["times"] == m); v = [r[f"hidden_pct_{a}"] for a in (1, 2, 3)]
            ax.bar(x + off, v, .38, color=col, alpha=al, label=f"間違い{m}回")
            for i, k in zip(x, v):
                ax.text(i + off, k + 1, f"{f(k, 1)}%", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["色違い1本", "色違い2本", "色違い3本"]); ax.set_title(name); ax.set_ylim(0, 82); ax.legend(frameon=False)
    axes[0].set_ylabel("色の並びに出ない割合（%）")
    fig.tight_layout(); save(fig, "a3922_one_and_two.png", SRC + "。7本・120手。起きる手と色違いの選び方の全部")

    # ---- 図3：2回の間の手数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (name, _), col in zip(axes, KINDS, (BROWN, PURPLE)):
        g = [r for r in gaps if r["slip"] == name]
        for a, mk, ls in ((1, "o", "-"), (2, "s", "--"), (3, "^", ":")):
            ax.plot([r["gap_mod14"] for r in g], [r[f"hidden_pct_{a}"] for r in g], ls, marker=mk, color=col, label=f"色違い{a}本")
        ax.set_xticks(range(1, 15)); ax.set_ylim(0, 105); ax.set_title(name); ax.set_xlabel("2回の間違いの間の手数（1〜14手）"); ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("色の並びに出ない割合（%）")
    fig.tight_layout(); save(fig, "a3922_by_gap.png", SRC + "。15手より離れた組は、14手ごとに同じ値をくり返すので、14で割った余りの所に入れた")


if __name__ == "__main__":
    main()
