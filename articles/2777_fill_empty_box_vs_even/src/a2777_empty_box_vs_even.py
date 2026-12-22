"""2777 3×3の枠のうち1つに手がかりが1つもない盤は、9つの枠にそろえて置いた盤より、答えが1つに決まる割合が何ポイント低いのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚。手がかりの個数は同じ（主な比べは36個）で、置く場所だけを変える。
1つの枠に置かない／9つの枠にそろえる／でたらめ の3つの置き方で、答えが1つに決まる盤の割合を数える。
場面の種（2777）は、盤を作り直す確かめ（seed 277701〜277705）にだけ使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, puzzle_empty_box, puzzle_balanced, unique_rate, field_check, round_half_up,
                    n_clues, FIELD_EXPECTED, BOXES, RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2777）。企画165の共通の場、乱数 seed 2769"
KS = (30, 36, 40)
SEEDS = [2777 * 100 + k for k in range(1, 6)]


def conv(o):
    if isinstance(o, dict):
        return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return round_half_up(o, 6)
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.4f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def fmt(x, nd):
    return f"{round_half_up(x, nd):,.{nd}f}"


def box_counts(p):
    return [sum(1 for i in bx if p[i]) for bx in BOXES]


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    # ---- 主な比べ ----
    ok = {}; rows = []
    for k in KS:
        e, ok["empty", k] = unique_rate(B, puzzle_empty_box, k)
        v, ok["even", k] = unique_rate(B, puzzle_balanced, k)
        r, ok["random", k] = unique_rate(B, puzzle_random, k)
        rows.append({"clues": k, "empty_box_pct": e, "even_pct": v, "random_pct": r,
                     "even_minus_empty_pt": v - e, "even_minus_random_pt": v - r, "random_minus_empty_pt": r - e})
    out["by_clues"] = rows
    m = rows[KS.index(36)]
    E, V = set(ok["empty", 36]), set(ok["even", 36])
    # 置き方の確かめ：手がかりの個数と、枠ごとの個数
    ce = [box_counts(puzzle_empty_box(b, 36)) for b in B]
    cv = [box_counts(puzzle_balanced(b, 36)) for b in B]
    cr = [box_counts(puzzle_random(b, 36)) for b in B]
    assert all(sum(c) == 36 for c in ce + cv + cr)
    assert all(c[b["empty_box"]] == 0 for c, b in zip(ce, B)) and all(c == [4] * 9 for c in cv)
    out["main"] = {**m, "ratio_even_over_empty": m["even_pct"] / m["empty_box_pct"],
                   "same_board": {"both": len(E & V), "only_even": len(V - E), "only_empty": len(E - V), "neither": 1000 - len(E | V)},
                   "random_boards_with_empty_box": sum(1 for c in cr if min(c) == 0),
                   "random_min_box_mean": float(np.mean([min(c) for c in cr])), "random_max_box_mean": float(np.mean([max(c) for c in cr])),
                   "empty_other_box_max_mean": float(np.mean([max(c) for c in ce]))}
    # ---- 置かない枠を真ん中（枠4）に決める ----
    c4 = unique_rate(B, puzzle_empty_box, 36, box=4)[0]
    out["fixed_center_box"] = {"empty_center_pct": c4, "even_minus_center_pt": m["even_pct"] - c4}
    print("main", round(time.time() - t0, 1))
    # ---- 盤を作り直す ----
    rob = [{"seed": 2769, "empty_box_pct": m["empty_box_pct"], "even_pct": m["even_pct"], "random_pct": m["random_pct"],
            "even_minus_empty_pt": m["even_minus_empty_pt"]}]
    for s in SEEDS:
        F = make_field(seed=s)
        e, v, r = (unique_rate(F, f, 36)[0] for f in (puzzle_empty_box, puzzle_balanced, puzzle_random))
        rob.append({"seed": s, "empty_box_pct": e, "even_pct": v, "random_pct": r, "even_minus_empty_pt": v - e})
        print(s, round(time.time() - t0, 1))
    d = [x["even_minus_empty_pt"] for x in rob[1:]]
    out["remake"] = {"rows": rob, "diff_min": min(d), "diff_max": max(d), "diff_mean": float(np.mean(d))}

    with open(RES / "a2777_main.json", "w", encoding="utf-8") as f:
        json.dump(conv(out), f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_clues.csv", rows)
    wcsv(RES / "remake.csv", rob)
    wcsv(DATA / "boards_36.csv", [{"board": j + 1, "empty_box": b["empty_box"], "unique_empty_box": int(j in E), "unique_even": int(j in V),
                                   "unique_random": int(j in set(ok["random", 36]))} for j, b in enumerate(B)])

    # ---- 図1：36個の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = [m["empty_box_pct"], m["random_pct"], m["even_pct"]]
    ax.bar(range(3), v, color=[ORANGE, GRAY, BLUE], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.5, fmt(x, 1) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["1つの枠に置かない", "でたらめ", "9つの枠にそろえる\n（4個ずつ）"])
    ax.set_ylabel("答えが1つに決まる盤の割合（%）"); ax.set_ylim(0, 31)
    ax.set_title("手がかりは同じ36個でも、置く場所の偏りで割合が変わる")
    save(fig, "a2777_main36.png", SRC, y=-0.03)

    # ---- 図2：30・36・40個 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(KS)); w = 0.26
    for off, key, c, lab in [(-w, "empty_box_pct", ORANGE, "1つの枠に置かない"), (0, "random_pct", GRAY, "でたらめ"), (w, "even_pct", BLUE, "9つの枠にそろえる")]:
        y = [r[key] for r in rows]
        ax.bar(x + off, y, width=w * 0.94, color=c, label=lab)
        for xi, yy in zip(x + off, y):
            ax.text(xi, yy + 0.6, fmt(yy, 1), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['clues']}個\n（差 {fmt(r['even_minus_empty_pt'], 1)}ポイント）" for r in rows])
    ax.set_xlabel("手がかりの個数（かっこ内は、そろえる−1つの枠に置かない）")
    ax.set_ylabel("答えが1つに決まる盤の割合（%）"); ax.set_ylim(0, 50); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("30・36・40個のどれでも、1つの枠に置かない盤が低い")
    save(fig, "a2777_by_clues.png", SRC, y=-0.08)

    # ---- 図3：作り直し ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, r in enumerate(rob):
        ax.plot([r["empty_box_pct"], r["even_pct"]], [i, i], color=LIGHT, lw=3, zorder=1)
        ax.text(r["even_pct"] + 0.6, i, "差 " + fmt(r["even_minus_empty_pt"], 1), va="center", fontsize=9.5)
    ax.scatter([r["empty_box_pct"] for r in rob], range(len(rob)), color=ORANGE, s=60, zorder=2, label="1つの枠に置かない")
    ax.scatter([r["even_pct"] for r in rob], range(len(rob)), color=BLUE, s=60, zorder=2, label="9つの枠にそろえる")
    ax.set_yticks(range(len(rob))); ax.set_yticklabels(["主な場"] + [f"作り直し{k}" for k in range(1, 6)]); ax.invert_yaxis()
    ax.set_xlim(0, 32); ax.set_xlabel("答えが1つに決まる盤の割合（%、手がかり36個）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("盤を作り直しても、差の向きは変わらない（差はポイント）")
    save(fig, "a2777_remake.png", SRC + "、作り直しは seed 277701〜277705", y=-0.03)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
