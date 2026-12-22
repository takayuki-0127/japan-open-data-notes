"""2778 手がかりの個数が同じでも、9つの数字のうち1つが1つも置かれていない盤で、答えが1つに決まる割合は何%なのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚。手がかりの個数は同じ（主な比べは40個）で、1つの数字を置かない盤とでたらめの盤を比べる。
2つの数字を置かない盤は、その2つを入れかえた盤も答えになるので、答えは必ず2つ以上（作りどおり0%）。これも確かめに数える。
場面の種（2778）は、盤を作り直す確かめ（seed 277801〜277805）にだけ使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, puzzle_missing, unique_rate, field_check, round_half_up, UNITS,
                    FIELD_EXPECTED, RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事2778）。企画165の共通の場、乱数 seed 2769"
KS = (30, 35, 40, 45)
SEEDS = [2778 * 100 + k for k in range(1, 6)]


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


def swapped_is_answer(b, k):
    """2つの数字を置かない盤で、答えの盤のその2つを入れかえた盤も、手がかりと合い、重なりのない別の答えになっているか"""
    p = puzzle_missing(b, k, n_missing=2); a, c = b["missing"]
    g = [c if v == a else a if v == c else v for v in b["grid"]]
    return g != b["grid"] and all(x == 0 or x == y for x, y in zip(p, g)) and all(len({g[i] for i in u}) == 9 for u in UNITS)


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED

    ok = {}; rows = []
    for k in KS:
        r, ok["random", k] = unique_rate(B, puzzle_random, k)
        a, ok["miss1", k] = unique_rate(B, puzzle_missing, k, n_missing=1)
        c, ok["miss2", k] = unique_rate(B, puzzle_missing, k, n_missing=2)
        rows.append({"clues": k, "random_pct": r, "missing1_pct": a, "missing2_pct": c, "random_minus_missing1_pt": r - a})
    out["by_clues"] = rows
    m = rows[KS.index(40)]
    R, A = set(ok["random", 40]), set(ok["miss1", 40])
    p1 = [puzzle_missing(b, 40, 1) for b in B]; pr = [puzzle_random(b, 40) for b in B]
    assert all(sum(1 for v in p if v) == 40 for p in p1 + pr) and all(b["missing"][0] not in p for p, b in zip(p1, B))
    kinds = [len(set(p) - {0}) for p in pr]
    natural = [j for j, n in enumerate(kinds) if n == 8]
    out["main"] = {**m, "ratio_random_over_missing1": m["random_pct"] / m["missing1_pct"],
                   "same_board": {"both": len(R & A), "only_random": len(R - A), "only_missing1": len(A - R), "neither": 1000 - len(R | A)},
                   "random_boards_with_missing_digit": len(natural)}
    out["two_missing"] = {"boards": len(B), "unique_by_clues": {k: len(ok["miss2", k]) for k in KS},
                          "swapped_grid_is_answer_40": sum(swapped_is_answer(b, 40) for b in B)}
    print("main", round(time.time() - t0, 1))
    # ---- 盤を作り直す ----
    rob = [{"seed": 2769, "random_pct": m["random_pct"], "missing1_pct": m["missing1_pct"], "random_minus_missing1_pt": m["random_minus_missing1_pt"]}]
    for s in SEEDS:
        F = make_field(seed=s)
        r = unique_rate(F, puzzle_random, 40)[0]; a = unique_rate(F, puzzle_missing, 40, n_missing=1)[0]
        rob.append({"seed": s, "random_pct": r, "missing1_pct": a, "random_minus_missing1_pt": r - a})
        print(s, round(time.time() - t0, 1))
    d = [x["random_minus_missing1_pt"] for x in rob[1:]]; a = [x["missing1_pct"] for x in rob[1:]]
    out["remake"] = {"rows": rob, "diff_min": min(d), "diff_max": max(d), "diff_mean": float(np.mean(d)),
                     "missing1_min": min(a), "missing1_max": max(a)}

    with open(RES / "a2778_main.json", "w", encoding="utf-8") as f:
        json.dump(conv(out), f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_clues.csv", rows)
    wcsv(RES / "remake.csv", rob)
    M2 = set(ok["miss2", 40])
    wcsv(DATA / "boards_40.csv", [{"board": j + 1, "missing_digit": b["missing"][0], "second_missing_digit": b["missing"][1],
                                   "unique_random": int(j in R), "unique_missing1": int(j in A), "unique_missing2": int(j in M2)} for j, b in enumerate(B)])

    # ---- 図1：40個の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = [m["random_pct"], m["missing1_pct"], m["missing2_pct"]]
    ax.bar(range(3), v, color=[GRAY, BLUE, ORANGE], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.7, fmt(x, 1) + "%" + ("（作りどおり）" if i == 2 else ""), ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["でたらめ", "1つの数字を置かない", "2つの数字を置かない"])
    ax.set_ylabel("答えが1つに決まる盤の割合（%）"); ax.set_ylim(0, 42)
    ax.set_title("手がかり40個：1つ置かないと下がり、2つ置かないと必ず0%")
    save(fig, "a2778_main40.png", SRC, y=-0.03)

    # ---- 図2：個数ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for key, c, lab, dy, ha in [("random_pct", GRAY, "でたらめ", 1.8, "right"), ("missing1_pct", BLUE, "1つの数字を置かない", -4.2, "left"),
                                ("missing2_pct", ORANGE, "2つの数字を置かない（作りどおり0%）", None, None)]:
        y = [r[key] for r in rows]
        ax.plot(KS, y, "o-", color=c, lw=2, ms=7, label=lab, clip_on=False, zorder=3)
        if dy is not None:
            for k, yy in zip(KS, y):
                if k == 30:                     # 30個は2つの点が重なるので、左に上下に並べる
                    ax.text(k - 0.3, 3.6 if ha == "right" else 0.7, fmt(yy, 1), ha="right", fontsize=9.5, color=INK if ha == "right" else BLUE)
                else:
                    ax.text(k + (0.25 if ha == "left" else -0.25), yy + dy, fmt(yy, 1), ha=ha, fontsize=9.5, color=INK if ha == "right" else BLUE)
    ax.set_xticks(KS); ax.set_xlim(28.5, 46.5); ax.set_ylim(0, 68)
    ax.set_xlabel("手がかりの個数"); ax.set_ylabel("答えが1つに決まる盤の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("30〜45個のどれでも、1つの数字を置かない盤が低い")
    save(fig, "a2778_by_clues.png", SRC, y=-0.03)

    # ---- 図3：作り直し ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, r in enumerate(rob):
        ax.plot([r["missing1_pct"], r["random_pct"]], [i, i], color=LIGHT, lw=3, zorder=1)
        ax.text(r["random_pct"] + 0.9, i, "差 " + fmt(r["random_minus_missing1_pt"], 1), va="center", fontsize=9.5)
    ax.scatter([r["missing1_pct"] for r in rob], range(len(rob)), color=BLUE, s=60, zorder=2, label="1つの数字を置かない")
    ax.scatter([r["random_pct"] for r in rob], range(len(rob)), color=GRAY, s=60, zorder=2, label="でたらめ")
    ax.set_yticks(range(len(rob))); ax.set_yticklabels(["主な場"] + [f"作り直し{k}" for k in range(1, 6)]); ax.invert_yaxis()
    ax.set_xlim(0, 46); ax.set_xlabel("答えが1つに決まる盤の割合（%、手がかり40個）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("盤を作り直しても低いが、差の大きさは振れる（差はポイント）")
    save(fig, "a2778_remake.png", SRC + "、作り直しは seed 277801〜277805", y=-0.03)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
