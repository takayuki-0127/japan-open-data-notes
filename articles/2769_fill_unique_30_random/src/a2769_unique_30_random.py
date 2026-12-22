"""2769 答えの盤から手がかりを30個残してでたらめに消すと、答えが1つに決まる盤は1,000枚のうち何%なのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769）の答えの盤1,000枚で、消す順の前から30個を残した盤の答えの数を数える。
確かめ：29・31個、答えの数の分かれ方（100個で打ち切り）、盤の作り直し5通り（種 276901〜276905）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, unique_rate, count_solutions, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, R_OF, C_OF, B_OF, ALL, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2769
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。答えの盤1,000枚、場の種2769"
LIMIT = 100
BINS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 99), (100, 100)]
BIN_LABELS = ["1つ", "2つ", "3〜5", "6〜10", "11〜20", "21〜50", "51〜99", "100以上"]


def r4(x):
    return round_half_up(x, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def list_solutions(puz, limit):
    """答えの盤そのものを limit 枚まで並べる（図3 の例に使う）"""
    p = list(puz); out = []

    def rec():
        best = None
        for i in range(81):
            if p[i]:
                continue
            used = 0
            for j in range(81):
                if p[j] and (R_OF[j] == R_OF[i] or C_OF[j] == C_OF[i] or B_OF[j] == B_OF[i]):
                    used |= 1 << (p[j] - 1)
            m = ALL & ~used
            n = bin(m).count("1")
            if best is None or n < best[0]:
                best = (n, i, m)
        if best is None:
            out.append(p[:]); return len(out) >= limit
        _, i, m = best
        for d in range(9):
            if m >> d & 1:
                p[i] = d + 1
                if rec():
                    return True
                p[i] = 0
        return False

    rec()
    return out


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主な値と、29・31個 ----
    by_k = {}
    for k in (29, 30, 31):
        r, ok = unique_rate(B, puzzle_random, k); by_k[k] = (r, ok)
    ok30 = by_k[30][1]
    # ---- 答えの数（100個で打ち切り） ----
    ns = np.array([count_solutions(puzzle_random(b, 30), LIMIT)[0] for b in B])
    assert [j for j in range(len(B)) if ns[j] == 1] == ok30
    dist = [{"solutions": l, "boards": int(((ns >= a) & (ns <= b)).sum()),
             "share_pct": r4(((ns >= a) & (ns <= b)).mean() * 100)} for (a, b), l in zip(BINS, BIN_LABELS)]
    out["main"] = {"clues": 30, "boards": len(B), "unique_boards": len(ok30), "unique_pct": r4(by_k[30][0]),
                   "unique_board_numbers": [j + 1 for j in ok30],
                   "by_clues": {str(k): {"unique_boards": len(v[1]), "unique_pct": r4(v[0])} for k, v in by_k.items()},
                   "solutions_limit": LIMIT, "solutions_dist": dist,
                   "solutions_2_to_10_boards": int(((ns >= 2) & (ns <= 10)).sum()),
                   "solutions_median": int(q_inv(ns, 0.5)), "solutions_q10": int(q_inv(ns, 0.1)), "solutions_q25": int(q_inv(ns, 0.25)),
                   "solutions_q50_is_cut": bool(q_inv(ns, 0.5) >= LIMIT)}
    print("main", round(time.time() - t0, 1), out["main"])

    # ---- 盤の作り直し ----
    ref = []
    for s in range(1, 6):
        seed = NO * 100 + s; b2 = make_field(seed=seed)
        row = {"seed": seed}
        for k in (29, 30, 31):
            row[f"unique_pct_{k}"] = r4(unique_rate(b2, puzzle_random, k)[0])
        ref.append(row)
    v30 = [r["unique_pct_30"] for r in ref]
    out["refield"] = {"rows": ref, "unique_pct_30_min": min(v30), "unique_pct_30_max": max(v30),
                      "unique_pct_30_all6_mean": r4(np.mean(v30 + [by_k[30][0]]))}
    print("refield", round(time.time() - t0, 1), out["refield"])

    # ---- 例：答えがちょうど2つの最初の盤 ----
    j2 = int(np.flatnonzero(ns == 2)[0]); p2 = puzzle_random(B[j2], 30); sols = list_solutions(p2, 3)
    assert len(sols) == 2 and B[j2]["grid"] in sols
    diff = [i for i in range(81) if sols[0][i] != sols[1][i]]
    other = sols[1] if sols[0] == B[j2]["grid"] else sols[0]
    out["example_two_answers"] = {"board": j2 + 1, "cells_differ": len(diff), "cells": diff}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "solutions_dist.csv", dist)
    wcsv(RES / "refield.csv", [{"seed": 2769, **{f"unique_pct_{k}": r4(by_k[k][0]) for k in (29, 30, 31)}}] + ref)
    wcsv(DATA / "solutions_by_board.csv", [{"board": j + 1, "solutions_cut_at_100": int(n)} for j, n in enumerate(ns)])

    # ---- 図1：29・30・31個 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    v = [by_k[k][0] for k in (29, 30, 31)]
    ax.bar(range(3), v, color=[LIGHT, BLUE, LIGHT], width=0.55, label="主な場（1,000枚）")
    for i, k in enumerate((29, 30, 31)):
        ax.plot([i + (s - 2) * 0.07 for s in range(5)], [r[f"unique_pct_{k}"] for r in ref], "o", color=ORANGE, ms=5,
                label="作り直した盤（5通り）" if i == 0 else None)
        ax.text(i - 0.31, v[i], f"{v[i]:.1f}%", ha="right", va="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["29個", "30個", "31個"]); ax.set_xlim(-0.65, 2.5)
    ax.set_ylim(0, max(v + [r["unique_pct_31"] for r in ref]) * 1.3)
    ax.set_xlabel("でたらめに残した手がかりの数"); ax.set_ylabel("答えが1つに決まる盤（%）")
    ax.set_title("でたらめに30個残すと、答えが1つの盤は1.2%"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_unique_rate.png", SRC)

    # ---- 図2：答えの数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ys = [d["boards"] for d in dist]
    ax.bar(range(len(ys)), ys, color=[ORANGE] + [BLUE] * (len(ys) - 2) + [GRAY], width=0.7)
    for i, y in enumerate(ys):
        ax.text(i, y + max(ys) * 0.015, f"{y}", ha="center", fontsize=9)
    ax.set_xticks(range(len(ys))); ax.set_xticklabels(BIN_LABELS, fontsize=9)
    ax.set_ylim(0, max(ys) * 1.12)
    ax.set_xlabel("答えの数（100個見つけたら打ち切り）"); ax.set_ylabel("盤の数（1,000枚のうち）")
    ax.set_title("手がかり30個の盤の答えの数")
    save(fig, f"a{NO}_solutions_dist.png", SRC)

    # ---- 図3：答えが2つある盤の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.7))
    for ax, sol, tt in [(axes[0], B[j2]["grid"], "1つ目の答え（もとの答えの盤）"), (axes[1], other, "2つ目の答え")]:
        for i in diff:
            ax.add_patch(plt.Rectangle((C_OF[i], R_OF[i]), 1, 1, color="#fbd9c9", lw=0))
        for g in range(10):
            lw = 1.6 if g % 3 == 0 else 0.5
            ax.plot([g, g], [0, 9], color=INK, lw=lw); ax.plot([0, 9], [g, g], color=INK, lw=lw)
        for i in range(81):
            clue = p2[i] > 0
            ax.text(C_OF[i] + 0.5, R_OF[i] + 0.52, str(sol[i]), ha="center", va="center", fontsize=12 if clue else 10.5,
                    fontweight="bold" if clue else "normal", color=INK if clue else (ORANGE if i in diff else GRAY))
        ax.set_xlim(-0.05, 9.05); ax.set_ylim(9.05, -0.05); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(tt, fontsize=11)
    fig.suptitle(f"盤{j2 + 1}：手がかり30個（黒の太字）で答えが2つ。色のついた{len(diff)}マスが違う", fontsize=12, y=1.0)
    save(fig, f"a{NO}_two_answers.png", SRC, y=0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
