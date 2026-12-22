"""2773 手がかりを点対称に置くと、でたらめに置くのと比べて、同じ個数で答えが1つに決まる割合は何ポイント違うのか？（数字を埋めるパズル）

企画165の共通の場（場の種2769、答えの盤1,000枚）。同じ答えの盤に、同じ個数の手がかりを「でたらめ」と「点対称」で置き、
答えが1つに決まる盤の割合（%）の差（点対称−でたらめ、ポイント）を数える。主な比べは40個。
確かめ：20〜50個（5個ごと）、盤を作り直す（seed 2773×100＋1〜5、30〜50個）、場と作り直しを合わせた6,000枚。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, puzzle_random, puzzle_sym, n_clues, is_unique, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2773
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画165の共通の場、乱数 seed 2769"
R = lambda x, nd=4: round_half_up(x, nd)
KS = (20, 25, 30, 35, 40, 45, 50)
KS_RE = (30, 35, 40, 45, 50)


def compare(boards, k):
    """同じ答えの盤ごとに、2つの置き方で答えが1つか（0/1）を並べる"""
    a = np.zeros(len(boards), int); s = np.zeros(len(boards), int)
    for j, b in enumerate(boards):
        pa, ps = puzzle_random(b, k), puzzle_sym(b, k)
        assert n_clues(pa) == n_clues(ps) == k
        assert all((ps[i] > 0) == (ps[80 - i] > 0) for i in range(81))
        a[j] = is_unique(pa); s[j] = is_unique(ps)
    return a, s


def row(label, k, a, s):
    n = len(a); d = s - a
    return {"case": label, "k": k, "n": n, "random_n": int(a.sum()), "sym_n": int(s.sum()),
            "random_pct": R(a.mean() * 100), "sym_pct": R(s.mean() * 100), "diff_pt": R(d.mean() * 100),
            "both": int((a & s).sum()), "only_random": int((d == -1).sum()), "only_sym": int((d == 1).sum()),
            "neither": int(((a + s) == 0).sum()),
            "diff_se_pt": R(d.std(ddof=1) / np.sqrt(n) * 100)}


def main():
    t0 = time.time()
    B = make_field()
    got = field_check(B)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    raw = {k: [compare(B, k)] for k in KS}
    main_rows = [row("場（seed 2769）", k, *raw[k][0]) for k in KS]
    re_rows = []
    for m in range(1, 6):
        sd = NO * 100 + m
        B2 = make_field(seed=sd)
        for k in KS_RE:
            r = compare(B2, k); raw[k].append(r)
            re_rows.append(row(f"作り直し（seed {sd}）", k, *r))
    summ = []
    for k in KS_RE:
        ds = [r["diff_pt"] for r in re_rows if r["k"] == k]
        d0 = next(r["diff_pt"] for r in main_rows if r["k"] == k)
        ran = [r["random_pct"] for r in re_rows if r["k"] == k]
        syn = [r["sym_pct"] for r in re_rows if r["k"] == k]
        al = row("6通りを合わせた6,000枚", k, np.concatenate([a for a, _ in raw[k]]), np.concatenate([s for _, s in raw[k]]))
        summ.append({"k": k, "diff_field_pt": d0, "remade_min_pt": min(ds), "remade_max_pt": max(ds),
                     "remade_mean_pt": R(np.mean(ds)), "remade_minus": sum(d < 0 for d in ds), "remade_plus": sum(d > 0 for d in ds),
                     "field_inside_remade_range": bool(min(ds) <= d0 <= max(ds)),
                     "random_remade_min": min(ran), "random_remade_max": max(ran), "sym_remade_min": min(syn), "sym_remade_max": max(syn),
                     "all6_random_pct": al["random_pct"], "all6_sym_pct": al["sym_pct"], "all6_diff_pt": al["diff_pt"],
                     "all6_diff_se_pt": al["diff_se_pt"]})
    out["main"] = next(r for r in main_rows if r["k"] == 40)
    out["by_k"] = main_rows
    out["remade_summary"] = summ
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "by_k.csv", main_rows)
    write_csv(RES / "remade.csv", re_rows)
    write_csv(RES / "remade_summary.csv", summ)
    write_csv(DATA / "unique_per_board.csv",
              [{"board": j + 1, **{f"random{k}": int(raw[k][0][0][j]) for k in KS}, **{f"sym{k}": int(raw[k][0][1][j]) for k in KS}}
               for j in range(len(B))])
    figs(main_rows, re_rows, summ, B[0])
    print(json.dumps(main_rows, ensure_ascii=False)); print(json.dumps(re_rows, ensure_ascii=False)); print(json.dumps(summ, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def draw_board(ax, p, title, color):
    for i in range(10):
        ax.plot([i, i], [0, 9], color=INK, lw=1.8 if i % 3 == 0 else 0.5)
        ax.plot([0, 9], [i, i], color=INK, lw=1.8 if i % 3 == 0 else 0.5)
    for i, v in enumerate(p):
        if v:
            ax.add_patch(plt.Rectangle((i % 9, i // 9), 1, 1, color=color, alpha=0.25, lw=0))
            ax.text(i % 9 + 0.5, i // 9 + 0.53, str(v), ha="center", va="center", fontsize=11)
    ax.set_xlim(-0.1, 9.1); ax.set_ylim(9.1, -0.1); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=11)


def figs(mr, rr, summ, b1):
    # 図1：2つの置き方の例（盤1、40個）
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.5))
    draw_board(axs[0], puzzle_random(b1, 40), "でたらめに置く（盤1、40個）", BLUE)
    draw_board(axs[1], puzzle_sym(b1, 40), "点対称に置く（盤1、40個）", ORANGE)
    save(fig, f"a{NO}_two_layouts.png", SRC + "。答えの盤は同じ。点対称は、盤を半回転しても手がかりのある場所が同じ", y=0.03)
    # 図2：個数ごとの割合
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(mr)); w = 0.38
    ax.bar(x - w / 2, [r["random_pct"] for r in mr], w, color=BLUE, label="でたらめ")
    ax.bar(x + w / 2, [r["sym_pct"] for r in mr], w, color=ORANGE, label="点対称")
    for i, r in enumerate(mr):
        ax.text(i - w / 2, r["random_pct"] + 1, f"{r['random_pct']:.1f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, r["sym_pct"] + 1, f"{r['sym_pct']:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{r['k']}個" for r in mr]); ax.set_ylim(0, 90)
    ax.set_xlabel("手がかりの数"); ax.set_ylabel("答えが1つに決まる盤の割合（%）"); ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_rate_by_k.png", SRC + "。各1,000枚")
    # 図3：差の振れ
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for i, k in enumerate(KS_RE):
        ds = [r["diff_pt"] for r in rr if r["k"] == k]
        ax.plot([i] * len(ds), ds, "o", mfc="none", mec=GRAY, ms=8, mew=1.6, label="作り直した5通り（各1,000枚）" if i == 0 else None)
        ax.plot(i - 0.15, summ[i]["diff_field_pt"], "D", color=ORANGE, ms=8, label="場の1,000枚" if i == 0 else None)
        ax.plot(i + 0.15, summ[i]["all6_diff_pt"], "s", color=BLUE, ms=8, label="6通りを合わせた6,000枚" if i == 0 else None)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(range(len(KS_RE)), [f"{k}個" for k in KS_RE]); ax.set_xlim(-0.5, len(KS_RE) - 0.5); ax.set_ylim(-5, 5)
    ax.set_xlabel("手がかりの数"); ax.set_ylabel("差（点対称−でたらめ、ポイント）"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, f"a{NO}_diff_remade.png", SRC + "。作り直しは seed 277301〜277305。重なった点は差が同じか近い")


if __name__ == "__main__":
    main()
