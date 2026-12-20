"""2464 ふさいだマスの角を斜めにすり抜けてよい決まりにすると、8方向の盤の平均の歩数は何%減るのか？（マス目の距離）

企画139の共通の場（場の種2457）のふさいだ盤（60×60、200枚、1枚5か所の出発のマス、p＝0.2）で、r8（斜めも1歩）の歩数を
すり抜けない決まり（cut="none"、共通の場）と、すり抜けてよい決まり（cut="all"：行き先が通れれば斜めに動ける）で比べる。
数える組：すり抜けない決まりで届く組（出発のマス自身は除く）。数える量：1−（すり抜けてよいときの平均÷すり抜けないときの平均）。
確かめ：cut="one"（縦横のとなりのどちらか1つが通れればよい）、r8h、p＝0.1・0.3（同じ u）、すり抜けてよい決まりで初めて届くマスの数。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, free_cells, pick_starts, grid_steps, pair_mask, open_steps_from, field_check, q_inv,
                    FIELD_EXPECTED, BOARD, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2464、企画139の共通の場）"
BANDS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 60), (61, 200)]
CUT_NAME = {"none": "すり抜けない（共通の場）", "one": "1つ通れればよい", "all": "すり抜けてよい"}


def compare(u, perm, p, rule, cuts=("all",), keep_detail=False):
    free = free_cells(u, p)
    st = pick_starts(free, perm)
    dn = grid_steps(free, st, rule, "none")
    m = pair_mask(dn, st, BOARD)
    base = dn[m]
    op = open_steps_from(st, BOARD, BOARD, rule)[m]
    res = {"p": p, "rule": rule, "n_pairs": int(m.sum()), "mean_none": float(base.mean()), "mean_open": float(op.mean()),
           "none_over_open_pct": float(100 * (base.mean() / op.mean() - 1))}
    detail = None
    for c in cuts:
        dc = grid_steps(free, st, rule, c)
        v = dc[m]
        new_reach = np.isfinite(dc) & ~np.isfinite(dn)
        res[c] = {"mean_cut": float(v.mean()), "drop_pct": float(100 * (1 - v.mean() / base.mean())),
                  "drop_pair_pct": float(100 * (1 - v / base).mean()),
                  "pairs_shorter_pct": float(100 * np.mean(v < base)),
                  "drop_steps_mean": float((base - v).mean()),
                  "cut_over_open_pct": float(100 * (v.mean() / op.mean() - 1)),
                  "n_new_reach": int(new_reach.sum()),
                  "n_pairs_cut_reach": int(pair_mask(dc, st, BOARD).sum())}
        if keep_detail and c == "all":
            detail = (base.copy(), v.copy(), op.copy())
        del dc, v, new_reach
    del dn, m
    return res, detail


def by_band(base, cut, op):
    rows = []
    for lo, hi in BANDS:
        m = (base >= lo) & (base <= hi)
        b, c, o = base[m], cut[m], op[m]
        rows.append({"band": f"{lo}〜{hi}", "lo": lo, "hi": hi, "n_pairs": int(m.sum()),
                     "mean_none": float(b.mean()), "mean_all": float(c.mean()), "mean_open": float(o.mean()),
                     "drop_pct": float(100 * (1 - c.mean() / b.mean())), "drop_pair_pct": float(100 * (1 - c / b).mean()),
                     "pairs_shorter_pct": float(100 * np.mean(c < b))})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    u, perm, _ = make_field()
    main_res, (base, cut, op) = compare(u, perm, 0.2, "r8", cuts=("all", "one"), keep_detail=True)
    out["main"] = main_res
    out["by_band"] = by_band(base, cut, op)
    fine = []
    for v in range(1, 200):
        mm = base == v
        if mm.sum() >= 200:
            fine.append((v, int(mm.sum()), float(cut[mm].mean()), float(100 * (1 - cut[mm].mean() / v))))
    out["drop_steps_dist"] = {"q50": float(q_inv(base - cut, 0.5)), "q90": float(q_inv(base - cut, 0.9)),
                              "max": float((base - cut).max())}
    del base, cut, op
    print("main", round(time.time() - t0, 1))

    rob = []
    r, _ = compare(u, perm, 0.2, "r8h", cuts=("all",)); rob.append(r)
    print("r8h", round(time.time() - t0, 1))
    for p in (0.1, 0.3):
        r, _ = compare(u, perm, p, "r8", cuts=("all",)); rob.append(r)
        print("p", p, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2464_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("p,rule,cut,n_pairs,mean_none,mean_cut,drop_pct,drop_pair_pct,pairs_shorter_pct,n_new_reach,mean_open\n")
        for r in [main_res] + rob:
            for c in ("all", "one"):
                if c in r:
                    x = r[c]
                    f.write(f"{r['p']},{r['rule']},{c},{r['n_pairs']},{r['mean_none']},{x['mean_cut']},{x['drop_pct']},"
                            f"{x['drop_pair_pct']},{x['pairs_shorter_pct']},{x['n_new_reach']},{r['mean_open']}\n")
    with open(RES / "by_band.csv", "w", encoding="utf-8") as f:
        bc = ["band", "n_pairs", "mean_none", "mean_all", "mean_open", "drop_pct", "drop_pair_pct", "pairs_shorter_pct"]
        f.write(",".join(bc) + "\n")
        for r in out["by_band"]:
            f.write(",".join(f"{r[c]}" for c in bc) + "\n")
    with open(DATA / "by_none_steps.csv", "w", encoding="utf-8") as f:
        f.write("none_steps,n_pairs,mean_all,drop_pct\n")
        for v, n, mc, dp in fine:
            f.write(f"{v},{n},{mc:.6f},{dp:.6f}\n")

    # ---- 図1：平均の歩数（p＝0.2、r8） ----
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    labels = [CUT_NAME["none"], CUT_NAME["one"], CUT_NAME["all"], "ふさいでいない盤（式）"]
    vals = [main_res["mean_none"], main_res["one"]["mean_cut"], main_res["all"]["mean_cut"], main_res["mean_open"]]
    cols = [BLUE, LIGHT, ORANGE, GRAY]
    ax.barh(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        t = f"{v:.3f}歩"
        if i in (1, 2):
            t += f"（−{main_res['one' if i == 1 else 'all']['drop_pct']:.3f}%）"
        ax.text(v + 0.4, i, t, va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.45)
    ax.set_xlabel("同じ組（すり抜けない決まりで届く組）の平均の歩数")
    ax.set_title("2割をふさいだ盤、斜めも1歩（r8）：角の決まりで平均の歩数が変わる", fontsize=11.5)
    save(fig, "a2464_mean_steps.png", SRC, y=-0.03)

    # ---- 図2：すり抜けない決まりの歩数ごとの減り ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vv = np.array([f_[0] for f_ in fine]); dd = np.array([f_[3] for f_ in fine])
    ax.plot(vv, dd, color=ORANGE, lw=1.5)
    ax.axhline(main_res["all"]["drop_pct"], color=BLUE, lw=1, ls="--")
    ax.text(vv.max() * 0.12, main_res["all"]["drop_pct"] - 0.4,
            f"全部の組の平均どうし {main_res['all']['drop_pct']:.3f}%", fontsize=9, color=BLUE, va="top")
    ax.set_xlabel("すり抜けない決まりでの歩数")
    ax.set_ylabel("すり抜けてよい決まりでの減り（%）")
    ax.set_xlim(0, vv.max() + 1)
    ax.set_ylim(0, max(dd.max(), main_res["all"]["drop_pct"]) * 1.15)
    ax.set_title("すり抜けない決まりでの歩数ごとの減り（組が200以上の歩数だけ）", fontsize=12)
    save(fig, "a2464_by_none_steps.png", SRC, y=-0.03)

    # ---- 図3：確かめ（決まり・ふさぐ割合） ----
    rows = [("r8・p＝0.1", rob[1]), ("r8・p＝0.2\n（主）", main_res), ("r8・p＝0.3", rob[2]), ("r8h・p＝0.2", rob[0])]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(len(rows)); w = 0.36
    a = [r["all"]["drop_pct"] for _, r in rows]; b = [r["all"]["drop_pair_pct"] for _, r in rows]
    ax.bar(x - w / 2, a, w, color=ORANGE, label="平均どうしの減り（主）")
    ax.bar(x + w / 2, b, w, color=LIGHT, label="組ごとの減りの平均")
    for xi, v in zip(x - w / 2, a):
        ax.text(xi, v + 0.3, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    for xi, v in zip(x + w / 2, b):
        ax.text(xi, v + 0.3, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([n for n, _ in rows])
    ax.set_ylabel("すり抜けてよい決まりでの減り（%）")
    ax.set_ylim(0, max(a + b) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("ふさぐ割合と斜めの数え方を変えた確かめ（すり抜けない→すり抜けてよい）", fontsize=11)
    save(fig, "a2464_robust.png", SRC, y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
