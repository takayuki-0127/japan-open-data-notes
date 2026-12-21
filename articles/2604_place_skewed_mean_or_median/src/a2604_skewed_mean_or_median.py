"""2604 客の6割が通りの左3分の1に住むと、2つの売り場が寄る位置は、客の平均の位置と真ん中の客の位置の
どちらに近いのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の片寄った客 skew をそのまま使う。250m・750m から交互に動かし（dynamics）、
落ち着いた位置を、客の平均の位置と真ん中の客の位置（q_inv）と比べる。
確かめ：6割を5割・7割・8割にする（共通の場の g・r から np.where(g < p, r*1000/3, 1000/3 + r*2000/3) で作り直す）、
場を作り直す（make_field(seed=260401〜260405)）。この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2604×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dynamics, shares_line, field_check, FIELD_EXPECTED, q_inv, STREET,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2604
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のまっすぐな通り1,000m・客10,000人（共通の場、乱数 seed 2601）"


def skew_of(g, r, p):
    return np.where(g < p, r * STREET / 3, STREET / 3 + r * (STREET - STREET / 3))


def formula(p):
    """客が連続でいるときの平均と真ん中（左3分の1に割合 p、残りに 1−p、それぞれ一様）"""
    mean = p * (STREET / 6) + (1 - p) * (STREET / 3 + STREET / 3)
    if p >= 0.5:
        med = 0.5 / p * (STREET / 3)
    else:
        med = STREET / 3 + (0.5 - p) / (1 - p) * (STREET * 2 / 3)
    return float(mean), float(med)


def run(xx, label, p):
    d = dynamics(xx, [250, 750])
    fin = [float(v) for v in d["pos"][-1]]
    mean = float(np.mean(xx)); med = float(q_inv(xx, 0.5))
    fm, fmed = formula(p)
    return {"label": label, "p_left": p, "settled": bool(d["settled"]), "moves": int(d["moves"]), "final_pos": fin,
            "final_share": [float(v) for v in shares_line(xx, fin)["share"]],
            "mean": mean, "median": med, "dist_to_median": abs(fin[0] - med), "dist_to_mean": abs(fin[0] - mean),
            "closer_to": "median" if abs(fin[0] - med) < abs(fin[0] - mean) else "mean",
            "left_n": int((xx < STREET / 3).sum()), "formula_mean": fm, "formula_median": fmed}, d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    sk = F["skew"]

    # ---- 主な比べ ----
    main, d = run(sk, "共通の場（左3分の1に6割）", 0.6)
    pos = d["pos"]
    main["pos_after_move1"] = [float(v) for v in pos[1]]
    out["main"] = main
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：片寄りの割合を変える ----
    by_p = []
    for p in (0.5, 0.6, 0.7, 0.8):
        if p == 0.6:
            by_p.append(main); continue
        r, _ = run(skew_of(F["g"], F["r"], p), f"左3分の1に{int(p*10)}割", p)
        by_p.append(r)
    out["by_p"] = by_p
    # ---- 確かめ2：場を作り直す ----
    by_seed = []
    for k in range(1, 6):
        seed = NO * 100 + k
        r, _ = run(make_field(seed=seed)["skew"], f"場の種{seed}", 0.6)
        r["seed"] = seed
        by_seed.append(r)
    out["by_seed"] = by_seed
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,p_left,settled,moves,final_a,final_b,mean,median,dist_to_median,dist_to_mean,closer_to,formula_mean,formula_median\n")
        for r in by_p + by_seed:
            f.write(f"{r['label']},{r['p_left']},{r['settled']},{r['moves']},{r['final_pos'][0]:.0f},{r['final_pos'][1]:.0f},"
                    f"{r['mean']:.6f},{r['median']:.6f},{r['dist_to_median']:.6f},{r['dist_to_mean']:.6f},{r['closer_to']},"
                    f"{r['formula_mean']:.6f},{r['formula_median']:.6f}\n")
    with open(DATA / "positions_by_move.csv", "w", encoding="utf-8") as f:
        f.write("move,pos_a,pos_b\n")
        for t, p in enumerate(pos):
            f.write(f"{t},{p[0]:.0f},{p[1]:.0f}\n")
    edges = np.arange(0, 1001, 20)
    cnt, _ = np.histogram(sk, bins=edges)
    with open(DATA / "customers_20m.csv", "w", encoding="utf-8") as f:
        f.write("from_m,to_m,customers\n")
        for a, b, c in zip(edges[:-1], edges[1:], cnt):
            f.write(f"{a},{b},{c}\n")

    # ---- 図1：客の住む所と、平均・真ん中・落ち着いた位置 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(edges[:-1], cnt, width=20, align="edge", color=LIGHT, edgecolor="white", lw=0.5)
    ymax = cnt.max() * 1.45
    for v, c, lab, yy in ((main["median"], BLUE, f"真ん中の客 {main['median']:.1f}m", 0.93),
                          (main["final_pos"][0], INK, f"落ち着いた位置 {main['final_pos'][0]:.0f}m（2つ重なる）", 0.80),
                          (main["mean"], ORANGE, f"客の平均 {main['mean']:.1f}m", 0.67)):
        ax.axvline(v, color=c, lw=1.2, ls="-" if c == INK else "--")
        ax.text(v + 8, ymax * yy, lab, color=c, fontsize=9, ha="left", va="center")
    ax.set_xlim(0, 1000); ax.set_ylim(0, ymax)
    ax.set_xlabel("通りの位置（m）"); ax.set_ylabel("20m ごとの客の数（人）")
    ax.set_title("2つの売り場は、平均ではなく真ん中の客の位置に寄った")
    save(fig, f"a{NO}_customers_and_positions.png", SRC + "。左3分の1（0〜333.3m）に6割")

    # ---- 図2：位置の動き ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    t = np.arange(len(pos))
    ax.step(t, pos[:, 0], where="post", color=BLUE, label="売り場1（始め250m）")
    ax.step(t, pos[:, 1], where="post", color=ORANGE, label="売り場2（始め750m）", lw=1)
    ax.axhline(main["median"], color=BLUE, lw=0.8, ls="--")
    ax.axhline(main["mean"], color=ORANGE, lw=0.8, ls="--")
    ax.text(len(pos) - 1, main["median"] - 12, "真ん中の客", ha="right", va="top", fontsize=9, color=BLUE)
    ax.text(len(pos) - 1, main["mean"] + 12, "客の平均", ha="right", va="bottom", fontsize=9, color=ORANGE)
    ax.set_xlim(0, len(pos) - 1); ax.set_ylim(0, 1000)
    ax.set_xlabel("動かした回数（1回に1つずつ）"); ax.set_ylabel("売り場の位置（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"1回目に売り場1が{pos[1][0]:.0f}m へ移り、{main['moves']}回で{main['final_pos'][0]:.0f}m に落ち着いた")
    save(fig, f"a{NO}_positions.png", SRC)

    # ---- 図3：片寄りの割合を変える ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ps = [r["p_left"] * 100 for r in by_p]
    ax.plot(ps, [r["mean"] for r in by_p], "s--", color=ORANGE, label="客の平均")
    ax.plot(ps, [r["median"] for r in by_p], "o--", color=BLUE, label="真ん中の客")
    ax.plot(ps, [r["final_pos"][0] for r in by_p], "D", color=INK, ms=8, mfc="none", mew=1.5, label="落ち着いた位置")
    for r in by_p:
        ax.text(r["p_left"] * 100, r["final_pos"][0] - 22, f"{r['final_pos'][0]:.0f}m", ha="center", va="top", fontsize=9)
    ax.set_xticks(ps); ax.set_xticklabels([f"{int(p)}%" for p in ps])
    ax.set_xlim(46, 86); ax.set_ylim(0, 500)
    ax.set_xlabel("左3分の1に住む客の割合"); ax.set_ylabel("通りの位置（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("片寄りの割合を変えても、落ち着いた位置は真ん中の客の位置と重なった")
    save(fig, f"a{NO}_by_skew.png", SRC + "。割合を変えた客は共通の場の乱数 g・r から作り直した")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
