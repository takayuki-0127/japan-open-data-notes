"""2468 6つの向きに動ける六角のマスの盤にすると、10歩で届くマスの数と円の中のマスの数のずれは、四角のマスの盤より何%小さいのか？（マス目の距離）

企画139の共通の場（場の種2457）。主な値は数え上げ（乱数なし）。
六角のマスの盤（となりのマスの真ん中どうしの距離1、`hex_offsets`）：10歩で届くマス＝6方向の歩数≤10、
円の中のマス＝まっすぐの距離≤10（その盤のマス、自分のマスを含む）。
ずれ＝届くマスと円の中のマスの食い違うマス（届くのに円の外＋円の中なのに届かない）の数÷円の中のマスの数。
四角のマスの盤は r4（主）・r8 と比べ、r8h も並べる。
確かめ：n＝1〜20、円の境を≤n＋0.5。
場面の乱数は使わない（場面の種2468は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, Rectangle, Circle
from common import (make_field, field_check, FIELD_EXPECTED, hex_offsets, square_offsets, steps_open, euclid,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2468）"
N = 10
SQ = ("r4", "r8", "r8h")
NAME = {"hex": "六角のマス（6方向）", "r4": "四角・縦横だけ（r4）", "r8": "四角・斜めも1歩（r8）", "r8h": "四角・斜め1.5歩（r8h）"}
COL = {"hex": GREEN, "r4": BLUE, "r8": ORANGE, "r8h": GRAY}


def cells(kind, n, R):
    if kind == "hex":
        q, r, s, e = hex_offsets(R)
        x, y = q + r / 2, r * np.sqrt(3) / 2
        return x, y, s, e
    dx, dy = square_offsets(R)
    return dx.astype(float), dy.astype(float), steps_open(dx, dy, kind), euclid(dx, dy)


def compare(kind, n, half=False):
    R = int(np.ceil(1.5 * n)) + 3
    x, y, s, e = cells(kind, n, R)
    m = s <= n + 1e-9
    c = e <= n + (0.5 if half else 0) + 1e-9
    rn, cn = int((m & ~c).sum()), int((~m & c).sum())
    return {"kind": kind, "n": n, "half": half, "reach": int(m.sum()), "circle": int(c.sum()), "reach_not_circle": rn,
            "circle_not_reach": cn, "mismatch": rn + cn, "mismatch_share_pct": 100 * (rn + cn) / int(c.sum()),
            "outer_edge": int(R)}


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    del field
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値（n＝10） ----
    main = {k: compare(k, N) for k in ("hex",) + SQ}
    h = main["hex"]["mismatch_share_pct"]
    out["main"] = main
    out["hex_smaller_pct"] = {k: 100 * (1 - h / main[k]["mismatch_share_pct"]) for k in SQ}
    out["formula"] = {"hex_reach_3n2_3n_1": 3 * N * N + 3 * N + 1, "match": main["hex"]["reach"] == 3 * N * N + 3 * N + 1,
                      "hex_cell_area": float(np.sqrt(3) / 2),
                      "circle_area_over_hex_cell": float(np.pi * N * N / (np.sqrt(3) / 2)),
                      "circle_area_over_square_cell": float(np.pi * N * N)}
    # R を広げても数が変わらないこと（外の縁の確かめ）
    out["edge_check"] = all(compare(k, N)["reach"] == (lambda kk: int((cells(kk, N, 30)[2] <= N + 1e-9).sum()))(k)
                            and compare(k, N)["circle"] == int((cells(k, N, 30)[3] <= N + 1e-9).sum()) for k in ("hex",) + SQ)

    # ---- 確かめ：n＝1〜20、円の境を≤n＋0.5 ----
    by_n = []
    for half in (False, True):
        for n in range(1, 21):
            row = {"n": n, "half": half}
            for k in ("hex",) + SQ:
                c = compare(k, n, half)
                row[f"{k}_reach"] = c["reach"]; row[f"{k}_circle"] = c["circle"]; row[f"{k}_mismatch"] = c["mismatch"]
                row[f"{k}_share_pct"] = c["mismatch_share_pct"]
            for k in SQ:
                sq = row[f"{k}_share_pct"]
                row[f"hex_smaller_than_{k}_pct"] = 100 * (1 - row["hex_share_pct"] / sq) if sq > 0 else float("nan")
            row["hex_reach_formula_match"] = row["hex_reach"] == 3 * n * n + 3 * n + 1
            by_n.append(row)
    out["by_n_hex_reach_formula_all"] = all(r["hex_reach_formula_match"] for r in by_n)
    pick = {}
    for half in (False, True):
        for n in (5, 10, 20):
            r = next(x for x in by_n if x["n"] == n and x["half"] == half)
            pick[f"n{n}_{'half' if half else 'edge'}"] = {k: v for k, v in r.items() if k not in ("n", "half")}
    out["picked"] = pick
    print("by_n", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2468_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_n.csv", by_n)
    wcsv(RES / "main_n10.csv", [main[k] for k in ("hex",) + SQ])
    cell_rows = []
    for k in ("hex",) + SQ:
        x, y, s, e = cells(k, N, 18)
        m, c = s <= N + 1e-9, e <= N + 1e-9
        for i in np.where(m | c)[0]:
            cell_rows.append({"kind": k, "x": float(x[i]), "y": float(y[i]), "steps": float(s[i]), "euclid": float(e[i]),
                              "reach": int(m[i]), "circle": int(c[i])})
    wcsv(DATA / "cells_n10.csv", cell_rows)

    # ---- 図1：届くマスと円の中のマス（n＝10） ----
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, k in zip(axes, ("hex", "r4", "r8", "r8h")):
        x, y, s, e = cells(k, N, 18)
        m, c = s <= N + 1e-9, e <= N + 1e-9
        for i in np.where(m | c)[0]:
            col = LIGHT if (m[i] and c[i]) else (ORANGE if m[i] else INK)
            if k == "hex":
                p = RegularPolygon((x[i], y[i]), numVertices=6, radius=1 / np.sqrt(3), orientation=0,
                                   facecolor=col, edgecolor="white", lw=0.4)
            else:
                p = Rectangle((x[i] - 0.5, y[i] - 0.5), 1, 1, facecolor=col, edgecolor="white", lw=0.4)
            ax.add_patch(p)
        ax.add_patch(Circle((0, 0), N, fill=False, ls="--", lw=1.0, color=INK))
        ax.set_xlim(-11.5, 11.5); ax.set_ylim(-11.5, 11.5); ax.set_aspect("equal")
        r = main[k]
        ax.set_title(f"{NAME[k]}\n届く{r['reach']}・円の中{r['circle']}・食い違い{r['mismatch']}（{r['mismatch_share_pct']:.3f}%）",
                     fontsize=9.5)
        ax.set_xticks([-10, 0, 10]); ax.set_yticks([-10, 0, 10])
    axes[0].plot([], [], "s", color=LIGHT, label="届く・円の中")
    axes[0].plot([], [], "s", color=ORANGE, label="届くのに円の外")
    axes[0].plot([], [], "s", color=INK, label="円の中なのに届かない")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("10歩で届くマスと、まっすぐの距離10の円（破線）の中のマス", y=1.02)
    save(fig, "a2468_cells_n10.png", SRC + "。ふさいでいない盤、式どおりの数え上げ。六角はとなりのマスの真ん中どうしの距離1", y=-0.08)

    # ---- 図2：ずれ（n＝10）の棒 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = ("hex", "r8h", "r4", "r8")
    v = [main[k]["mismatch_share_pct"] for k in ks]
    ax.bar(range(4), v, color=[COL[k] for k in ks], width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.8, f"{vv:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([NAME[k].replace("（", "\n（") for k in ks], fontsize=9)
    ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel("食い違うマス÷円の中のマス（%）")
    ax.set_title("10歩で届くマスと円の中のマスのずれ")
    save(fig, "a2468_mismatch_n10.png", SRC + "。ふさいでいない盤、式どおりの数え上げ")

    # ---- 図3：n＝1〜20 のずれ ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, half, tt in ((axes[0], False, "円の境：まっすぐの距離≤n"), (axes[1], True, "円の境：まっすぐの距離≤n＋0.5")):
        rr = [x for x in by_n if x["half"] == half]
        for k in ("hex", "r8h", "r4", "r8"):
            ax.plot([x["n"] for x in rr], [x[f"{k}_share_pct"] for x in rr], marker="o", ms=3.5, color=COL[k], label=NAME[k])
        ax.axvline(N, color=GRAY, lw=0.7, ls=":")
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("届く範囲 n（歩）"); ax.set_title(tt, fontsize=11)
    axes[0].set_ylabel("食い違うマス÷円の中のマス（%）")
    axes[0].set_ylim(0, None)
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a2468_mismatch_by_n.png", SRC + "。ふさいでいない盤、式どおりの数え上げ")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
