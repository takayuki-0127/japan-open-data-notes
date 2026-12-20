"""2466 届く範囲を3歩から10歩まで広げると、8方向で届くマスの数と4方向で届くマスの数の比は何倍から何倍に動くのか？（マス目の距離）

企画139の共通の場（場の種2457）。
ふさいでいない盤：n 歩で届くマス（自分のマスを含む）r8＝(2n＋1)²、r4＝2n²＋2n＋1、比は式どおり。
ふさいだ盤（共通の場：60×60 を200枚、p＝0.2、出発のマス1枚5か所、斜めはすり抜けない）：
出発のマスから n 歩以内で届く通れるマスの数（出発のマスを含む）を1,000か所で足し、r8 のべ÷r4 のべ を新しく数える。
同じ出発のマスで、ふさいでいない60×60 の盤（盤の端だけがある）の比も並べ、盤の端の分と、ふさいだマスの分を分ける。
確かめ：n＝1・2・20、p＝0.1・0.3、すり抜けてよい決まり（cut="all"）と1つ通れればよい決まり（cut="one"）。
場面の乱数は使わない（場面の種2466は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, reach_count, free_cells, pick_starts, grid_steps,
                    open_steps_from, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2466）"
NS = list(range(1, 21))
MAIN_NS = list(range(3, 11))


def counts_by_n(dist, ns=NS):
    """出発のマスごとの、n 歩以内で届くマスの数（出発のマスを含む）。(len(ns), B, K)"""
    return np.stack([(dist <= n + 1e-9).sum(axis=(2, 3)) for n in ns])


def blocked_counts(u, perm, p, rules_cuts):
    free = free_cells(u, p)
    st = pick_starts(free, perm)
    res = {}
    for key, (rule, cut) in rules_cuts.items():
        d = grid_steps(free, st, rule, cut)
        res[key] = counts_by_n(d)
        del d
    return res, free, st


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))
    u, perm, _ = field

    # ---- ふさいでいない盤（式） ----
    open_rows = []
    for n in NS:
        c8, c4 = reach_count(n, "r8"), reach_count(n, "r4")
        f8, f4 = (2 * n + 1) ** 2, 2 * n * n + 2 * n + 1
        open_rows.append({"n": n, "r8": c8, "r4": c4, "ratio": c8 / c4, "formula_match": bool(c8 == f8 and c4 == f4)})
    out["open"] = {"rows": open_rows, "all_formula_match": all(r["formula_match"] for r in open_rows),
                   "limit": 2.0}

    # ---- ふさいだ盤 p＝0.2（すり抜けない） ----
    cases = {"r4": ("r4", "none"), "r8": ("r8", "none"), "r8_all": ("r8", "all"), "r8_one": ("r8", "one")}
    cnt, free, st = blocked_counts(u, perm, 0.2, cases)
    B, H, W = free.shape
    # 同じ出発のマス、ふさいでいない60×60 の盤（盤の端だけ）
    edge = {}
    for rule in ("r4", "r8"):
        op = open_steps_from(st, H, W, rule)
        edge[rule] = counts_by_n(op)
        del op
    print("p0.2", round(time.time() - t0, 1))

    rows = []
    per_start = {}
    for i, n in enumerate(NS):
        s4, s8 = cnt["r4"][i].sum(), cnt["r8"][i].sum()
        e4, e8 = edge["r4"][i].sum(), edge["r8"][i].sum()
        r = {"n": n, "open_ratio": open_rows[i]["ratio"],
             "edge_only_ratio": float(e8 / e4),
             "blocked_r4_total": int(s4), "blocked_r8_total": int(s8), "blocked_ratio": float(s8 / s4),
             "blocked_r4_mean": float(s4 / st.size), "blocked_r8_mean": float(s8 / st.size),
             "edge_r4_mean": float(e4 / st.size), "edge_r8_mean": float(e8 / st.size),
             "blocked_r8_all_ratio": float(cnt["r8_all"][i].sum() / s4),
             "blocked_r8_one_ratio": float(cnt["r8_one"][i].sum() / s4)}
        rows.append(r)
        pr = (cnt["r8"][i] / cnt["r4"][i]).ravel()
        per_start[n] = pr
    out["blocked_p20"] = rows
    # 出発のマスごとの比（参考）
    out["per_start_ratio_p20"] = {str(n): {"mean": float(per_start[n].mean()), "q10": float(q_inv(per_start[n], 0.1)),
                                           "q50": float(q_inv(per_start[n], 0.5)), "q90": float(q_inv(per_start[n], 0.9)),
                                           "min": float(per_start[n].min()), "max": float(per_start[n].max()),
                                           "share_eq_1": float(np.mean(per_start[n] == 1))}
                                  for n in (3, 10)}
    # 出発のマスのうち、縦横10以内が盤の中に収まるもの（盤の端に触れない）だけの比（参考）
    sy, sx = st // W, st % W
    inner = (sx >= 10) & (sx < W - 10) & (sy >= 10) & (sy < H - 10)
    out["inner_starts"] = {"n_starts": int(inner.sum()),
                           "ratio": {str(n): float(cnt["r8"][NS.index(n)][inner].sum() / cnt["r4"][NS.index(n)][inner].sum())
                                     for n in (3, 10)}}
    del cnt, edge, free

    # ---- 確かめ：p＝0.1・0.3 ----
    rob = []
    for p in (0.1, 0.3):
        c, fr, stp = blocked_counts(u, perm, p, {"r4": ("r4", "none"), "r8": ("r8", "none"), "r8_all": ("r8", "all")})
        for n in (1, 2, 3, 10, 20):
            i = NS.index(n)
            rob.append({"p": p, "n": n, "ratio_none": float(c["r8"][i].sum() / c["r4"][i].sum()),
                        "ratio_all": float(c["r8_all"][i].sum() / c["r4"][i].sum()),
                        "r4_mean": float(c["r4"][i].sum() / stp.size), "r8_mean": float(c["r8"][i].sum() / stp.size)})
        del c, fr
        print("p", p, round(time.time() - t0, 1))
    for n in (1, 2, 3, 10, 20):
        r = rows[NS.index(n)]
        rob.append({"p": 0.2, "n": n, "ratio_none": r["blocked_ratio"], "ratio_all": r["blocked_r8_all_ratio"],
                    "r4_mean": r["blocked_r4_mean"], "r8_mean": r["blocked_r8_mean"]})
    rob.sort(key=lambda x: (x["p"], x["n"]))
    out["robust_p"] = rob

    # 主な値のまとめ
    r3, r10 = rows[NS.index(3)], rows[NS.index(10)]
    out["main"] = {"open_ratio_n3": r3["open_ratio"], "open_ratio_n10": r10["open_ratio"],
                   "blocked_ratio_n3": r3["blocked_ratio"], "blocked_ratio_n10": r10["blocked_ratio"],
                   "edge_only_ratio_n3": r3["edge_only_ratio"], "edge_only_ratio_n10": r10["edge_only_ratio"],
                   "blocked_all_ratio_n3": r3["blocked_r8_all_ratio"], "blocked_all_ratio_n10": r10["blocked_r8_all_ratio"],
                   "blocked_one_ratio_n3": r3["blocked_r8_one_ratio"], "blocked_one_ratio_n10": r10["blocked_r8_one_ratio"],
                   "n_starts": int(st.size)}

    # ---- 書き出し ----
    with open(RES / "a2466_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_n.csv", rows)
    wcsv(RES / "robust_p.csv", rob)
    wcsv(DATA / "open_counts.csv", open_rows)
    with open(DATA / "per_start_ratio.csv", "w", encoding="utf-8") as f:
        f.write("board,start,ratio_n3,ratio_n10\n")
        K = st.shape[1]
        for j in range(st.size):
            f.write(f"{j // K + 1},{j % K + 1},{per_start[3][j]:.6f},{per_start[10][j]:.6f}\n")

    # ---- 図1：比の動き ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.array(NS)
    ax.axvspan(2.5, 10.5, color=LIGHT, alpha=0.25, lw=0)
    ax.plot(x, [r["open_ratio"] for r in rows], marker="o", ms=4, color=BLUE,
            label=f"ふさいでいない盤（式）：3歩 {r3['open_ratio']:.3f}・10歩 {r10['open_ratio']:.3f}")
    ax.plot(x, [r["edge_only_ratio"] for r in rows], marker="s", ms=3.5, color=GRAY,
            label=f"60×60 の盤、ふさがない（盤の端だけ）：{r3['edge_only_ratio']:.3f}・{r10['edge_only_ratio']:.3f}")
    ax.plot(x, [r["blocked_r8_all_ratio"] for r in rows], marker="^", ms=4, color=GREEN,
            label=f"2割ふさいだ盤、角をすり抜けてよい：{r3['blocked_r8_all_ratio']:.3f}・{r10['blocked_r8_all_ratio']:.3f}")
    ax.plot(x, [r["blocked_ratio"] for r in rows], marker="o", ms=4, color=ORANGE,
            label=f"2割ふさいだ盤、すり抜けない（共通の場）：{r3['blocked_ratio']:.3f}・{r10['blocked_ratio']:.3f}")
    ax.axhline(2, color=INK, lw=0.7, ls="--")
    ax.set_xlim(0.5, 20.5); ax.set_ylim(1.0, 2.35)
    ax.set_xticks(NS)
    ax.set_xlabel("届く範囲 n（歩）"); ax.set_ylabel("8方向で届くマス ÷ 4方向で届くマス（倍）")
    ax.set_title("8方向と4方向の届くマスの数の比（色の帯が3〜10歩）")
    ax.legend(fontsize=8, frameon=False, loc="lower right", title="3歩・10歩の比", title_fontsize=8)
    save(fig, "a2466_ratio_by_n.png", SRC + "。ふさいだ盤は200枚・1,000か所ののべの比")

    # ---- 図2：届くマスの数（出発のマス1か所あたり） ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    xm = np.array(MAIN_NS)
    for ax, keys, tt in [(axes[0], (("r4", "open"), ("r8", "open")), "ふさいでいない盤（式）"),
                         (axes[1], (("r4", "blocked"), ("r8", "blocked")), "2割ふさいだ盤（1か所あたりの平均）")]:
        for rule, kind in keys:
            if kind == "open":
                v = [open_rows[NS.index(n)][rule] for n in MAIN_NS]
            else:
                v = [rows[NS.index(n)][f"blocked_{rule}_mean"] for n in MAIN_NS]
            ax.plot(xm, v, marker="o", ms=4, color=BLUE if rule == "r8" else ORANGE,
                    label="8方向（斜めも1歩）" if rule == "r8" else "4方向（縦横だけ）")
            ax.annotate(f"{v[-1]:.1f}" if kind == "blocked" else f"{v[-1]}", (xm[-1], v[-1]), textcoords="offset points",
                        xytext=(-4, 6), ha="right", fontsize=8.5)
        ax.set_ylim(0, 470); ax.set_xticks(MAIN_NS)
        ax.set_xlabel("届く範囲 n（歩）"); ax.set_ylabel("n 歩以内で届くマス（自分のマスを含む）")
        ax.set_title(tt, fontsize=11)
        ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a2466_counts_by_n.png", SRC + "。ふさいだ盤は斜めの角をすり抜けない決まり")

    # ---- 図3：ふさぐ割合と角の決まり ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = []
    vals3, vals10 = [], []
    for p in (0.1, 0.2, 0.3):
        for cutk, cname in (("ratio_none", "すり抜けない"), ("ratio_all", "すり抜けてよい")):
            labels.append(f"{int(p * 100)}%\n{cname}")
            vals3.append(next(x[cutk] for x in rob if abs(x["p"] - p) < 1e-9 and x["n"] == 3))
            vals10.append(next(x[cutk] for x in rob if abs(x["p"] - p) < 1e-9 and x["n"] == 10))
    xi = np.arange(len(labels)); w = 0.38
    ax.bar(xi - w / 2, vals3, width=w, color=LIGHT, label="3歩")
    ax.bar(xi + w / 2, vals10, width=w, color=BLUE, label="10歩")
    for i in range(len(labels)):
        ax.text(xi[i] - w / 2, vals3[i] + 0.02, f"{vals3[i]:.3f}", ha="center", fontsize=7.5)
        ax.text(xi[i] + w / 2, vals10[i] + 0.02, f"{vals10[i]:.3f}", ha="center", fontsize=7.5)
    ax.axhline(2, color=INK, lw=0.7, ls="--")
    ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 3.05); ax.set_ylabel("8方向÷4方向（倍）")
    ax.set_xlabel("ふさぐ割合と、斜めの角の決まり")
    ax.set_title("ふさいだ盤での比（破線はふさいでいない盤の行き着く先の2倍）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=2)
    save(fig, "a2466_ratio_by_p_cut.png", SRC + "。200枚・1,000か所ののべの比")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
