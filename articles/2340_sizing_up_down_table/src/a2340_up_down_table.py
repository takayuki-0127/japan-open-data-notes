"""2340 違う等級に入る個を「どの等級からどの等級へ」の表で数えると、上へ入る数と下へ入る数はつり合うのか？（大きさの選別）

企画129の共通の場（場の種2337）のまま（誤差3g・癖0）。本当の等級（行）×表示の等級（列）の5×5の表を作り、
上へ入る数（表示の等級＞本当の等級）と下へ入る数、境ごとの上へ・下へとその差を数える。
境ごとの差（上へ−下へ）を、10万×［本当の重さで境より下の割合 − 測った値（ばらつき√(35²＋誤差²)）で境より下の割合］の式と比べる。
くり返しは記事の番号2340を種にした200回（iter_fields(2340, 200)）。
"""
import json
import time
from math import erf, sqrt
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, iter_fields, true_weight, measure_t, grade_true, grade_t, field_check, field_match,
                    FIELD_EXPECTED, round_half_up, q_inv, N, MEAN_G, SD_G, ERR_SD, EDGES_G,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2340
REPS = 200
SYM_EDGES = (170, 230, 270, 330)   # 確かめ：平均250g の左右に対称に置いた境
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def Phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def formula_net_up(err=ERR_SD, edges=EDGES_G):
    """境ごとの上へ−下への式：10万×［Φ((b−250)/35) − Φ((b−250)/√(35²+誤差²))］"""
    return [N * (Phi((b - MEAN_G) / SD_G) - Phi((b - MEAN_G) / sqrt(SD_G ** 2 + err ** 2))) for b in edges]


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def count(w, e, err=ERR_SD, edges=EDGES_G):
    """表（行＝本当の等級、列＝表示の等級）、上へ・下へ、境ごとの上へ・下へ（境を越えた向きで数える）"""
    edges_t = np.array(edges, dtype=np.int64) * 10
    m = measure_t(w, e, err_sd=err)
    gt = grade_true(w, edges)
    gm = grade_t(m, edges_t)
    tab = np.zeros((5, 5), dtype=np.int64)
    np.add.at(tab, (gt, gm), 1)
    up_e = [int(((w < b) & (m >= bt)).sum()) for b, bt in zip(edges, edges_t)]
    dn_e = [int(((w >= b) & (m < bt)).sum()) for b, bt in zip(edges, edges_t)]
    return {"table": tab, "up": int((gm > gt).sum()), "down": int((gm < gt).sum()),
            "up_by_edge": up_e, "down_by_edge": dn_e, "net_up_by_edge": [a - b for a, b in zip(up_e, dn_e)]}


def main():
    t0 = time.time()
    bad = field_match()
    if bad:
        raise SystemExit(f"共通の場の確かめの値が一致しない: {bad}")
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    zd, z, e1, e2 = make_field()
    w = true_weight(zd, z)
    c = count(w, e1)
    fnet = formula_net_up()
    tab = c["table"]
    main_ = {"table_true_rows_meas_cols": tab.tolist(), "up": c["up"], "down": c["down"], "net_up": c["up"] - c["down"],
             "up_by_edge": c["up_by_edge"], "down_by_edge": c["down_by_edge"], "net_up_by_edge": c["net_up_by_edge"],
             "formula_net_up_by_edge": fnet, "formula_net_up_total": sum(fnet),
             "n_true_by_grade": tab.sum(axis=1).tolist(), "n_meas_by_grade": tab.sum(axis=0).tolist(),
             "n_jump_two_or_more": int(sum(tab[i, j] for i in range(5) for j in range(5) if abs(i - j) >= 2))}

    # ---- くり返し200回（種2340） ----
    ups, dns, nets, net_e = [], [], [], []
    for a, b, cc, d in iter_fields(NO, REPS):
        r = count(true_weight(a, b), cc)
        ups.append(r["up"]); dns.append(r["down"]); nets.append(r["up"] - r["down"]); net_e.append(r["net_up_by_edge"])
    net_e = np.array(net_e)
    main_["reps"] = {"n": REPS, "seed": NO, "up": summ(ups), "down": summ(dns), "net_up": summ(nets),
                     "net_up_by_edge": [summ(net_e[:, k]) for k in range(4)],
                     "runs_net_up_positive_pct": float((np.array(nets) > 0).mean() * 100),
                     "runs_edge_sign_as_formula_pct": [float((np.sign(net_e[:, k]) == np.sign(fnet[k])).mean() * 100) for k in range(4)]}
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：誤差8g、境を平均の左右に対称に置く ----
    rob = []
    for name, err, edges in [("誤差3g・境200/240/280/320g（主な比べ）", 3.0, EDGES_G), ("誤差8g・境200/240/280/320g", 8.0, EDGES_G),
                             ("誤差3g・境170/230/270/330g（平均の左右に対称）", 3.0, SYM_EDGES),
                             ("誤差8g・境170/230/270/330g（平均の左右に対称）", 8.0, SYM_EDGES)]:
        r = count(w, e1, err, edges)
        fm = formula_net_up(err, edges)
        row = {"variant": name, "err_g": err, "edges_g": "/".join(str(b) for b in edges), "up": r["up"], "down": r["down"],
               "net_up": r["up"] - r["down"], "formula_net_up_total": sum(fm)}
        for k in range(4):
            row[f"net_up_edge{k + 1}"] = r["net_up_by_edge"][k]
            row[f"formula_net_up_edge{k + 1}"] = fm[k]
        rob.append(row)
    out["robust"] = rob
    out["sym_edges_g"] = list(SYM_EDGES)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    edge_rows = []
    for k in range(4):
        s_ = main_["reps"]["net_up_by_edge"][k]
        edge_rows.append({"edge_g": EDGES_G[k], "up": c["up_by_edge"][k], "down": c["down_by_edge"][k],
                          "net_up": c["net_up_by_edge"][k], "formula_net_up": fnet[k], "reps_net_up_mean": s_["mean"],
                          "reps_net_up_q10": s_["q10"], "reps_net_up_q90": s_["q90"]})
    wcsv(RES / "by_edge.csv", edge_rows)
    with open(DATA / "table_true_x_meas.csv", "w", encoding="utf-8") as f:
        f.write("true_grade," + ",".join(f"meas_grade{j + 1}" for j in range(5)) + "\n")
        for i in range(5):
            f.write(f"{i + 1}," + ",".join(str(int(v)) for v in tab[i]) + "\n")
    with open(DATA / "reps_up_down.csv", "w", encoding="utf-8") as f:
        f.write("rep,up,down,net_up," + ",".join(f"net_up_edge{k + 1}" for k in range(4)) + "\n")
        for i in range(REPS):
            f.write(f"{i + 1},{ups[i]},{dns[i]},{nets[i]}," + ",".join(str(int(v)) for v in net_e[i]) + "\n")

    # ---- 図1：5×5の表 ----
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    col = np.full((5, 5, 3), 1.0)
    for i in range(5):
        for j in range(5):
            if i == j:
                col[i, j] = (0.93, 0.93, 0.92)
            elif j > i:
                col[i, j] = (0.99, 0.84, 0.76)
            else:
                col[i, j] = (0.80, 0.88, 0.97)
    ax.imshow(col, aspect="auto")
    for i in range(5):
        for j in range(5):
            v = int(tab[i, j])
            ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=10.5,
                    color=INK if v else GRAY, fontweight="bold" if (v and i != j) else "normal")
    names = ["等級1\n200g未満", "等級2\n200〜240g", "等級3\n240〜280g", "等級4\n280〜320g", "等級5\n320g以上"]
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_yticks(range(5)); ax.set_yticklabels(names, fontsize=8.5)
    ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
    ax.set_xlabel("列＝表示の等級（測った重さ）", fontsize=10)
    ax.set_ylabel("行＝本当の等級（本当の重さ）", fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.5, -0.03, f"右上（オレンジ）＝上へ入る {c['up']:,}個、左下（青）＝下へ入る {c['down']:,}個",
            transform=ax.transAxes, ha="center", va="top", fontsize=11.5)
    save(fig, f"a{NO}_table.png", SRC + "。共通の場（誤差3g・癖0）。行＝本当の等級、列＝表示の等級")

    # ---- 図2：境ごとの上へ・下へ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xe = np.arange(4)
    ax.bar(xe - 0.18, c["up_by_edge"], width=0.36, color=ORANGE, label="上へ（本当は境より下、表示は境以上）")
    ax.bar(xe + 0.18, c["down_by_edge"], width=0.36, color=BLUE, label="下へ（本当は境以上、表示は境より下）")
    for xi in xe:
        ax.text(xi - 0.18, c["up_by_edge"][xi] + 25, f"{c['up_by_edge'][xi]:,}", ha="center", fontsize=8.5)
        ax.text(xi + 0.18, c["down_by_edge"][xi] + 25, f"{c['down_by_edge'][xi]:,}", ha="center", fontsize=8.5)
        n = c["net_up_by_edge"][xi]
        ax.text(xi, max(c["up_by_edge"][xi], c["down_by_edge"][xi]) + 150, f"差 {'+' if n > 0 else '−' if n < 0 else '±'}{abs(n)}",
                ha="center", fontsize=9, color=INK)
    ax.set_xticks(xe); ax.set_xticklabels([f"境 {b}g" for b in EDGES_G])
    ax.set_ylim(0, max(c["down_by_edge"] + c["up_by_edge"]) * 1.3)
    ax.set_ylabel("境を越えた個の数（10万個のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title(f"合計は上へ{c['up']:,}・下へ{c['down']:,}でも、境ごとには向きが分かれる")
    save(fig, f"a{NO}_by_edge.png", SRC + "。共通の場（誤差3g）。差＝上へ−下へ")

    # ---- 図3：境ごとの差、200回と式 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    rs = main_["reps"]["net_up_by_edge"]
    mean_ = [s_["mean"] for s_ in rs]
    lo = [s_["mean"] - s_["q10"] for s_ in rs]; hi = [s_["q90"] - s_["mean"] for s_ in rs]
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.errorbar(xe - 0.12, mean_, yerr=[lo, hi], fmt="o", color=BLUE, ms=7, capsize=4,
                label="200回の平均（線は10%点〜90%点）")
    ax.plot(xe + 0.12, fnet, "D", color=ORANGE, ms=7, label="式")
    ax.plot(xe + 0.12, c["net_up_by_edge"], "x", color=INK, ms=7, label="共通の場")
    for xi in xe:
        ax.text(xi - 0.2, mean_[xi], f"{'+' if mean_[xi] > 0 else '−'}{abs(round_half_up(mean_[xi], 1)):.1f}", ha="right",
                va="center", fontsize=8.5, color=BLUE)
        ax.text(xi + 0.2, fnet[xi], f"{'+' if fnet[xi] > 0 else '−'}{abs(round_half_up(fnet[xi], 1)):.1f}", ha="left",
                va="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(xe); ax.set_xticklabels([f"境 {b}g" for b in EDGES_G]); ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("上へ − 下へ（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("平均より下の境は下へ、上の境は上へ片寄る")
    save(fig, f"a{NO}_net_by_edge_reps.png", SRC + f"。場の引き直し200回（種{NO}）、誤差3g")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
