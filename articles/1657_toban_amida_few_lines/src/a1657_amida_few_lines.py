"""1657 あみだくじの横線が少ないと、上から引いた場所の真下の当たりに行く割合はどれだけ高く、
横線を何本にすればどの場所から引いても同じに近づくのか？（架空のデータ）

企画72の共通の場（9人 A〜I の当番）に、この場面だけのあみだくじを足す。
縦線9本（左から1〜9）。横線1本ごとに、隣り合う縦線の間8か所から1か所を同じ割合で選び、高さを0〜1の一様で置く。
上から下へ（高さの大きい順に）たどる。当たりは下の端の5本目（真ん中）、比べに1本目（端）。
横線 5・10・15・20・30本で各100,000枚（seed 1657）。式（隣どうしの入れかえ8通りを同じ割合で n 回）でも出す。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED_FIELD, SEED = 1653, 1657
SRC = "架空の当番のあみだくじ（企画72の共通の場に足した場面、作成者が置いた横線の乱数、seed 1657）"
M = 9
LINES = [5, 10, 15, 20, 30]
SHEETS = 100_000
DAYS, P_ABS = 260, 0.04
HOLIDAYS = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)] + [129, 130, 258, 259, 260]
OPEN = np.array([d for d in range(1, DAYS + 1) if d not in HOLIDAYS])


def step_matrix(m):
    """横線1本でたどる位置が動く表（隣り合う間 m−1 か所から1か所を同じ割合で選ぶ）"""
    T = np.zeros((m, m))
    for j in range(m):
        if j > 0:
            T[j, j - 1] += 1 / (m - 1)
        if j < m - 1:
            T[j, j + 1] += 1 / (m - 1)
        T[j, j] = 1 - T[j].sum()
    return T


def formula(m, n):
    return np.linalg.matrix_power(step_matrix(m), n)


def simulate(rng, m, n, sheets):
    """横線を引いて上から下へたどる。col[s, c] = 下の端 c に着いた上の場所"""
    gaps = rng.integers(0, m - 1, size=(sheets, n))
    heights = rng.random((sheets, n))
    order = np.argsort(-heights, axis=1, kind="stable")
    gaps = np.take_along_axis(gaps, order, 1)
    col = np.tile(np.arange(m), (sheets, 1))
    rows = np.arange(sheets)
    for k in range(n):
        g = gaps[:, k]
        a, b = col[rows, g].copy(), col[rows, g + 1].copy()
        col[rows, g], col[rows, g + 1] = b, a
    return col, gaps, np.take_along_axis(heights, order, 1)


def need_lines(m, target, tol, nmax=400):
    """どの上の場所から引いても、当たり（下の端 target）へ行く割合が 1/m から ±tol に入る最初の本数"""
    T = step_matrix(m); P = np.eye(m)
    for n in range(1, nmax + 1):
        P = P @ T
        if np.abs(P[:, target] - 1 / m).max() <= tol:
            return n
    return None


def need_lines_all(m, tol, nmax=400):
    """当たりがどこにあっても（下の端どれでも）、どの上の場所からでも ±tol に入る最初の本数"""
    T = step_matrix(m); P = np.eye(m)
    for n in range(1, nmax + 1):
        P = P @ T
        if np.abs(P - 1 / m).max() <= tol:
            return n
    return None


def main():
    t0 = time.time()
    frng = np.random.default_rng(SEED_FIELD)
    field = frng.random((DAYS, 10)) < P_ABS
    check = {"absent_all_260x10": int(field.sum()), "absent_open_AtoI": int(field[OPEN - 1][:, :9].sum()),
             "expected_260x10": 132, "expected_open_AtoI": 118}
    check["match"] = check["absent_all_260x10"] == 132 and check["absent_open_AtoI"] == 118

    rng = np.random.default_rng(SEED)
    rows, mats = [], []
    sample = None
    for n in LINES:
        col, gaps, hts = simulate(rng, M, n, SHEETS)
        if n == 5:
            sample = (gaps[:1000], hts[:1000])
        P = formula(M, n)
        sim = np.zeros((M, M))
        for c in range(M):
            sim[:, c] = np.bincount(col[:, c], minlength=M) / SHEETS
        rows.append({"lines": n,
                     "center_straight_sim_pct_raw": sim[4, 4] * 100, "center_straight_formula_pct_raw": P[4, 4] * 100,
                     "center_straight_sim_pct": round(sim[4, 4] * 100, 2), "center_straight_formula_pct": round(P[4, 4] * 100, 2),
                     "edge_straight_sim_pct": round(sim[0, 0] * 100, 2), "edge_straight_formula_pct": round(P[0, 0] * 100, 2),
                     "edge_to_center_formula_pct": round(P[0, 4] * 100, 2), "edge_to_center_sim_pct": round(sim[0, 4] * 100, 2),
                     "center_from_any_min_formula_pct": round(P[:, 4].min() * 100, 2),
                     "center_from_any_max_formula_pct": round(P[:, 4].max() * 100, 2),
                     "max_abs_gap_sim_vs_formula_pt": round(float(np.abs(sim - P).max() * 100), 2),
                     "year250_center_straight_expected_formula": round(250 * P[4, 4], 2)})
        for s in range(M):
            for c in range(M):
                mats.append({"lines": n, "top": s + 1, "bottom": c + 1, "formula_pct": round(P[s, c] * 100, 2),
                             "sim_pct": round(sim[s, c] * 100, 2)})
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(RES / "by_lines.csv", index=False)
    pd.DataFrame(mats).to_csv(RES / "top_to_bottom.csv", index=False)
    g, h = sample
    pd.DataFrame([{"sheet": i + 1, "order_from_top": k + 1, "gap_left_line": int(g[i, k]) + 1,
                   "height": round(float(h[i, k]), 6)} for i in range(len(g)) for k in range(g.shape[1])]).to_csv(
        DATA / "amida_5lines_first1000.csv", index=False)

    # 式：横線1〜60本
    curve = []
    T = step_matrix(M); P = np.eye(M)
    for n in range(0, 61):
        if n > 0:
            P = P @ T
        curve.append({"lines": n, "center_straight_pct": round(P[4, 4] * 100, 2), "edge_straight_pct": round(P[0, 0] * 100, 2),
                      "edge_to_center_pct": round(P[0, 4] * 100, 2)})
    curve = pd.DataFrame(curve)
    curve.to_csv(RES / "curve_formula.csv", index=False)

    # 何本で同じに近づくか（式）
    need = []
    for m in (7, 9, 10):
        mid = (m - 1) // 2   # 真ん中（10本は左寄りの5本目）
        for tol_pt in (2.0, 1.0, 0.5):
            need.append({"vertical_lines": m, "prize_line": mid + 1, "tol_pt": tol_pt,
                         "lines_needed_center_prize": need_lines(m, mid, tol_pt / 100),
                         "lines_needed_edge_prize": need_lines(m, 0, tol_pt / 100),
                         "lines_needed_any_prize": need_lines_all(m, tol_pt / 100),
                         "lines_per_gap_any_prize": round(need_lines_all(m, tol_pt / 100) / (m - 1), 2)})
    need = pd.DataFrame(need)
    need.to_csv(RES / "lines_needed.csv", index=False)
    # 縦線の本数を変えたときの横線5本・30本の真下（式）
    vr = []
    for m in (7, 9, 10):
        mid = (m - 1) // 2
        for n in (5, 30):
            P = formula(m, n)
            vr.append({"vertical_lines": m, "lines": n, "even_pct": round(100 / m, 2),
                       "center_straight_pct": round(P[mid, mid] * 100, 2), "edge_straight_pct": round(P[0, 0] * 100, 2)})
    vr = pd.DataFrame(vr)
    vr.to_csv(RES / "robust_vertical.csv", index=False)

    out = {"field_check": check, "field_used": "暦・休みの表はこの場面では使わない（確かめのみ）",
           "even_pct": round(100 / M, 2), "year250_even_expected_formula": round(250 / M, 3), "by_lines": main_tab.drop(columns=["center_straight_sim_pct_raw", "center_straight_formula_pct_raw"]).to_dict("records"),
           "lines_needed_9": need[need.vertical_lines == 9].to_dict("records"),
           "robust_vertical": vr.to_dict("records")}

    # 図1：横線の本数と真下へ行く割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(curve.lines, curve.edge_straight_pct, color=ORANGE, lw=1.8, label="端（1本目）の真下（式）")
    ax.plot(curve.lines, curve.center_straight_pct, color=BLUE, lw=1.8, label="真ん中（5本目）の真下（式）")
    ax.scatter(main_tab.lines, main_tab.edge_straight_sim_pct, color=ORANGE, s=22, zorder=3, label="乱数で引いた10万枚")
    ax.scatter(main_tab.lines, main_tab.center_straight_sim_pct, color=BLUE, s=22, zorder=3)
    ax.axhline(100 / 9, color=GRAY, ls="--", lw=1)
    ax.text(60, 100 / 9 - 5, "点線：1÷9＝11.11%", ha="right", fontsize=9, color=INK)
    ax.set_xlim(0, 60); ax.set_ylim(0, 100)
    ax.set_xlabel("横線の本数"); ax.set_ylabel("引いた場所の真下に着く割合（%）")
    ax.set_title("縦線9本：横線が少ないと真下に着きやすい"); ax.legend(frameon=False, fontsize=9)
    save(fig, "a1657_straight_down.png", SRC)

    # 図2：どの場所から引くと真ん中（当たり）に着くか
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    tb = pd.DataFrame(mats)
    w = 0.27
    for i, (n, colr) in enumerate([(5, BLUE), (15, GREEN), (30, ORANGE)]):
        v = tb[(tb.lines == n) & (tb.bottom == 5)].sort_values("top")
        ax.bar(np.arange(1, 10) + (i - 1) * w, v.formula_pct, w, color=colr, label=f"横線{n}本")
    ax.axhline(100 / 9, color=GRAY, ls="--", lw=1)
    ax.set_xticks(range(1, 10), [f"{k}本目" for k in range(1, 10)], fontsize=9)
    ax.set_ylim(0, 45); ax.set_ylabel("真ん中の当たりに着く割合（%、式）")
    ax.set_xlabel("上で引いた場所"); ax.set_title("当たりが真ん中のとき、引く場所ごとの当たりやすさ")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1657_by_start.png", SRC)

    # 図3：±1ポイントに入るのに要る横線の本数（縦線の本数別）
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    sub = need[need.tol_pt == 1.0]
    x = np.arange(len(sub))
    ax.bar(x - .2, sub.lines_needed_center_prize, .4, color=BLUE, label="当たりが真ん中（縦線10本は5本目）")
    ax.bar(x + .2, sub.lines_needed_any_prize, .4, color=ORANGE, label="当たりがどこでも（端を含む）")
    for i, (a, b) in enumerate(zip(sub.lines_needed_center_prize, sub.lines_needed_any_prize)):
        ax.text(i - .2, a + 5, f"{a}本", ha="center", fontsize=9)
        ax.text(i + .2, b + 5, f"{b}本", ha="center", fontsize=9)
    ax.set_xticks(x, [f"縦線{m}本" for m in sub.vertical_lines])
    ax.set_ylim(0, sub.lines_needed_any_prize.max() * 1.2)
    ax.set_ylabel("要る横線の本数（式）"); ax.set_title("どこから引いても 1/縦線の本数 ±1ポイントに入る横線の本数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1657_lines_needed.png", SRC)

    with open(RES / "a1657_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(main_tab.to_string()); print(need.to_string()); print(vr.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
