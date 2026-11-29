"""1341 2つの条件を関係なしと見て、それぞれに当てはまる割合を掛けた見込みの件数は、
条件どうしが関係していると、実際の件数の何分の1になるのか？（架空のデータ）

作成者が置いた架空の通販の注文の表（100万行）。列は「商品の分類」（50種類）と「仕入れ先」（50社）。
分類ごとの行の割合は作成者が乱数で置く（ややばらつく）。1行ごとに、確率 rho（基本 0.8）で
その分類の「いつもの仕入れ先」（分類と同じ番号の社）、残りは50社からでたらめに仕入れ先を決める。
件数の見込み：行数 ×（分類が当てはまる割合）×（仕入れ先が当てはまる割合）。割合は表の全行から数えた値。
実際の件数：表を数えた値。
確かめ：値の種類（5〜200）× 関係の強さ rho（0〜1）の36通り、いつもの仕入れ先が3社に分かれる形。
実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1341
SRC = "架空の通販の注文の表（作成者が置いた分類と仕入れ先の関係からの乱数、seed 1341）"
N, K, RHO = 1_000_000, 50, 0.8
K_LIST = [5, 10, 20, 50, 100, 200]
RHO_LIST = [0.0, 0.2, 0.5, 0.8, 0.95, 1.0]


def make_table(rng, n, k, rho, n_main=1):
    """分類 c と仕入れ先 s の行を作る。いつもの仕入れ先は c, c+1, ..（n_main 社）"""
    p = rng.dirichlet(np.full(k, 20.0))
    c = rng.choice(k, size=n, p=p)
    tied = rng.random(n) < rho
    main = (c + rng.integers(0, n_main, size=n)) % k
    s = np.where(tied, main, rng.integers(0, k, size=n))
    return p, c, s


def pair_table(c, s, k):
    cnt = np.bincount(c * k + s, minlength=k * k).reshape(k, k)
    n = cnt.sum()
    pc = cnt.sum(1) / n
    ps = cnt.sum(0) / n
    est = n * np.outer(pc, ps)
    return cnt, est


def summarize(cnt, est, k, rho, n_main=1):
    idx = np.arange(k)
    matched = np.zeros((k, k), bool)
    for j in range(n_main):
        matched[idx, (idx + j) % k] = True
    a_m, e_m = cnt[matched], est[matched]
    a_u, e_u = cnt[~matched], est[~matched]
    r_m = a_m / e_m
    pos = a_u > 0
    r_u = e_u[pos] / a_u[pos]
    return {"values": k, "rho": rho, "main_suppliers": n_main,
            "matched_pairs": int(matched.sum()),
            "matched_actual_mean": round(float(a_m.mean()), 1),
            "matched_est_mean": round(float(e_m.mean()), 1),
            "matched_actual_share_pct": round(float(a_m.mean() / cnt.sum() * 100), 4),
            "matched_ratio_median": round(float(np.median(r_m)), 4),
            "matched_ratio_min": round(float(r_m.min()), 4),
            "matched_ratio_max": round(float(r_m.max()), 4),
            "formula_ratio_uniform": round(k * rho / n_main + 1 - rho, 4),
            "other_pairs": int((~matched).sum()),
            "other_zero_share_pct": round(float((a_u == 0).mean() * 100), 2),
            "other_est_over_actual_median": round(float(np.median(r_u)), 4) if pos.any() else None,
            "formula_other_uniform": round(1 / (1 - rho), 4) if rho < 1 else None}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    p, c, s = make_table(rng, N, K, RHO)
    cnt, est = pair_table(c, s, K)
    base = summarize(cnt, est, K, RHO)
    # 分類ごとの割合から出した式の値（いつもの組）
    q = RHO * p + (1 - RHO) / K
    f = (RHO + (1 - RHO) / K) / q
    base["formula_ratio_median"] = round(float(np.median(f)), 4)
    base["formula_ratio_min"] = round(float(f.min()), 4)
    base["formula_ratio_max"] = round(float(f.max()), 4)
    # 例：分類1 × いつもの仕入れ先1
    base["example_actual"] = int(cnt[0, 0])
    base["example_est"] = round(float(est[0, 0]), 1)
    base["example_ratio"] = round(float(cnt[0, 0] / est[0, 0]), 4)
    base["example_other_actual"] = int(cnt[0, 1])
    base["example_other_est"] = round(float(est[0, 1]), 1)
    base["class_share_min_pct"] = round(float(cnt.sum(1).min() / N * 100), 3)
    base["class_share_max_pct"] = round(float(cnt.sum(1).max() / N * 100), 3)
    base["share_class1"] = round(float(cnt[0].sum() / N * 100), 3)
    base["share_supplier1"] = round(float(cnt[:, 0].sum() / N * 100), 3)
    base["share_matched_rows_pct"] = round(float(np.trace(cnt) / N * 100), 2)
    base["sum_est_matched"] = round(float(np.trace(est)), 1)
    base["sum_actual_matched"] = int(np.trace(cnt))

    rows = []
    for i in range(K):
        for j in range(K):
            rows.append({"class": i + 1, "supplier": j + 1, "actual_rows": int(cnt[i, j]),
                         "est_rows": round(float(est[i, j]), 2), "usual_pair": int(i == j)})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(DATA / "pair_counts.csv", index=False)

    # 確かめ1：値の種類 × 関係の強さ（36通り）
    grid = []
    for a, k in enumerate(K_LIST):
        for b, rho in enumerate(RHO_LIST):
            g = np.random.default_rng(SEED * 100 + a * 10 + b)
            _, cc, ss = make_table(g, N, k, rho)
            ct, et = pair_table(cc, ss, k)
            grid.append(summarize(ct, et, k, rho))
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid_values_rho.csv", index=False)

    # 確かめ2：いつもの仕入れ先が3社に分かれる（値50種類）
    three = []
    for b, rho in enumerate(RHO_LIST):
        g = np.random.default_rng(SEED * 1000 + b)
        _, cc, ss = make_table(g, N, K, rho, n_main=3)
        ct, et = pair_table(cc, ss, K)
        three.append(summarize(ct, et, K, rho, n_main=3))
    three = pd.DataFrame(three)
    three.to_csv(RES / "three_suppliers.csv", index=False)

    def recs(df):
        return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                for r in df.to_dict("records")]
    out = {"base": base, "grid_values_rho": recs(grid), "three_suppliers": recs(three)}

    # 図1：見込みと実際（2,500組、対数）
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    u = pairs[pairs.usual_pair == 0]; m = pairs[pairs.usual_pair == 1]
    u2 = u[u.actual_rows > 0]
    ax.scatter(u2.est_rows, u2.actual_rows, s=6, color=GRAY, alpha=.5, label=f"ほかの組（{len(u):,}組）")
    ax.scatter(m.est_rows, m.actual_rows, s=16, color=ORANGE, label=f"いつもの組（{len(m)}組）")
    lim = [10, 60000]
    ax.plot(lim, lim, color=INK, lw=1, ls="--")
    ax.text(30000, 22000, "見込み＝実際", fontsize=9, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("見込みの件数（割合を掛けた値、行）"); ax.set_ylabel("実際の件数（行）")
    ax.set_title("分類×仕入れ先の2,500組：見込みと実際")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a1341_scatter.png", SRC + "。100万行・値50種類・いつもの仕入れ先の割合0.8。両方の軸は対数")

    # 図2：例の1組（棒、0から）
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    vals = [base["example_est"], base["example_actual"]]
    ax.bar(["見込み\n（割合を掛けた値）", "実際"], vals, color=[LIGHT, BLUE], width=.55)
    for x, v in enumerate(vals):
        ax.text(x, v, f"{v:,.1f}行" if x == 0 else f"{v:,}行", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.15); ax.set_ylabel("行")
    ax.set_title(f"分類1 かつ 仕入れ先1：実際は見込みの{base['example_ratio']}倍")
    save(fig, "a1341_example.png", SRC + "。分類1の割合" + f"{base['share_class1']}%・仕入れ先1の割合{base['share_supplier1']}%")

    # 図3：値の種類と関係の強さ（中央値、対数）
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    cols = [GRAY, LIGHT, GREEN, BLUE, ORANGE, INK]
    for rho, col in zip(RHO_LIST, cols):
        d = grid[grid.rho == rho]
        ax.plot(d["values"], d.matched_ratio_median, marker="o", color=col, label=f"いつもの割合 {rho}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(K_LIST); ax.set_xticklabels([str(k) for k in K_LIST])
    ax.set_xlabel("値の種類（分類の数＝仕入れ先の数）"); ax.set_ylabel("実際÷見込み（いつもの組の中央値）")
    ax.set_title("いつもの組の実際÷見込み：値の種類と関係の強さで変わる")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1341_grid.png", SRC + "。各100万行・36通り。縦軸・横軸は対数")

    out["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1341_main.json").write_text(json.dumps({k: v for k, v in out.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1))
    print(json.dumps(base, ensure_ascii=False, indent=1))
    print(grid[["values", "rho", "matched_ratio_median", "formula_ratio_uniform", "other_est_over_actual_median", "other_zero_share_pct"]].to_string())
    print(three[["rho", "matched_ratio_median", "formula_ratio_uniform", "other_est_over_actual_median"]].to_string())
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
