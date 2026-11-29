"""1342 値が偏っている列で、「行数÷異なる値の数」で1つの値の件数を見込むと、
よく出る値と珍しい値でそれぞれ何倍外れるのか？（架空のデータ）

作成者が置いた架空の通販の注文の表（100万行）の「商品の番号」の列。商品は1万種類。
r番目によく出る商品が出る確率を 1÷r^a に比例させる（基本 a=1.0）。乱数で100万行を作る。
見込み：行数 ÷ 表に出てきた異なる値の数（どの値も同じ件数と見る）。
くらべ：よく出る上位100個の値だけ件数を別に持ち、残りは「残りの行数÷残りの値の数」で見込む。
外れの倍率：実際÷見込み（多く出る側）、見込み÷実際（少なく出る側）。どちらも1以上で数える。
確かめ：偏り a（0〜1.2）× 値の種類（1,000〜10万）の15通り。
実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1342
SRC = "架空の通販の注文の表の商品の番号（作成者が置いた偏りからの乱数、seed 1342）"
N, D, A, TOP = 1_000_000, 10_000, 1.0, 100
A_LIST = [0.0, 0.5, 0.8, 1.0, 1.2]
D_LIST = [1_000, 10_000, 100_000]
RANKS = [1, 2, 10, 100, 1000, 5000, 10000]


def make_counts(rng, n, d, a):
    r = np.arange(1, d + 1)
    w = 1.0 / r ** a
    return rng.multinomial(n, w / w.sum())


def estimates(cnt, top):
    n = cnt.sum()
    present = cnt > 0
    d_obs = int(present.sum())
    est_flat = np.full(len(cnt), n / d_obs)
    order = np.argsort(-cnt, kind="stable")
    est_top = est_flat.copy()
    top_idx = order[:top]
    rest_rows = n - cnt[top_idx].sum()
    rest_vals = d_obs - top
    est_top[:] = rest_rows / rest_vals
    est_top[top_idx] = cnt[top_idx]
    return d_obs, est_flat, est_top


def err(actual, est):
    """外れの倍率（1以上）"""
    return np.maximum(actual / est, est / actual)


def summarize(cnt, d, a, top=TOP):
    n = cnt.sum()
    d_obs, ef, et = estimates(cnt, top)
    pres = cnt > 0
    act = cnt[pres].astype(float)
    ef_p, et_p = ef[pres], et[pres]
    e1, e2 = err(act, ef_p), err(act, et_p)
    w = act / act.sum()  # 行からでたらめに選んだ値の重み
    order = np.argsort(e1); cw = np.cumsum(w[order])
    row_med_flat = float(e1[order][np.searchsorted(cw, .5)])
    order2 = np.argsort(e2); cw2 = np.cumsum(w[order2])
    row_med_top = float(e2[order2][np.searchsorted(cw2, .5)])
    half = np.arange(len(cnt)) >= d // 2  # 出る順位の下半分
    hp = half & pres
    return {"values": d, "skew_a": a, "values_seen": d_obs, "values_not_seen": int(d - d_obs),
            "est_per_value": round(n / d_obs, 2),
            "top1_rows": int(cnt.max()), "top1_actual_over_est": round(float(cnt.max() / (n / d_obs)), 4),
            "top1_share_pct": round(float(cnt.max() / n * 100), 3),
            "share_values_overestimated_pct": round(float((act < ef_p).mean() * 100), 2),
            "share_rows_in_underestimated_values_pct": round(float(act[act > ef_p].sum() / n * 100), 2),
            "lower_half_est_over_actual_median": round(float(np.median(ef[hp] / cnt[hp])), 4),
            "value_median_err_flat": round(float(np.median(e1)), 4),
            "row_median_err_flat": round(row_med_flat, 4),
            "value_median_err_top": round(float(np.median(e2)), 4),
            "row_median_err_top": round(row_med_top, 4),
            "max_err_flat": round(float(e1.max()), 2),
            "max_err_top": round(float(e2.max()), 2)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    cnt = make_counts(rng, N, D, A)
    base = summarize(cnt, D, A)
    d_obs, ef, et = estimates(cnt, TOP)
    r = np.arange(1, D + 1)
    w = 1.0 / r ** A; pexp = w / w.sum()
    base["formula_top1_actual_over_est"] = round(float(pexp[0] * D), 4)
    base["top100_share_pct"] = round(float(np.sort(cnt)[::-1][:TOP].sum() / N * 100), 2)
    base["est_rest_with_top"] = round(float(et[np.argsort(-cnt, kind="stable")[TOP]]), 2)
    rank_rows = []
    for k in RANKS:
        a_ = int(cnt[k - 1]); e_ = ef[k - 1]
        rank_rows.append({"rank": k, "actual_rows": a_, "expected_rows_formula": round(float(pexp[k - 1] * N), 1),
                          "est_flat": round(float(e_), 2), "actual_over_est_flat": round(a_ / e_, 4),
                          "err_flat": round(max(a_ / e_, e_ / a_), 2), "side_flat": "少なく見込む" if a_ >= e_ else "多く見込む",
                          "est_top": round(float(et[k - 1]), 2),
                          "actual_over_est_top": round(a_ / et[k - 1], 4) if a_ > 0 else None})
    ranks = pd.DataFrame(rank_rows)
    ranks.to_csv(RES / "by_rank.csv", index=False)
    pd.DataFrame({"rank": r, "rows": cnt, "est_flat": np.round(ef, 2), "est_top100": np.round(et, 2)}).to_csv(
        DATA / "value_counts.csv", index=False)

    grid = []
    for i, a in enumerate(A_LIST):
        for j, d in enumerate(D_LIST):
            if a == A and d == D:
                grid.append(summarize(cnt, d, a))  # 基本と同じ乱数
                continue
            g = np.random.default_rng(SEED * 100 + i * 10 + j)
            grid.append(summarize(make_counts(g, N, d, a), d, a))
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid_skew_values.csv", index=False)

    out = {"base": base, "by_rank": ranks.to_dict("records"), "grid_skew_values": grid.to_dict("records")}

    # 図1：順位ごとの実際と見込み（対数）
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.scatter(r, np.where(cnt > 0, cnt, np.nan), s=3, color=BLUE, label="実際の件数")
    ax.axhline(N / d_obs, color=ORANGE, lw=2, label=f"見込み（行数÷異なる値の数＝{N / d_obs:,.2f}行）")
    ax.plot(r, et, color=GREEN, lw=1.2, ls="--", label="上位100個を別に持った見込み")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("よく出る順の順位（商品）"); ax.set_ylabel("1つの値の件数（行）")
    ax.set_title("1つの値の件数：実際と見込み（1万種類・偏り1.0）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1342_by_rank.png", SRC + "。100万行。両方の軸は対数")

    # 図2：順位ごとの外れの倍率（棒、0から）
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    labels = [f"{k:,}位" for k in RANKS]
    vals = list(ranks.err_flat)
    cols = [BLUE if x >= 1 else ORANGE for x in ranks.actual_over_est_flat]
    ax.bar(labels, vals, color=cols)
    for i, (v, x) in enumerate(zip(vals, ranks.actual_over_est_flat)):
        ax.text(i, v, f"{v:,.2f}倍\n" + ("少なく見込む" if x >= 1 else "多く見込む"), ha="center", va="bottom", fontsize=8)
    ax.set_yscale("symlog", linthresh=10); ax.set_ylim(0, max(vals) * 4)
    ax.set_yticks([0, 5, 10, 100, 1000]); ax.set_yticklabels(["0", "5", "10", "100", "1,000"])
    ax.set_ylabel("外れの倍率（1以上で表す）")
    ax.set_title("順位ごとの外れ（青：実際が多い、橙：実際が少ない）")
    save(fig, "a1342_err_rank.png", SRC + "。縦軸は0〜10を目盛りどおり、10より上を対数で表示")

    # 図3：偏りごとの外れ（行からでたらめに選んだ値の中央値）
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for d, col in zip(D_LIST, [LIGHT, BLUE, INK]):
        g = grid[grid["values"] == d]
        ax.plot(g.skew_a, g.row_median_err_flat, marker="o", color=col, label=f"{d:,}種類：行数÷値の数")
        ax.plot(g.skew_a, g.row_median_err_top, marker="s", ls="--", color=col, alpha=.8, label=f"{d:,}種類：上位100個を別に")
    ax.set_yscale("log")
    ax.set_xlabel("偏りの大きさ a（r番目の値の出やすさ∝1÷r^a）"); ax.set_ylabel("外れの倍率（中央値、行から選んだ値）")
    ax.set_title("偏りの大きさと外れ（15通り）")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
    save(fig, "a1342_grid.png", SRC + "。各100万行。中央値は、行からでたらめに選んだ値で数えた。縦軸は対数")

    run = round(time.time() - t0, 1)
    (RES / "a1342_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(base, ensure_ascii=False, indent=1))
    print(ranks.to_string())
    print(grid.drop(columns=["max_err_top"]).to_string())
    print("sec", run)


if __name__ == "__main__":
    main()
