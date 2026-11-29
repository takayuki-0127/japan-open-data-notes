"""1343 2つの表をつないだ件数を、つなぐ列の異なる値の数から見込むと、
つなぐ列の値が両方の表で同じ値に偏っているとき、どれだけ少なく見込むのか？（架空のデータ）

作成者が置いた架空の通販の2つの表。注文の表（50万行）と問い合わせの表（5万行）を「商品の番号」でつなぐ。
商品は5,000種類。r番目によく出る商品が出る確率を 1÷r^a に比例させる（基本 a=1.0）。
偏りの向き：①同じ（両方の表で同じ商品が多い）②でたらめ（問い合わせの表の順位をでたらめに並べ替える）
③逆（注文で多い商品ほど問い合わせは少ない）。
見込み：注文の行数 × 問い合わせの行数 ÷（2つの表に出てきた異なる値の数の大きい方）。
実際：商品ごとの「注文の行数×問い合わせの行数」の合計。各20回作り直す。
確かめ：偏り a（0〜1.2）× 向き3通り × 値の種類（1,000・5,000・5万）。
実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1343
SRC = "架空の通販の注文と問い合わせの表（作成者が置いた偏りからの乱数、seed 1343）"
NR, NS, D, A, REPS = 500_000, 50_000, 5_000, 1.0, 20
A_LIST = [0.0, 0.5, 0.8, 1.0, 1.2]
D_LIST = [1_000, 5_000, 50_000]
ALIGN = {"same": "同じ値に偏る", "random": "でたらめ", "reverse": "逆の値に偏る"}


def probs(d, a):
    w = 1.0 / np.arange(1, d + 1) ** a
    return w / w.sum()


def one(rng, d, a, align):
    p = probs(d, a)
    if align == "same":
        q = p
    elif align == "reverse":
        q = p[::-1]
    else:
        q = p[rng.permutation(d)]
    r = rng.multinomial(NR, p)
    s = rng.multinomial(NS, q)
    d_obs = max(int((r > 0).sum()), int((s > 0).sum()))
    est = NR * NS / d_obs
    act = float((r.astype(np.int64) * s).sum())
    return r, s, d_obs, est, act, p, q


def run(d, a, align, seed):
    rng = np.random.default_rng(seed)
    ratios, acts, ests = [], [], []
    for _ in range(REPS):
        r, s, d_obs, est, act, p, q = one(rng, d, a, align)
        ratios.append(act / est); acts.append(act); ests.append(est)
    ratios = np.array(ratios)
    return {"values": d, "skew_a": a, "align": ALIGN[align],
            "actual_mean": round(float(np.mean(acts)), 1), "est_mean": round(float(np.mean(ests)), 1),
            "actual_over_est_mean": round(float(ratios.mean()), 4),
            "actual_over_est_min": round(float(ratios.min()), 4),
            "actual_over_est_max": round(float(ratios.max()), 4),
            # 式：値の種類 ×Σ（2つの表の出やすさの積）。でたらめは並べ替えの期待で1
            "formula_ratio": 1.0 if align == "random" else round(float(d * (p * q).sum()), 4)}


def main():
    t0 = time.time()
    # 基本：1回目の表（同じ値に偏る）
    rng = np.random.default_rng(SEED)
    r, s, d_obs, est, act, p, q = one(rng, D, A, "same")
    contrib = r.astype(np.int64) * s
    order = np.argsort(-contrib)
    cum = np.cumsum(contrib[order]) / contrib.sum()
    base = {"orders_rows": NR, "inquiries_rows": NS, "values": D, "skew_a": A,
            "values_seen_orders": int((r > 0).sum()), "values_seen_inquiries": int((s > 0).sum()),
            "values_used": d_obs, "est_rows": round(est, 1), "actual_rows": int(act),
            "actual_over_est": round(act / est, 4), "formula_ratio": round(float(D * (p * p).sum()), 4),
            "top1_share_of_join_pct": round(float(cum[0] * 100), 2),
            "top10_share_of_join_pct": round(float(cum[9] * 100), 2),
            "top100_share_of_join_pct": round(float(cum[99] * 100), 2),
            "top1_joined_rows": int(contrib[order[0]]), "top1_orders": int(r[order[0]]), "top1_inquiries": int(s[order[0]]),
            "uniform_formula_ratio": 1.0}
    pd.DataFrame({"rank": np.arange(1, D + 1), "orders_rows": r, "inquiries_rows": s,
                  "joined_rows": contrib}).to_csv(DATA / "trial1_value_counts.csv", index=False)

    # 基本の3つの向き（各20回）
    align_rows = [run(D, A, al, SEED * 10 + i) for i, al in enumerate(ALIGN)]
    aligns = pd.DataFrame(align_rows)
    aligns.to_csv(RES / "by_align.csv", index=False)

    # 確かめ：偏り × 向き × 値の種類
    grid = []
    for i, a in enumerate(A_LIST):
        for j, d in enumerate(D_LIST):
            for k, al in enumerate(ALIGN):
                if a == A and d == D:
                    grid.append(align_rows[k])  # 基本の3つの向きと同じ乱数
                    continue
                grid.append(run(d, a, al, SEED * 1000 + i * 100 + j * 10 + k))
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid_skew_align_values.csv", index=False)

    out = {"base": base, "by_align": aligns.to_dict("records"), "grid": grid.to_dict("records")}

    # 図1：3つの向きの実際と見込み（棒、0から、各20回の平均）
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    x = np.arange(3)
    ax.bar(x - .2, aligns.est_mean / 1e6, .38, color=LIGHT, label="見込み")
    ax.bar(x + .2, aligns.actual_mean / 1e6, .38, color=BLUE, label="実際")
    for i, row in aligns.iterrows():
        ax.text(i + .2, row.actual_mean / 1e6, f"{row.actual_mean / 1e6:,.1f}\n（{row.actual_over_est_mean}倍）",
                ha="center", va="bottom", fontsize=8.5)
        ax.text(i - .2, row.est_mean / 1e6, f"{row.est_mean / 1e6:,.1f}", ha="center", va="bottom", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(list(aligns["align"]))
    ax.set_ylabel("つないだ件数（百万行）"); ax.set_ylim(0, aligns.actual_mean.max() / 1e6 * 1.2)
    ax.set_title("つないだ件数：見込みと実際（偏り1.0・5,000種類）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1343_align.png", SRC + "。注文50万行×問い合わせ5万行。各20回の平均。数字は実際÷見込みの平均")

    # 図2：偏りの大きさと実際÷見込み（5,000種類、対数）
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for al, col in zip(ALIGN.values(), [ORANGE, GRAY, BLUE]):
        g = grid[(grid["values"] == D) & (grid["align"] == al)]
        ax.plot(g.skew_a, g.actual_over_est_mean, marker="o", color=col, label=al)
    ax.axhline(1, color=INK, lw=.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("偏りの大きさ a（r番目の値の出やすさ∝1÷r^a）"); ax.set_ylabel("実際÷見込み（20回の平均）")
    ax.set_title("偏りの向きと大きさで、見込みのずれが変わる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1343_skew.png", SRC + "。5,000種類。縦軸は対数")

    # 図3：つないだ行がどの値から来るか（1回目、同じ値に偏る）
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(np.arange(1, D + 1), cum * 100, color=BLUE)
    ax.set_xscale("log"); ax.set_ylim(0, 100)
    ax.scatter([1, 10, 100], [cum[0] * 100, cum[9] * 100, cum[99] * 100], color=ORANGE, zorder=3)
    for k in [1, 10, 100]:
        ax.text(k * 1.15, cum[k - 1] * 100 - 6, f"上位{k}個：{cum[k - 1] * 100:.2f}%", fontsize=9)
    ax.set_xlabel("つないだ行の多い順の値の数（対数）"); ax.set_ylabel("つないだ行のうちの割合（%、累計）")
    ax.set_title("つないだ行の大半は、ごく少ない値から来る")
    save(fig, "a1343_contrib.png", SRC + "。1回目の表、同じ値に偏る・偏り1.0・5,000種類")

    run_sec = round(time.time() - t0, 1)
    (RES / "a1343_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(base, ensure_ascii=False, indent=1))
    print(aligns.to_string())
    print(grid.to_string())
    print("sec", run_sec)


if __name__ == "__main__":
    main()
