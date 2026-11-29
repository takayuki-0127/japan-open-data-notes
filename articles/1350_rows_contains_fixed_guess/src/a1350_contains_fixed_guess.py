"""1350 「文字の途中に〜を含む」のように見込みの手がかりがない条件に、決め打ちの割合を当てると、実際の件数は何倍外れるのか？（架空のデータ）

作成者が置いた架空の通販の商品の表（10万行）。商品名は、作成者が乱数で作った語（カタカナ2〜4文字、3,000語）を2〜4個つないだもの。
語の使われ方は偏っていて、よく使う語ほど多く出る（使われる確率は語の順位の逆数に比例）。
条件「商品名の途中に〇〇を含む」の見込みの件数は、どの〇〇にも同じ決め打ちの割合（基本1%）×行数とする。
〇〇（探す文字）は、ランダムに選んだ1行の商品名から、ランダムな位置で2・3・4・6文字を切り出したもの（各120個、計480個。どれも1件以上ある）。
外れ＝見込み÷実際（1より大きいと多く見込んだ）。外れの大きさ＝max(外れ, 1/外れ)。
確かめ：語の偏りの強さ（順位の逆数の0.5乗・1乗・1.5乗）×探す文字の選び方（行から切り出す・語の一覧から等しく選んだ語そのもの）の6通り（各160個）。
決め打ちの割合は0.1%・0.5%・1%・5%・10%と、外れの大きさの中央値がいちばん小さくなる割合（実際の件数を見てあとから選んだもの）でも数える。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1350
SRC = "架空の通販の商品の表（作成者が置いた語と使われ方の偏りからの乱数、seed 1350）"
N_ROWS, N_WORDS = 100_000, 3_000
CHARS = [chr(c) for c in range(0x30A2, 0x30F3)][:40]  # カタカナ40文字
LENGTHS = [2, 3, 4, 6]
N_PAT, N_PAT_GRID = 120, 40
BASE_RATE = 0.01
RATES = [0.001, 0.005, 0.01, 0.05, 0.10]


def r(x, d=4):
    return round(float(x), d)


def make_table(rng, skew):
    words = ["".join(rng.choice(CHARS, rng.integers(2, 5))) for _ in range(N_WORDS)]
    p = 1.0 / np.arange(1, N_WORDS + 1) ** skew
    p /= p.sum()
    k = rng.integers(2, 5, N_ROWS)
    idx = rng.choice(N_WORDS, k.sum(), p=p)
    cs = np.r_[0, np.cumsum(k)]
    names = ["".join(words[j] for j in idx[cs[i]:cs[i + 1]]) for i in range(N_ROWS)]
    return words, pd.Series(names)


def pick_from_rows(rng, names, L, n):
    out = []
    while len(out) < n:
        s = names.iat[int(rng.integers(0, N_ROWS))]
        if len(s) < L:
            continue
        a = int(rng.integers(0, len(s) - L + 1))
        out.append(s[a:a + L])
    return out


def count(names, pats):
    lst = names.tolist()
    return np.array([sum(1 for x in lst if p in x) for p in pats])


def summarize(actual, rate):
    est = rate * N_ROWS
    ratio = est / actual
    size = np.maximum(ratio, 1 / ratio)
    return {"rate_pct": r(rate * 100, 4), "est_rows": r(est, 1),
            "ratio_median": r(np.median(ratio), 4), "miss_median_x": r(np.median(size), 4),
            "within2x_pct": r((size <= 2).mean() * 100, 2), "over10x_pct": r((size > 10).mean() * 100, 2),
            "over100x_pct": r((size > 100).mean() * 100, 2),
            "est_more_pct": r((ratio > 1).mean() * 100, 2), "miss_max_x": r(size.max(), 1)}


def best_rate(actual):
    """外れの大きさの中央値がいちばん小さくなる決め打ちの割合（実際の件数を見てあとから選ぶ。0.001%〜50%を対数で細かく）"""
    grid = np.exp(np.linspace(np.log(1e-5), np.log(0.5), 801))
    meds = [np.median(np.maximum(g * N_ROWS / actual, actual / (g * N_ROWS))) for g in grid]
    return float(grid[int(np.argmin(meds))])


def main():
    t0 = time.time()
    rng = np.random.default_rng([SEED, 1])
    words, names = make_table(rng, 1.0)
    pats, lens = [], []
    for L in LENGTHS:
        ps = pick_from_rows(rng, names, L, N_PAT)
        pats += ps; lens += [L] * len(ps)
    actual = count(names, pats)
    lens = np.array(lens)
    pat_df = pd.DataFrame({"pattern_len": lens, "pattern": pats, "actual_rows": actual,
                           "actual_pct": np.round(actual / N_ROWS * 100, 4),
                           "est_rows_1pct": BASE_RATE * N_ROWS,
                           "est_div_actual_1pct": np.round(BASE_RATE * N_ROWS / actual, 4)})
    pat_df.to_csv(DATA / "patterns_base.csv", index=False)
    names.head(2000).to_frame("name").to_csv(DATA / "names_first2000.csv", index_label="row")

    by_rate = pd.DataFrame([summarize(actual, q) for q in RATES])
    b = best_rate(actual)
    by_rate_best = summarize(actual, b)
    by_rate.to_csv(RES / "base_by_rate.csv", index=False)

    by_len = []
    for L in LENGTHS:
        a = actual[lens == L]
        s = summarize(a, BASE_RATE)
        by_len.append({"pattern_len": L, "actual_median": r(np.median(a), 1), "actual_p10": r(np.quantile(a, .1), 1),
                       "actual_p90": r(np.quantile(a, .9), 1), "actual_min": int(a.min()), "actual_max": int(a.max()),
                       **{k: s[k] for k in ["ratio_median", "miss_median_x", "within2x_pct", "over10x_pct", "est_more_pct"]},
                       "best_rate_pct": r(best_rate(a) * 100, 4)})
    by_len = pd.DataFrame(by_len)
    by_len.to_csv(RES / "base_by_length.csv", index=False)

    # 確かめ：偏り × 探す文字の選び方
    grid = []
    for si, skew in enumerate([0.5, 1.0, 1.5]):
        g = np.random.default_rng([SEED, 2, si])
        w, nm = make_table(g, skew)
        for how in ["rows", "words"]:
            if how == "rows":
                ps = []
                for L in LENGTHS:
                    ps += pick_from_rows(g, nm, L, N_PAT_GRID)
            else:
                ps = [w[int(j)] for j in g.choice(N_WORDS, N_PAT_GRID * len(LENGTHS), replace=False)]
            a = count(nm, ps)
            a0 = a[a > 0]
            s = summarize(a0, BASE_RATE)
            bb = best_rate(a0)
            sb = summarize(a0, bb)
            grid.append({"skew": skew, "pick": how, "n_patterns": len(ps), "n_zero": int((a == 0).sum()),
                         "actual_median": r(np.median(a0), 1),
                         **{f"r1_{k}": s[k] for k in ["miss_median_x", "within2x_pct", "over10x_pct", "est_more_pct"]},
                         "best_rate_pct": r(bb * 100, 4), "best_miss_median_x": sb["miss_median_x"], "best_within2x_pct": sb["within2x_pct"],
                         "best_over10x_pct": sb["over10x_pct"]})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    def rg(s):
        return [r(s.min(), 4), r(s.max(), 4)]

    out = {"base": {"n_rows": N_ROWS, "n_patterns": int(len(pats)), "actual_median": r(np.median(actual), 1),
                    "actual_min": int(actual.min()), "actual_max": int(actual.max()),
                    "at_1pct": summarize(actual, BASE_RATE), "best_rate": by_rate_best,
                    "by_rate": by_rate.to_dict("records")},
           "by_length": by_len.to_dict("records"),
           "grid_summary": {"n_configs": int(len(grid)),
                            "r1_within2x_range": rg(grid.r1_within2x_pct), "r1_over10x_range": rg(grid.r1_over10x_pct),
                            "r1_miss_median_range": rg(grid.r1_miss_median_x),
                            "best_rate_pct_range": rg(grid.best_rate_pct),
                            "best_within2x_range": rg(grid.best_within2x_pct),
                            "best_miss_median_range": rg(grid.best_miss_median_x),
                            "best_over10x_range": rg(grid.best_over10x_pct),
                            "words_pick_zero_total": int(grid[grid["pick"] == "words"].n_zero.sum())}}

    # 図1：探す文字ごとの実際の件数（文字数ごと）と見込み
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for i, L in enumerate(LENGTHS):
        a = actual[lens == L]
        x = i + np.random.default_rng([SEED, 9, L]).uniform(-0.28, 0.28, len(a))
        ax.scatter(x, a, s=10, color=BLUE, alpha=0.55, lw=0)
    ax.axhline(BASE_RATE * N_ROWS, color=ORANGE, lw=1.6)
    ax.text(3.45, BASE_RATE * N_ROWS * 1.25, "決め打ち1%の見込み\n（1,000件）", color=ORANGE, fontsize=9, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xticks(range(len(LENGTHS)), [f"{L}文字" for L in LENGTHS])
    ax.set_xlabel("探す文字の長さ（各120個）")
    ax.set_ylabel("実際に当てはまる行（件、対数の目盛り）")
    ax.set_title("同じ見込みの1,000件に対して、実際の件数は1件から3万件余りまで散らばった")
    save(fig, "a1350_actual_by_length.png", SRC + "。10万行。探す文字は行から切り出したもの（どれも1件以上）")

    # 図2：決め打ちの割合ごとの「2倍以内」と「10倍超」
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    lab = [f"{q * 100:g}%" for q in RATES] + [f"あとから選んだ\n{r(b * 100, 4)}%"]
    w2 = list(by_rate.within2x_pct) + [by_rate_best["within2x_pct"]]
    o10 = list(by_rate.over10x_pct) + [by_rate_best["over10x_pct"]]
    x = np.arange(len(lab))
    ax.bar(x - 0.2, w2, 0.4, color=BLUE, label="見込みが実際の2倍以内")
    ax.bar(x + 0.2, o10, 0.4, color=ORANGE, label="10倍より外れた")
    for xi, v in zip(x - 0.2, w2):
        ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=7.5)
    for xi, v in zip(x + 0.2, o10):
        ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, lab, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("探す文字480個のうちの割合（%）")
    ax.set_xlabel("どの条件にも当てる決め打ちの割合")
    ax.set_title("どの割合に決めても、2倍以内に入るのは一部だけだった")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1350_by_rate.png", SRC, y=-0.08)

    # 図3：確かめ6通りで、外れの大きさの中央値がいちばん小さくなる割合（あとから選んだもの）
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    lab = [f"偏り{s:g}乗\n{'行から切り出す' if p == 'rows' else '語そのもの'}" for s, p in zip(grid["skew"], grid["pick"])]
    x = np.arange(len(grid))
    ax.scatter(x, grid.best_rate_pct, s=46, color=BLUE, zorder=3, label="あとから選んだ割合")
    for xi, v in zip(x, grid.best_rate_pct):
        ax.text(xi + 0.12, v, f"{v}%", fontsize=8, va="center")
    ax.axhline(BASE_RATE * 100, color=ORANGE, lw=1.4)
    ax.text(len(grid) - 0.6, BASE_RATE * 100 * 1.3, "基本の決め打ち1%", color=ORANGE, fontsize=9, ha="right")
    ax.set_yscale("log")
    ax.set_xticks(x, lab, fontsize=8)
    ax.set_xlim(-0.5, len(grid) - 0.3)
    ax.set_ylabel("決め打ちの割合（%、対数の目盛り）")
    ax.set_title("外れがいちばん小さくなる割合は、置き方で0.0024%から16.7186%まで動いた")
    save(fig, "a1350_grid_best_rate.png", SRC + "。各160個（語そのものは0件の語を除く）")

    json.dump(out, open(RES / "a1350_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
