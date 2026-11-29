"""1347 空欄の多い列に「等しい」の条件を付けたとき、空欄を行数に入れたまま見込むと、件数はどれだけ多く出るのか？（架空のデータ）

作成者が置いた架空の会員の表（10万行）。「紹介コード」の列は、紹介なしの会員では空欄。
基本：空欄の割合80%、空欄でない行には紹介コード200種類のどれかが同じ確率で入る。
件数の見込み（表の統計として、行数・空欄でない異なる値の数・空欄の割合を持つと置く）：
  ①空欄を行数に入れたまま：行数÷異なる値の数
  ②空欄を除く：行数×（1−空欄の割合）÷異なる値の数
  ③空欄を「空の文字」で入れ、空の文字も1つの値に数える：行数÷（異なる値の数＋1）
「紹介コード＝ある値」の条件を、表にあるすべての値について1つずつ問い合わせ、見込み÷実際の件数を数える。
「等しくない」の条件と、③で空欄（空の文字）の行を探す条件も数える。
確かめ：空欄の割合 0〜99% の7通り × 値の種類 10・200・10,000 × 値の偏り 0・0.5・1.0（出る確率が順位の−偏り乗に比例）の63通り。
実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1347
SRC = "架空の会員の表（作成者が置いた空欄の割合・値の種類からの乱数、seed 1347）"
N = 100_000
BASE = dict(blank=0.8, d=200, skew=0.0)
BLANKS = [0.0, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99]
DS = [10, 200, 10_000]
SKEWS = [0.0, 0.5, 1.0]


def r(x, d=4):
    return round(float(x), d)


def make_table(rng, blank, d, skew):
    """紹介コードの列。-1 が空欄、0..d-1 が値"""
    p = np.arange(1, d + 1, dtype=float) ** (-skew)
    p /= p.sum()
    is_blank = rng.random(N) < blank
    code = rng.choice(d, N, p=p)
    code[is_blank] = -1
    return code


def estimates(code):
    nb = code >= 0
    vals, cnt = np.unique(code[nb], return_counts=True)
    d_obs = len(vals)
    blank_obs = 1 - nb.mean()
    est1 = N / d_obs
    est2 = N * (1 - blank_obs) / d_obs
    est3 = N / (d_obs + 1)
    return cnt, d_obs, blank_obs, est1, est2, est3


def q(x, p):
    return float(np.quantile(x, p))


def main():
    t0 = time.time()
    # (1) 基本
    rng = np.random.default_rng([SEED, 1])
    code = make_table(rng, **BASE)
    cnt, d_obs, blank_obs, e1, e2, e3 = estimates(code)
    n_blank = int((code < 0).sum())
    rat1, rat2, rat3 = e1 / cnt, e2 / cnt, e3 / cnt
    vals = pd.DataFrame({"code": np.arange(len(cnt)), "actual": cnt, "est_keep_blank": round(e1, 2),
                         "est_drop_blank": round(e2, 2), "ratio_keep_blank": np.round(rat1, 4),
                         "ratio_drop_blank": np.round(rat2, 4)})
    vals.to_csv(DATA / "base_values.csv", index=False)
    # 「等しくない」
    ne_actual = (N - n_blank) - cnt  # 空欄は「等しくない」にも当てはまらない
    ne1 = N * (1 - 1 / d_obs)
    ne2 = N * (1 - blank_obs) * (1 - 1 / d_obs)
    base = {
        "rows": N, "blank_rows": n_blank, "blank_pct": r(blank_obs * 100, 2), "distinct_values": d_obs,
        "actual_mean": r(cnt.mean(), 2), "actual_min": int(cnt.min()), "actual_max": int(cnt.max()),
        "est_keep_blank": r(e1, 2), "est_drop_blank": r(e2, 2), "est_blank_as_value": r(e3, 2),
        "formula_ratio": r(1 / (1 - BASE["blank"]), 4), "keep_over_drop": r(e1 / e2, 4),
        "ratio_keep_blank_median": r(np.median(rat1)), "ratio_keep_blank_p10": r(q(rat1, .1)),
        "ratio_keep_blank_p90": r(q(rat1, .9)), "ratio_keep_blank_min": r(rat1.min()), "ratio_keep_blank_max": r(rat1.max()),
        "ratio_drop_blank_median": r(np.median(rat2)), "ratio_drop_blank_p10": r(q(rat2, .1)),
        "ratio_drop_blank_p90": r(q(rat2, .9)),
        "ratio_blank_as_value_median": r(np.median(rat3)),
        "keep_blank_over2x_pct": r((rat1 >= 2).mean() * 100, 1),
        "drop_blank_over2x_pct": r((rat2 >= 2).mean() * 100, 1),
        "sum_est_keep_blank_over_values": r(e1 * d_obs, 1), "sum_actual_over_values": int(cnt.sum()),
        "ne_actual_mean": r(ne_actual.mean(), 2), "ne_est_keep_blank": r(ne1, 2), "ne_est_drop_blank": r(ne2, 2),
        "ne_ratio_keep_blank_median": r(np.median(ne1 / ne_actual)),
        "ne_ratio_drop_blank_median": r(np.median(ne2 / ne_actual)),
        "blank_string_actual": n_blank, "blank_string_est": r(e3, 2),
        "blank_string_ratio": r(e3 / n_blank, 6), "blank_string_under_times": r(n_blank / e3, 2),
    }
    pd.DataFrame([{"method": k, "estimate": base[f"est_{k}"], "actual_mean": base["actual_mean"],
                   "ratio_median": base[f"ratio_{k}_median"]}
                  for k in ["keep_blank", "drop_blank", "blank_as_value"]]).to_csv(RES / "base_methods.csv", index=False)

    # (2) 確かめ
    grid = []
    for bi, b in enumerate(BLANKS):
        for di, d in enumerate(DS):
            for si, s in enumerate(SKEWS):
                c = make_table(np.random.default_rng([SEED, 2, bi, di, si]), b, d, s)
                cnt_g, dg, bg, g1, g2, g3 = estimates(c)
                a1, a2 = g1 / cnt_g, g2 / cnt_g
                grid.append({"blank_set_pct": r(b * 100, 1), "values_set": d, "value_skew": s,
                             "distinct_obs": dg, "blank_obs_pct": r(bg * 100, 2), "actual_mean": r(cnt_g.mean(), 2),
                             "formula_ratio": r(1 / (1 - b), 4),
                             "keep_blank_median": r(np.median(a1)), "keep_blank_p10": r(q(a1, .1)),
                             "keep_blank_p90": r(q(a1, .9)),
                             "drop_blank_median": r(np.median(a2)), "drop_blank_p10": r(q(a2, .1)),
                             "drop_blank_p90": r(q(a2, .9)),
                             "keep_over_drop": r(g1 / g2, 4), "formula_obs_ratio": r(1 / (1 - bg), 4),
                             "blank_string_under_times": r((c < 0).sum() / g3, 2) if b > 0 else None})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    mixed = g[g.blank_set_pct > 0]
    uni = g[(g.value_skew == 0) & (g.values_set <= 200)]
    gs = {
        "keep_over_drop_minus_formula_obs_max_abs": r((g.keep_over_drop - g.formula_obs_ratio).abs().max(), 4),
        "keep_over_drop_min": r(g.keep_over_drop.min(), 4), "keep_over_drop_max": r(g.keep_over_drop.max(), 4),
        "keep_median_range_uniform_d10_200": [r(uni.keep_blank_median.min()), r(uni.keep_blank_median.max())],
        "drop_median_range_uniform_d10_200": [r(uni.drop_blank_median.min()), r(uni.drop_blank_median.max())],
        "keep_median_range_all": [r(g.keep_blank_median.min()), r(g.keep_blank_median.max())],
        "drop_median_range_all": [r(g.drop_blank_median.min()), r(g.drop_blank_median.max())],
        "drop_median_range_skew0": [r(g[g.value_skew == 0].drop_blank_median.min()), r(g[g.value_skew == 0].drop_blank_median.max())],
        "drop_median_range_skew0_d10000": [r(g[(g.value_skew == 0) & (g.values_set == 10000)].drop_blank_median.min()),
                                           r(g[(g.value_skew == 0) & (g.values_set == 10000)].drop_blank_median.max())],
        "drop_median_range_skew05": [r(g[g.value_skew == 0.5].drop_blank_median.min()), r(g[g.value_skew == 0.5].drop_blank_median.max())],
        "drop_median_range_skew1": [r(g[g.value_skew == 1].drop_blank_median.min()), r(g[g.value_skew == 1].drop_blank_median.max())],
        "blank_string_under_range": [r(mixed.blank_string_under_times.min(), 2), r(mixed.blank_string_under_times.max(), 2)],
    }
    out = {"base": base, "grid_summary": gs}

    # 図1：基本の見込みと実際
    fig, ax = plt.subplots(figsize=(7.2, 4))
    labels = ["実際の件数\n（1つの値の平均）", "①空欄を行数に\n入れたまま", "②空欄を除く", "③空欄を空の文字で\n1つの値に数える"]
    vs = [base["actual_mean"], base["est_keep_blank"], base["est_drop_blank"], base["est_blank_as_value"]]
    bars = ax.bar(labels, vs, color=[INK, ORANGE, BLUE, GRAY], width=0.6)
    for bb, v in zip(bars, vs):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 8, f"{v:,.2f}件", ha="center", fontsize=10)
    ax.set_ylim(0, max(vs) * 1.18)
    ax.set_ylabel("「紹介コード＝ある値」の件数")
    ax.set_title("空欄80%・200種類の列で、1つの値の見込みの件数")
    save(fig, "a1347_base.png", SRC)

    # 図2：値ごとの 見込み÷実際（基本）
    fig, ax = plt.subplots(figsize=(7.2, 4))
    bins = np.linspace(0, max(rat1.max(), 7) * 1.02, 60)
    ax.hist(rat2, bins=bins, color=BLUE, alpha=0.85, label="②空欄を除く")
    ax.hist(rat1, bins=bins, color=ORANGE, alpha=0.85, label="①空欄を行数に入れたまま")
    ax.axvline(1, color=INK, lw=1)
    ax.annotate("見込み＝実際", xy=(1, ax.get_ylim()[1] * 0.6), xytext=(1.8, ax.get_ylim()[1] * 0.6), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xlabel("見込みの件数÷実際の件数（200の値それぞれ）")
    ax.set_ylabel("値の数")
    ax.set_title("値ごとに見ると、①はどの値でも多く見込む")
    ax.legend(frameon=False)
    save(fig, "a1347_values.png", SRC)

    # 図3：空欄の割合と 見込み÷実際（中央値）
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, s in zip(axes, SKEWS):
        for d, col in zip(DS, [GREEN, ORANGE, BLUE]):
            sub = g[(g.value_skew == s) & (g.values_set == d)].sort_values("blank_set_pct")
            ax.plot(sub.blank_set_pct, sub.keep_blank_median, "o-", color=col, label=f"①　{d:,}種類")
            ax.plot(sub.blank_set_pct, sub.drop_blank_median, "s--", color=col, alpha=0.6, ms=4,
                    label=f"②　{d:,}種類")
        f = g[(g.value_skew == s) & (g.values_set == 200)].sort_values("blank_set_pct")
        ax.plot(f.blank_set_pct, f.formula_ratio, color=GRAY, lw=4, alpha=0.4, label="1÷（1−空欄の割合）")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
        ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
        ax.minorticks_off()
        ax.set_title(f"値の偏り {s}")
        ax.set_xlabel("空欄の割合（%）")
    axes[0].set_ylabel("見込み÷実際（値の中央値、対数）")
    axes[2].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("①の見込みは、どの置き方でも②の 1÷（1−空欄の割合）倍（灰色の線は②が1倍のとき）", y=1.02)
    save(fig, "a1347_by_blank.png", SRC, y=-0.04)

    out["run_sec"] = r(time.time() - t0, 1)
    (RES / "a1347_main.json").write_text(json.dumps({k: v for k, v in out.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
