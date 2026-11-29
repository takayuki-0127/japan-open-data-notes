"""1440 大きさ違いを2つ頼んで合わない方を返す注文が広がると、品の数で数えた返品率はどれだけ上がり、そのうち何割がこの頼み方の分なのか？（架空のデータ）

作成者が置いた架空の通販の服の注文（1つの注文＝1人の客）。
客ごとに置いたもの：
  - いつもの大きさを1つ頼んだときに合う確からしさ f（0〜1 の値を、平均 F（基本 0.75）・散らばりを置いた乱数で引く）
  - 大きさ違いを2つ頼む（以下「2つ頼み」）確からしさ：全体の割合 b に、合う確からしさの低い客ほど頼みやすい傾き k（基本 1.0）を掛ける
    （客ごとの値は b×exp(−k×(f−平均)/f の散らばり) を、平均が b になるよう割り直し、1 で頭打ち）
1つだけ頼んだ注文：合えば確率 0.05 でほかの理由で返す、合わなければ確率 0.9 で返す
2つ頼み：いつもの大きさが合う（f）か、合わなければ隣の大きさが合う（確率 0.6）。
  どちらかが合えば、合わない方を確率 0.97 で返し（この頼み方で初めから返すつもりの分＝「計画した返品」）、合った方も確率 0.05 でほかの理由で返す。
  どちらも合わなければ、確率 0.9 で2つとも返す
比べるもの：
  - 品の数で数えた返品率（返った品÷売れた品）、注文の数で数えた返品率（1つでも返った注文÷注文）
  - 計画した返品を、返品からも売れた品からも除いた率
  - 同じ客が全員1つだけ頼んだとしたときの品の数の返品率（作り直した記録で数える）
基本は1回に4万件の注文を50回作り直す。2つ頼みの割合 b は 0〜40%。
確かめ：F（0.6・0.75・0.9）× b（10・25・40%）× k（0・1・2）の27通りを各20回（1回2万件）、隣の大きさが合う確率（0.4・0.6・0.8）の3通り。seed 1440
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1440
SRC = "架空の通販の服の注文と返品（作成者が置いた合う確からしさ・2つ頼みの割合・返し方からの乱数、seed 1440）"
N, REPS = 40000, 50
GN, GREPS = 20000, 20
CONC = 6.0          # 合う確からしさの散らばり（大きいほど客どうしが似る）
R_OTHER, R_MISFIT, R_EXTRA = 0.05, 0.9, 0.97
B_LEVELS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
B_TABLE = [0.0, 0.1, 0.2, 0.3, 0.4]


def r(x, d=4):
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), d) + 0.0


def customers(rng, n, F, b, k):
    f = rng.beta(F * CONC, (1 - F) * CONC, n)
    if b <= 0:
        return f, np.zeros(n)
    w = np.exp(-k * (f - f.mean()) / f.std())
    p = b * w / w.mean()
    for _ in range(20):                      # 頭打ちのあと平均を b に戻す
        p = np.minimum(p, 1.0)
        p = p * b / p.mean()
    return f, np.minimum(p, 1.0)


def orders(rng, f, p, a):
    n = len(f)
    br = rng.random(n) < p
    g = rng.random(n) < f                    # いつもの大きさが合う
    adj = (~g) & (rng.random(n) < a)          # 合わないとき隣が合う（2つ頼みだけ使う）
    u1, u2 = rng.random(n), rng.random(n)
    # 1つだけ
    s_ret = np.where(g, u1 < R_OTHER, u1 < R_MISFIT).astype(int)
    s_keep_fit = g & ~(u1 < R_OTHER)
    # 2つ頼み
    one = g | adj
    extra = (one & (u2 < R_EXTRA)).astype(int)
    kept_ret = (one & (u1 < R_OTHER)).astype(int)
    none_ret = ((~one) & (u1 < R_MISFIT)).astype(int) * 2
    b_ret = extra + kept_ret + none_ret
    b_keep_fit = one & ~(u1 < R_OTHER)
    pieces = np.where(br, 2, 1)
    ret = np.where(br, b_ret, s_ret)
    planned = np.where(br, extra, 0)
    keep_fit = np.where(br, b_keep_fit, s_keep_fit)
    return dict(br=br, pieces=pieces, ret=ret, planned=planned, keep_fit=keep_fit)


def measure(o):
    S, R, P = o["pieces"].sum(), o["ret"].sum(), o["planned"].sum()
    br = o["br"]
    out = dict(share_bracket=br.mean(), piece_rate=R / S, order_rate=(o["ret"] > 0).mean(),
               excl_planned_rate=(R - P) / (S - P), planned_share_of_returns=P / R if R else 0.0,
               keep_fit_share=o["keep_fit"].mean(), returns_per_100_orders=100 * R / len(br))
    out["single_only_rate"] = o["ret"][~br].sum() / o["pieces"][~br].sum()
    out["bracket_only_rate"] = (o["ret"][br].sum() / o["pieces"][br].sum()) if br.any() else np.nan
    return out


def expected_piece_rate(f, p, a):
    """置いた値からの式どおりの品の数の返品率（客ごとの見込みを足し合わせる）"""
    s_ret = f * R_OTHER + (1 - f) * R_MISFIT
    one = f + (1 - f) * a
    b_ret = one * (R_EXTRA + R_OTHER) + (1 - one) * R_MISFIT * 2
    return ((1 - p) * s_ret + p * b_ret).sum() / ((1 - p) + 2 * p).sum()


def scenario(rng, n, reps, F, b, k, a=0.6, keep=False):
    rows, kept = [], None
    for i in range(reps):
        f, p = customers(rng, n, F, b, k)
        o = orders(rng, f, p, a)
        m = measure(o)
        cf = measure(orders(rng, f, np.zeros(n), a))          # 同じ客が全員1つだけ頼んだら
        m["cf_piece_rate"] = cf["piece_rate"]
        m["cf_keep_fit_share"] = cf["keep_fit_share"]
        m["cf_returns_per_100_orders"] = cf["returns_per_100_orders"]
        m["expected_piece_rate"] = expected_piece_rate(f, p, a)
        m["expected_cf_rate"] = expected_piece_rate(f, np.zeros(n), a)
        m["mean_fit_bracket"] = f[o["br"]].mean() if o["br"].any() else np.nan
        m["mean_fit_single"] = f[~o["br"]].mean()
        rows.append(m)
        if keep and i == 0:
            kept = (f, p, o)
    d = pd.DataFrame(rows)
    d["rise"] = d["piece_rate"] - d["cf_piece_rate"]
    d["planned_part"] = d["piece_rate"] - d["excl_planned_rate"]
    d["other_part"] = d["excl_planned_rate"] - d["cf_piece_rate"]
    d["single_drop"] = d["single_only_rate"] - d["cf_piece_rate"]
    return d, kept


def summarize(d):
    m = d.mean(numeric_only=True)
    out = {c: r(m[c]) for c in d.columns}
    out["planned_part_over_rise"] = r(m["planned_part"] / m["rise"]) if m["rise"] > 0 else None
    out["rise_p5"], out["rise_p95"] = r(d["rise"].quantile(0.05)), r(d["rise"].quantile(0.95))
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"base": dict(orders_per_rep=N, reps=REPS, mean_fit=0.75, tilt=1.0, adjacent_fit=0.6,
                        r_other=R_OTHER, r_misfit=R_MISFIT, r_extra=R_EXTRA)}
    by_b, one_run = [], None
    for b in B_LEVELS:
        d, kept = scenario(rng, N, REPS, 0.75, b, 1.0, keep=(b == 0.3))
        s = summarize(d)
        s["b"] = b
        by_b.append(s)
        if kept is not None:
            one_run = kept
    tab = pd.DataFrame(by_b)
    cols = ["b", "share_bracket", "piece_rate", "order_rate", "excl_planned_rate", "cf_piece_rate",
            "single_only_rate", "bracket_only_rate", "rise", "planned_part", "other_part", "single_drop",
            "planned_part_over_rise", "planned_share_of_returns", "keep_fit_share", "cf_keep_fit_share",
            "returns_per_100_orders", "cf_returns_per_100_orders", "expected_piece_rate", "expected_cf_rate",
            "mean_fit_bracket", "mean_fit_single", "rise_p5", "rise_p95"]
    tab[cols].to_csv(RES / "by_bracket_share.csv", index=False)
    res["by_b"] = {f"{int(round(s['b'] * 100))}%": {c: s[c] for c in cols if c != "b"} for s in by_b if s["b"] in B_TABLE}

    # 傾きなし（2つ頼みを選ぶ客が合う確からしさと関係しない）の 30%
    d0, _ = scenario(rng, N, REPS, 0.75, 0.3, 0.0)
    res["b30_no_tilt"] = summarize(d0)

    # 1回分の記録（b=30%）
    f, p, o = one_run
    res["base"]["fit_sd_one_run"] = r(f.std())
    res["base"]["fit_mean_one_run"] = r(f.mean())
    pd.DataFrame({"order_id": np.arange(1, N + 1), "fit_prob": np.round(f, 4), "bracket_prob": np.round(p, 4),
                  "two_sizes": o["br"].astype(int), "pieces": o["pieces"], "returned_pieces": o["ret"],
                  "planned_returns": o["planned"], "kept_fitting": o["keep_fit"].astype(int)}).to_csv(
        DATA / "orders_b30_one_run.csv", index=False)

    # 確かめ1：27通り
    grid = []
    for F in [0.6, 0.75, 0.9]:
        for b in [0.1, 0.25, 0.4]:
            for k in [0.0, 1.0, 2.0]:
                d, _ = scenario(rng, GN, GREPS, F, b, k)
                s = summarize(d)
                grid.append(dict(mean_fit=F, b=b, tilt=k, piece_rate=s["piece_rate"], cf_piece_rate=s["cf_piece_rate"],
                                 rise=s["rise"], planned_part=s["planned_part"], other_part=s["other_part"],
                                 planned_part_over_rise=s["planned_part_over_rise"], single_drop=s["single_drop"],
                                 keep_fit_share=s["keep_fit_share"], cf_keep_fit_share=s["cf_keep_fit_share"],
                                 expected_piece_rate=s["expected_piece_rate"]))
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = dict(rise_min=r(g.rise.min()), rise_max=r(g.rise.max()),
                         planned_min=r(g.planned_part.min()), planned_max=r(g.planned_part.max()),
                         other_min=r(g.other_part.min()), other_max=r(g.other_part.max()),
                         ratio_min=r(g.planned_part_over_rise.min()), ratio_max=r(g.planned_part_over_rise.max()),
                         n_ratio_over_1=int((g.planned_part_over_rise > 1).sum()),
                         single_drop_min=r(g.single_drop.min()), single_drop_max=r(g.single_drop.max()),
                         max_abs_sim_minus_expected=r((g.piece_rate - g.expected_piece_rate).abs().max(), 5))
    for F in [0.6, 0.75, 0.9]:
        h = g[g.mean_fit == F]
        res["grid27"][f"F{F}"] = dict(rise_min=r(h.rise.min()), rise_max=r(h.rise.max()),
                                      ratio_min=r(h.planned_part_over_rise.min()), ratio_max=r(h.planned_part_over_rise.max()))
    for k in [0.0, 1.0, 2.0]:
        h = g[g.tilt == k]
        res["grid27"][f"tilt{k}"] = dict(single_drop_min=r(h.single_drop.min()), single_drop_max=r(h.single_drop.max()))

    # 確かめ2：隣の大きさが合う確率
    adj = []
    for a in [0.4, 0.6, 0.8]:
        d, _ = scenario(rng, GN, GREPS, 0.75, 0.3, 1.0, a=a)
        s = summarize(d)
        adj.append(dict(adjacent_fit=a, piece_rate=s["piece_rate"], cf_piece_rate=s["cf_piece_rate"], rise=s["rise"],
                        planned_part=s["planned_part"], other_part=s["other_part"],
                        planned_part_over_rise=s["planned_part_over_rise"], keep_fit_share=s["keep_fit_share"],
                        cf_keep_fit_share=s["cf_keep_fit_share"]))
    pd.DataFrame(adj).to_csv(RES / "by_adjacent_fit.csv", index=False)
    res["by_adjacent_fit"] = {f"{x['adjacent_fit']}": {kk: v for kk, v in x.items() if kk != "adjacent_fit"} for x in adj}

    with open(RES / "a1440_main.json", "w", encoding="utf-8") as fp:
        json.dump(res, fp, ensure_ascii=False, indent=1)

    # 図1：割合ごとの率
    x = tab.b * 100
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.plot(x, tab.piece_rate * 100, "-o", color=ORANGE, label="品の数で数えた返品率")
    ax.plot(x, tab.order_rate * 100, "-s", color=BLUE, label="注文の数で数えた返品率")
    ax.plot(x, tab.excl_planned_rate * 100, "-^", color=GREEN, label="計画した返品を除いた率（品の数）")
    ax.plot(x, tab.cf_piece_rate * 100, "--", color=GRAY, label="同じ客が全員1つだけ頼んだとき（品の数）")
    ax.plot(x, tab.single_only_rate * 100, ":", color=INK, label="1つだけ頼んだ注文だけの率（品の数）")
    ax.set_xlabel("2つ頼みの注文の割合（%）")
    ax.set_ylabel("返品率（%）")
    ax.set_ylim(0, max(tab.piece_rate.max(), tab.order_rate.max()) * 100 * 1.15)
    ax.set_xticks(x)
    ax.set_title("2つ頼みが広がったときの返品率（50回の平均）")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a1440_rate_by_share.png", SRC)

    # 図2：30% での上がりの分け方
    s30 = tab[tab.b == 0.3].iloc[0]
    s30n = res["b30_no_tilt"]
    labels = ["上がり全体", "計画した返品の分", "それ以外の分"]
    v1 = [s30.rise * 100, s30.planned_part * 100, s30.other_part * 100]
    v2 = [s30n["rise"] * 100, s30n["planned_part"] * 100, s30n["other_part"] * 100]
    xx = np.arange(3)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    b1 = ax.bar(xx - 0.2, v1, 0.4, color=ORANGE, label="合わなそうな客ほど2つ頼む（傾き1）")
    b2 = ax.bar(xx + 0.2, v2, 0.4, color=LIGHT, label="誰でも同じように2つ頼む（傾き0）")
    for bars, vals in [(b1, v1), (b2, v2)]:
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + (0.3 if v >= 0 else -0.3), f"{v:.2f}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx, labels)
    ax.set_ylabel("全員1つだけのときとの差（ポイント）")
    lo = min(min(v1), min(v2), 0)
    ax.set_ylim(lo * 1.4 - 0.5, max(max(v1), max(v2)) * 1.45)
    ax.set_title("2つ頼み30%：品の数の返品率の上がりの内訳")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1440_parts.png", SRC)

    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    ymax = max(g.planned_part.max(), g.rise.max()) * 100 * 1.15
    ymin = min(g.other_part.min() * 100 * 1.15, 0)
    for ax, F in zip(axes, [0.6, 0.75, 0.9]):
        h = g[g.mean_fit == F].reset_index(drop=True)
        xx = np.arange(len(h))
        ax.bar(xx - 0.27, h.rise * 100, 0.27, color=ORANGE, label="上がり全体")
        ax.bar(xx, h.planned_part * 100, 0.27, color=BLUE, label="計画した返品の分")
        ax.bar(xx + 0.27, h.other_part * 100, 0.27, color=GRAY, label="それ以外の分")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(xx, [f"{int(bb * 100)}%\n{int(k)}" for bb, k in zip(h.b, h.tilt)], fontsize=8)
        ax.set_xlabel("上：2つ頼みの割合　下：傾き", fontsize=9)
        ax.set_title(f"いつもの大きさが合う平均 {F}", fontsize=11)
        ax.set_ylim(ymin, ymax)
    axes[0].set_ylabel("全員1つだけのときとの差（ポイント）")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("置き方を変えた27通り（各20回の平均）", fontsize=12, y=1.02)
    save(fig, "a1440_grid.png", SRC)
    print(json.dumps(res["by_b"], ensure_ascii=False, indent=0)[:4000])
    print(json.dumps(res["b30_no_tilt"], ensure_ascii=False))
    print(json.dumps(res["grid27"], ensure_ascii=False))
    print(json.dumps(res["by_adjacent_fit"], ensure_ascii=False))


if __name__ == "__main__":
    main()
