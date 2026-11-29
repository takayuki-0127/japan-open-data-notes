"""1429 夏に両方よく売れる2つの商品は、同じ月の中では結びつきがなくても、1年分のかごをまとめて数えると、どれだけ一緒に買われて見えるのか？（架空のデータ）

作成者が置いた架空のスーパーの1年分のかご（レシート）。1か月10,000件×12か月＝120,000件。商品は60品。
・商品 k は、かごごとに 0.3÷k^0.6 の確からしさで、ほかの品と関係なく入る（k は作成者が決めた売れやすさの順）。
  夏の品・冬の品は、この値の代わりに 0.08 を季節の掛け算の元にする
・夏の品6品（アイス・麦茶 など）は月 t の確からしさに R^(0.5×cos(2π(t−8)/12)) を掛ける（8月が山、2月が谷。山÷谷＝R）。
  冬の品6品（鍋の素・白菜 など）は 1月が山で同じ形。基本は R＝4
・本当に結びついた組は6組（A→B）。A があって B がないかごに、35%で B を足す
・夏の品どうし・冬の品どうしの組には結びつきを置いていない（同じ月の中では関係がない）
数え方（「持ち上げの度合い」＝ 両方があるかご×全部のかご ÷（Aがあるかご×Bがあるかご））：
  ①1年分をまとめて数える ②3か月ずつに分けて見込みを足し上げる ③1か月ずつに分けて見込みを足し上げる
  ②③は「両方があるかご ÷ Σ（その区切りのAのかご×Bのかご÷その区切りのかご）」。1なら結びつきなし並み
1年まとめの式：月のかごの数が同じなら、結びつきのない2品の持ち上げの度合いは
  （月ごとの pA×pB の平均）÷（pA の平均×pB の平均）になる（式どおり）
確かめ：R（1.5・2・4・8）の4通り×各10回作り直す。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1429
SRC = "架空のスーパーの1年分のかご（作成者が置いた売れやすさ・季節・結びつきからの乱数、seed 1429）"
ITEMS = ["牛乳", "卵", "食パン", "豆腐", "納豆", "バナナ", "玉ねぎ", "にんじん", "キャベツ", "ヨーグルト",
         "鶏肉", "豚肉", "じゃがいも", "ねぎ", "アイス", "トマト", "白菜", "ひき肉", "麦茶", "きゅうり",
         "みかん", "ハム", "チーズ", "そうめん", "ほうれん草", "もやし", "鍋の素", "しょうゆ", "すいか", "みそ",
         "ポテトチップス", "炭酸水", "りんご", "鮭", "おでんの具", "うどん", "ソーセージ", "冷やし中華の麺", "バター", "肉まん",
         "ジャム", "カレールー", "春菊", "焼きそば麺", "マヨネーズ", "めんつゆ", "ケチャップ", "米", "パスタ", "パスタソース",
         "しめじ", "大根", "ちくわ", "こんにゃく", "ごま油", "小麦粉", "砂糖", "わかめ", "かまぼこ", "ラップ"]
V = len(ITEMS)
IDX = {n: i for i, n in enumerate(ITEMS)}
SUMMER = ["アイス", "麦茶", "そうめん", "すいか", "炭酸水", "冷やし中華の麺"]
WINTER = ["白菜", "みかん", "鍋の素", "おでんの具", "肉まん", "春菊"]
TRUE_PAIRS = [("食パン", "バター"), ("豆腐", "ねぎ"), ("カレールー", "じゃがいも"), ("パスタ", "パスタソース"),
              ("そうめん", "めんつゆ"), ("鍋の素", "白菜")]
TP = [(IDX[a], IDX[b]) for a, b in TRUE_PAIRS]
IN_TP = set(i for p in TP for i in p)
SEASON = np.zeros(V, int)  # 0 なし、1 夏、2 冬
SEASON[[IDX[n] for n in SUMMER]] = 1
SEASON[[IDX[n] for n in WINTER]] = 2
PER_MONTH, MONTHS = 10000, 12
R_BASE, R_GRID, REPS = 4.0, [1.5, 2.0, 4.0, 8.0], 10
P_ADD = 0.35
MINC = 30
TOPK = 20
BASEP = 0.3 / np.arange(1, V + 1) ** 0.6
SEASON_BASE = 0.08
MONTH = np.arange(1, 13)


def r(x, d=3):
    return round(float(x), d) + 0.0


def season_mult(R):
    """月ごと×品ごとの掛け算（12×V）"""
    m = np.ones((MONTHS, V))
    s = R ** (0.5 * np.cos(2 * np.pi * (MONTH - 8) / 12))
    w = R ** (0.5 * np.cos(2 * np.pi * (MONTH - 1) / 12))
    m[:, SEASON == 1] = s[:, None]
    m[:, SEASON == 2] = w[:, None]
    return m


def base_p():
    p = BASEP.copy()
    p[SEASON > 0] = SEASON_BASE
    return p


def baskets(rng, R=R_BASE):
    P = base_p()[None, :] * season_mult(R)  # 12×V
    month = np.repeat(MONTH, PER_MONTH)
    X = rng.random((len(month), V)) < P[month - 1]
    for a, b in TP:
        add = X[:, a] & ~X[:, b] & (rng.random(len(month)) < P_ADD)
        X[add, b] = True
    return X, month, P


def boosts(X, month):
    """1年まとめ・3か月ずつ・1か月ずつの持ち上げの度合い（V×V）と、両方があるかご"""
    Y = X.astype(np.float64)
    n = len(Y)
    co = Y.T @ Y
    c = Y.sum(0)
    out = {"co": co, "year": co * n / np.outer(c, c)}
    for key, groups in [("quarter", [(12, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]), ("month", [(m,) for m in MONTH])]:
        exp = np.zeros((V, V))
        for g in groups:
            k = np.isin(month, g)
            cg = Y[k].sum(0)
            exp += np.outer(cg, cg) / k.sum()
        out[key] = co / exp
    return out


def group_of(a, b):
    sa, sb = SEASON[a], SEASON[b]
    if sa == 1 and sb == 1:
        return "夏の品どうし"
    if sa == 2 and sb == 2:
        return "冬の品どうし"
    if {sa, sb} == {1, 2}:
        return "夏の品と冬の品"
    if sa or sb:
        return "季節の品とふつうの品"
    return "ふつうの品どうし"


def pair_table(L):
    iu = np.triu_indices(V, 1)
    tp = set(tuple(sorted(p)) for p in TP)
    df = pd.DataFrame({"a": iu[0], "b": iu[1], "both": L["co"][iu], "boost_year": L["year"][iu],
                       "boost_quarter": L["quarter"][iu], "boost_month": L["month"][iu]})
    df["true_pair"] = [(a, b) in tp for a, b in zip(df.a, df.b)]
    df["group"] = [group_of(a, b) for a, b in zip(df.a, df.b)]
    df["touches_true_pair_item"] = [(a in IN_TP) or (b in IN_TP) for a, b in zip(df.a, df.b)]
    return df


def formula(P, a, b):
    return float((P[:, a] * P[:, b]).mean() / (P[:, a].mean() * P[:, b].mean()))


def top(df, col):
    d = df[df.both >= MINC].sort_values([col, "a", "b"], ascending=[False, True, True]).head(TOPK)
    return dict(true=int(d.true_pair.sum()),
                same_season_unrelated=int((~d.true_pair & d.group.isin(["夏の品どうし", "冬の品どうし"])).sum()),
                other_unrelated=int((~d.true_pair & ~d.group.isin(["夏の品どうし", "冬の品どうし"])).sum()))


def main():
    rng = np.random.default_rng(SEED)
    X, month, P = baskets(rng)
    L = boosts(X, month)
    df = pair_table(L)
    clean = df[~df.true_pair & ~df.touches_true_pair_item]
    groups = []
    for g in ["夏の品どうし", "冬の品どうし", "夏の品と冬の品", "季節の品とふつうの品", "ふつうの品どうし"]:
        d = clean[clean.group == g]
        f = np.mean([formula(P, a, b) for a, b in zip(d.a, d.b)])
        groups.append(dict(group=g, n_pairs=len(d), boost_year_mean=r(d.boost_year.mean()), boost_year_formula=r(f),
                           boost_year_min=r(d.boost_year.min()), boost_year_max=r(d.boost_year.max()),
                           boost_quarter_mean=r(d.boost_quarter.mean()), boost_month_mean=r(d.boost_month.mean()),
                           boost_month_min=r(d.boost_month.min()), boost_month_max=r(d.boost_month.max())))
    groups = pd.DataFrame(groups); groups.to_csv(RES / "pair_groups.csv", index=False)
    tpt = pd.DataFrame([dict(A=ITEMS[a], B=ITEMS[b], both=int(L["co"][a, b]), boost_year=r(L["year"][a, b]),
                             boost_quarter=r(L["quarter"][a, b]), boost_month=r(L["month"][a, b])) for a, b in TP])
    tpt.to_csv(RES / "true_pairs.csv", index=False)
    # 月ごとの持ち上げの度合い（アイス×麦茶、アイス×みかん）
    rows = []
    for m in MONTH:
        k = month == m
        Y = X[k]
        n = k.sum()
        for a, b in [("アイス", "麦茶"), ("アイス", "みかん"), ("鍋の素", "白菜")]:
            i, j = IDX[a], IDX[b]
            ca, cb, cab = Y[:, i].sum(), Y[:, j].sum(), (Y[:, i] & Y[:, j]).sum()
            rows.append(dict(month=int(m), pair=f"{a}×{b}", A_share=r(ca / n), B_share=r(cb / n), both=int(cab),
                             boost=r(cab * n / (ca * cb))))
    monthly = pd.DataFrame(rows); monthly.to_csv(RES / "monthly_boost.csv", index=False)
    ice = monthly[monthly.pair == "アイス×麦茶"]
    ty, tq, tm = top(df, "boost_year"), top(df, "boost_quarter"), top(df, "boost_month")
    # 1年まとめで1.2以上に見えた結びつきのない組
    over = df[(~df.true_pair) & (df.both >= MINC)]
    pd.DataFrame({"month": MONTH, **{n: np.round(P[:, IDX[n]], 3) for n in ["アイス", "麦茶", "みかん", "牛乳"]}}).to_csv(DATA / "month_item_prob.csv", index=False)
    pd.DataFrame({"basket_id": np.arange(1, 241) * 500 - 499, "month": month[::500][:240],
                  "items": ["・".join(ITEMS[j] for j in np.where(X[i])[0]) for i in range(0, len(X), 500)][:240]}).to_csv(DATA / "baskets_sample240.csv", index=False)
    df.assign(A=[ITEMS[a] for a in df.a], B=[ITEMS[b] for b in df.b]).drop(columns=["a", "b"]).round(3).to_csv(DATA / "pairs.csv", index=False)

    grid = []
    for R in R_GRID:
        acc = []
        for rep in range(REPS):
            Xg, mg, Pg = baskets(rng, R)
            dg = pair_table(boosts(Xg, mg))
            cg = dg[~dg.true_pair & ~dg.touches_true_pair_item]
            ss, sw = cg[cg.group == "夏の品どうし"], cg[cg.group == "夏の品と冬の品"]
            nb = dg[dg.true_pair & (dg.a == min(IDX["鍋の素"], IDX["白菜"])) & (dg.b == max(IDX["鍋の素"], IDX["白菜"]))]
            t = top(dg, "boost_year"); tmm = top(dg, "boost_month")
            acc.append(dict(summer_pair_year=ss.boost_year.mean(), summer_pair_quarter=ss.boost_quarter.mean(), summer_pair_month=ss.boost_month.mean(),
                            summer_winter_year=sw.boost_year.mean(), summer_winter_month=sw.boost_month.mean(),
                            nabe_year=float(nb.boost_year.iloc[0]), nabe_month=float(nb.boost_month.iloc[0]),
                            top20_year_same_season=t["same_season_unrelated"], top20_year_true=t["true"],
                            top20_month_same_season=tmm["same_season_unrelated"], top20_month_true=tmm["true"]))
        a = pd.DataFrame(acc).mean()
        Pf = base_p()[None, :] * season_mult(R)
        grid.append(dict(R=R, summer_pair_year_formula=r(formula(Pf, IDX["アイス"], IDX["麦茶"])),
                         summer_winter_formula=r(formula(Pf, IDX["アイス"], IDX["みかん"])), **{k: r(v) for k, v in a.items()}))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    out = dict(baskets=int(len(X)), per_month=PER_MONTH, R=R_BASE, mean_items=r(X.sum(1).mean()),
               ice_share_aug=r(ice[ice.month == 8].A_share.iloc[0]), ice_share_feb=r(ice[ice.month == 2].A_share.iloc[0]),
               ice_mugicha_year=r(L["year"][IDX["アイス"], IDX["麦茶"]]),
               ice_mugicha_month_adjusted=r(L["month"][IDX["アイス"], IDX["麦茶"]]),
               ice_mugicha_formula=r(formula(P, IDX["アイス"], IDX["麦茶"])),
               ice_mugicha_monthly_boost_range=[r(ice.boost.min()), r(ice.boost.max())],
               ice_mikan_year=r(L["year"][IDX["アイス"], IDX["みかん"]]), ice_mikan_formula=r(formula(P, IDX["アイス"], IDX["みかん"])),
               top20_year=ty, top20_quarter=tq, top20_month=tm, minc=MINC,
               unrelated_year_ge_1_2=int((over.boost_year >= 1.2).sum()), unrelated_month_ge_1_2=int((over.boost_month >= 1.2).sum()),
               unrelated_eligible=len(over))
    with open(RES / "a1429_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：アイス×麦茶の月ごとの持ち上げの度合いと、1年まとめ
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    a0 = ax[0]
    a0.plot(ice.month, ice.A_share * 100, color=ORANGE, marker="o", label="アイスがあるかごの割合")
    a0.plot(ice.month, ice.B_share * 100, color=BLUE, marker="s", label="麦茶があるかごの割合")
    a0.set_xticks(MONTH); a0.set_xticklabels([f"{m}月" for m in MONTH], fontsize=8)
    a0.set_ylim(0, max(ice.A_share.max(), ice.B_share.max()) * 100 * 1.25); a0.set_ylabel("%")
    a0.set_title("どちらも夏によく売れる（置いたとおり）", fontsize=11)
    a0.legend(fontsize=8, frameon=False, loc="upper left")
    a1 = ax[1]
    vals = [ice.boost.min(), ice.boost.max(), L["month"][IDX["アイス"], IDX["麦茶"]], L["year"][IDX["アイス"], IDX["麦茶"]]]
    labs = ["月ごとで\nいちばん\n小さい月", "月ごとで\nいちばん\n大きい月", "1か月ずつ\nそろえた", "1年分を\nまとめた"]
    cols = [GRAY, GRAY, BLUE, ORANGE]
    a1.bar(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        a1.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=8.5)
    a1.axhline(1, color=INK, lw=0.8, ls=":")
    a1.set_xticks(range(4)); a1.set_xticklabels(labs, fontsize=8)
    a1.set_ylim(0, max(vals) * 1.2); a1.set_ylabel("持ち上げの度合い")
    a1.set_title("アイス×麦茶（結びつきは置いていない）", fontsize=11)
    save(fig, "a1429_ice_mugicha.png", SRC)

    # 図2：組の集まりごとの1年まとめと1か月ずつ
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(groups))
    ax.bar(x - 0.27, groups.boost_year_mean, 0.26, color=ORANGE, label="1年分をまとめた")
    ax.bar(x, groups.boost_quarter_mean, 0.26, color=LIGHT, label="3か月ずつそろえた")
    ax.bar(x + 0.27, groups.boost_month_mean, 0.26, color=BLUE, label="1か月ずつそろえた")
    for xx, a, b, c in zip(x, groups.boost_year_mean, groups.boost_quarter_mean, groups.boost_month_mean):
        for dx, v in [(-0.27, a), (0, b), (0.27, c)]:
            ax.text(xx + dx, v + 0.02, f"{v:.3f}", ha="center", fontsize=7)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([f"{g}\n（{n}組）" for g, n in zip(groups.group, groups.n_pairs)], fontsize=8.5)
    ax.set_ylim(0, groups.boost_year_mean.max() * 1.2); ax.set_ylabel("持ち上げの度合い（組の平均）")
    ax.set_title("結びつきを置いていない組：季節の品どうしは1年まとめで1から離れた（山÷谷＝4）")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1429_groups.png", SRC)

    # 図3：R を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(grid))
    ax.bar(x - 0.2, grid.summer_pair_year, 0.38, color=ORANGE, label="1年分をまとめた（夏の品どうし）")
    ax.bar(x + 0.2, grid.summer_pair_month, 0.38, color=BLUE, label="1か月ずつそろえた（夏の品どうし）")
    ax.scatter(x - 0.2, grid.summer_pair_year_formula, color=INK, marker="_", s=300, zorder=3, label="1年まとめの式の値")
    for xx, a, b in zip(x, grid.summer_pair_year, grid.summer_pair_month):
        ax.text(xx - 0.2, a + 0.04, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(xx + 0.2, b + 0.04, f"{b:.3f}", ha="center", fontsize=8)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels([f"山÷谷＝{g:g}" for g in grid.R])
    ax.set_ylim(0, grid.summer_pair_year.max() * 1.25); ax.set_ylabel("持ち上げの度合い（組の平均・10回の平均）")
    ax.set_title("季節の山が高いほど、1年まとめの見かけの結びつきは大きい")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1429_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(groups.to_string()); print(tpt.to_string()); print(ice.to_string()); print(grid.to_string())


if __name__ == "__main__":
    main()
