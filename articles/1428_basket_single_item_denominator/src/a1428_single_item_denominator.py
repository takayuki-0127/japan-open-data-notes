"""1428 1品だけのかごを分母に入れるか除くかで、「Aを買ったかごのうちBも」の割合と持ち上げの度合いはどれだけ動くのか？（架空のデータ）

作成者が置いた架空のスーパーの1か月のかご（レシート）20,000件。商品は60品。
・商品 k の売れやすさは 1÷k^0.8 に比べた重み（k は作成者が決めた売れやすさの順）
・かごの35%は「1品だけを買いに来た客」で、その1品は売れやすさ×「ひとつだけ買われやすさ」の重みで選ぶ。
  ひとつだけ買われやすい品（弁当・おにぎり・お茶 など8品）は重みを6倍、ほかの品は1倍
・残りのかごの品数は 2＋（平均4.5のまれに起きることの回数の散らばり方の乱数）、30品で切る。品は売れやすさの重みで重ならずに選ぶ
・本当に結びついた組は8組（A→B）。A があって B がないかごに、35%で B を足す（1品のかごにも足すので、2品のかごになることがある）
数え方：①1品だけのかごも入れる ②1品だけのかごを除く。
  「Aを買ったかごのうちBも買った割合」＝ AとBの両方があるかご ÷ Aがあるかご
  「持ち上げの度合い」＝ 上の割合 ÷（Bがあるかご ÷ 全部のかご）
②÷① は、割合で 1÷(1−sA)、持ち上げの度合いで (1−s)÷((1−sA)(1−sB)) になる（s は全部のかごのうち1品のかごの割合、
sA は Aがあるかごのうち1品のかごの割合）。両方のかごの数は変わらないので、この式は数えた値でそのまま成り立つ（式どおり）。
確かめ：1品のかごの割合（20%・35%・50%）×ひとつだけ買われやすい品の重み（1倍・6倍・15倍）の9通り、各20回作り直す。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1428
SRC = "架空のスーパーの買い物のかご（作成者が置いた売れやすさ・結びつきからの乱数、seed 1428）"
ITEMS = ["牛乳", "卵", "食パン", "お茶", "豆腐", "納豆", "バナナ", "おにぎり", "玉ねぎ", "にんじん",
         "キャベツ", "弁当", "ヨーグルト", "鶏肉", "豚肉", "じゃがいも", "コーヒー", "ねぎ", "トマト", "菓子パン",
         "ひき肉", "きゅうり", "炭酸飲料", "ハム", "チーズ", "サンドイッチ", "ほうれん草", "もやし", "しょうゆ", "みそ",
         "ポテトチップス", "アイス", "りんご", "鮭", "うどん", "ソーセージ", "バター", "ジャム", "カレールー", "焼きそば麺",
         "マヨネーズ", "ケチャップ", "米", "パスタ", "パスタソース", "しめじ", "大根", "白菜", "ちくわ", "こんにゃく",
         "ごま油", "小麦粉", "砂糖", "塩", "わかめ", "かまぼこ", "洗剤", "ティッシュ", "ラップ", "電池"]
V = len(ITEMS)
IDX = {n: i for i, n in enumerate(ITEMS)}
ALONE = ["弁当", "おにぎり", "お茶", "コーヒー", "菓子パン", "サンドイッチ", "炭酸飲料", "ヨーグルト"]
ALONE_IDX = np.array([IDX[n] for n in ALONE])
TRUE_PAIRS = [("食パン", "バター"), ("豆腐", "ねぎ"), ("カレールー", "じゃがいも"), ("焼きそば麺", "キャベツ"),
              ("パスタ", "パスタソース"), ("おにぎり", "お茶"), ("弁当", "炭酸飲料"), ("菓子パン", "牛乳")]
TP = [(IDX[a], IDX[b]) for a, b in TRUE_PAIRS]
N_BASKET = 20000
S0_BASE, ALONE_BASE = 0.35, 6.0
S0S, ALONES = [0.2, 0.35, 0.5], [1.0, 6.0, 15.0]
P_ADD = 0.35
MEAN_EXTRA, MAX_SIZE = 4.5, 30
MINC = 20  # 上位の比べで使う：両方があるかごが20件以上の組（1品のかごを除いても両方のかごは変わらないので、同じ組の集まりになる）
TOPK = 20
REPS = 20
W = 1 / np.arange(1, V + 1) ** 0.8


def r(x, d=3):
    return round(float(x), d) + 0.0


def baskets(rng, n=N_BASKET, s0=S0_BASE, alone=ALONE_BASE):
    """かごごとの品の有無（n×V の 0/1）"""
    single = rng.random(n) < s0
    X = np.zeros((n, V), dtype=bool)
    ns = int(single.sum())
    wa = W.copy(); wa[ALONE_IDX] *= alone; wa = wa / wa.sum()
    X[np.where(single)[0], rng.choice(V, ns, p=wa)] = True
    mi = np.where(~single)[0]
    size = np.minimum(2 + rng.poisson(MEAN_EXTRA, len(mi)), MAX_SIZE)
    keys = np.log(W)[None, :] + rng.gumbel(size=(len(mi), V))  # 重みに比べた確からしさで重ならずに選ぶ
    order = np.argsort(-keys, axis=1)
    pos = np.empty_like(order); np.put_along_axis(pos, order, np.arange(V)[None, :].repeat(len(mi), 0), axis=1)
    X[mi] = pos < size[:, None]
    for a, b in TP:
        add = X[:, a] & ~X[:, b] & (rng.random(n) < P_ADD)
        X[add, b] = True
    return X


def measures(X, keep):
    Y = X[keep].astype(np.float64)
    n = Y.shape[0]
    cnt = Y.sum(0)
    co = Y.T @ Y
    given = co / cnt[:, None]           # given[a,b]：Aがあるかごのうち Bもある割合
    boost = given / (cnt[None, :] / n)
    return n, cnt, co, given, boost


def analyse(X):
    size = X.sum(1)
    allk = np.ones(len(X), bool)
    exk = size >= 2
    nA, cA, coA, givenA, boostA = measures(X, allk)
    nE, cE, coE, givenE, boostE = measures(X, exk)
    s = 1 - nE / nA
    sA = 1 - cE / cA
    return dict(size=size, nA=nA, nE=nE, cA=cA, cE=cE, co=coA, givenA=givenA, givenE=givenE, boostA=boostA, boostE=boostE, s=s, sA=sA)


def pair_table(R):
    iu = np.triu_indices(V, 1)
    alone = np.zeros(V, bool); alone[ALONE_IDX] = True
    tp = set(tuple(sorted(p)) for p in TP)
    df = pd.DataFrame({"a": iu[0], "b": iu[1], "both": R["co"][iu], "boost_all": R["boostA"][iu], "boost_ex": R["boostE"][iu]})
    df["true_pair"] = [(a, b) in tp for a, b in zip(df.a, df.b)]
    df["n_alone_type"] = alone[df.a].astype(int) + alone[df.b].astype(int)
    df["formula"] = (1 - R["s"]) / ((1 - R["sA"][df.a]) * (1 - R["sA"][df.b]))
    return df


def topk_compare(df):
    d = df[df.both >= MINC]
    tA = set(d.sort_values(["boost_all", "a", "b"], ascending=[False, True, True]).head(TOPK).index)
    tE = set(d.sort_values(["boost_ex", "a", "b"], ascending=[False, True, True]).head(TOPK).index)
    return dict(n_eligible=len(d), overlap=len(tA & tE), true_in_all=int(df.loc[list(tA), "true_pair"].sum()),
                true_in_ex=int(df.loc[list(tE), "true_pair"].sum()),
                alone_any_in_all=int((df.loc[list(tA), "n_alone_type"] > 0).sum()),
                alone_any_in_ex=int((df.loc[list(tE), "n_alone_type"] > 0).sum()))


def group_summary(df):
    rows = []
    for k, lab in [(0, "どちらもひとつだけ買われやすい品でない"), (1, "片方がひとつだけ買われやすい品"), (2, "両方がひとつだけ買われやすい品")]:
        for t in [False, True]:
            d = df[(df.n_alone_type == k) & (df.true_pair == t)]
            if len(d) == 0:
                continue
            rows.append(dict(group=lab, true_pair=t, n_pairs=len(d), boost_all_median=r(d.boost_all.median()),
                             boost_ex_median=r(d.boost_ex.median()), ratio_median=r((d.boost_ex / d.boost_all).median()),
                             ratio_min=r((d.boost_ex / d.boost_all).min()), ratio_max=r((d.boost_ex / d.boost_all).max())))
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    X = baskets(rng)
    R = analyse(X)
    df = pair_table(R)
    # 式との照らし合わせ（数えた値でそのまま成り立つ）
    ratio = df.boost_ex / df.boost_all
    formula_maxdiff = float(np.nanmax(np.abs(ratio - df.formula)))
    given_formula_maxdiff = 0.0
    tp_rows = []
    for (a, b), (na, nb) in zip(TP, TRUE_PAIRS):
        cf = R["givenE"][a, b] / R["givenA"][a, b]
        given_formula_maxdiff = max(given_formula_maxdiff, abs(cf - 1 / (1 - R["sA"][a])))
        tp_rows.append(dict(A=na, B=nb, A_alone_type=na in ALONE, B_alone_type=nb in ALONE, both=int(R["co"][a, b]),
                            A_single_share=r(R["sA"][a]), B_single_share=r(R["sA"][b]),
                            given_all=r(R["givenA"][a, b]), given_ex=r(R["givenE"][a, b]), given_ratio=r(cf),
                            given_back_all=r(R["givenA"][b, a]), given_back_ex=r(R["givenE"][b, a]),
                            boost_all=r(R["boostA"][a, b]), boost_ex=r(R["boostE"][a, b]),
                            boost_ratio=r(R["boostE"][a, b] / R["boostA"][a, b]),
                            boost_ratio_formula=r((1 - R["s"]) / ((1 - R["sA"][a]) * (1 - R["sA"][b])))))
    tpt = pd.DataFrame(tp_rows); tpt.to_csv(RES / "true_pairs.csv", index=False)
    gs = group_summary(df); gs.to_csv(RES / "pair_groups.csv", index=False)
    items = pd.DataFrame({"item": ITEMS, "alone_type": [n in ALONE for n in ITEMS], "baskets_all": R["cA"].astype(int),
                          "baskets_ex": R["cE"].astype(int), "single_share": np.round(R["sA"], 3)})
    items.to_csv(DATA / "items.csv", index=False)
    tk = topk_compare(df)
    # 結びつきのない組で、1を下回る・上回るの入れかわり
    nt = df[~df.true_pair & (df.both >= MINC)]
    cross_up = int(((nt.boost_all < 1) & (nt.boost_ex >= 1)).sum()); cross_down = int(((nt.boost_all >= 1) & (nt.boost_ex < 1)).sum())
    # かご1件の見本（data）
    samp = pd.DataFrame({"basket_id": np.arange(1, 201), "n_items": R["size"][:200],
                         "items": ["・".join(ITEMS[j] for j in np.where(X[i])[0]) for i in range(200)]})
    samp.to_csv(DATA / "baskets_first200.csv", index=False)

    # 確かめ：9通り×20回
    grid = []
    for s0 in S0S:
        for al in ALONES:
            acc = []
            for rep in range(REPS):
                Rg = analyse(baskets(rng, s0=s0, alone=al)); dg = pair_table(Rg); tg = topk_compare(dg)
                t = dg[dg.true_pair]; tn = t[t.n_alone_type == 0]; ta = t[t.n_alone_type == 2]
                nt0 = dg[(~dg.true_pair) & (dg.n_alone_type == 0)]; nt2 = dg[(~dg.true_pair) & (dg.n_alone_type == 2)]
                acc.append(dict(single_share=1 - Rg["nE"] / Rg["nA"], given_ratio_true_normal=float(np.mean([Rg["givenE"][a, b] / Rg["givenA"][a, b] for a, b in TP[:5]])),
                                boost_ratio_true_normal=float((tn.boost_ex / tn.boost_all).mean()), boost_ratio_true_alone=float((ta.boost_ex / ta.boost_all).mean()),
                                boost_all_unrel_alone=float(nt2.boost_all.median()), boost_ex_unrel_alone=float(nt2.boost_ex.median()),
                                boost_all_unrel_normal=float(nt0.boost_all.median()), boost_ex_unrel_normal=float(nt0.boost_ex.median()),
                                overlap=tg["overlap"], true_in_all=tg["true_in_all"], true_in_ex=tg["true_in_ex"]))
            a = pd.DataFrame(acc).mean()
            grid.append(dict(single_basket_share_set=s0, alone_weight=al, **{k: r(v) for k, v in a.items()}))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    out = dict(baskets=int(R["nA"]), baskets_without_single=int(R["nE"]), single_baskets=int(R["nA"] - R["nE"]), single_share=r(R["s"]),
               mean_items_all=r(R["size"].mean()), mean_items_ex=r(R["size"][R["size"] >= 2].mean()),
               single_share_alone_items_median=r(np.median(R["sA"][ALONE_IDX])),
               single_share_other_items_median=r(np.median(np.delete(R["sA"], ALONE_IDX))),
               boost_ratio_formula_max_abs_diff=formula_maxdiff, given_ratio_formula_max_abs_diff=given_formula_maxdiff,
               top20=tk, minc=MINC, unrelated_cross_up=cross_up, unrelated_cross_down=cross_down,
               unrelated_eligible=len(nt),
               grid_overlap_range=[r(grid.overlap.min()), r(grid.overlap.max())],
               grid_boost_ratio_true_normal_range=[r(grid.boost_ratio_true_normal.min()), r(grid.boost_ratio_true_normal.max())],
               grid_boost_ratio_true_alone_range=[r(grid.boost_ratio_true_alone.min()), r(grid.boost_ratio_true_alone.max())],
               grid_given_ratio_true_normal_range=[r(grid.given_ratio_true_normal.min()), r(grid.given_ratio_true_normal.max())])
    with open(RES / "a1428_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：本当に結びついた8組の持ち上げの度合い（入れる・除く）
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y = np.arange(len(tpt))[::-1]
    ax.barh(y + 0.2, tpt.boost_all, 0.38, color=GRAY, label="1品だけのかごも入れる")
    ax.barh(y - 0.2, tpt.boost_ex, 0.38, color=BLUE, label="1品だけのかごを除く")
    for yy, a, e in zip(y, tpt.boost_all, tpt.boost_ex):
        ax.text(a + 0.05, yy + 0.2, f"{a:.3f}", va="center", fontsize=8, color=INK)
        ax.text(e + 0.05, yy - 0.2, f"{e:.3f}", va="center", fontsize=8, color=BLUE)
    lab = [f"{a}→{b}" + ("（両方ひとつだけ型）" if (a in ALONE and b in ALONE) else "（片方ひとつだけ型）" if (a in ALONE or b in ALONE) else "")
           for a, b in zip(tpt.A, tpt.B)]
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=9)
    ax.axvline(1, color=INK, lw=0.8, ls=":")
    ax.set_xlim(0, max(tpt.boost_all.max(), tpt.boost_ex.max()) * 1.15)
    ax.set_xlabel("持ち上げの度合い（1＝結びつきなし並み）")
    ax.set_title("本当に結びついた8組：1品だけのかごを除くと、どの組も小さく出た")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)
    save(fig, "a1428_true_pairs.png", SRC)

    # 図2：結びつきのない組の散らばり（入れる vs 除く）
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    for k, col, lab in [(0, GRAY, "どちらもふつうの品"), (1, GREEN, "片方がひとつだけ型"), (2, ORANGE, "両方がひとつだけ型")]:
        d = df[(~df.true_pair) & (df.n_alone_type == k) & (df.both >= MINC)]
        ax.scatter(d.boost_all, d.boost_ex, s=9, color=col, alpha=0.6, label=f"{lab}（結びつきなし）")
    d = df[df.true_pair]
    ax.scatter(d.boost_all, d.boost_ex, s=40, color=BLUE, marker="D", label="本当に結びついた組")
    lim = [0, max(df[df.both >= MINC].boost_all.max(), df[df.both >= MINC].boost_ex.max()) * 1.05]
    ax.plot(lim, lim, color=INK, lw=0.8, ls=":")
    ax.axhline(1, color=GRAY, lw=0.6); ax.axvline(1, color=GRAY, lw=0.6)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("1品だけのかごも入れたときの持ち上げの度合い"); ax.set_ylabel("1品だけのかごを除いたときの持ち上げの度合い")
    ax.set_title(f"両方があるかごが{MINC}件以上の組：ほとんどが点線より下（除くと小さく出る）", fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    save(fig, "a1428_scatter.png", SRC)

    # 図3：9通り
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    lab = [f"1品のかご\n{int(s*100)}%\n重み{int(a)}倍" for s, a in zip(grid.single_basket_share_set, grid.alone_weight)]
    x = np.arange(len(grid))
    ax.bar(x - 0.2, grid.boost_ratio_true_normal, 0.38, color=GRAY, label="ふつうの品どうしの本当の組（5組）")
    ax.bar(x + 0.2, grid.boost_ratio_true_alone, 0.38, color=ORANGE, label="両方ひとつだけ型の本当の組（2組）")
    for xx, a, b in zip(x, grid.boost_ratio_true_normal, grid.boost_ratio_true_alone):
        ax.text(xx - 0.2, a + 0.03, f"{a:.3f}", ha="center", fontsize=6.5)
        ax.text(xx + 0.2, b + 0.03, f"{b:.3f}", ha="center", fontsize=6.5)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylim(0, grid.boost_ratio_true_alone.max() * 1.18)
    ax.set_ylabel("除いた÷入れた（持ち上げの度合い）")
    ax.set_title("置き方9通り（各20回の平均）：1より下は、除くと小さく出たことを表す")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1428_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(tpt.to_string()); print(gs.to_string()); print(grid.to_string())


if __name__ == "__main__":
    main()
