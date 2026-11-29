"""1448 不良に気づいても返品しない人がいると、返品の数から数えた不良の割合は本当の不良の何割になり、返品の手間の大きい品ほどどれだけ少なく出るのか？（架空のデータ）

作成者が置いた架空の通販の20商品の3か月分の販売。商品ごとに置いたもの：
  - 本当の不良の割合 d（1〜8%の一様の乱数）と3か月の売れた数（1,000〜5,000、対数で一様）
  - 返品の手間（小・中・大）：安い小物は「大」（返す手間に見合わない）、かさばる品も「大」、ふつうの服・小物は「小」「中」（作成者が商品ごとに決めた）
  - 不良の品を受け取った人が不良に気づく確率 ν（基本0.8、どの商品も同じ）
  - 気づいた人が返品する確率：手間 小0.85・中0.55・大0.25
返品から数えた不良の割合＝不良で返ってきた品÷売れた品。本当の不良の割合との比は ν×返品する確率（式どおり）。
返品の理由はすべて正しく付くと置いた（不良でない品の返品は数えない）。
比べ：倉庫で商品ごとに k 個（50・100・200個）を抜き出して確かめた不良の割合（見つける確率0.95）。
基本は同じ20商品で記録を200回作り直す。確かめ：ν（0.5・0.8・1.0）× 手間による返品のしやすさの差（弱 0.8/0.7/0.6・基本 0.85/0.55/0.25・強 0.9/0.4/0.1）
× 手間と不良の結びつき（手間の大きい品ほど不良が少ない・なし・多い）の27通り、それぞれ商品の置き方を50回作り直す。seed 1448
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1448
SRC = "出典：架空の通販の販売と返品（作成者が置いた商品ごとの不良の割合・気づく確率・手間ごとの返品する確率からの乱数、seed 1448）"
PRODUCTS = [("靴下", "大"), ("タオル", "中"), ("シャツ", "小"), ("ズボン", "小"), ("上着", "小"), ("帽子", "中"), ("手袋", "中"),
            ("かばん", "小"), ("財布", "小"), ("マグカップ", "中"), ("皿", "中"), ("ハンガー", "大"), ("文具セット", "大"),
            ("クッション", "大"), ("敷物", "大"), ("収納箱", "大"), ("小さな棚", "大"), ("傘", "中"), ("靴", "小"), ("時計", "小")]
NAMES = [p[0] for p in PRODUCTS]
HASSLE = np.array([p[1] for p in PRODUCTS])
P = len(PRODUCTS)
LEVELS = ["小", "中", "大"]
RET_BASE = {"小": 0.85, "中": 0.55, "大": 0.25}
RET_SETS = {"弱": {"小": 0.8, "中": 0.7, "大": 0.6}, "基本": RET_BASE, "強": {"小": 0.9, "中": 0.4, "大": 0.1}}
NOTICE = 0.8
INSPECT_FIND = 0.95
REPS, STORES = 200, 50


def r(v, d=4):
    return round(float(v), d) + 0.0


def rank_corr(a, b):
    ra = pd.Series(a).rank().to_numpy(); rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def top5(v):
    return set(np.argsort(-np.asarray(v), kind="stable")[:5])


def make_products(rng, link=0.0):
    """link：手間の大きさと不良の割合の結びつき（+ なら手間の大きい品ほど不良が多い）"""
    d = rng.uniform(0.01, 0.08, P)
    if link != 0:
        hv = np.array([LEVELS.index(h) for h in HASSLE]) + rng.uniform(-0.5, 0.5, P)
        order_h = np.argsort(hv * np.sign(link), kind="stable")
        d_new = np.empty(P); d_new[order_h] = np.sort(d); d = d_new
    n = np.exp(rng.uniform(np.log(1000), np.log(5000), P)).astype(int)
    return d, n


def observe(rng, d, n, notice, ret):
    rho = np.array([ret[h] for h in HASSLE])
    defect = rng.binomial(n, d)
    noticed = rng.binomial(defect, notice)
    returned = rng.binomial(noticed, rho)
    return defect, noticed, returned


def inspect(rng, d, k):
    found = rng.binomial(rng.binomial(k, d), INSPECT_FIND)
    return found / k


def main():
    rng = np.random.default_rng(SEED)
    d, n = make_products(rng)
    rho = np.array([RET_BASE[h] for h in HASSLE])
    obs_formula = d * NOTICE * rho

    OBS, TRUE_S, INS = [], [], {k: [] for k in [50, 100, 200]}
    first = None
    for i in range(REPS):
        defect, noticed, returned = observe(rng, d, n, NOTICE, RET_BASE)
        if i == 0:
            first = (defect, noticed, returned)
        OBS.append(returned / n); TRUE_S.append(defect / n)
        for k in INS:
            INS[k].append(inspect(rng, d, k))
    OBS, TRUE_S = np.array(OBS), np.array(TRUE_S)
    INS = {k: np.array(v) for k, v in INS.items()}

    tab = pd.DataFrame(dict(product=NAMES, hassle=HASSLE, sold=n, true_defect_pct=np.round(d * 100, 2),
                            return_prob_if_noticed=rho, from_returns_pct=np.round(obs_formula * 100, 2),
                            ratio=np.round(obs_formula / d, 4), sim_from_returns_pct=np.round(OBS.mean(0) * 100, 2)))
    tab["rank_true"] = (-tab.true_defect_pct).rank(method="min").astype(int)
    tab["rank_from_returns"] = (-tab.from_returns_pct).rank(method="min").astype(int)
    tab = tab.sort_values("rank_true").reset_index(drop=True)
    tab.to_csv(RES / "products.csv", index=False)

    # 手間ごとのまとめ（式どおり）
    hz = []
    for h in LEVELS:
        m = HASSLE == h
        hz.append(dict(hassle=h, products=int(m.sum()), true_defect_pct=r((d[m] * n[m]).sum() / n[m].sum() * 100, 2),
                       from_returns_pct=r((obs_formula[m] * n[m]).sum() / n[m].sum() * 100, 2), ratio=r(NOTICE * RET_BASE[h])))
    hz.append(dict(hassle="全体", products=P, true_defect_pct=r((d * n).sum() / n.sum() * 100, 2),
                   from_returns_pct=r((obs_formula * n).sum() / n.sum() * 100, 2), ratio=r((obs_formula * n).sum() / (d * n).sum())))
    hz = pd.DataFrame(hz); hz.to_csv(RES / "by_hassle.csv", index=False)

    # 順位の当たり（200回）
    t5 = top5(d)
    worst = int(np.argmax(d))
    def rank_stats(est):
        return dict(top5_overlap_mean=r(np.mean([len(top5(e) & t5) for e in est]), 3),
                    rank_corr_mean=r(np.mean([rank_corr(d, e) for e in est])),
                    share_true_worst_in_top5=r(np.mean([worst in top5(e) for e in est])))
    rank_tab = [dict(method="返品から数える", **rank_stats(OBS))]
    for k in INS:
        rank_tab.append(dict(method=f"倉庫で{k}個ずつ確かめる", **rank_stats(INS[k])))
    rank_tab = pd.DataFrame(rank_tab); rank_tab.to_csv(RES / "rank_methods.csv", index=False)

    # 確かめ 27通り
    grid = []
    for nu in [0.5, 0.8, 1.0]:
        for rk, ret in RET_SETS.items():
            for lk, link in [("手間の大きい品ほど不良が少ない", -1.0), ("結びつきなし", 0.0), ("手間の大きい品ほど不良が多い", 1.0)]:
                ov, rc, ratio_all, worst_in = [], [], [], []
                for _ in range(STORES):
                    dd, nn = make_products(rng, link)
                    _, _, ret_cnt = observe(rng, dd, nn, nu, ret)
                    est = ret_cnt / nn
                    ov.append(len(top5(est) & top5(dd))); rc.append(rank_corr(dd, est))
                    ratio_all.append(ret_cnt.sum() / (dd * nn).sum()); worst_in.append(int(np.argmax(dd)) in top5(est))
                grid.append(dict(notice=nu, return_gap=rk, hassle_defect_link=lk, overall_ratio=r(np.mean(ratio_all)),
                                 top5_overlap=r(np.mean(ov), 3), rank_corr=r(np.mean(rc)), share_true_worst_in_top5=r(np.mean(worst_in))))
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid27.csv", index=False)

    defect, noticed, returned = first
    pd.DataFrame(dict(product=NAMES, hassle=HASSLE, sold=n, defective=defect, noticed=noticed, returned_as_defect=returned)).to_csv(DATA / "products_one_run.csv", index=False)

    hzd = hz.set_index("hassle")
    main_json = dict(
        base=dict(notice=NOTICE, return_prob_if_noticed=RET_BASE,
                  overall_true_pct=float(hzd.loc["全体", "true_defect_pct"]), overall_from_returns_pct=float(hzd.loc["全体", "from_returns_pct"]),
                  overall_ratio=float(hzd.loc["全体", "ratio"]), ratio_by_hassle={h: float(hzd.loc[h, "ratio"]) for h in LEVELS},
                  first_run=dict(defective=int(defect.sum()), noticed=int(noticed.sum()), returned_as_defect=int(returned.sum()), sold=int(n.sum())),
                  formula_top5_overlap=len(top5(obs_formula) & t5), formula_rank_corr=r(rank_corr(d, obs_formula)),
                  true_worst=NAMES[worst], true_worst_rank_from_returns_formula=int(tab.loc[tab["product"] == NAMES[worst], "rank_from_returns"].iloc[0]),
                  max_abs_diff_sim_vs_formula_pt=r(np.abs(OBS.mean(0) - obs_formula).max() * 100, 3)),
        rank_methods=rank_tab.set_index("method").to_dict(orient="index"),
        grid27=dict(overall_ratio_range=[r(grid.overall_ratio.min()), r(grid.overall_ratio.max())],
                    top5_overlap_range=[r(grid.top5_overlap.min(), 3), r(grid.top5_overlap.max(), 3)],
                    rank_corr_range=[r(grid.rank_corr.min()), r(grid.rank_corr.max())],
                    share_true_worst_in_top5_range=[r(grid.share_true_worst_in_top5.min()), r(grid.share_true_worst_in_top5.max())]),
    )
    main_json["grid27_by_link"] = {lk: dict(top5_overlap_range=[r(g.top5_overlap.min(), 3), r(g.top5_overlap.max(), 3)],
                                            rank_corr_range=[r(g.rank_corr.min()), r(g.rank_corr.max())],
                                            overall_ratio_range=[r(g.overall_ratio.min()), r(g.overall_ratio.max())])
                                   for lk, g in grid.groupby("hassle_defect_link", sort=False)}
    (RES / "a1448_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1))

    # 図1：商品ごとの本当と返品から数えた不良の割合
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    yy = np.arange(P)
    col = {"小": BLUE, "中": GREEN, "大": ORANGE}
    ax.barh(yy, tab.true_defect_pct, 0.75, color=LIGHT, label="本当の不良の割合")
    for h in LEVELS:
        m = (tab.hassle == h).to_numpy()
        ax.barh(yy[m], tab.from_returns_pct[m], 0.4, color=col[h], label=f"返品から数えた（手間{h}）")
    for y0, a, b in zip(yy, tab.true_defect_pct, tab.from_returns_pct):
        ax.text(a + 0.1, y0, f"{a:.2f}→{b:.2f}", va="center", fontsize=6.8)
    ax.set_yticks(yy); ax.set_yticklabels([f"{p}（{h}）" for p, h in zip(tab["product"], tab.hassle)], fontsize=7.5); ax.invert_yaxis()
    ax.set_xlim(0, 10); ax.set_xlabel("不良の割合（%、式どおり）")
    ax.set_title("本当の不良の割合の順に並べた20商品（括弧は返品の手間）", fontsize=11)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    save(fig, "a1448_products.png", SRC)

    # 図2：順位の当たり
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    yy = np.arange(len(rank_tab))
    b = ax.barh(yy, rank_tab.top5_overlap_mean, 0.6, color=[ORANGE, LIGHT, BLUE, INK])
    for y0, v, c in zip(yy, rank_tab.top5_overlap_mean, rank_tab.rank_corr_mean):
        ax.text(v + 0.05, y0, f"{v}品（順位の相関 {c}）", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels(rank_tab.method, fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 5.5)
    ax.set_xlabel("本当の不良の上位5品と重なった数（200回の平均）")
    ax.set_title("不良の多い上位5品の当たり（基本の置き方）", fontsize=11)
    save(fig, "a1448_rank.png", SRC)

    # 図3：27通りの全体の比
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    lab = [f"気づく{a}・差{b}・{c}" for a, b, c in zip(grid.notice, grid.return_gap, grid.hassle_defect_link)]
    yy = np.arange(len(grid))
    ax.barh(yy, grid.overall_ratio, 0.6, color=BLUE)
    for y0, v, o in zip(yy, grid.overall_ratio, grid.top5_overlap):
        ax.text(v + 0.008, y0, f"{v}倍（上位5品の重なり {o}品）", va="center", fontsize=6.5)
    ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=6.3); ax.invert_yaxis(); ax.set_xlim(0, 1.15)
    ax.set_xlabel("返品から数えた不良÷本当の不良（全商品まとめて、倍、各50回の平均）")
    ax.set_title("27通り（気づく：気づく確率、差：手間による返品のしやすさの差）", fontsize=10)
    save(fig, "a1448_grid.png", SRC, y=-0.01)
    print("done")


if __name__ == "__main__":
    main()
