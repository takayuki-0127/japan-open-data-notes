"""1501 力の近い人どうしを組むと、強い人も弱い人も勝率が5割に寄るのはなぜで、勝率から力の差はどれだけ読めなくなるのか？（架空のデータ）

作成者が置いた、名前を付けない架空の1対1の対戦ゲームの、オンラインで相手を探す場。
・遊ぶ人2,000人。本当の力は平均1500・標準偏差200の正規分布（基本）
・力の点数（組むときに使う値）＝本当の力＋見込みの誤差（平均0・標準偏差50の正規分布、基本）。点数は試合で動かさない
・1人200試合。相手は、自分の力の点数から ±幅 の中に点数がある人（自分を除く）からでたらめに選ぶ。
  幅は ±25・±50・±100・±150・±200・±300・±400点と「幅なし（全員からでたらめ）」
  （相手の側の勝ち負けは、その相手の記録には数えない。1人ずつ自分の200試合だけを数える）
・勝つ確率は、本当の力の差 d から 1÷(1＋10^(−d/400))（差400点で10対1）。作成者が置いた式
・勝率の散らばり（分散）を、勝つ見込みの差から来る分（その人の200試合の勝つ確率の平均の散らばり）と、運の分（1試合ごとの当たり外れ）に分ける。
  勝率の散らばりのうち本当の力で説明できる分は、勝率と本当の力の相関の2乗
・基本は点数の誤差50。誤差0（点数が本当の力どおり）でも幅ごとに10回ずつ数える
・幅ごとに20回作り直して平均。確かめ：本当の力の標準偏差（100・200・300）×点数の誤差（0・50・100）×試合数（100・200・400）
  の27通りを、幅 ±50・±100・幅なしで各5回
seed 1501
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1501
SRC = "架空の対戦ゲームの相手探しの場（作成者が置いた力と点数の誤差からの乱数、seed 1501）"
NP = 2000
WIDTHS = [25, 50, 100, 150, 200, 300, 400, None]
BASE = {"sd": 200, "err": 50, "games": 200}


def r(x, d=2):
    return round(float(x), d) + 0.0


def wlab(w):
    return "幅なし" if w is None else f"±{w}"


def pwin(d):
    return 1 / (1 + 10 ** (-d / 400))


def one(rng, w, sd, err, games, keep=False):
    true = rng.normal(1500, sd, NP)
    rating = true + rng.normal(0, err, NP)
    order = np.argsort(rating)
    rs = rating[order]
    if w is None:
        lo = np.zeros(NP, int); hi = np.full(NP, NP)
    else:
        lo = np.searchsorted(rs, rating - w, "left"); hi = np.searchsorted(rs, rating + w, "right")
    pos = np.searchsorted(rs, rating)                      # 自分の場所（同じ値はない）
    cnt = hi - lo - 1                                      # 自分を除いた候補の数
    u = rng.random((NP, games))
    k = lo[:, None] + np.floor(u * np.maximum(cnt, 1)[:, None]).astype(int)
    k = k + (k >= pos[:, None])                            # 自分を飛ばす
    k = np.minimum(k, NP - 1)
    opp = order[k]
    p = pwin(true[:, None] - true[opp])
    p = np.where(cnt[:, None] > 0, p, 0.5)                 # 相手がいない人（ほぼいない）
    win = rng.random((NP, games)) < p
    wr = win.mean(axis=1)
    pbar = p.mean(axis=1)
    var_obs = wr.var()
    var_skill = pbar.var()
    luck_var = (p * (1 - p)).mean(axis=1).mean() / games
    top = true >= np.quantile(true, 0.9)
    wtop = wr >= np.quantile(wr, 0.9)
    hi10 = wr >= np.quantile(wr, 0.9); lo10 = wr <= np.quantile(wr, 0.1)
    out = {
        "share_45_55_pct": (np.abs(wr - 0.5) <= 0.05).mean() * 100,
        "winrate_sd_pt": wr.std() * 100,
        "expected_sd_pt": pbar.std() * 100,
        "luck_sd_pt": np.sqrt(luck_var) * 100,
        "expected_share_of_var_pct": var_skill / var_obs * 100,
        "corr_winrate_true": np.corrcoef(wr, true)[0, 1],
        "true_explained_pct": np.corrcoef(wr, true)[0, 1] ** 2 * 100,
        "corr_winrate_rating_error": np.corrcoef(wr, true - rating)[0, 1],
        "top10_hit_by_winrate_pct": (top & wtop).sum() / top.sum() * 100,
        "true_gap_top_bottom10_by_winrate": true[hi10].mean() - true[lo10].mean(),
        "top10_true_mean_winrate_pct": wr[top].mean() * 100,
        "mean_abs_true_gap_opp": np.abs(true[:, None] - true[opp]).mean(),
        "mean_candidates": cnt.mean(),
    }
    if keep:
        return out, pd.DataFrame({"player_id": np.arange(NP), "true": true.round(1), "rating": rating.round(1),
                                  "winrate": wr.round(4), "expected_winrate": pbar.round(4)})
    return out


def main():
    rng = np.random.default_rng(SEED)
    rows, keep = [], {}
    for w in WIDTHS:
        res = []
        for rep in range(20):
            if rep == 0 and w in (50, None):
                o, df = one(rng, w, **BASE, keep=True); keep[wlab(w)] = df
            else:
                o = one(rng, w, **BASE)
            res.append(o)
        m = pd.DataFrame(res).mean()
        rows.append({"width": wlab(w), **{k: r(v, 3 if k.startswith("corr") else 2) for k, v in m.items()}})
    bw = pd.DataFrame(rows)
    bw.to_csv(RES / "by_width.csv", index=False)
    rows0 = []
    for w in WIDTHS:
        m = pd.DataFrame([one(rng, w, BASE["sd"], 0, BASE["games"]) for _ in range(10)]).mean()
        rows0.append({"width": wlab(w), **{k: r(v, 3 if k.startswith("corr") else 2) for k, v in m.items()}})
    bw0 = pd.DataFrame(rows0).drop(columns="corr_winrate_rating_error")     # 誤差0では数えられない
    bw0.to_csv(RES / "by_width_err0.csv", index=False)

    # 式：同じ力の相手とだけ試合をすると、勝率の散らばりは運だけ
    g = BASE["games"]
    from math import comb
    k = np.arange(g + 1)
    pmf = np.array([comb(g, int(i)) for i in k], dtype=float) * 0.5 ** g
    formula = {"pwin_diff400_pct": r(pwin(400) * 100), "luck_only_sd_pt_200games": r(np.sqrt(0.25 / g) * 100), "luck_only_share_45_55_pct": r(pmf[(k >= 90) & (k <= 110)].sum() * 100)}

    # 確かめ 27通り×3つの幅
    grows = []
    rng2 = np.random.default_rng(SEED + 1)
    for sd in (100, 200, 300):
        for err in (0, 50, 100):
            for games in (100, 200, 400):
                for w in (50, 100, None):
                    m = pd.DataFrame([one(rng2, w, sd, err, games) for _ in range(5)]).mean()
                    if err == 0:
                        m["corr_winrate_rating_error"] = np.nan
                    grows.append({"true_sd": sd, "rating_err_sd": err, "games": games, "width": wlab(w),
                                  "share_45_55_pct": r(m.share_45_55_pct), "true_explained_pct": r(m.true_explained_pct),
                                  "corr_winrate_true": r(m.corr_winrate_true, 3), "corr_winrate_rating_error": r(m.corr_winrate_rating_error, 3),
                                  "top10_hit_by_winrate_pct": r(m.top10_hit_by_winrate_pct),
                                  "true_gap_top_bottom10_by_winrate": r(m.true_gap_top_bottom10_by_winrate)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    def rng_of(col, w):
        s = grid[grid.width == w][col]
        return [r(s.min()), r(s.max())]
    g50, g100, gr = grid[grid.width == "±50"], grid[grid.width == "±100"], grid[grid.width == "幅なし"]
    gsum = {
        "true_explained_pct_range": {w: rng_of("true_explained_pct", w) for w in ("±50", "±100", "幅なし")},
        "share_45_55_range": {w: rng_of("share_45_55_pct", w) for w in ("±50", "±100", "幅なし")},
        "top10_hit_range": {w: rng_of("top10_hit_by_winrate_pct", w) for w in ("±50", "±100", "幅なし")},
        "w50_below_random_true_explained_all": bool((g50.true_explained_pct.values < gr.true_explained_pct.values).all()),
        "w50_err_gt_true_corr_when_err50_of9": int(((g50.corr_winrate_rating_error > g50.corr_winrate_true) & (g50.rating_err_sd == 50)).sum()),
        "w50_err_gt_true_corr_when_err100_of9": int(((g50.corr_winrate_rating_error > g50.corr_winrate_true) & (g50.rating_err_sd == 100)).sum()),
        "w50_err100_not_gt_settings": g50[(g50.rating_err_sd == 100) & ~(g50.corr_winrate_rating_error > g50.corr_winrate_true)][["true_sd", "games"]].astype(int).values.tolist(),
        "w50_err0_true_explained_range": [r(g50[g50.rating_err_sd == 0].true_explained_pct.min()), r(g50[g50.rating_err_sd == 0].true_explained_pct.max())],
        "w50_err0_share_45_55_range": [r(g50[g50.rating_err_sd == 0].share_45_55_pct.min()), r(g50[g50.rating_err_sd == 0].share_45_55_pct.max())],
        "w50_err100_corr_err_range": [r(g50[g50.rating_err_sd == 100].corr_winrate_rating_error.min(), 3), r(g50[g50.rating_err_sd == 100].corr_winrate_rating_error.max(), 3)],
        "w50_games400_true_explained_range": [r(g50[g50.games == 400].true_explained_pct.min()), r(g50[g50.games == 400].true_explained_pct.max())],
    }

    base = {wl: bw[bw.width == wl].iloc[0].drop("width").to_dict() for wl in ("±25", "±50", "±100", "±200", "幅なし")}
    base0 = {wl: bw0[bw0.width == wl].iloc[0].drop("width").to_dict() for wl in ("±25", "±50", "±100", "±200", "幅なし")}
    out = {"base_setting": BASE, "by_width": base, "by_width_err0": base0, "formula": formula, "grid_summary": gsum,
           "note": "勝率・割合は%、差は力の点（本当の力の物差し）。expected_share_of_var_pct は勝率の散らばり（分散）のうち勝つ見込みの差から来る分、true_explained_pct は本当の力で説明できる分（相関の2乗）。基本は各幅20回、誤差0は各幅10回の平均"}
    with open(RES / "a1501_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    d = keep["±50"].rename(columns={"winrate": "winrate_w50", "expected_winrate": "expected_winrate_w50"})
    d.to_csv(DATA / "players_w50.csv", index=False)
    keep["幅なし"].rename(columns={"winrate": "winrate_random", "expected_winrate": "expected_winrate_random"}).to_csv(DATA / "players_random.csv", index=False)

    # 図1 散布図
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, (lab, df), c in zip(axs, [("幅なし（全員からでたらめ）", keep["幅なし"]), ("±50点の中で組む", keep["±50"])], [GRAY, BLUE]):
        ax.scatter(df.true, df.winrate * 100, s=4, color=c, alpha=0.5)
        ax.axhline(50, color=INK, lw=0.8, ls="--")
        ax.set_title(lab, fontsize=11); ax.set_xlabel("本当の力（作成者が置いた値）")
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("200試合の勝率（%）")
    fig.suptitle("近い相手とだけ組むと、勝率は5割のまわりに寄り、本当の力とほとんど関係しなくなる", fontsize=12, y=1.03)
    save(fig, "a1501_scatter.png", "出典：" + SRC + "。点数の誤差の標準偏差50、2,000人×200試合、1回分", y=-0.05)

    # 図2 幅ごとの力から来る分と上位10%の当たり
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(bw))
    ax.plot(x, bw.true_explained_pct, marker="o", color=BLUE, label="勝率の散らばりのうち本当の力で説明できる分（%、点数の誤差50）")
    ax.plot(x, bw0.true_explained_pct, marker="o", color=LIGHT, label="同じ（%、点数の誤差0）")
    ax.plot(x, bw.top10_hit_by_winrate_pct, marker="s", color=ORANGE, label="本当の上位10%が勝率でも上位10%だった割合（%、点数の誤差50）")
    ax.set_xticks(x); ax.set_xticklabels([f"{w}" for w in bw.width], fontsize=9.5)
    ax.set_xlabel("組む相手の力の点数の幅"); ax.set_ylabel("%"); ax.set_ylim(0, 135); ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("幅を狭めるほど、勝率から力が読めなくなる", fontsize=12)
    save(fig, "a1501_by_width.png", "出典：" + SRC + "。各幅20回の平均")

    # 図3 勝率は本当の力と点数の誤差のどちらに付くか
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(x - 0.2, bw.corr_winrate_true, 0.4, color=BLUE, label="勝率と本当の力の相関")
    ax.bar(x + 0.2, bw.corr_winrate_rating_error, 0.4, color=ORANGE, label="勝率と点数の見込みの誤差（本当−点数）の相関")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{w}" for w in bw.width], fontsize=9.5)
    ax.set_xlabel("組む相手の力の点数の幅"); ax.set_ylabel("相関"); ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("幅が狭いと、勝率は力より点数の見込みのずれを映す", fontsize=12)
    save(fig, "a1501_corr.png", "出典：" + SRC + "。点数の誤差の標準偏差50、各幅20回の平均")
    print(bw.to_string()); print(json.dumps(gsum, ensure_ascii=False)); print(formula)


if __name__ == "__main__":
    main()
