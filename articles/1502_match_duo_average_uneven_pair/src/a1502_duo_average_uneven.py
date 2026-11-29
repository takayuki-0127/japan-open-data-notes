"""1502 2対2の遊び方で、2人組で入る人を2人の力の点数の平均で相手と組むと、2人の力が大きく違う組は、
平均の同じ1人ずつで入った組と比べてどれだけ勝ち負けが偏るのか？（架空のデータ）

作成者が置いた、名前を付けない架空の2対2の対戦ゲームの、オンラインで相手を探す場。
・遊ぶ人の本当の力は平均1500・標準偏差200の正規分布。力の点数＝本当の力＋見込みの誤差（標準偏差50の正規分布）
・2人組（友だちどうしで入る組）20,000組：1人目の本当の力を引き、2人目は1人目と相関0.5で引く（基本）
・2人組の組む値は2人の力の点数の平均。相手は1人ずつで入った人2人で、どちらも力の点数がその平均の ±50点（基本の幅）の中
  （1人ずつで入った人の候補は200,000人。幅の中からでたらめに選ぶ）
・チームの強さの決まり（作成者が置く。どれが実際に近いかはこの記事では決めない）
  ① 平均どおり：2人の本当の力の平均
  ② 強い方に寄る：0.65×強い方＋0.35×弱い方（強い人が試合を引っぱる遊び方を置いたもの）
  ③ 弱い方に寄る：0.35×強い方＋0.65×弱い方（弱い人がねらわれる遊び方を置いたもの）
  相手の組にも同じ決まりを当てる
・勝つ確率は、チームの強さの差 d から 1÷(1＋10^(−d/400))。1組50試合
・くらべ：平均の同じ1人ずつで入った組（1人ずつ2人で、どちらも同じ平均の ±50点の中）を、同じ相手と50試合させる（20,000組）
・2人の差は力の点数の差（組む側に見える値）で5つに分ける
・確かめ：寄る重み（0.55・0.6・0.65・0.75）×2人組の2人の力の相関（0・0.5・0.8）×幅（±25・±50・±100）の36通り（②で、各20,000組×50試合）
seed 1502
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1502
SRC = "架空の2対2の対戦ゲームの相手探しの場（作成者が置いた力とチームの強さの決まりからの乱数、seed 1502）"
NDUO = 20000
NPOOL = 200000
GAMES = 50
SD, ERR = 200, 50
BASE = {"rho": 0.5, "width": 50, "weight": 0.65}
BANDS = [(0, 100), (100, 200), (200, 300), (300, 400), (400, np.inf)]
BLAB = ["0〜100点", "100〜200点", "200〜300点", "300〜400点", "400点以上"]


def r(x, d=2):
    return round(float(x), d) + 0.0


def pwin(d):
    return 1 / (1 + 10 ** (-d / 400))


def team(a, b, rule, wt):
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    if rule == "mean":
        return (a + b) / 2
    if rule == "strong":
        return wt * hi + (1 - wt) * lo
    return (1 - wt) * hi + wt * lo


def make_pool(rng):
    t = rng.normal(1500, SD, NPOOL)
    rt = t + rng.normal(0, ERR, NPOOL)
    o = np.argsort(rt)
    return t[o], rt[o]


def draw_solo(rng, pool, center, width, shape):
    pt, pr = pool
    lo = np.searchsorted(pr, center - width, "left"); hi = np.searchsorted(pr, center + width, "right")
    k = lo[..., None] + np.floor(rng.random(shape) * np.maximum(hi - lo, 1)[..., None]).astype(int)
    k = np.minimum(k, NPOOL - 1)
    return pt[k], pr[k]


def make_duos(rng, rho, n):
    ta = rng.normal(1500, SD, n)
    tb = 1500 + rho * (ta - 1500) + np.sqrt(1 - rho ** 2) * SD * rng.standard_normal(n)
    ra = ta + rng.normal(0, ERR, n); rb = tb + rng.normal(0, ERR, n)
    return ta, tb, ra, rb


def play(rng, pool, ta, tb, center, width, rules):
    """ta,tb：自分の組の2人の本当の力（n）。相手は center ±width の1人ずつ2人を試合ごとに選ぶ"""
    n = len(ta)
    o1, _ = draw_solo(rng, pool, center, width, (n, GAMES))
    o2, _ = draw_solo(rng, pool, center, width, (n, GAMES))
    u = rng.random((n, GAMES))
    out = {}
    for name, rule, wt in rules:
        my = team(ta, tb, rule, wt)[:, None]
        op = team(o1, o2, rule, wt)
        p = pwin(my - op)
        w = (u < p).mean(axis=1)
        out[name] = (w, p.mean(axis=1))
    return out


def main():
    rng = np.random.default_rng(SEED)
    pool = make_pool(rng)
    rules = [("①平均どおり", "mean", 0.5), ("②強い方に寄る", "strong", BASE["weight"]), ("③弱い方に寄る", "weak", BASE["weight"])]
    ta, tb, ra, rb = make_duos(rng, BASE["rho"], NDUO)
    center = (ra + rb) / 2
    gap = np.abs(ra - rb)
    band = np.digitize(gap, [100, 200, 300, 400])
    res = play(rng, pool, ta, tb, center, BASE["width"], rules)
    # くらべ：同じ平均の1人ずつ2人
    s1, _ = draw_solo(rng, pool, center, BASE["width"], (NDUO, 1))
    s2, _ = draw_solo(rng, pool, center, BASE["width"], (NDUO, 1))
    s1, s2 = s1[:, 0], s2[:, 0]
    res_solo = play(rng, pool, s1, s2, center, BASE["width"], rules)

    rows = []
    for name, _, _ in rules:
        w, pe = res[name]
        for k, lab in enumerate(BLAB):
            m = band == k
            rows.append({"rule": name, "gap_band": lab, "duo_share_pct": r(m.mean() * 100), "duos": int(m.sum()),
                         "mean_true_gap": r(np.abs(ta - tb)[m].mean(), 1),
                         "winrate_pct": r(w[m].mean() * 100), "expected_winrate_pct": r(pe[m].mean() * 100),
                         "share_winning_record_pct": r((w[m] > 0.5).mean() * 100),
                         "share_le40_pct": r((w[m] <= 0.4).mean() * 100), "share_ge60_pct": r((w[m] >= 0.6).mean() * 100)})
        ws, pes = res_solo[name]
        rows.append({"rule": name, "gap_band": "1人ずつ2人（くらべ）", "duo_share_pct": None, "duos": NDUO,
                     "mean_true_gap": r(np.abs(s1 - s2).mean(), 1),
                     "winrate_pct": r(ws.mean() * 100), "expected_winrate_pct": r(pes.mean() * 100),
                     "share_winning_record_pct": r((ws > 0.5).mean() * 100),
                     "share_le40_pct": r((ws <= 0.4).mean() * 100), "share_ge60_pct": r((ws >= 0.6).mean() * 100)})
        rows.append({"rule": name, "gap_band": "2人組の全体", "duo_share_pct": 100.0, "duos": NDUO,
                     "mean_true_gap": r(np.abs(ta - tb).mean(), 1),
                     "winrate_pct": r(w.mean() * 100), "expected_winrate_pct": r(pe.mean() * 100),
                     "share_winning_record_pct": r((w > 0.5).mean() * 100),
                     "share_le40_pct": r((w <= 0.4).mean() * 100), "share_ge60_pct": r((w >= 0.6).mean() * 100)})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_gap_band.csv", index=False)

    def get(rule, b, col):
        return float(tab[(tab.rule == rule) & (tab.gap_band == b)][col].iloc[0])

    # 式：差が g の2人組が、強さ c の相手（1人ずつ2人、差ほぼ0）と当たるとき
    wt = BASE["weight"]
    formula = {}
    for g in (100, 200, 300, 400, 500):
        shift = (wt - 0.5) * g
        formula[f"gap{g}_strong_winrate_pct"] = r(pwin(shift) * 100)
        formula[f"gap{g}_weak_winrate_pct"] = r(pwin(-shift) * 100)
    b400 = get("②強い方に寄る", "400点以上", "winrate_pct") - 50
    formula["luck_sd_50games_pt"] = r(np.sqrt(0.25 / GAMES) * 100)
    formula["games_for_bias_2sd_400plus"] = r((2 * 50 / b400) ** 2, 0) if b400 > 0 else None

    base = {
        "duo_share_gap400plus_pct": get("①平均どおり", "400点以上", "duo_share_pct"),
        "duo_share_gap300plus_pct": r(get("①平均どおり", "300〜400点", "duo_share_pct") + get("①平均どおり", "400点以上", "duo_share_pct")),
        "mean_true_gap_400plus": get("①平均どおり", "400点以上", "mean_true_gap"),
        "mean_true_gap_solo_pair": get("①平均どおり", "1人ずつ2人（くらべ）", "mean_true_gap"),
    }
    for name, _, _ in rules:
        base[name] = {b: get(name, b, "winrate_pct") for b in BLAB + ["1人ずつ2人（くらべ）", "2人組の全体"]}
        base[name + "_winning_record_400plus_pct"] = get(name, "400点以上", "share_winning_record_pct")
        base[name + "_winning_record_solo_pct"] = get(name, "1人ずつ2人（くらべ）", "share_winning_record_pct")
        base[name + "_le40_400plus_pct"] = get(name, "400点以上", "share_le40_pct")
        base[name + "_le40_solo_pct"] = get(name, "1人ずつ2人（くらべ）", "share_le40_pct")
        base[name + "_ge60_400plus_pct"] = get(name, "400点以上", "share_ge60_pct")
        base[name + "_ge60_solo_pct"] = get(name, "1人ずつ2人（くらべ）", "share_ge60_pct")
        base[name + "_400plus_minus_solo_pt"] = r(get(name, "400点以上", "winrate_pct") - get(name, "1人ずつ2人（くらべ）", "winrate_pct"))
        base[name + "_not_winning_record_400plus_pct"] = r(100 - get(name, "400点以上", "share_winning_record_pct"))
    # 2人組の全体の偏りのうち、400点以上の組の分
    w2, _ = res["②強い方に寄る"]
    base["strong_overall_bias_pt"] = r((w2.mean() - 0.5) * 100)
    base["strong_400plus_bias_pt"] = r(b400)
    base["strong_bias_from_300plus_pct"] = r(((w2 - 0.5)[band >= 3].sum()) / ((w2 - 0.5).sum()) * 100)

    pd.DataFrame({"duo_id": np.arange(2000), "true_a": ta[:2000].round(1), "true_b": tb[:2000].round(1),
                  "rating_a": ra[:2000].round(1), "rating_b": rb[:2000].round(1),
                  "winrate_mean_rule": res["①平均どおり"][0][:2000], "winrate_strong_rule": res["②強い方に寄る"][0][:2000],
                  "winrate_weak_rule": res["③弱い方に寄る"][0][:2000]}).to_csv(DATA / "duos_first2000.csv", index=False)

    # 確かめ 36通り（②）
    rng2 = np.random.default_rng(SEED + 1)
    g = []
    for wt_ in (0.55, 0.6, 0.65, 0.75):
        for rho in (0.0, 0.5, 0.8):
            for width in (25, 50, 100):
                a, b_, ra_, rb_ = make_duos(rng2, rho, NDUO)
                c = (ra_ + rb_) / 2
                bd = np.digitize(np.abs(ra_ - rb_), [100, 200, 300, 400])
                rr = play(rng2, pool, a, b_, c, width, [("s", "strong", wt_)])
                w, pe = rr["s"]
                q1, _ = draw_solo(rng2, pool, c, width, (NDUO, 1)); q2, _ = draw_solo(rng2, pool, c, width, (NDUO, 1))
                rs = play(rng2, pool, q1[:, 0], q2[:, 0], c, width, [("s", "strong", wt_)])
                ws, _ = rs["s"]
                g.append({"weight": wt_, "rho": rho, "width": width,
                          "share_gap400plus_pct": r((bd == 4).mean() * 100),
                          "winrate_gap0_100_pct": r(w[bd == 0].mean() * 100),
                          "winrate_gap400plus_pct": r(w[bd == 4].mean() * 100),
                          "winrate_all_duos_pct": r(w.mean() * 100),
                          "winrate_solo_pair_pct": r(ws.mean() * 100),
                          "winning_record_gap400plus_pct": r((w[bd == 4] > 0.5).mean() * 100)})
    grid = pd.DataFrame(g)
    grid.to_csv(RES / "grid.csv", index=False)
    gsum = {"gap400_winrate_range": [r(grid.winrate_gap400plus_pct.min()), r(grid.winrate_gap400plus_pct.max())],
            "all_duos_winrate_range": [r(grid.winrate_all_duos_pct.min()), r(grid.winrate_all_duos_pct.max())],
            "solo_pair_winrate_range": [r(grid.winrate_solo_pair_pct.min()), r(grid.winrate_solo_pair_pct.max())],
            "share_gap400_range": [r(grid.share_gap400plus_pct.min()), r(grid.share_gap400plus_pct.max())],
            "w055_gap400_range": [r(grid[grid.weight == 0.55].winrate_gap400plus_pct.min()), r(grid[grid.weight == 0.55].winrate_gap400plus_pct.max())],
            "w075_gap400_range": [r(grid[grid.weight == 0.75].winrate_gap400plus_pct.min()), r(grid[grid.weight == 0.75].winrate_gap400plus_pct.max())],
            "rho08_all_duos_range": [r(grid[grid.rho == 0.8].winrate_all_duos_pct.min()), r(grid[grid.rho == 0.8].winrate_all_duos_pct.max())],
            "rho0_all_duos_range": [r(grid[grid.rho == 0.0].winrate_all_duos_pct.min()), r(grid[grid.rho == 0.0].winrate_all_duos_pct.max())]}

    out = {"base_setting": BASE, "base": base, "formula": formula, "grid_summary": gsum,
           "note": "勝率は%。差は力の点数の差（組む側に見える値）。①は作りどおり50%のまわり、②③の向きと大きさは置いた重みからの式どおり"}
    with open(RES / "a1502_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：差の帯ごとの勝率（3つの決まり）
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    labs = BLAB + ["1人ずつ2人\n（くらべ）"]
    xx = np.arange(len(labs))
    cols = [GRAY, BLUE, ORANGE]
    for j, (name, _, _) in enumerate(rules):
        v = [get(name, b, "winrate_pct") for b in BLAB] + [get(name, "1人ずつ2人（くらべ）", "winrate_pct")]
        ax.bar(xx + (j - 1) * 0.27, v, 0.27, color=cols[j], label=name)
    ax.axhline(50, color=INK, lw=0.8, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=9)
    ax.set_xlabel("2人組の2人の力の点数の差"); ax.set_ylabel("50試合の勝率（%、組の平均）")
    ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    ax.set_title("差の大きい2人組ほど、チームの強さの決まりの向きに勝ち負けが偏る", fontsize=12)
    save(fig, "a1502_by_gap.png", "出典：" + SRC + "。2人組20,000組×50試合", y=-0.05)

    # 図2：400点以上の組と1人ずつ2人の勝率の分布（②）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    w2 = res["②強い方に寄る"][0]; ws2 = res_solo["②強い方に寄る"][0]
    bins = np.arange(0.17, 0.86, 0.04) * 100          # 50試合の勝率は2%刻みなので、1つの棒に2つの値が入るように区切る
    ax.hist(ws2 * 100, bins=bins, weights=np.full(len(ws2), 100 / len(ws2)), color=LIGHT, label="1人ずつ2人（くらべ）")
    m4 = band == 4
    ax.hist(w2[m4] * 100, bins=bins, weights=np.full(m4.sum(), 100 / m4.sum()), color=BLUE, alpha=0.75, label="差400点以上の2人組")
    ax.axvline(50, color=INK, lw=0.8, ls="--")
    ax.set_xlabel("50試合の勝率（%）"); ax.set_ylabel("組の割合（%）"); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("50試合の勝率では、差400点以上の組と1人ずつ2人の山が大きく重なる", fontsize=12)
    save(fig, "a1502_hist.png", "出典：" + SRC + "。②（重み0.65）、50試合")

    # 図3：確かめ（重み×相関、幅±50）
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    sub = grid[grid.width == 50]
    xs = np.arange(4)
    for j, rho in enumerate((0.0, 0.5, 0.8)):
        s = sub[sub.rho == rho]
        ax.bar(xs + (j - 1) * 0.27, s.winrate_gap400plus_pct - 50, 0.27, color=[LIGHT, BLUE, GREEN][j], label=f"差400点以上の組（2人の相関{rho}）")
        ax.plot(xs + (j - 1) * 0.27, s.winrate_all_duos_pct - 50, "_", color=INK, ms=14, mew=2)
    ax.plot([], [], "_", color=INK, ms=14, mew=2, label="2人組の全体（同じ相関）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([f"重み{w}" for w in (0.55, 0.6, 0.65, 0.75)])
    ax.set_xlabel("②強い方に寄る決まりの重み（強い方に掛ける値）"); ax.set_ylabel("勝率 − 50%（ポイント）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("差の大きい組の偏りは重みで決まり、2人組の全体では薄まる", fontsize=12)
    save(fig, "a1502_grid.png", "出典：" + SRC + "。幅±50点、各20,000組×50試合")
    print(tab.to_string()); print(json.dumps(base, ensure_ascii=False)); print(formula); print(gsum)


if __name__ == "__main__":
    main()
