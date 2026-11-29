"""1621 新しく入った人に「全体の平均の腕」と見た仮のハンデを付けて始めると、最初の5回の勝ち負けはどれだけ偏り、
記録が何回たまるとそろうのか（ハンディキャップ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import handi as H

T0 = time.time()
SEED = 1621
REC_OLD = 20       # すでにいる人の記録（共通の場）
NEW_PER = 20       # 1回に入る新しい人
G = 45             # 新しい人が打つ回数
R = 100
R_ROB = 40
PROV = 5           # ①で仮のハンデを使う回数
RULES = ["A", "B", "C"]
RULE_LAB = {"A": "①最初の5回は仮、6回目から自分の記録の平均",
            "B": "②2回目から自分の記録の平均",
            "C": "③仮の値を記録1回分と数えてならす"}
SRC = "出典：架空の大会の参加者50人と新しく入る人（作成者が置いた腕と乱数、seed 1621）"
BANDS = [(100, 119, "低い（100〜119点）"), (120, 159, "中ほど（120〜159点）"), (160, 200, "高い（160点以上）")]


def r4(x):
    return float(round(float(x), 4))


def estimates(x, m0, rule):
    """x：新しい人の点 (人, G)。g 回目（0始まり）の前までの記録から見積もる。戻り値 (人, G)"""
    n, g = x.shape
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)[:, :-1]], axis=1)
    k = np.arange(g)[None, :].astype(float)
    own = np.where(k > 0, cs / np.maximum(k, 1), m0)
    if rule == "A":
        return np.where(k < PROV, m0, own)
    if rule == "B":
        return own
    if rule == "C":
        return (m0 + cs) / (1 + k)
    raise ValueError(rule)


def run(ss, mu, sd, fo_rev, sf_old, nmu=(100, 180), nsd=(10.0, 30.0), reps=R, keep=False):
    ia, ib = H.all_pairs()
    rows_old = np.arange(len(ia))
    out = {r: dict(p=[], win=[]) for r in RULES}
    true_new, base_dev, m0s, first = [], [], [], None
    for rep, kk in enumerate(ss.spawn(reps)):
        rng = np.random.default_rng(kk)
        rec = H.scores(rng, mu, sd, REC_OLD)
        mo = rec.mean(axis=1)
        m0 = rec.mean()
        m0s.append(m0)
        base_dev.append(np.abs(H.win_a(sf_old, rows_old, mo[ia] - mo[ib]) - 0.5).mean())
        nm, ns = H.make_players(rng, NEW_PER, nmu[0], nmu[1], nsd[0], nsd[1])
        true_new.append(nm)
        pn = H.pmfs(nm, ns)
        fn = np.fft.rfft(pn, H.NFFT, axis=1)
        dp = np.fft.irfft(fn[:, None, :] * fo_rev[None, :, :], H.NFFT, axis=2)[:, :, : 2 * H.KMAX + 1]
        dp = np.maximum(dp, 0.0)
        dp /= dp.sum(axis=2, keepdims=True)
        sf = np.cumsum(dp[:, :, ::-1], axis=2)[:, :, ::-1]
        sf = np.concatenate([sf, np.zeros(sf.shape[:2] + (1,))], axis=2).reshape(NEW_PER * H.N, -1)
        opp = rng.integers(0, H.N, (NEW_PER, G))
        x = H.scores(rng, nm, ns, G)
        y = np.maximum(np.round(rng.normal(mu[opp], sd[opp])), 0.0)
        rows = np.arange(NEW_PER)[:, None] * H.N + opp
        for r in RULES:
            est = estimates(x, m0, r)
            t = est - mo[opp]
            p = H.win_a(sf, rows, t)
            d = x - y
            win = np.where(d > t + 1e-9, 1.0, np.where(np.abs(d - t) <= 1e-9, 0.5, 0.0))
            out[r]["p"].append(p)
            out[r]["win"].append(win)
        if keep and rep == 0:
            first = dict(nm=nm, ns=ns, opp=opp, x=x, y=y, m0=m0, mo=mo,
                         estA=estimates(x, m0, "A"), pA=out["A"]["p"][-1], winA=out["A"]["win"][-1])
    for r in RULES:
        out[r]["p"] = np.concatenate(out[r]["p"])
        out[r]["win"] = np.concatenate(out[r]["win"])
    return out, np.concatenate(true_new), float(np.mean(base_dev)), float(np.mean(m0s)), first


def reach(dev_by_g, target):
    ok = np.where(dev_by_g <= target)[0]
    return int(ok[0] + 1) if len(ok) else None


def main():
    ss = np.random.SeedSequence(SEED)
    k_people, k_run, k_rob = ss.spawn(3)
    mu, sd = H.make_players(np.random.default_rng(k_people))
    po = H.pmfs(mu, sd)
    fo_rev = np.fft.rfft(po[:, ::-1], H.NFFT, axis=1)
    ia, ib = H.all_pairs()
    sf_old = H.diff_sf(po[ia], po[ib])

    out, tn, base, m0, first = run(k_run, mu, sd, fo_rev, sf_old, keep=True)
    target = 1.1 * base

    # 回ごとの5割からの離れ
    rows = []
    for g in range(G):
        row = dict(game=g + 1, own_records_before=g)
        for r in RULES:
            p = out[r]["p"][:, g]
            row[f"dev_abs_{r}_pt"] = r4(np.abs(p - 0.5).mean() * 100)
            row[f"out40_60_{r}_pct"] = r4((np.abs(p - 0.5) > 0.1).mean() * 100)
        rows.append(row)
    by_game = pd.DataFrame(rows)
    by_game.to_csv(RES / "by_game.csv", index=False)

    # 最初の5回（①、帯ごと）
    pA = out["A"]["p"][:, :5]
    wA = out["A"]["win"][:, :5]
    band_rows = []
    for lo, hi, lab in [(100, 200, "全員")] + BANDS:
        sel = (tn >= lo) & (tn <= hi)
        exp_w = pA[sel].sum(axis=1)
        act_w = wA[sel].sum(axis=1)
        band_rows.append(dict(band=lab, newcomers=int(sel.sum()),
                              win_first5_mean_pct=r4(pA[sel].mean() * 100),
                              dev_abs_first5_pt=r4(np.abs(pA[sel] - 0.5).mean() * 100),
                              exp_wins_first5=r4(exp_w.mean()), act_win_first5_mean_pct=r4(wA[sel].mean() * 100),
                              act_4plus_pct=r4((act_w >= 4).mean() * 100), act_1minus_pct=r4((act_w <= 1).mean() * 100),
                              act_5_0_pct=r4((act_w == 5).mean() * 100), act_0_5_pct=r4((act_w == 0).mean() * 100),
                              act_all_same_pct=r4(((act_w == 5) | (act_w == 0)).mean() * 100),
                              win_game6_10_mean_pct=r4(out["A"]["p"][sel, 5:10].mean() * 100),
                              win_game21_25_mean_pct=r4(out["A"]["p"][sel, 20:25].mean() * 100)))
    bands = pd.DataFrame(band_rows)
    bands.to_csv(RES / "first5_by_band.csv", index=False)

    # 新しい人の本当の平均と、最初の5回の勝つ割合（図1用）
    w5 = pA.mean(axis=1)

    rules_sum = {}
    for r in RULES:
        dv = by_game[f"dev_abs_{r}_pt"].values
        p = out[r]["p"]
        rules_sum[r] = dict(label=RULE_LAB[r],
                            dev_first5_pt=r4(np.abs(p[:, :5] - 0.5).mean() * 100),
                            dev_game6_10_pt=r4(np.abs(p[:, 5:10] - 0.5).mean() * 100),
                            dev_game21_25_pt=r4(np.abs(p[:, 20:25] - 0.5).mean() * 100),
                            game_reach_110pct=reach(dv / 100, target), game_reach_100pct=reach(dv / 100, base),
                            records_reach_110pct=reach(dv / 100, target) - 1, records_reach_100pct=reach(dv / 100, base) - 1)
    main_js = dict(seed=SEED, players_existing=H.N, records_existing=REC_OLD, newcomers=int(len(tn)),
                   newcomer_reps=R, newcomers_per_rep=NEW_PER, games=G,
                   people=dict(mean_min=int(mu.min()), mean_max=int(mu.max()), mean_avg=r4(mu.mean()), sd_min=float(sd.min()), sd_max=float(sd.max())),
                   provisional_mean=r4(m0), newcomer_true_mean_avg=r4(tn.mean()),
                   newcomer_gap_abs_mean=r4(np.abs(tn - m0).mean()),
                   baseline_existing_dev_abs_pt=r4(base * 100), target_110pct_pt=r4(target * 100),
                   rules=rules_sum,
                   rule_A_games={str(g): dict(dev_abs_pt=float(by_game.loc[g - 1, "dev_abs_A_pt"]),
                                              out40_60_pct=float(by_game.loc[g - 1, "out40_60_A_pct"]))
                                 for g in [1, 5, 6, 10, 11, 20, 21, 30, 41]},
                   first5_all=bands.iloc[0].to_dict(),
                   first5_fair_reference=dict(act_4plus_pct=r4(6 / 32 * 100), act_1minus_pct=r4(6 / 32 * 100),
                                              act_5_0_pct=r4(1 / 32 * 100), act_all_same_pct=r4(2 / 32 * 100)),
                   corr_true_mean_vs_first5_win=r4(np.corrcoef(tn, w5)[0, 1]))

    # 確かめ：新しい人の置き方
    settings = [("基本：すでにいる人と同じ（平均100〜180・ばらつき10〜30）", (100, 180), (10.0, 30.0)),
                ("新しい人は低め（平均100〜160）", (100, 160), (10.0, 30.0)),
                ("新しい人は近い（平均130〜150）", (130, 150), (10.0, 30.0)),
                ("新しい人はばらつき大（20〜40）", (100, 180), (20.0, 40.0))]
    rob = []
    for (lab, nmu, nsd), kk in zip(settings, k_rob.spawn(len(settings))):
        o, tn2, b2, m02, _ = run(kk, mu, sd, fo_rev, sf_old, nmu, nsd, R_ROB)
        for r in RULES:
            p = o[r]["p"]
            dv = np.abs(p - 0.5).mean(axis=0)
            rob.append(dict(setting=lab, rule=RULE_LAB[r], newcomers=int(len(tn2)),
                            newcomer_mean_avg=r4(tn2.mean()), provisional=r4(m02),
                            dev_first5_pt=r4(np.abs(p[:, :5] - 0.5).mean() * 100),
                            win_first5_mean_pct=r4(p[:, :5].mean() * 100),
                            dev_game6_10_pt=r4(np.abs(p[:, 5:10] - 0.5).mean() * 100),
                            baseline_pt=r4(b2 * 100),
                            game_reach_110pct=reach(dv, 1.1 * b2), game_reach_100pct=reach(dv, b2),
                            records_reach_110pct=reach(dv, 1.1 * b2) - 1))
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)
    main_js["robust_first5_A"] = [r4(rob[rob.rule == RULE_LAB["A"]].dev_first5_pt.min()),
                                  r4(rob[rob.rule == RULE_LAB["A"]].dev_first5_pt.max())]
    main_js["robust_reach110_records_all"] = [int(rob.records_reach_110pct.min()), int(rob.records_reach_110pct.max())]

    # データ
    pd.DataFrame(dict(player=np.arange(1, H.N + 1), true_mean=mu.astype(int), true_sd=sd,
                      record_mean_20=np.round(first["mo"], 4))).to_csv(DATA / "players.csv", index=False)
    rows_n = []
    for i in range(NEW_PER):
        for g in range(G):
            rows_n.append(dict(newcomer=i + 1, true_mean=int(first["nm"][i]), true_sd=float(first["ns"][i]), game=g + 1,
                               opponent=int(first["opp"][i, g] + 1), score=int(first["x"][i, g]),
                               opponent_score=int(first["y"][i, g]), estimate_rule1=round(float(first["estA"][i, g]), 4),
                               win_prob_rule1_pct=round(float(first["pA"][i, g] * 100), 4),
                               result_rule1=float(first["winA"][i, g])))
    pd.DataFrame(rows_n).to_csv(DATA / "newcomers_first.csv", index=False)
    main_js["first_rep_provisional"] = r4(first["m0"])

    # 図1：新しい人の本当の平均と、最初の5回の勝つ割合
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.scatter(tn, w5 * 100, s=6, color=BLUE, alpha=0.35, lw=0)
    ax.axhline(50, color=GRAY, lw=1, ls="--")
    ax.axvline(m0, color=ORANGE, lw=1.2)
    ax.text(m0 + 1, 96, f"仮の値（記録の全体の平均 {m0:.1f}点）", color=ORANGE, fontsize=9, va="top")
    ax.set_xlabel("新しい人の本当の平均の点")
    ax.set_ylabel("最初の5回の勝つ割合（見込み、%）")
    ax.set_ylim(0, 100)
    ax.set_title(f"仮のハンデで打つ最初の5回（新しい人{len(tn):,}人）")
    save(fig, "a1621_first5_scatter.png", SRC)

    # 図2：回ごとの5割からの離れ
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    gx = by_game.game.values
    for r, col in zip(RULES, [ORANGE, BLUE, GREEN]):
        ax.plot(gx, by_game[f"dev_abs_{r}_pt"], color=col, lw=1.8, label=RULE_LAB[r])
    ax.axhline(base * 100, color=INK, lw=1, ls="--")
    ax.text(G, base * 100 + 0.4, f"すでにいる人どうし（記録20回）{base * 100:.2f}", ha="right", fontsize=8.5)
    ax.set_ylim(0, None)
    ax.set_xlim(1, G)
    ax.set_xlabel("新しい人の何回目の対戦か")
    ax.set_ylabel("勝つ割合の5割からの離れ（平均、ポイント）")
    ax.set_title("新しい人の勝つ割合が5割からどれだけ離れるか")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1621_by_game.png", SRC)

    # 図3：確かめ（最初の5回の離れ）
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    labs = [s[0].split("（")[0] for s in settings]
    x = np.arange(len(settings))
    w = 0.26
    for i, (r, col) in enumerate(zip(RULES, [ORANGE, BLUE, GREEN])):
        v = rob[rob.rule == RULE_LAB[r]].dev_first5_pt.values
        bb = ax.bar(x + (i - 1) * w, v, w, color=col, label=RULE_LAB[r])
        for q in bb:
            ax.text(q.get_x() + q.get_width() / 2, q.get_height() + 0.3, f"{q.get_height():.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, labs, fontsize=9)
    ax.set_ylim(0, rob.dev_first5_pt.max() * 1.3)
    ax.set_ylabel("最初の5回の5割からの離れ（平均、ポイント）")
    ax.set_title(f"新しい人の置き方を変えた4通り（各{R_ROB * NEW_PER}人）")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "a1621_robust.png", SRC)

    with open(RES / "a1621_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_js, fp, ensure_ascii=False, indent=1)
    print(json.dumps(main_js, ensure_ascii=False, indent=1))
    print(bands.to_string())
    print(rob.to_string())
    print(by_game.iloc[[0, 4, 5, 9, 10, 15, 19, 20, 29, 40]].to_string())
    print(f"{time.time() - T0:.1f} sec")


if __name__ == "__main__":
    main()
