"""1622 前の大会でよかった人のハンデを次から減らす決まりにすると、次の大会でその人が負けるのは、
ハンデを減らしたせいか、点が平均へ戻ったせいか（ハンディキャップ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import handi as H

T0 = time.time()
SEED = 1622
R = 2000
R_ROB = 500
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と乱数、seed 1622）"


def r4(x):
    return float(round(float(x), 4))


def outcome(d, t):
    return np.where(d > t + 1e-9, 1.0, np.where(np.abs(d - t) <= 1e-9, 0.5, 0.0))


def pair_scores(rng, mu, sd, idx):
    """組ごとの1回の点（整数）。1人の49回の点は互いに関係なし"""
    return np.maximum(np.round(rng.normal(mu[idx], sd[idx])), 0.0)


def per_person(v, ia, ib):
    tot = np.zeros(H.N)
    np.add.at(tot, ia, v)
    np.add.at(tot, ib, 1 - v)
    return tot / (H.N - 1)


def run(ss, mu, sd, sf, n_rec=20, delta=5.0, k_top=5, reps=R, keep=False):
    ia, ib = H.all_pairs()
    rows = np.arange(len(ia))
    acc = {k: [] for k in ["t1", "e1", "t2_same", "t2_cut", "e2_cut", "b_t1", "b_e1", "b_t2_same"]}
    drop_cut, drop_same = [], []
    first = None
    for rep, kk in enumerate(ss.spawn(reps)):
        rng = np.random.default_rng(kk)
        m = H.scores(rng, mu, sd, n_rec).mean(axis=1)
        t = m[ia] - m[ib]
        # 大会1：総当たり（1組1回）
        d1 = pair_scores(rng, mu, sd, ia) - pair_scores(rng, mu, sd, ib)
        w1 = per_person(outcome(d1, t), ia, ib)
        e1 = per_person(H.win_a(sf, rows, t), ia, ib)
        order = np.lexsort((rng.random(H.N), -w1))
        top = order[:k_top]
        bot = order[-k_top:]
        # 決まり：よかった人の見積もりを delta 点上げる（ハンデを delta 点減らす）
        m2 = m + delta * np.isin(np.arange(H.N), top)
        t2 = m2[ia] - m2[ib]
        d2 = pair_scores(rng, mu, sd, ia) - pair_scores(rng, mu, sd, ib)
        w2s = per_person(outcome(d2, t), ia, ib)
        w2c = per_person(outcome(d2, t2), ia, ib)
        e2c = per_person(H.win_a(sf, rows, t2), ia, ib)
        acc["t1"].append(w1[top]); acc["e1"].append(e1[top]); acc["t2_same"].append(w2s[top])
        acc["t2_cut"].append(w2c[top]); acc["e2_cut"].append(e2c[top])
        acc["b_t1"].append(w1[bot]); acc["b_e1"].append(e1[bot]); acc["b_t2_same"].append(w2s[bot])
        if keep and rep == 0:
            first = dict(m=m, w1=w1, e1=e1, w2s=w2s, w2c=w2c, e2c=e2c, top=top)
    a = {k: np.concatenate(v) for k, v in acc.items()}
    res = dict(
        t1=r4(a["t1"].mean() * 100), e1=r4(a["e1"].mean() * 100), t2_same=r4(a["t2_same"].mean() * 100),
        t2_cut=r4(a["t2_cut"].mean() * 100), e2_cut=r4(a["e2_cut"].mean() * 100),
        drop_total_pt=r4((a["t1"] - a["t2_cut"]).mean() * 100),
        drop_luck_pt=r4((a["t1"] - a["e1"]).mean() * 100),
        drop_cut_pt=r4((a["e1"] - a["e2_cut"]).mean() * 100),
        drop_rest_pt=r4((a["e2_cut"] - a["t2_cut"]).mean() * 100),
        handicap_error_part_pt=r4((a["e1"] - 0.5).mean() * 100),
        left_after_cut_pt=r4((a["e2_cut"] - 0.5).mean() * 100),
        share_dropped_cut_pct=r4((a["t2_cut"] < a["t1"]).mean() * 100),
        share_dropped_same_pct=r4((a["t2_same"] < a["t1"]).mean() * 100),
        bottom_t1=r4(a["b_t1"].mean() * 100), bottom_e1=r4(a["b_e1"].mean() * 100),
        bottom_t2_same=r4(a["b_t2_same"].mean() * 100),
        top_e1_p10=r4(np.percentile(a["e1"], 10) * 100), top_e1_p90=r4(np.percentile(a["e1"], 90) * 100),
    )
    tot = res["drop_total_pt"]
    res["share_luck_pct"] = r4(res["drop_luck_pt"] / tot * 100) if tot else None
    res["share_cut_pct"] = r4(res["drop_cut_pt"] / tot * 100) if tot else None
    return res, first


def main():
    ss = np.random.SeedSequence(SEED)
    k_people, k_run, k_rob = ss.spawn(3)
    mu, sd = H.make_players(np.random.default_rng(k_people))
    p = H.pmfs(mu, sd)
    ia, ib = H.all_pairs()
    sf = H.diff_sf(p[ia], p[ib])

    base, first = run(k_run, mu, sd, sf, keep=True)

    rob = []
    combos = [(n, dl, k) for k in (5, 10) for n in (10, 20, 40) for dl in (0, 5, 10, 15)]
    for (n, dl, k), kk in zip(combos, k_rob.spawn(len(combos))):
        res, _ = run(kk, mu, sd, sf, n, float(dl), k, R_ROB)
        rob.append(dict(records=n, delta=dl, top_k=k, **res))
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    pd.DataFrame(dict(player=np.arange(1, H.N + 1), true_mean=mu.astype(int), true_sd=sd,
                      record_mean_20=np.round(first["m"], 4),
                      meet1_win_pct=np.round(first["w1"] * 100, 4), meet1_expected_pct=np.round(first["e1"] * 100, 4),
                      top5=np.isin(np.arange(H.N), first["top"]).astype(int),
                      meet2_same_win_pct=np.round(first["w2s"] * 100, 4), meet2_cut_win_pct=np.round(first["w2c"] * 100, 4),
                      meet2_cut_expected_pct=np.round(first["e2c"] * 100, 4))).to_csv(DATA / "players_first.csv", index=False)

    sel = lambda n, dl, k: rob[(rob.records == n) & (rob.delta == dl) & (rob.top_k == k)].iloc[0]
    main_js = dict(seed=SEED, players=H.N, games_per_meet=H.N - 1, reps=R, records=20, delta=5, top_k=5,
                   people=dict(mean_min=int(mu.min()), mean_max=int(mu.max()), sd_min=float(sd.min()), sd_max=float(sd.max())),
                   base=base,
                   first_meet=dict(top_players=[int(i + 1) for i in first["top"]],
                                   t1=r4(first["w1"][first["top"]].mean() * 100), e1=r4(first["e1"][first["top"]].mean() * 100),
                                   t2_same=r4(first["w2s"][first["top"]].mean() * 100), t2_cut=r4(first["w2c"][first["top"]].mean() * 100),
                                   e2_cut=r4(first["e2c"][first["top"]].mean() * 100)),
                   robust_share_cut_pct_range=[r4(rob[rob.delta > 0].share_cut_pct.min()), r4(rob[rob.delta > 0].share_cut_pct.max())],
                   robust_handicap_error_part_range=[r4(rob.handicap_error_part_pt.min()), r4(rob.handicap_error_part_pt.max())],
                   n10_d5_k5=sel(10, 5, 5)[["t1", "e1", "t2_cut", "drop_luck_pt", "drop_cut_pt", "share_cut_pct", "left_after_cut_pt"]].to_dict(),
                   n40_d5_k5=sel(40, 5, 5)[["t1", "e1", "t2_cut", "drop_luck_pt", "drop_cut_pt", "share_cut_pct", "left_after_cut_pt"]].to_dict())

    # 図1：よかった5人の勝つ割合
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["大会1\n実際", "大会1\nハンデどおりの見込み", "大会2\nハンデそのまま\n実際", "大会2\nハンデを5点減らす\n実際", "大会2\nハンデを5点減らす\n見込み"]
    vals = [base["t1"], base["e1"], base["t2_same"], base["t2_cut"], base["e2_cut"]]
    cols = [ORANGE, LIGHT, BLUE, GREEN, LIGHT]
    bb = ax.bar(range(5), vals, color=cols, edgecolor=[ORANGE, BLUE, BLUE, GREEN, GREEN], lw=1.2)
    for q, v in zip(bb, vals):
        ax.text(q.get_x() + q.get_width() / 2, v + 1, f"{v:.2f}%", ha="center", fontsize=9)
    ax.axhline(50, color=GRAY, ls="--", lw=1)
    ax.set_xticks(range(5), labs, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("勝つ割合（%）")
    ax.set_title(f"大会1でよかった5人の勝つ割合（{R:,}回の平均）")
    save(fig, "a1622_top5_bars.png", SRC)

    # 図2：下がった分の内訳（記録20回・5人）
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    sub = rob[(rob.records == 20) & (rob.top_k == 5)].sort_values("delta")
    x = np.arange(len(sub))
    b1 = ax.bar(x, sub.drop_luck_pt, color=BLUE, label="平均へ戻った分（大会1の実際−見込み）")
    b2 = ax.bar(x, sub.drop_cut_pt, bottom=sub.drop_luck_pt, color=ORANGE, label="ハンデを減らした分（見込みの差）")
    for i, (l, c) in enumerate(zip(sub.drop_luck_pt, sub.drop_cut_pt)):
        ax.text(i, l / 2, f"{l:.2f}", ha="center", va="center", color="white", fontsize=9)
        if c > 0.8:
            ax.text(i, l + c / 2, f"{c:.2f}", ha="center", va="center", color="white", fontsize=9)
        ax.text(i, l + c + 0.4, f"計{l + c:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{d}点" for d in sub.delta])
    ax.set_ylim(0, (sub.drop_luck_pt + sub.drop_cut_pt).max() * 1.3)
    ax.set_xlabel("よかった5人のハンデを減らす点（記録20回）")
    ax.set_ylabel("大会1から大会2への下がり（ポイント）")
    ax.set_title(f"よかった5人の勝つ割合の下がりの内訳（各{R_ROB}回）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1622_drop_parts.png", SRC)

    # 図3：確かめ（ハンデの外れの分と、減らしたあとに残る分）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for n, col in [(10, ORANGE), (20, BLUE), (40, GREEN)]:
        s = rob[(rob.records == n) & (rob.top_k == 5)].sort_values("delta")
        ax.plot(s.delta, s.left_after_cut_pt, marker="o", color=col, label=f"記録{n}回・5人")
        s = rob[(rob.records == n) & (rob.top_k == 10)].sort_values("delta")
        ax.plot(s.delta, s.left_after_cut_pt, marker="s", ls="--", color=col, label=f"記録{n}回・10人")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xlabel("よかった人のハンデを減らす点")
    ax.set_ylabel("大会2の見込みの勝つ割合−50%（ポイント）")
    ax.set_title(f"大会2でよかった人に残る有利・不利の見込み（各{R_ROB}回）")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "a1622_grid.png", SRC)

    with open(RES / "a1622_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_js, fp, ensure_ascii=False, indent=1)
    print(json.dumps(main_js, ensure_ascii=False, indent=1))
    print(rob[["records", "delta", "top_k", "t1", "e1", "t2_same", "t2_cut", "e2_cut", "drop_luck_pt", "drop_cut_pt",
               "share_cut_pct", "handicap_error_part_pt", "left_after_cut_pt", "share_dropped_cut_pct", "share_dropped_same_pct"]].to_string())
    print(f"{time.time() - T0:.1f} sec")


if __name__ == "__main__":
    main()
