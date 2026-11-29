"""1570 3位を決める試合をしないとき、準決勝で負けた2チームのどちらが強いか（勝ち抜き戦）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1570
SRC = "出典：架空の大人の大会16チーム（作成者が乱数で作成、seed 1570）"
N_TEAM, SPREAD, REPS = 16, 0.6, 20000


def dfround(df, k=2):
    """表の丸め（json と同じ Python の round を使う）"""
    return df.apply(lambda c: c.map(lambda v: round(float(v), k)) if c.dtype.kind == "f" else c)


def p_win(d):
    return 1 / (1 + np.exp(-d))


def run(rng, spread, reps):
    """くじの組み合わせの1回負けたら終わりの16チームの大会。
    返す：S、準決勝で優勝チームに負けたチーム A、準優勝チームに負けたチーム B、優勝 C、準優勝 R、
    3位を決める試合をしたときの勝者（A か B）"""
    S = rng.normal(0, spread, (reps, N_TEAM))
    order = np.argsort(rng.random((reps, N_TEAM)), axis=1)
    rows = np.arange(reps)[:, None]
    idx = order.copy()
    while idx.shape[1] > 2:  # 準決勝まで
        a, b = idx[:, 0::2], idx[:, 1::2]
        if idx.shape[1] == 4:
            sf_a, sf_b = a, b
        w = np.where(rng.random(a.shape) < p_win(S[rows, a] - S[rows, b]), a, b)
        idx = w
    r = np.arange(reps)
    f1, f2 = idx[:, 0], idx[:, 1]
    win1 = rng.random(reps) < p_win(S[r, f1] - S[r, f2])
    C = np.where(win1, f1, f2)
    R = np.where(win1, f2, f1)
    # 準決勝の負け：枠の前半の準決勝の負けは f1 に負けた
    l1 = np.where(sf_a[:, 0] == f1, sf_b[:, 0], sf_a[:, 0])
    l2 = np.where(sf_a[:, 1] == f2, sf_b[:, 1], sf_a[:, 1])
    A = np.where(win1, l1, l2)  # 優勝したチームに負けた
    B = np.where(win1, l2, l1)  # 準優勝のチームに負けた
    third = np.where(rng.random(reps) < p_win(S[r, A] - S[r, B]), A, B)
    return S, A, B, C, R, third


def summarize(S, A, B, C, R, third):
    r = np.arange(S.shape[0])
    rank = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
    sA, sB = S[r, A], S[r, B]
    a_str = sA > sB
    champ_stronger = S[r, C] > S[r, R]
    t_str = S[r, third] == np.maximum(sA, sB)
    p3 = p_win(np.abs(sA - sB))  # 3位を決める試合で強い方が勝つ確率（式）
    gap = np.abs(sA - sB)
    return {
        "rule_correct_pct": 100 * a_str.mean(),
        "third_place_match_correct_pct": 100 * t_str.mean(),
        "third_place_match_correct_formula_pct": 100 * p3.mean(),
        "rule_agrees_with_match_pct": 100 * np.mean(third == A),
        "champion_is_stronger_finalist_pct": 100 * champ_stronger.mean(),
        "champion_is_weaker_finalist_pct": 100 * (~champ_stronger).mean(),
        "rule_correct_when_champion_stronger_pct": 100 * a_str[champ_stronger].mean(),
        "rule_correct_when_champion_weaker_pct": 100 * a_str[~champ_stronger].mean(),
        "A_true_rank_mean": float(rank[r, A].mean()), "B_true_rank_mean": float(rank[r, B].mean()),
        "A_strength_mean": float(sA.mean()), "B_strength_mean": float(sB.mean()),
        "gap_abs_mean": float(gap.mean()), "gap_abs_median": float(np.median(gap)),
        "gap_lt_0_2_pct": 100 * np.mean(gap < 0.2),
        "A_in_true_top4_pct": 100 * np.mean(rank[r, A] <= 4), "B_in_true_top4_pct": 100 * np.mean(rank[r, B] <= 4),
        "true_rank3_is_A_pct": 100 * np.mean(rank[r, A] == 3), "true_rank3_is_B_pct": 100 * np.mean(rank[r, B] == 3),
        "stronger_loser_is_true_top3_pct": 100 * np.mean(np.minimum(rank[r, A], rank[r, B]) <= 3),
        "ab_rank_le4_both_pct": 100 * np.mean((rank[r, A] <= 4) & (rank[r, B] <= 4)),
    }


def rnd(x, k=2):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


rng = np.random.default_rng(SEED)
S, A, B, C, R, third = run(rng, SPREAD, REPS)
base = summarize(S, A, B, C, R, third)
r = np.arange(REPS)
gap = np.abs(S[r, A] - S[r, B])
a_str = S[r, A] > S[r, B]
t_str = S[r, third] == np.maximum(S[r, A], S[r, B])
gap_rows = []
for lo, hi, lab in [(0, 0.2, "0.2未満"), (0.2, 0.5, "0.2〜0.5"), (0.5, 1.0, "0.5〜1.0"), (1.0, 99, "1.0以上")]:
    m = (gap >= lo) & (gap < hi)
    gap_rows.append({"gap_between_losers": lab, "share_pct": 100 * m.mean(),
                     "rule_correct_pct": 100 * a_str[m].mean(), "match_correct_pct": 100 * t_str[m].mean()})
gap_df = dfround(pd.DataFrame(gap_rows), 2)
gap_df.to_csv(RES / "by_gap.csv", index=False)

sens = []
for i, sp in enumerate([0.1, 0.3, 0.6, 1.0, 1.5, 3.0]):
    s = summarize(*run(np.random.default_rng(SEED * 10 + i), sp, REPS))
    sens.append({"spread": sp, "rule_correct_pct": s["rule_correct_pct"],
                 "third_place_match_correct_pct": s["third_place_match_correct_pct"],
                 "third_place_match_correct_formula_pct": s["third_place_match_correct_formula_pct"],
                 "match_sim_minus_formula_pt": s["third_place_match_correct_pct"] - s["third_place_match_correct_formula_pct"],
                 "champion_is_stronger_finalist_pct": s["champion_is_stronger_finalist_pct"],
                 "rule_correct_when_champion_stronger_pct": s["rule_correct_when_champion_stronger_pct"],
                 "rule_correct_when_champion_weaker_pct": s["rule_correct_when_champion_weaker_pct"]})
sens_df = dfround(pd.DataFrame(sens), 2)
sens_df.to_csv(RES / "sensitivity.csv", index=False)

big = summarize(*run(np.random.default_rng(SEED * 100), SPREAD, 200000))
big_rule = big["rule_correct_pct"]
se = 100 * np.sqrt(0.25 / 200000)
check_200k = {"reps": 200000, "rule_correct_pct": big_rule, "rule_correct_95pct_low": big_rule - 1.96 * se,
              "rule_correct_95pct_high": big_rule + 1.96 * se,
              "third_place_match_correct_pct": big["third_place_match_correct_pct"],
              "rule_correct_when_champion_stronger_pct": big["rule_correct_when_champion_stronger_pct"],
              "rule_correct_when_champion_weaker_pct": big["rule_correct_when_champion_weaker_pct"]}
se2 = 100 * np.sqrt(0.25 / REPS)
main = {"setup": {"teams": N_TEAM, "strength_sd": SPREAD, "reps": REPS, "bracket": "くじ", "seed": SEED},
        "base": rnd(base), "coin_pct": 50.0, "ref_1569_runnerup_is_rank2_pct": 11.43,
        "base_rule_95pct_range": rnd({"low": base["rule_correct_pct"] - 1.96 * se2, "high": base["rule_correct_pct"] + 1.96 * se2,
                                      "half_width_pt": 1.96 * se2}),
        "check_200k": rnd(check_200k)}
with open(RES / "a1570_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

rank = np.argsort(np.argsort(-S, axis=1), axis=1) + 1
pd.DataFrame({"tournament": np.arange(1, 1001), "champion_strength": S[r, C][:1000].round(4),
              "runnerup_strength": S[r, R][:1000].round(4),
              "lost_to_champion_strength": S[r, A][:1000].round(4), "lost_to_champion_true_rank": rank[r, A][:1000],
              "lost_to_runnerup_strength": S[r, B][:1000].round(4), "lost_to_runnerup_true_rank": rank[r, B][:1000],
              "third_place_match_winner": np.where(third == A, "lost_to_champion", "lost_to_runnerup")[:1000]}
             ).to_csv(DATA / "first1000_semifinal_losers.csv", index=False)

# 図1：当たる割合の比べ
fig, ax = plt.subplots(figsize=(8, 4.2))
labs = ["くじ（コインを投げる）", "「優勝したチームに\n負けたほう」を強いと見る", "3位を決める試合を\n1試合したときの勝者"]
vals = [50.0, base["rule_correct_pct"], base["third_place_match_correct_pct"]]
cols = [GRAY, BLUE, GREEN]
ax.barh(labs[::-1], vals[::-1], color=cols[::-1], height=0.55)
for i, v in enumerate(vals[::-1]):
    ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=10)
ax.set_xlim(0, 100)
ax.set_xlabel("準決勝で負けた2チームのうち、本当に強いほうを当てた割合（%）")
ax.set_title("準決勝で負けた2チームのどちらが強いか（2万大会）")
save(fig, "a1570_compare.png", SRC)

# 図2：2チームの強さの差ごと
fig, ax = plt.subplots(figsize=(8, 4.2))
xx = np.arange(len(gap_df))
ax.bar(xx - 0.2, gap_df["rule_correct_pct"], 0.4, color=BLUE, label="「優勝したチームに負けたほう」")
ax.bar(xx + 0.2, gap_df["match_correct_pct"], 0.4, color=GREEN, label="3位を決める試合の勝者")
for xi, a, b in zip(xx, gap_df["rule_correct_pct"], gap_df["match_correct_pct"]):
    ax.text(xi - 0.2, a + 1, f"{a:.2f}", ha="center", fontsize=8)
    ax.text(xi + 0.2, b + 1, f"{b:.2f}", ha="center", fontsize=8)
ax.axhline(50, color=INK, lw=0.8, ls=":")
ax.set_xticks(xx)
ax.set_xticklabels([f"{g}\n（{s:.2f}%の大会）" for g, s in zip(gap_df["gap_between_losers"], gap_df["share_pct"])])
ax.set_xlabel("準決勝で負けた2チームの本当の強さの差")
ax.set_ylabel("強いほうを当てた割合（%）")
ax.set_ylim(0, 100)
ax.set_title("2チームの強さの差ごとの当たり")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "a1570_by_gap.png", SRC, y=-0.08)

# 図3：強さの差の置き方
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(sens_df["spread"], sens_df["rule_correct_pct"], "o-", color=BLUE, label="「優勝したチームに負けたほう」")
ax.plot(sens_df["spread"], sens_df["third_place_match_correct_pct"], "s-", color=GREEN, label="3位を決める試合の勝者")
for xs, ys in zip(sens_df["spread"], sens_df["rule_correct_pct"]):
    ax.text(xs, ys - 5, f"{ys:.2f}", ha="center", fontsize=8.5, color=BLUE)
ax.axhline(50, color=INK, lw=0.8, ls=":")
ax.set_xlabel("チームの強さの標準偏差（基本0.6）")
ax.set_ylabel("強いほうを当てた割合（%）")
ax.set_ylim(0, 100)
ax.set_title("強さの差の置き方を変えると（各2万大会）")
ax.legend(frameon=False, loc="lower right", fontsize=9)
save(fig, "a1570_spread.png", SRC)

print(json.dumps(main["base"], ensure_ascii=False, indent=1))
print(gap_df.to_string())
print(sens_df.to_string())
print(main["check_200k"], main["base_rule_95pct_range"])
print("sec", round(time.time() - T0, 1))
