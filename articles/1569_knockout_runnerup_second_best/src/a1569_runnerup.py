"""1569 準優勝のチームは、本当に2番目に強いチームか（勝ち抜き戦）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1569
SRC = "出典：架空の大人の大会16チーム（作成者が乱数で作成、seed 1569）"
N_TEAM, SPREAD, REPS = 16, 0.6, 20000
ROUND_NAMES = ["1回戦", "準々決勝", "準決勝", "決勝", "優勝"]


def dfround(df, k=2):
    """表の丸め（json と同じ Python の round を使う）"""
    return df.apply(lambda c: c.map(lambda v: round(float(v), k)) if c.dtype.kind == "f" else c)


def p_win(d):
    return 1 / (1 + np.exp(-d))


def run(rng, spread, reps, seeded=False):
    """くじ（または本当の強さの1〜4位だけシード）の1回負けたら終わりの16チームの大会を reps 回。
    返す：強さ S、本当の順位 rank（0=いちばん強い）、各チームの終わった回 out（0=1回戦で負け…4=優勝）、
    各チームを負かした相手 beaten_by（優勝は -1）、枠の並び order"""
    S = rng.normal(0, spread, (reps, N_TEAM))
    rank = np.argsort(np.argsort(-S, axis=1), axis=1)  # チームごとの順位
    if not seeded:
        order = np.argsort(rng.random((reps, N_TEAM)), axis=1)  # 枠→チーム
    else:
        order = seeded_order(rng, rank)
    rows = np.arange(reps)[:, None]
    out = np.full((reps, N_TEAM), 4)
    beaten_by = np.full((reps, N_TEAM), -1)
    idx = order.copy()
    r = 0
    while idx.shape[1] > 1:
        a, b = idx[:, 0::2], idx[:, 1::2]
        win_a = rng.random(a.shape) < p_win(S[rows, a] - S[rows, b])
        w = np.where(win_a, a, b)
        l = np.where(win_a, b, a)
        out[rows, l] = r
        beaten_by[rows, l] = w
        idx = w
        r += 1
    return S, rank, out, beaten_by, order


def seeded_order(rng, rank):
    """本当の強さの1位を枠0〜3の山、2位を12〜15の山、3位・4位を残りの2つの山にくじで置き、残り12チームはくじ"""
    reps = rank.shape[0]
    order = np.empty((reps, N_TEAM), dtype=int)
    by_rank = np.argsort(rank, axis=1)  # 順位→チーム
    for i in range(reps):
        slots = np.arange(16)
        s1 = rng.integers(0, 4)
        s2 = 12 + rng.integers(0, 4)
        q = rng.permutation([1, 2])
        s3 = 4 * q[0] + rng.integers(0, 4)
        s4 = 4 * q[1] + rng.integers(0, 4)
        used = [s1, s2, s3, s4]
        rest = rng.permutation(np.setdiff1d(slots, used))
        order[i, used] = by_rank[i, :4]
        order[i, rest] = by_rank[i, 4:]
    return order


def summarize(S, rank, out, beaten_by, order):
    reps = S.shape[0]
    rows = np.arange(reps)
    by_rank = np.argsort(rank, axis=1)
    t1, t2 = by_rank[:, 0], by_rank[:, 1]
    runner = np.argmax(out == 3, axis=1)
    champ = np.argmax(out == 4, axis=1)
    ru_rank = rank[rows, runner] + 1
    ch_rank = rank[rows, champ] + 1
    # 1位と2位が同じ半分（枠0〜7 か 8〜15）にいるか
    pos = np.argsort(order, axis=1)  # チーム→枠
    same_half = (pos[rows, t1] // 8) == (pos[rows, t2] // 8)
    out2 = out[rows, t2]
    by2 = beaten_by[rows, t2]
    lost2 = out2 < 4
    by_top1 = lost2 & (by2 == t1)
    # 1位と2位が当たれる回（同じ枠の組になる最初の回）
    meet_round = np.zeros(reps, dtype=int)
    p1, p2 = pos[rows, t1], pos[rows, t2]
    for r in range(4):
        m = (p1 >> (r + 1)) == (p2 >> (r + 1))
        meet_round = np.where((meet_round == 0) & m, r + 1, meet_round)
    meet_round -= 1  # 0=1回戦…3=決勝
    final_12 = ((champ == t1) & (runner == t2)) | ((champ == t2) & (runner == t1))
    res = {
        "runnerup_is_rank2_pct": 100 * np.mean(ru_rank == 2),
        "runnerup_is_rank1_pct": 100 * np.mean(ru_rank == 1),
        "runnerup_rank_le3_pct": 100 * np.mean(ru_rank <= 3),
        "runnerup_rank_mean": float(np.mean(ru_rank)),
        "champion_is_rank1_pct": 100 * np.mean(ch_rank == 1),
        "champion_rank_mean": float(np.mean(ch_rank)),
        "final_is_rank1_vs_rank2_pct": 100 * np.mean(final_12),
        "rank1_rank2_same_half_pct": 100 * np.mean(same_half),
        "runnerup_is_rank2_when_diff_half_pct": 100 * np.mean(ru_rank[~same_half] == 2),
        "runnerup_is_rank2_when_same_half_pct": 100 * np.mean(ru_rank[same_half] == 2),
        "rank2_out_round_pct": {ROUND_NAMES[r]: 100 * np.mean(out2 == r) for r in range(5)},
        "rank2_lost_to_rank1_pct_of_all": 100 * np.mean(by_top1),
        "rank2_lost_to_rank1_pct_of_losses": 100 * np.mean(by_top1[lost2]),
        "rank2_lost_to_rank3plus_pct_of_all": 100 * np.mean(lost2 & ~by_top1),
        "rank2_reach_final_pct": 100 * np.mean(out2 >= 3),
        "rank2_reach_final_when_diff_half_pct": 100 * np.mean(out2[~same_half] >= 3),
        "meet_round_possible_pct": {ROUND_NAMES[r]: 100 * np.mean(meet_round == r) for r in range(4)},
        "rank2_out_round_pct_by_who": {},
        "runnerup_rank_dist_pct": {int(k): 100 * np.mean(ru_rank == k) for k in range(1, 17)},
    }
    for r in range(4):
        m = out2 == r
        res["rank2_out_round_pct_by_who"][ROUND_NAMES[r]] = {
            "by_rank1": 100 * np.mean(m & by_top1), "by_rank3plus": 100 * np.mean(m & ~by_top1)}
    return res


def rnd(x, k=2):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


rng = np.random.default_rng(SEED)
S, rank, out, beaten_by, order = run(rng, SPREAD, REPS)
base = summarize(S, rank, out, beaten_by, order)
# 1位と2位の強さの差ごと
rows = np.arange(REPS)
srt = -np.sort(-S, axis=1)
gap12 = srt[:, 0] - srt[:, 1]
gap23 = srt[:, 1] - srt[:, 2]
by_rank = np.argsort(rank, axis=1)
runner = np.argmax(out == 3, axis=1)
gap_rows = []
for lo, hi, lab in [(0, 0.1, "0.1未満"), (0.1, 0.25, "0.1〜0.25"), (0.25, 0.5, "0.25〜0.5"), (0.5, 9, "0.5以上")]:
    m = (gap23 >= lo) & (gap23 < hi)
    gap_rows.append({"gap_rank2_minus_rank3": lab, "share_pct": 100 * m.mean(),
                     "runnerup_is_rank2_pct": 100 * np.mean(rank[rows, runner][m] == 1),
                     "rank2_reach_final_pct": 100 * np.mean(out[rows, by_rank[:, 1]][m] >= 3)})
gap_df = dfround(pd.DataFrame(gap_rows), 2)
gap_df.to_csv(RES / "by_gap_2_3.csv", index=False)

# 確かめ：強さの差の大きさ・本当の強さでシード
sens = []
for i, sp in enumerate([0.3, 0.6, 1.0, 1.5, 3.0]):
    for seeded in (False, True):
        r2 = np.random.default_rng(SEED * 10 + i * 2 + int(seeded))
        n = REPS if not seeded else 10000
        s = summarize(*run(r2, sp, n, seeded))
        od = s["rank2_out_round_pct"]
        lost_rounds = {k: v for k, v in od.items() if k != "優勝"}
        sens.append({"spread": sp, "bracket": "本当の強さの1〜4位をシード" if seeded else "くじ", "reps": n,
                     "runnerup_is_rank2_pct": s["runnerup_is_rank2_pct"],
                     "champion_is_rank1_pct": s["champion_is_rank1_pct"],
                     "rank2_reach_final_pct": s["rank2_reach_final_pct"],
                     "rank2_out_r1_pct": od["1回戦"], "rank2_out_qf_pct": od["準々決勝"],
                     "rank2_out_sf_pct": od["準決勝"], "rank2_out_final_pct": od["決勝"], "rank2_win_pct": od["優勝"],
                     "rank2_most_common_loss_round": max(lost_rounds, key=lost_rounds.get),
                     "rank2_lost_to_rank1_pct_of_losses": s["rank2_lost_to_rank1_pct_of_losses"]})
sens_df = dfround(pd.DataFrame(sens), 2)
sens_df.to_csv(RES / "sensitivity.csv", index=False)

# 式：1位と2位が当たれる回（くじ、作りどおり）
formula_meet = {"1回戦": 100 / 15, "準々決勝": 200 / 15, "準決勝": 400 / 15, "決勝": 800 / 15}

main = {"setup": {"teams": N_TEAM, "strength_sd": SPREAD, "reps": REPS, "bracket": "くじ", "seed": SEED},
        "base": rnd(base),
        "formula_meet_round_pct": rnd(formula_meet),
        "formula_same_half_pct": round(700 / 15, 2),
        "ref_829_champion_rank_pct": {"1位": 25.4, "2位": 16.6, "3位": 11.9}}
# 2位の負けた回（表）
od = dfround(pd.DataFrame([{"round": k, "rank2_out_pct": base["rank2_out_round_pct"][k],
                    "by_rank1_pct": base["rank2_out_round_pct_by_who"].get(k, {}).get("by_rank1", np.nan),
                    "by_rank3plus_pct": base["rank2_out_round_pct_by_who"].get(k, {}).get("by_rank3plus", np.nan),
                    "possible_meet_rank1_pct": base["meet_round_possible_pct"].get(k, np.nan),
                    "formula_meet_rank1_pct": formula_meet.get(k, np.nan)} for k in ROUND_NAMES]), 2)
od.to_csv(RES / "rank2_out_round.csv", index=False)
rd = dfround(pd.DataFrame([{"true_rank": k, "runnerup_pct": base["runnerup_rank_dist_pct"][k],
                    "champion_pct": 100 * np.mean(rank[rows, np.argmax(out == 4, axis=1)] + 1 == k)} for k in range(1, 17)]), 2)
rd.to_csv(RES / "runnerup_rank_dist.csv", index=False)

# データ：はじめの200大会
recs = []
for i in range(200):
    for t in range(N_TEAM):
        recs.append({"tournament": i + 1, "team": t + 1, "slot": int(np.argsort(order[i])[t]) + 1,
                     "strength": round(float(S[i, t]), 4), "true_rank": int(rank[i, t]) + 1,
                     "out_round": ROUND_NAMES[out[i, t]],
                     "beaten_by_team": int(beaten_by[i, t]) + 1 if beaten_by[i, t] >= 0 else ""})
pd.DataFrame(recs).to_csv(DATA / "first200_tournaments.csv", index=False)

# 図1：準優勝の本当の順位
fig, ax = plt.subplots(figsize=(8, 4.2))
x = rd["true_rank"].values
ax.bar(x - 0.2, rd["runnerup_pct"], 0.4, color=BLUE, label="準優勝のチーム")
ax.bar(x + 0.2, rd["champion_pct"], 0.4, color=LIGHT, label="優勝のチーム")
for xi, v in zip(x[:3], rd["runnerup_pct"].values[:3]):
    ax.text(xi - 0.2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, color=BLUE, rotation=90)
ax.set_xticks(x)
ax.set_xlabel("そのチームの本当の強さの順位（16チーム中）")
ax.set_ylabel("2万大会のうちの割合（%）")
ax.set_ylim(0, max(rd["champion_pct"].max(), rd["runnerup_pct"].max()) * 1.2)
ax.set_title("準優勝のチームの本当の順位（くじの組み合わせ、強さの標準偏差0.6）")
ax.legend(frameon=False)
save(fig, "a1569_runnerup_rank.png", SRC)

# 図2：2番目に強いチームが負けた回
fig, ax = plt.subplots(figsize=(8, 4.2))
lab = ROUND_NAMES[:4]
v1 = [base["rank2_out_round_pct_by_who"][k]["by_rank1"] for k in lab]
v3 = [base["rank2_out_round_pct_by_who"][k]["by_rank3plus"] for k in lab]
xx = np.arange(4)
ax.bar(xx, v3, 0.55, color=ORANGE, label="3番目以下のチームに負けた")
ax.bar(xx, v1, 0.55, bottom=v3, color=BLUE, label="いちばん強いチームに負けた")
for xi, a, b in zip(xx, v3, v1):
    ax.text(xi, a + b + 0.6, f"計{a + b:.2f}%", ha="center", fontsize=9)
ax.set_xticks(xx)
ax.set_xticklabels(lab)
ax.set_ylabel("2万大会のうちの割合（%）")
ax.set_ylim(0, max(np.array(v1) + np.array(v3)) * 1.2)
ax.set_title(f"2番目に強いチームが負けた回（優勝は{base['rank2_out_round_pct']['優勝']:.2f}%）")
ax.legend(frameon=False, loc="upper right")
save(fig, "a1569_rank2_out_round.png", SRC)

# 図3：強さの差の大きさで
fig, ax = plt.subplots(figsize=(8, 4.2))
sd = sens_df[sens_df["bracket"] == "くじ"]
ss = sens_df[sens_df["bracket"] != "くじ"]
ax.plot(sd["spread"], sd["runnerup_is_rank2_pct"], "o-", color=BLUE, label="準優勝が2番目に強いチーム（くじ）")
ax.plot(ss["spread"], ss["runnerup_is_rank2_pct"], "s--", color=GREEN, label="同（本当の強さの1〜4位をシード）")
ax.plot(sd["spread"], sd["champion_is_rank1_pct"], "o-", color=GRAY, label="優勝がいちばん強いチーム（くじ）")
for xs, ys in zip(sd["spread"], sd["runnerup_is_rank2_pct"]):
    ax.text(xs, ys - 4.5, f"{ys:.2f}%", ha="center", fontsize=8.5, color=BLUE)
ax.axhline(800 / 15, color=INK, lw=0.8, ls=":")
ax.text(0.25, 800 / 15 + 1.2, "くじで1位と2位が別の半分に入る割合 53.33%（式どおり）", ha="left", fontsize=8.5)
ax.set_xlabel("チームの強さの標準偏差（基本0.6）")
ax.set_ylabel("割合（%）")
ax.set_ylim(0, 100)
ax.set_title("強さの差の置き方を変えると（くじは各2万大会、シードは各1万大会）")
ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 1.0))
save(fig, "a1569_spread.png", SRC)

with open(RES / "a1569_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps(main["base"], ensure_ascii=False, indent=1))
print(gap_df)
print(sens_df.to_string())
print("sec", round(time.time() - T0, 1))
