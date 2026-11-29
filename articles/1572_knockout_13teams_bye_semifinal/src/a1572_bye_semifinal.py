"""1572 参加13チームで3チームだけ1回戦のない枠に入るとき、準決勝に残る割合は何倍になるか（勝ち抜き戦）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK
from knockout import play_bracket, true_rank

SEED = 1572
N = 20000
SRC = "出典：架空の大会（作成者が乱数で作成、seed 1572）"
EMPTY = {12: [1, 5, 9, 13], 13: [1, 5, 9], 14: [1, 9], 15: [1]}  # 空きの枠（その相手の枠が1回戦のない枠）


def run(n_teams, sd, n, rng):
    empty = EMPTY[n_teams]
    bye_slots = [e - 1 for e in empty]
    open_slots = np.array([s for s in range(16) if s not in empty])
    strength = rng.normal(0.0, sd, size=(n, n_teams))
    perm = np.argsort(rng.random((n, n_teams)), axis=1)  # くじ：チーム perm[:, k] を open_slots[k] へ
    slots = -np.ones((n, 16), dtype=int)
    slots[:, open_slots] = perm
    rounds = play_bracket(slots, strength, rng)
    rows = np.arange(n)[:, None]
    slot_of = np.empty((n, n_teams), dtype=int)
    slot_of[rows, perm] = open_slots[None, :]
    bye = np.isin(slot_of, bye_slots)
    # 準決勝に残った＝2回目の勝者（4チーム）
    sf = np.zeros((n, n_teams), dtype=bool)
    sf[rows, rounds[1][2]] = True
    champ = np.zeros((n, n_teams), dtype=bool)
    champ[rows, rounds[3][2]] = True
    # 1回戦を勝った（1回戦の試合をしたチームのうち）
    r1w = np.zeros((n, n_teams), dtype=bool)
    a, b, w, played = rounds[0]
    wp = np.where(played, w, -1)
    for k in range(wp.shape[1]):
        m = wp[:, k] >= 0
        r1w[np.nonzero(m)[0], wp[m, k]] = True
    section_full = np.zeros((n, n_teams), dtype=bool)  # 4チームの山にいる
    full_sections = [q for q in range(4) if not any(e // 4 == q for e in empty)]
    for q in full_sections:
        section_full |= (slot_of // 4 == q)
    return dict(strength=strength, rank=true_rank(strength), bye=bye, sf=sf, champ=champ, r1w=r1w,
                slot_of=slot_of, section_full=section_full)


def pct(x):
    return round(float(np.mean(x)) * 100, 2)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    T = 13
    r = run(T, 0.6, N, rng)
    rank, bye, sf, champ, r1w = r["rank"], r["bye"], r["sf"], r["champ"], r["r1w"]

    rows = []
    for k in range(1, T + 1):
        m = rank == k
        mb, mn = m & bye, m & ~bye
        psb, psn = sf[mb].mean(), sf[mn].mean()
        pw = r1w[mn].mean()
        rows.append(dict(rank=k, n_bye=int(mb.sum()), n_r1=int(mn.sum()),
                         sf_bye_pct=round(psb * 100, 2), sf_r1_pct=round(psn * 100, 2),
                         ratio=round(psb / psn, 4),
                         r1_win_pct=round(pw * 100, 2), inv_r1_win=round(1 / pw, 4),
                         champ_bye_pct=round(champ[mb].mean() * 100, 2), champ_r1_pct=round(champ[mn].mean() * 100, 2),
                         champ_ratio=round(champ[mb].mean() / champ[mn].mean(), 4)))
    by_rank = pd.DataFrame(rows)
    by_rank.to_csv(RES / "by_rank.csv", index=False)

    # 1回戦から出るチーム：1回戦のないチームと同じ山（3チームの山）か、4チームの山か
    nb = ~bye
    in3 = nb & ~r["section_full"]
    in4 = nb & r["section_full"]
    overall = dict(sf_bye_pct=pct(sf[bye]), sf_r1_pct=pct(sf[nb]),
                   ratio=round(sf[bye].mean() / sf[nb].mean(), 4),
                   sf_r1_in_3team_section_pct=pct(sf[in3]), sf_r1_in_4team_section_pct=pct(sf[in4]),
                   champ_bye_pct=pct(champ[bye]), champ_r1_pct=pct(champ[nb]),
                   champ_ratio=round(champ[bye].mean() / champ[nb].mean(), 4),
                   top1_bye_pct=pct(bye[rank == 1]),
                   sf_bye_teams_mean=round(float((sf & bye).sum(axis=1).mean()), 4),
                   sf_r1_teams_mean=round(float((sf & nb).sum(axis=1).mean()), 4))
    # 1回戦から出るチームで、同じ順位でも3チームの山と4チームの山とで
    sec_rows = []
    for k in [1, 4, 7, 10, 13]:
        m = rank == k
        sec_rows.append(dict(rank=k, sf_r1_in_3team_section_pct=pct(sf[m & in3]), sf_r1_in_4team_section_pct=pct(sf[m & in4])))
    pd.DataFrame(sec_rows).to_csv(RES / "r1_by_section_type.csv", index=False)

    # 確かめ：強さの標準偏差 × チームの数
    rob = []
    for T2 in [12, 13, 14, 15]:
        for sd in [0.0, 0.3, 0.6, 1.0]:
            rr = run(T2, sd, N, rng)
            b2, s2 = rr["bye"], rr["sf"]
            row = dict(n_teams=T2, n_bye_slots=16 - T2, sd=sd,
                       sf_bye_pct=pct(s2[b2]), sf_r1_pct=pct(s2[~b2]), ratio=round(s2[b2].mean() / s2[~b2].mean(), 4))
            if sd > 0:
                z = rr["strength"] / sd
                for name, m in [("strong", z >= 1.0), ("middle", np.abs(z) < 0.5), ("weak", z <= -1.0)]:
                    row[f"ratio_{name}"] = round(s2[m & b2].mean() / s2[m & ~b2].mean(), 4)
            rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # data：最初の200大会
    k = 200
    d = pd.DataFrame(dict(tournament=np.repeat(np.arange(1, k + 1), T), team=np.tile(np.arange(1, T + 1), k),
                          strength=np.round(r["strength"][:k].ravel(), 4), rank=rank[:k].ravel(),
                          slot=r["slot_of"][:k].ravel() + 1, no_first_round=bye[:k].ravel().astype(int),
                          reached_semifinal=sf[:k].ravel().astype(int), champion=champ[:k].ravel().astype(int)))
    d.to_csv(DATA / "first200_tournaments.csv", index=False)

    main_json = dict(seed=SEED, tournaments=N, n_teams=T, strength_sd=0.6, empty_slots=[e + 1 for e in EMPTY[13]],
                     overall=overall,
                     ratio_rank1=by_rank.loc[0, "ratio"], ratio_rank7=by_rank.loc[6, "ratio"], ratio_rank13=by_rank.loc[12, "ratio"],
                     ratio_min=float(by_rank["ratio"].min()), ratio_max=float(by_rank["ratio"].max()),
                     robust_ratio_strong_range=[float(rob["ratio_strong"].min()), float(rob["ratio_strong"].max())],
                     robust_ratio_weak_range=[float(rob["ratio_weak"].min()), float(rob["ratio_weak"].max())],
                     run_sec=None)

    # 図1：順位ごとの準決勝に残る割合
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    x = by_rank["rank"].values
    ax.bar(x - 0.2, by_rank["sf_bye_pct"], 0.4, color=ORANGE, label="1回戦のない枠")
    ax.bar(x + 0.2, by_rank["sf_r1_pct"], 0.4, color=BLUE, label="1回戦から出る枠")
    ax.set_xticks(x); ax.set_xlabel("本当の強さの順位（13チーム中）"); ax.set_ylabel("準決勝に残った割合（%）")
    ax.set_ylim(0, 100); ax.legend(frameon=False)
    ax.set_title("13チーム・3チームが1回戦のない枠：順位ごとの準決勝に残った割合")
    save(fig, "a1572_sf_by_rank.png", SRC + "　各2万大会")

    # 図2：倍率と 1÷（1回戦を勝った割合）
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(x, by_rank["ratio"], 0.6, color=ORANGE, label="準決勝に残った割合の比（1回戦なし÷1回戦から）")
    ax.plot(x, by_rank["inv_r1_win"], "o-", color=INK, ms=4, label="1÷（1回戦から出て1回戦を勝った割合）")
    ax.axhline(overall["ratio"], color=GRAY, ls="--", lw=1)
    ax.text(0.6, overall["ratio"] + 0.05, f"全チームをまとめた比 {overall['ratio']}倍", va="bottom", ha="left", fontsize=9, color=GRAY)
    ax.set_xticks(x); ax.set_xlabel("本当の強さの順位（13チーム中）"); ax.set_ylabel("倍")
    ax.set_ylim(0, max(by_rank["ratio"].max(), by_rank["inv_r1_win"].max()) * 1.15); ax.legend(frameon=False, loc="upper left")
    ax.set_title("1回戦のない枠の有利は、強さの順位で何倍か")
    save(fig, "a1572_ratio_by_rank.png", SRC + "　各2万大会")

    # 図3：確かめ（13チーム、強さの標準偏差）
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), sharey=True)
    sub = rob[rob["sd"] > 0]
    for ax, (col, lab) in zip(axes, [("ratio_strong", "強い（標準偏差の+1倍以上）"), ("ratio_middle", "中くらい（±0.5倍の中）"), ("ratio_weak", "弱い（−1倍以下）")]):
        for j, sd in enumerate([0.3, 0.6, 1.0]):
            s = sub[sub["sd"] == sd]
            ax.bar(np.arange(4) + (j - 1) * 0.27, s[col], 0.27, color=[BLUE, ORANGE, GRAY][j], label=f"強さの標準偏差 {sd}")
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["12", "13", "14", "15"]); ax.set_xlabel("参加チームの数")
        ax.set_title(lab, fontsize=11)
    axes[0].set_ylabel("準決勝に残った割合の比（倍）"); axes[0].set_ylim(0, sub[["ratio_strong", "ratio_middle", "ratio_weak"]].values.max() * 1.1)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("確かめ：同じ強さで比べた倍率（チームの数・強さの差を変えて）", fontsize=13, y=1.04)
    save(fig, "a1572_robust.png", SRC + "　各2万大会")

    main_json["run_sec"] = round(time.time() - t0, 1)
    sec = main_json.pop("run_sec")
    (RES / "a1572_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(main_json, ensure_ascii=False, indent=1)); print(by_rank.to_string()); print(rob.to_string())
    print(pd.DataFrame(sec_rows).to_string()); print("sec", sec)


if __name__ == "__main__":
    main()
