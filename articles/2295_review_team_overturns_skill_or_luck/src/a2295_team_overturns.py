"""2295 覆った数の多いチームは、求め方の上手いチームなのか、受けた誤りの多かったチームなのか、90試合でどこまで見分けられるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン＝90,000試合）に既定の決まりを当て、
1シーズン（90試合、1チーム18試合）ごとに、チームの「覆った数」（そのチームが求めて覆った数）、
「受けた誤りの数」（審判の誤りで不利になった数）、見る目 a を並べる。
シーズンごとの10チームの相関の1,000シーズンの平均、覆った数が最多のチームが見る目最高（チーム3）だった割合を数える。
確かめ：シーズンを2つ・5つ・10合わせた場合、受けた誤りで割った「直った割合」と a の相関、場の種 229501〜229505（200シーズンずつ）。
この場面は場面の乱数を使わない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, FIELD_EXPECTED, SKILL, STRENGTH, N_TEAMS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2295
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（場の種2289、1,000シーズン）"
BEST = int(np.argmax(SKILL))      # 見る目が最も高いチーム（3）
GROUPS = (1, 2, 5, 10)


def team_table(seed, seasons):
    """シーズン×チームの表：覆った数・受けた誤り・求めた数・正しく直った数・正しい判定を覆した数"""
    keys = ("over", "err", "chal", "fixed", "bad")
    T = {k: np.zeros((seasons, N_TEAMS), dtype=np.int64) for k in keys}
    for F in iter_field(seed=seed, seasons=seasons):
        R = review(F)
        s = F["season"][:, None] * N_TEAMS + F["against"]          # (games, 120) シーズン×チームの番号
        W = F["wrong"]
        vals = dict(over=R["over"], err=W, chal=R["chal"], fixed=R["over"] & W, bad=R["over"] & ~W)
        for k in keys:
            T[k] += np.bincount(s[vals[k]], minlength=seasons * N_TEAMS).reshape(seasons, N_TEAMS)
        del F, R
    return T


def corr_rows(X, Y):
    """行ごと（シーズンごと）の10チームの相関"""
    X = X - X.mean(axis=1, keepdims=True); Y = Y - Y.mean(axis=1, keepdims=True)
    return (X * Y).sum(axis=1) / np.sqrt((X * X).sum(axis=1) * (Y * Y).sum(axis=1))


def group_stats(T, g):
    """g シーズンずつ合わせた表で数える"""
    n = T["over"].shape[0] // g
    G = {k: v[: n * g].reshape(n, g, N_TEAMS).sum(axis=1).astype(float) for k, v in T.items()}
    A = np.broadcast_to(SKILL, G["over"].shape)
    c_a = corr_rows(G["over"], A); c_e = corr_rows(G["over"], G["err"])
    rate = G["fixed"] / G["err"]
    c_ra = corr_rows(rate, A)
    mx = G["over"].max(axis=1, keepdims=True)
    is_max = G["over"] == mx
    n_max = is_max.sum(axis=1)
    best_unique = is_max[:, BEST] & (n_max == 1)
    best_share = is_max[:, BEST] / n_max                   # 並んだら最多のチーム数で割って数える
    err_mx = G["err"] == G["err"].max(axis=1, keepdims=True)
    top_is_err_top = (is_max & err_mx).any(axis=1)          # 覆った数の最多のチームが、受けた誤りでも最多（並びを含む）
    rmx = rate == rate.max(axis=1, keepdims=True)
    rate_best = rmx[:, BEST] & (rmx.sum(axis=1) == 1)
    return dict(seasons_per_group=g, groups=n, corr_over_a_mean=float(np.nanmean(c_a)),
                corr_over_err_mean=float(np.nanmean(c_e)), corr_fixrate_a_mean=float(np.nanmean(c_ra)),
                corr_over_a_q10=float(common.q_inv(c_a, 0.1)), corr_over_a_q90=float(common.q_inv(c_a, 0.9)),
                corr_over_err_q10=float(common.q_inv(c_e, 0.1)), corr_over_err_q90=float(common.q_inv(c_e, 0.9)),
                top_over_is_best_unique=float(best_unique.mean()), top_over_is_best_share=float(best_share.mean()),
                top_over_is_best_incl_ties=float(is_max[:, BEST].mean()),
                top_over_is_best_argmax=float((G["over"].argmax(axis=1) == BEST).mean()),
                top_over_tied=float((n_max > 1).mean()), top_over_also_err_top=float(top_is_err_top.mean()),
                top_fixrate_is_best_unique=float(rate_best.mean()), corr_over_a_nan=int(np.isnan(c_a).sum())), c_a, c_e


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    T = team_table(2289, 1000)
    by_g = {}
    for g in GROUPS:
        st, c_a, c_e = group_stats(T, g)
        by_g[g] = st
        if g == 1:
            ca1, ce1 = c_a, c_e
    teams = []
    for k in range(N_TEAMS):
        teams.append(dict(team=k, strength=float(STRENGTH[k]), skill_a=float(SKILL[k]),
                          over_per_season=float(T["over"][:, k].mean()), err_per_season=float(T["err"][:, k].mean()),
                          chal_per_season=float(T["chal"][:, k].mean()), fixed_per_season=float(T["fixed"][:, k].mean()),
                          bad_per_season=float(T["bad"][:, k].mean()),
                          fixed_over_err_pooled=float(T["fixed"][:, k].sum() / T["err"][:, k].sum()),
                          top_over_unique_share=float(((T["over"][:, k] == T["over"].max(axis=1)) &
                                                       ((T["over"] == T["over"].max(axis=1, keepdims=True)).sum(axis=1) == 1)).mean())))
    pooled = {
        "corr_over_per_season_vs_a": float(np.corrcoef([t["over_per_season"] for t in teams], SKILL)[0, 1]),
        "corr_over_per_season_vs_err": float(np.corrcoef([t["over_per_season"] for t in teams],
                                                         [t["err_per_season"] for t in teams])[0, 1]),
        "corr_fixrate_pooled_vs_a": float(np.corrcoef([t["fixed_over_err_pooled"] for t in teams], SKILL)[0, 1]),
        "corr_err_per_season_vs_strength": float(np.corrcoef([t["err_per_season"] for t in teams], STRENGTH)[0, 1]),
    }
    out["main"] = {
        "unit": "1シーズン（90試合、1チーム18試合）あたり、チームごと。相関はシーズンごとの10チームの相関の1,000シーズンの平均",
        "best_skill_team": BEST, "season": by_g[1], "teams": teams, "pooled_1000_seasons": pooled,
    }
    out["robust_groups"] = [by_g[g] for g in GROUPS]
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        st, _, _ = group_stats(team_table(sd, 200), 1)
        seeds.append({"seed": sd, "seasons": 200, **st})
    out["robust_seeds"] = seeds

    # ---- csv ----
    with open(DATA / "team_season_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["season", "team", "skill_a", "over", "err", "chal", "fixed", "bad"])
        for s in range(T["over"].shape[0]):
            for k in range(N_TEAMS):
                w.writerow([s + 1, k, SKILL[k], T["over"][s, k], T["err"][s, k], T["chal"][s, k], T["fixed"][s, k], T["bad"][s, k]])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["seasons_per_group", "groups", "corr_over_a_mean", "corr_over_err_mean", "corr_fixrate_a_mean",
                "top_over_is_best_unique", "top_over_is_best_share", "top_over_is_best_incl_ties", "top_over_is_best_argmax",
                "top_over_tied", "top_fixrate_is_best_unique"]
        w = csv.writer(f); w.writerow(["case"] + cols)
        for g in GROUPS:
            w.writerow([f"field2289_group{g}"] + [by_g[g][c] for c in cols])
        for s in seeds:
            w.writerow([f"seed{s['seed']}"] + [s[c] for c in cols])
    with open(RES / "teams.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(list(teams[0].keys()))
        for t in teams:
            w.writerow(list(t.values()))

    # ---- 図1：チームごとの受けた誤りと覆った数 ----
    x = np.arange(N_TEAMS)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.bar(x - 0.2, [t["err_per_season"] for t in teams], width=0.4, color=LIGHT, label="受けた誤り")
    ax.bar(x + 0.2, [t["over_per_season"] for t in teams], width=0.4, color=ORANGE, label="覆った数")
    ax.set_xticks(x, [f"チーム{k}\na={SKILL[k]:.2f}" for k in range(N_TEAMS)], fontsize=8.5)
    ax.set_ylabel("1シーズンあたりの回数（チームごと）")
    ax.set_title("受けた誤りは強いチームほど多く、覆った数もそれに引かれる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlabel("チーム（番号が大きいほど強い。a は見る目）")
    fig.tight_layout()
    save(fig, f"a{NO}_team_err_and_over.png", SRC)

    # ---- 図2：シーズンごとの相関の分布 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.linspace(-1, 1, 41)
    ax.hist(ce1, bins=bins, color=LIGHT, label=f"覆った数と受けた誤り（平均{by_g[1]['corr_over_err_mean']:.3f}）")
    ax.hist(ca1, bins=bins, histtype="step", lw=2, color=ORANGE, label=f"覆った数と見る目 a（平均{by_g[1]['corr_over_a_mean']:.3f}）")
    ax.set_xlabel("1シーズンの10チームの相関"); ax.set_ylabel("シーズンの数（1,000シーズン）")
    ax.set_title("1シーズンの覆った数は、見る目より受けた誤りとよくそろう")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_corr_hist.png", SRC)

    # ---- 図3：シーズンを合わせると ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    gx = np.arange(len(GROUPS)); lab = [f"{g}シーズン" for g in GROUPS]
    ax[0].plot(gx, [by_g[g]["corr_over_a_mean"] for g in GROUPS], "o-", color=ORANGE, label="覆った数と a")
    ax[0].plot(gx, [by_g[g]["corr_over_err_mean"] for g in GROUPS], "s-", color=BLUE, label="覆った数と受けた誤り")
    ax[0].plot(gx, [by_g[g]["corr_fixrate_a_mean"] for g in GROUPS], "^--", color=GREEN, label="直った割合と a")
    ax[0].set_xticks(gx, lab); ax[0].set_ylim(0, 1); ax[0].set_ylabel("相関の平均")
    ax[0].set_title("合わせたシーズンの数と相関"); ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[1].bar(gx - 0.2, [100 * by_g[g]["top_over_is_best_unique"] for g in GROUPS], width=0.4, color=ORANGE,
              label="覆った数が最多")
    ax[1].bar(gx + 0.2, [100 * by_g[g]["top_fixrate_is_best_unique"] for g in GROUPS], width=0.4, color=GREEN,
              label="直った割合が最多")
    for i, g in enumerate(GROUPS):
        ax[1].text(gx[i] - 0.2, 100 * by_g[g]["top_over_is_best_unique"] + 1.5, f"{100 * by_g[g]['top_over_is_best_unique']:.1f}%",
                   ha="center", fontsize=8)
        ax[1].text(gx[i] + 0.2, 100 * by_g[g]["top_fixrate_is_best_unique"] + 1.5, f"{100 * by_g[g]['top_fixrate_is_best_unique']:.1f}%",
                   ha="center", fontsize=8)
    ax[1].set_xticks(gx, lab); ax[1].set_ylim(0, 100); ax[1].set_ylabel("見る目最高のチーム3が単独で最多の割合（%）")
    ax[1].set_title("1位が見る目最高のチームだった割合"); ax[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_by_seasons_combined.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(by_g[1], ensure_ascii=False))
    print(f"{time.time() - t0:.1f}秒")


if __name__ == "__main__":
    main()
