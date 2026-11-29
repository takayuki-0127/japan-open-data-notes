"""A1489 古い版との違いを差（ポイント）で見るか比（何倍か）で見るかで、いちばん悪い端末の種類は入れかわるか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1489
SRC = "出典：架空の社内の連絡のアプリの起動と落ちた記録（作成者が置いた率からの乱数、seed 1489）"
DEV = list("ABCDEF")
SHARE = np.array([0.30, 0.20, 0.15, 0.15, 0.10, 0.10])
OLD = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 10.0])   # 起動1万回あたり
NEW = np.array([3.0, 3.0, 4.8, 5.2, 8.4, 13.5])
N_USERS, MEAN_LAUNCH, SHAPE, DAYS = 1_000_000, 3.0, 2.0, 3
STAGES = [0.01, 0.10, 0.50]
REPS = 4000


def launches(rng, users, days, size):
    """利用者 users 人の days 日の起動の合計（1人ごとの平均を山の形の乱数で散らしたもの）"""
    p = SHAPE / (SHAPE + MEAN_LAUNCH * days)
    return rng.negative_binomial(np.maximum(SHAPE * users, 1e-9), p, size=size) * (users > 0)


def observe(rng, frac, reps):
    users = rng.binomial(np.round(N_USERS * SHARE).astype(int), frac, size=(reps, 6))
    users_old = np.round(N_USERS * SHARE).astype(int) - users
    Ln = launches(rng, users, DAYS, (reps, 6)); Lo = launches(rng, users_old, DAYS, (reps, 6))
    Cn = rng.binomial(Ln, NEW / 1e4); Co = rng.binomial(Lo, OLD / 1e4)
    rn = Cn / np.maximum(Ln, 1) * 1e4; ro = Co / np.maximum(Lo, 1) * 1e4
    diff = rn - ro
    ratio = np.where(ro > 0, rn / np.where(ro > 0, ro, 1), np.inf)
    return users, Ln, Cn, Lo, Co, diff, ratio


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    true = pd.DataFrame({"device": DEV, "share_pct": SHARE * 100, "old_per10k": OLD, "new_per10k": NEW,
                         "diff_per10k": np.round(NEW - OLD, 4), "ratio": np.round(NEW / OLD, 4)})
    true["rank_diff"] = true.diff_per10k.rank(ascending=False, method="min").astype(int)
    true["rank_ratio"] = true.ratio.rank(ascending=False, method="min").astype(int)
    true["extra_crashes_share_pct"] = np.round((NEW - OLD) * SHARE / ((NEW - OLD) * SHARE).sum() * 100, 2)
    true.to_csv(RES / "devices_true.csv", index=False)
    worst_diff, worst_ratio = int(np.argmax(NEW - OLD)), int(np.argmax(NEW / OLD))

    # 段ごとに3日見たときの観測（4,000回）
    stage_rows = []
    one = None
    for frac in STAGES:
        users, Ln, Cn, Lo, Co, diff, ratio = observe(rng, frac, REPS)
        od = diff.argmax(1); orr = ratio.argmax(1)
        rec = {"stage_pct": int(frac * 100),
               "new_launches_median": {d: int(np.median(Ln[:, i])) for i, d in enumerate(DEV)},
               "new_crashes_median": {d: int(np.median(Cn[:, i])) for i, d in enumerate(DEV)},
               "obs_worst_diff_is_F_pct": round(float((od == worst_diff).mean() * 100), 2),
               "obs_worst_ratio_is_A_pct": round(float((orr == worst_ratio).mean() * 100), 2),
               "obs_two_worsts_differ_pct": round(float((od != orr).mean() * 100), 2),
               "obs_worst_diff_share_pct": {d: round(float((od == i).mean() * 100), 2) for i, d in enumerate(DEV)},
               "obs_worst_ratio_share_pct": {d: round(float((orr == i).mean() * 100), 2) for i, d in enumerate(DEV)},
               "ratio_A_p10_p90": [round(float(np.percentile(ratio[:, 0], 10)), 3), round(float(np.percentile(ratio[:, 0], 90)), 3)],
               "ratio_F_p10_p90": [round(float(np.percentile(ratio[:, 5], 10)), 3), round(float(np.percentile(ratio[:, 5], 90)), 3)],
               "diff_A_p10_p90": [round(float(np.percentile(diff[:, 0], 10)), 3), round(float(np.percentile(diff[:, 0], 90)), 3)],
               "diff_F_p10_p90": [round(float(np.percentile(diff[:, 5], 10)), 3), round(float(np.percentile(diff[:, 5], 90)), 3)]}
        stage_rows.append(rec)
        if frac == 0.10:
            one = pd.DataFrame({"device": DEV, "new_users": users[0], "new_launches": Ln[0], "new_crashes": Cn[0],
                                "old_launches": Lo[0], "old_crashes": Co[0],
                                "new_per10k": np.round(Cn[0] / Ln[0] * 1e4, 3), "old_per10k": np.round(Co[0] / Lo[0] * 1e4, 3),
                                "diff_per10k": np.round(diff[0], 3), "ratio": np.round(ratio[0], 3)})
    one.to_csv(DATA / "stage10_one_draw.csv", index=False)

    # 確かめ：端末の種類の率をでたらめに置いた世界（古い版の率の散らばり×版の効き方）
    rng_w = np.random.default_rng(SEED + 1)
    grid = []
    W = 20000
    for spread in (0.2, 0.5, 1.0):
        for kind in ("ratio", "diff", "both"):
            old = 3.0 * np.exp(rng_w.normal(0, spread, size=(W, 6)) - spread ** 2 / 2)
            if kind == "ratio":
                new = old * np.exp(rng_w.normal(np.log(1.3), 0.3, size=(W, 6)))
            elif kind == "diff":
                new = old + rng_w.exponential(1.0, size=(W, 6))
            else:
                new = old * np.exp(rng_w.normal(np.log(1.15), 0.2, size=(W, 6))) + rng_w.exponential(0.5, size=(W, 6))
            wd, wr = (new - old).argmax(1), (new / old).argmax(1)
            hi = old.argmax(1); lo = old.argmin(1)
            grid.append({"old_spread": spread, "effect": kind, "worlds": W,
                         "worst_differs_pct": round(float((wd != wr).mean() * 100), 2),
                         "worst_diff_is_highest_old_pct": round(float((wd == hi).mean() * 100), 2),
                         "worst_ratio_is_lowest_old_pct": round(float((wr == lo).mean() * 100), 2)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid_worlds.csv", index=False)

    main_res = {
        "true": {"worst_by_diff": DEV[worst_diff], "worst_by_ratio": DEV[worst_ratio],
                 "rank_ratio_of_worst_by_diff": int(true.rank_ratio[worst_diff]),
                 "rank_diff_of_worst_by_ratio": int(true.rank_diff[worst_ratio]),
                 "old_mix_per10k": round(float((SHARE * OLD).sum()), 4), "new_mix_per10k": round(float((SHARE * NEW).sum()), 4)},
        "stages_3days": stage_rows,
        "grid_summary": {"worst_differs_pct_range": [float(g.worst_differs_pct.min()), float(g.worst_differs_pct.max())],
                         "by_effect": {k: [float(v.worst_differs_pct.min()), float(v.worst_differs_pct.max())] for k, v in g.groupby("effect")}},
        "settings": {"n_users": N_USERS, "days": DAYS, "reps": REPS, "mean_launch": MEAN_LAUNCH},
    }
    with open(RES / "a1489_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)

    # 図1：差と比
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.0))
    cd = [ORANGE if i == worst_diff else LIGHT for i in range(6)]
    cr = [BLUE if i == worst_ratio else LIGHT for i in range(6)]
    axs[0].bar(DEV, NEW - OLD, color=cd)
    for i, v in enumerate(NEW - OLD): axs[0].text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    axs[0].set_ylim(0, (NEW - OLD).max() * 1.2); axs[0].set_title("差（新しい版−古い版、1万回あたり）", fontsize=11)
    axs[1].bar(DEV, NEW / OLD, color=cr)
    for i, v in enumerate(NEW / OLD): axs[1].text(i, v, f"{v:.2f}倍", ha="center", va="bottom", fontsize=9)
    axs[1].set_ylim(0, (NEW / OLD).max() * 1.2); axs[1].set_title("比（新しい版÷古い版）", fontsize=11)
    for a in axs: a.set_xlabel("端末の種類")
    fig.suptitle("置いた率では、差でいちばん悪いのはF、比でいちばん悪いのはA（作りどおり）", fontsize=12, y=1.04)
    save(fig, "a1489_true_diff_ratio.png", SRC)

    # 図2：段ごとの観測で、いちばん悪いと出た端末の種類
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    x = np.arange(6); w = 0.26
    for j, (rec, c) in enumerate(zip(stage_rows, (LIGHT, BLUE, INK))):
        axs[0].bar(x + (j - 1) * w, [rec["obs_worst_diff_share_pct"][d] for d in DEV], w, color=c, label=f"{rec['stage_pct']}%の段")
        axs[1].bar(x + (j - 1) * w, [rec["obs_worst_ratio_share_pct"][d] for d in DEV], w, color=c, label=f"{rec['stage_pct']}%の段")
    for a, tt in zip(axs, ("差でいちばん悪いと出た割合", "比でいちばん悪いと出た割合")):
        a.set_xticks(x); a.set_xticklabels(DEV); a.set_title(tt, fontsize=11); a.set_ylim(0, 100); a.set_xlabel("端末の種類")
    axs[0].set_ylabel("4,000回のうち（%）"); axs[1].legend(frameon=False, fontsize=9)
    fig.suptitle("3日見たとき、どの端末の種類がいちばん悪いと出たか", fontsize=12, y=1.04)
    save(fig, "a1489_stage_worst.png", SRC)

    # 図3：でたらめに置いた世界で、差と比のいちばん悪い端末が違った割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = {"ratio": "比で効く版", "diff": "差で効く版", "both": "両方まざる版"}
    for j, (kind, c) in enumerate(zip(("ratio", "both", "diff"), (BLUE, GREEN, ORANGE))):
        sub = g[g.effect == kind]
        ax.bar(np.arange(3) + (j - 1) * 0.26, sub.worst_differs_pct, 0.26, color=c, label=names[kind])
        for k, v in enumerate(sub.worst_differs_pct): ax.text(k + (j - 1) * 0.26, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels(["小さい（0.2）", "中くらい（0.5）", "大きい（1.0）"])
    ax.set_xlabel("端末の種類ごとの古い版の率の散らばり"); ax.set_ylabel("差と比でいちばん悪い端末が違った割合（%）", fontsize=10)
    ax.set_ylim(0, 100); ax.legend(frameon=False, fontsize=9)
    ax.set_title("率をでたらめに置いた世界（各2万）で数えた入れかわり（振れなし）")
    save(fig, "a1489_grid_worlds.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
