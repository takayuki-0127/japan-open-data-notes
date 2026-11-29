"""1493 次の段へ進む決まりを「起動を1万回見たら」にするか「2日たったら」にするかで、見逃す不具合の率と、全員に届くまでの日数はどう引きかわるか（段階配信）

架空の2つのアプリ（写真整理：利用者3万人・1日2回、社内の連絡：利用者2万人・1日20回）。
配る割合を 1%→10%→50%→全員 と上げる。各段で、進む決まり（起動の回数・日数・両方）を満たした日の終わりに1回だけ判定し、
新しい版の起動1万回あたりの落ちる件数が、同じ日数の元の版の1.5倍を超えていたら止める。超えていなければ次の段へ進む。
50%の段を通ったら全員に届く。1日の起動の回数は段の人数×1人の平均の Poisson、落ちた件数は起動の回数×率の Poisson。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1493
SRC = "架空の写真整理のアプリ・社内の連絡のアプリの段階配信（作成者が置いた利用者数・使う回数・落ちる率からの乱数、seed 1493）"
APPS = {"photo": ("写真整理（3万人・1日2回）", 30_000, 2.0), "chat": ("社内の連絡（2万人・1日20回）", 20_000, 20.0)}
STAGES = [0.01, 0.10, 0.50]
LINE = 1.5
RULES = {"L5k": ("起動5千回", 5_000, 0, "or"), "L10k": ("起動1万回", 10_000, 0, "or"), "L40k": ("起動4万回", 40_000, 0, "or"),
         "D1": ("1日", 0, 1, "or"), "D2": ("2日", 0, 2, "or"), "D4": ("4日", 0, 4, "or"),
         "L10kD2": ("起動1万回かつ2日", 10_000, 2, "and")}


def rollout(rng, app, rule, r, base_rate, reps):
    _, n_users, lam = APPS[app]
    _, need_l, need_d, _ = RULES[rule]
    p = base_rate / 10_000
    alive = np.ones(reps, bool)
    stop_stage = np.full(reps, -1)
    days = np.zeros(reps); excess = np.zeros(reps); days_by_stage = []
    for si, share in enumerate(STAGES):
        n_new = n_users * share; n_old = n_users - n_new
        mu = n_new * lam
        dmax = int(max(need_d, np.ceil(need_l / mu * 1.3) + 3)) if need_l else need_d
        daily = rng.poisson(mu, (reps, dmax))
        cum = daily.cumsum(1)
        ok = (cum >= need_l) & (np.arange(1, dmax + 1) >= need_d)
        k = ok.argmax(1) + 1                                   # 決まりを満たした日（この段の何日目か）
        L_new = cum[np.arange(reps), k - 1]
        C_new = rng.poisson(L_new * p * r)
        L_old = rng.poisson(n_old * lam * k)
        C_old = rng.poisson(L_old * p)
        stop = (C_new / L_new) > LINE * (C_old / np.maximum(L_old, 1))
        days += np.where(alive, k, 0)
        excess += np.where(alive, L_new * p * (r - 1), 0)
        days_by_stage.append(float(k.mean()))
        newly = alive & stop
        stop_stage[newly] = si
        alive &= ~stop
    return {"reach_all_pct": float(alive.mean() * 100), "stop_stage_pct": [float((stop_stage == i).mean() * 100) for i in range(3)],
            "days_to_all_mean": float(days[alive].mean()) if alive.any() else float("nan"),
            "excess_crashes_mean": float(excess.mean()), "days_by_stage": days_by_stage}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    REPS = 10_000
    rows = []
    for app in APPS:
        for rule in RULES:
            same = rollout(rng, app, rule, 1.0, 5, REPS)
            bad = rollout(rng, app, rule, 2.0, 5, REPS)
            rows.append({"app": app, "rule": rule, "rule_name": RULES[rule][0],
                         "days_to_all_same_rate": round(same["days_to_all_mean"], 2),
                         "days_1pct_stage": round(same["days_by_stage"][0], 2),
                         "false_stop_same_rate_pct": round(100 - same["reach_all_pct"], 2),
                         "miss_2x_pct": round(bad["reach_all_pct"], 2),
                         "pass_1pct_2x_pct": round(100 - bad["stop_stage_pct"][0], 2),
                         "stop_2x_at_1pct_pct": round(bad["stop_stage_pct"][0], 2),
                         "stop_2x_at_10pct_pct": round(bad["stop_stage_pct"][1], 2),
                         "stop_2x_at_50pct_pct": round(bad["stop_stage_pct"][2], 2),
                         "excess_crashes_2x": round(bad["excess_crashes_mean"], 1)})
    base = pd.DataFrame(rows); base.to_csv(RES / "rules_base.csv", index=False)
    # 本当の倍率ごとの見逃し（基本の3つの決まり）
    mrows = []
    for app in APPS:
        for rule in ["L10k", "D2", "L10kD2"]:
            for r in [1.25, 1.5, 2.0, 3.0]:
                b = rollout(rng, app, rule, r, 5, 4000)
                mrows.append({"app": app, "rule": rule, "true_ratio": r, "miss_pct": round(b["reach_all_pct"], 2),
                              "stop_at_1pct_pct": round(b["stop_stage_pct"][0], 2), "excess_crashes": round(b["excess_crashes_mean"], 1)})
    miss = pd.DataFrame(mrows); miss.to_csv(RES / "miss_by_true_ratio.csv", index=False)
    # 元の版の率を変える（3・10件）
    grows = []
    for app in APPS:
        for base_rate in [3, 10]:
            for rule in RULES:
                same = rollout(rng, app, rule, 1.0, base_rate, 2000)
                bad = rollout(rng, app, rule, 2.0, base_rate, 2000)
                grows.append({"app": app, "old_rate_per10k": base_rate, "rule": rule,
                              "days_to_all_same_rate": round(same["days_to_all_mean"], 2),
                              "false_stop_same_rate_pct": round(100 - same["reach_all_pct"], 2),
                              "miss_2x_pct": round(bad["reach_all_pct"], 2), "pass_1pct_2x_pct": round(100 - bad["stop_stage_pct"][0], 2),
                              "excess_crashes_2x": round(bad["excess_crashes_mean"], 1)})
    grid = pd.DataFrame(grows); grid.to_csv(RES / "grid_old_rate.csv", index=False)
    # 1回目の写真整理・起動1万回の各段の日数（データ）
    pd.DataFrame([{"app": a, "share_pct": s * 100, "launches_per_day": APPS[a][1] * s * APPS[a][2],
                   "crashes_per_day_expected_old_rate": round(APPS[a][1] * s * APPS[a][2] * 5 / 10_000, 2),
                   "days_for_10k_launches_expected": round(10_000 / (APPS[a][1] * s * APPS[a][2]), 2)}
                  for a in APPS for s in STAGES]).to_csv(DATA / "stage_launches_per_day.csv", index=False)
    res = {"setup": {"apps": {k: {"users": v[1], "launches_per_user_day": v[2]} for k, v in APPS.items()},
                     "stages": STAGES, "line": LINE, "old_rate_per10k": 5, "reps": REPS,
                     "rules": {k: {"launches": v[1], "days": v[2], "combine": v[3]} for k, v in RULES.items()}},
           "base": {f"{a}_{r}": v for (a, r), v in base.set_index(["app", "rule"]).drop(columns="rule_name").to_dict("index").items()},
           "grid_range": {"miss_2x_pct": [float(grid.miss_2x_pct.min()), float(grid.miss_2x_pct.max())],
                          "false_stop_same_rate_pct": [float(grid.false_stop_same_rate_pct.min()), float(grid.false_stop_same_rate_pct.max())],
                          "pass_1pct_2x_pct": [float(grid.pass_1pct_2x_pct.min()), float(grid.pass_1pct_2x_pct.max())]}}
    with open(RES / "a1493_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：日数と見逃し・誤って止める
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col, ylab in [(axes[0], "pass_1pct_2x_pct", "2倍悪い版が1%の段を通った割合（%）"),
                          (axes[1], "false_stop_same_rate_pct", "同じ率の版を途中で止めた割合（%）")]:
        for app, c, mk in [("photo", ORANGE, "o"), ("chat", BLUE, "s")]:
            for rules, ls, short, off in [(["L5k", "L10k", "L40k"], "-", ["5千回", "1万回", "4万回"], (5, -12)),
                                          (["D1", "D2", "D4"], "--", ["1日", "2日", "4日"], (-4, 6))]:
                sub = base[(base.app == app)].set_index("rule").loc[rules]
                lab = f"{APPS[app][0]}・{'起動の回数' if ls == '-' else '日数'}で進む"
                ax.plot(sub.days_to_all_same_rate, sub[col], ls=ls, marker=mk, color=c, label=lab)
                for (_, rw), t in zip(sub.iterrows(), short):
                    ax.annotate(t, (rw.days_to_all_same_rate, rw[col]), xytext=off, textcoords="offset points", fontsize=8, color=c)
        ax.set_xscale("log"); ax.set_xlim(2.5, 110); ax.set_ylim(0, 60)
        ax.set_xticks([3, 5, 10, 20, 50, 100]); ax.set_xticklabels(["3", "5", "10", "20", "50", "100"])
        ax.set_xlabel("同じ率の版が全員に届くまでの日数（平均、目盛りは対数）"); ax.set_ylabel(ylab)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("日数で進むと速いが、小さいアプリでは1%の段で見逃しやすく、誤って止めやすい", fontsize=11.5, y=1.02)
    save(fig, "a1493_tradeoff.png", "出典：" + SRC + "。線1.5倍、各10,000回")

    # 図2：2倍悪い版がどの段で止まったか
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, app in zip(axes, APPS):
        sub = base[(base.app == app) & base.rule.isin(["L10k", "D2", "L10kD2"])]
        x = np.arange(len(sub)); bottom = np.zeros(len(sub))
        for col, c, lab in [("stop_2x_at_1pct_pct", BLUE, "1%の段で止めた"), ("stop_2x_at_10pct_pct", LIGHT, "10%の段で止めた"),
                            ("stop_2x_at_50pct_pct", GRAY, "50%の段で止めた"), ("miss_2x_pct", ORANGE, "全員に届いた")]:
            ax.bar(x, sub[col], 0.6, bottom=bottom, color=c, label=lab)
            for xx, b, v in zip(x, bottom, sub[col]):
                if v >= 4:
                    ax.text(xx, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8.5, color=INK)
            bottom += sub[col].values
        ax.set_xticks(x); ax.set_xticklabels(sub.rule_name); ax.set_ylim(0, 100)
        ax.set_title(APPS[app][0], fontsize=11)
    axes[0].set_ylabel("2倍悪い版の行き先（%）")
    axes[1].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("2倍悪い版は、どの段で止まったか", fontsize=11.5, y=1.02)
    save(fig, "a1493_stage.png", "出典：" + SRC + "。線1.5倍、各10,000回")

    # 図3：本当の倍率ごとの見逃し
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, app in zip(axes, APPS):
        for rule, c in [("L10k", BLUE), ("D2", ORANGE), ("L10kD2", INK)]:
            sub = miss[(miss.app == app) & (miss.rule == rule)]
            ax.plot(sub.true_ratio, sub.miss_pct, marker="o", color=c, label=RULES[rule][0])
        ax.set_title(APPS[app][0], fontsize=11); ax.set_xlabel("新しい版の本当の倍率"); ax.set_ylim(0, 100)
        ax.set_xticks([1.25, 1.5, 2.0, 3.0]); ax.set_xticklabels(["1.25", "1.5", "2", "3"])
    axes[0].set_ylabel("全員に届いた割合（%）"); axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("線（1.5倍）より軽い1.25倍の不具合は、どの決まりでも3〜6割が全員に届いた", fontsize=11.5, y=1.02)
    save(fig, "a1493_miss_ratio.png", "出典：" + SRC + "。線1.5倍、各4,000回", y=-0.06)
    print(base.to_string(), "\n", miss.to_string(), "\n", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
