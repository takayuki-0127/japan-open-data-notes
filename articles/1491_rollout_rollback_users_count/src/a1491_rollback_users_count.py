"""1491 新しい版から元の版に戻した人を、どちらの版の利用者に数えるかで、新しい版の落ちる率はどれだけ違って見えるか（段階配信）

架空の写真整理のアプリ。利用者10万人のうち10%に新しい版を配り、14日間1日ずつ動かす。
新しい版で落ちた人は、その日の落ちた回数に応じて元の版に戻す（次の日から元の版）。
数え方：
  ① 配った人で数える（戻した人の、戻したあとの起動も新しい版の側）
  ② 起動ごとに、そのとき動いていた版に数える
  ③ 戻した人を元の版の利用者に数える（戻す前の新しい版での起動も元の版の側）
  ④ 戻した人を数えない（新しい版の側から外し、元の版の側にも入れない）
本当の倍率は、配った人が誰も戻さなかったときの、新しい版の率÷元の版の率（作りどおり r）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1491
SRC = "架空の写真整理のアプリの段階配信（作成者が置いた落ちる率・使う回数・戻し方からの乱数、seed 1491）"
N_USERS = 100_000
SHARE = 0.10
DAYS = 14
DEV = list("ABCDEF")
DEV_SHARE = np.array([0.30, 0.25, 0.18, 0.12, 0.10, 0.05])
DEV_RATE = np.array([3, 4, 5, 7, 10, 15]) / 10_000   # 元の版の、起動1回あたりの落ちる確率
LAUNCH_MEAN, LAUNCH_SD = 5.0, 0.8                      # 1日の起動の回数（人ごとの平均）
BASE = dict(r=1.5, p_rb=0.3, sigma=1.0)
METHODS = ["① 配った人で数える", "② 起動ごとの版で数える", "③ 戻した人を元の版に数える", "④ 戻した人を数えない"]
KEYS = ["assigned", "per_launch", "rollers_to_old", "drop_rollers"]


def users(rng, n, sigma):
    d = rng.choice(6, size=n, p=DEV_SHARE)
    g = np.exp(sigma * rng.standard_normal(n) - sigma ** 2 / 2)      # 人ごとの落ちやすさ（平均1）
    lam = np.exp(np.log(LAUNCH_MEAN) + LAUNCH_SD * rng.standard_normal(n) - LAUNCH_SD ** 2 / 2)
    return d, DEV_RATE[d] * g, lam


def sim(rng, r, p_rb, sigma, keep=False, p_rand=0.0):
    n_new = int(N_USERS * SHARE)
    n_old = N_USERS - n_new
    d, p, lam = users(rng, n_new, sigma)
    p_new = np.minimum(p * r, 1.0)
    on_new = np.ones(n_new, bool)
    roll_day = np.full(n_new, -1)
    Ln = np.zeros(n_new, np.int64); Cn = np.zeros(n_new, np.int64)
    La = np.zeros(n_new, np.int64); Ca = np.zeros(n_new, np.int64)
    for day in range(DAYS):
        L = rng.poisson(lam)
        C = rng.binomial(L, np.where(on_new, p_new, p))
        Ln += np.where(on_new, L, 0); Cn += np.where(on_new, C, 0)
        La += np.where(on_new, 0, L); Ca += np.where(on_new, 0, C)
        back = on_new & (rng.random(n_new) < 1 - (1 - p_rb) ** C * (1 - p_rand))
        roll_day[back] = day + 1
        on_new &= ~back
    # 元の版だけの人（14日分をまとめて引く）
    d0, p0, lam0 = users(rng, n_old, sigma)
    L0 = rng.poisson(lam0 * DAYS)
    C0 = rng.binomial(L0, p0)
    rolled = roll_day >= 0
    S = lambda a: float(a.sum())
    rate = lambda c, l: c / l * 10_000
    out = {
        "assigned": (rate(S(Cn) + S(Ca), S(Ln) + S(La)), rate(S(C0), S(L0))),
        "per_launch": (rate(S(Cn), S(Ln)), rate(S(C0) + S(Ca), S(L0) + S(La))),
        "rollers_to_old": (rate(S(Cn[~rolled]), S(Ln[~rolled])),
                           rate(S(C0) + S(Cn[rolled]) + S(Ca[rolled]), S(L0) + S(Ln[rolled]) + S(La[rolled]))),
        "drop_rollers": (rate(S(Cn[~rolled]), S(Ln[~rolled])), rate(S(C0), S(L0))),
    }
    res = {k: {"new": v[0], "old": v[1], "ratio": v[0] / v[1]} for k, v in out.items()}
    res["true_new"] = float((lam * p_new).sum() / lam.sum() * 10_000)
    res["true_old"] = float((lam0 * p0).sum() / lam0.sum() * 10_000)
    res["share_rolled"] = float(rolled.mean())
    res["share_new_crashes_from_rolled"] = float(Cn[rolled].sum() / max(Cn.sum(), 1))
    res["share_new_launches_rolled_users"] = float(Ln[rolled].sum() / Ln.sum())
    frail_hi = p >= np.quantile(p, 0.9)
    res["share_rolled_top10pct_frail"] = float(rolled[frail_hi].mean())
    res["share_rolled_rest"] = float(rolled[~frail_hi].mean())
    if keep:
        res["_users"] = pd.DataFrame({"user_id": np.arange(n_new), "device": np.array(DEV)[d],
                                      "rolled_back_day": roll_day, "launches_new": Ln, "crashes_new": Cn,
                                      "launches_old_after": La, "crashes_old_after": Ca})
    return res


def summarize(runs):
    out = {}
    for k in KEYS:
        ratio = np.array([x[k]["ratio"] for x in runs])
        out[k] = {"new_per10k": round(float(np.mean([x[k]["new"] for x in runs])), 2),
                  "old_per10k": round(float(np.mean([x[k]["old"] for x in runs])), 2),
                  "ratio_mean": round(float(ratio.mean()), 3),
                  "ratio_p5": round(float(np.quantile(ratio, 0.05)), 3),
                  "ratio_p95": round(float(np.quantile(ratio, 0.95)), 3)}
    for k in ["true_new", "true_old", "share_rolled", "share_new_crashes_from_rolled",
              "share_new_launches_rolled_users", "share_rolled_top10pct_frail", "share_rolled_rest"]:
        v = float(np.mean([x[k] for x in runs]))
        out[k] = round(v * (100 if k.startswith("share") else 1), 2)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    first = sim(rng, **BASE, keep=True)
    first.pop("_users").to_csv(DATA / "assigned_users_first_run.csv", index=False)
    runs = [first] + [sim(rng, **BASE) for _ in range(99)]
    base = summarize(runs)
    # 誰も戻さないとき（確かめ：どの数え方も同じになる）
    norb = summarize([sim(rng, BASE["r"], 0.0, BASE["sigma"]) for _ in range(30)])
    # 落ちたことと関係なく戻す人だけ（1日0.4%）のとき
    rand = summarize([sim(rng, BASE["r"], 0.0, BASE["sigma"], p_rand=0.004) for _ in range(30)])
    # 置き方を変えた27通り
    rows = []
    for r in [1.0, 1.5, 2.0]:
        for p_rb in [0.1, 0.3, 0.6]:
            for sigma in [0.0, 0.5, 1.0]:
                s = summarize([sim(rng, r, p_rb, sigma) for _ in range(20)])
                row = {"true_ratio": r, "rollback_per_crash": p_rb, "user_spread": sigma,
                       "share_rolled_pct": s["share_rolled"]}
                for k in KEYS:
                    row[f"ratio_{k}"] = s[k]["ratio_mean"]
                rows.append(row)
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    tab = pd.DataFrame([{"method": m, "new_per10k": base[k]["new_per10k"], "old_per10k": base[k]["old_per10k"],
                         "ratio_mean": base[k]["ratio_mean"], "ratio_p5": base[k]["ratio_p5"],
                         "ratio_p95": base[k]["ratio_p95"]} for m, k in zip(METHODS, KEYS)])
    tab.to_csv(RES / "methods_base.csv", index=False)
    g = grid
    rng_ = lambda col, mask=None: [float((g if mask is None else g[mask])[col].min()), float((g if mask is None else g[mask])[col].max())]
    res = {"setup": {"users": N_USERS, "share_new": SHARE, "days": DAYS, "device_share": DEV_SHARE.tolist(),
                     "device_old_rate_per10k": [3, 4, 5, 7, 10, 15], "launch_mean": LAUNCH_MEAN, "launch_sd": LAUNCH_SD, **BASE, "reps": 100},
           "base": base, "no_rollback_check": {k: norb[k]["ratio_mean"] for k in KEYS},
           "random_rollback_check": {**{k: rand[k]["ratio_mean"] for k in KEYS}, "share_rolled": rand["share_rolled"],
                                     "share_new_crashes_from_rolled": rand["share_new_crashes_from_rolled"],
                                     "rollback_per_day": 0.004,
                                     "max_minus_min_ratio": round(max(rand[k]["ratio_mean"] for k in KEYS) - min(rand[k]["ratio_mean"] for k in KEYS), 3)},
           "grid_range": {
               "ratio_assigned": rng_("ratio_assigned"), "ratio_per_launch": rng_("ratio_per_launch"),
               "ratio_rollers_to_old": rng_("ratio_rollers_to_old"), "ratio_drop_rollers": rng_("ratio_drop_rollers"),
               "r1_ratio_assigned": rng_("ratio_assigned", g.true_ratio == 1.0),
               "r1_ratio_per_launch": rng_("ratio_per_launch", g.true_ratio == 1.0),
               "r1_ratio_rollers_to_old": rng_("ratio_rollers_to_old", g.true_ratio == 1.0),
               "r2_ratio_assigned": rng_("ratio_assigned", g.true_ratio == 2.0),
               "r2_ratio_rollers_to_old": rng_("ratio_rollers_to_old", g.true_ratio == 2.0),
               "share_rolled_pct": rng_("share_rolled_pct")}}
    res["run_sec"] = round(time.time() - t0, 1)
    with open(RES / "a1491_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in res.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)

    # 図1：倍率
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    vals = [base[k]["ratio_mean"] for k in KEYS]
    y = np.arange(len(KEYS))[::-1]
    ax.barh(y, vals, color=[BLUE, GRAY, ORANGE, LIGHT], height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v - 0.03, yy, f"{v:.3f}倍", va="center", ha="right", fontsize=10, color="white")
    ax.axvline(BASE["r"], color=INK, lw=1, ls="--")
    ax.text(BASE["r"] + 0.03, y[-1], f"本当の倍率\n{BASE['r']}倍\n（作りどおり）", fontsize=9, va="center")
    ax.set_yticks(y); ax.set_yticklabels(METHODS)
    ax.set_xlim(0, 2.0); ax.set_xlabel("新しい版の落ちる率 ÷ 元の版の落ちる率（100回の平均）")
    ax.set_title("同じ記録でも、戻した人の数え方で新しい版の倍率が変わる", fontsize=11.5)
    save(fig, "a1491_ratio.png", "出典：" + SRC + "。各100回")

    # 図2：率
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    x = np.arange(len(KEYS) + 1)
    nv = [base["true_new"]] + [base[k]["new_per10k"] for k in KEYS]
    ov = [base["true_old"]] + [base[k]["old_per10k"] for k in KEYS]
    ax.bar(x - 0.2, nv, 0.4, color=ORANGE, label="新しい版")
    ax.bar(x + 0.2, ov, 0.4, color=BLUE, label="元の版")
    for xx, a, b in zip(x, nv, ov):
        ax.text(xx - 0.2, a + 0.1, f"{a:.2f}", ha="center", fontsize=8.5)
        ax.text(xx + 0.2, b + 0.1, f"{b:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["本当\n（誰も戻さない）", "①配った人\nで数える", "②起動ごと\nの版で数える", "③戻した人を\n元の版に数える", "④戻した人を\n数えない"], fontsize=8.5)
    ax.set_ylim(0, max(nv + ov) * 1.2); ax.set_ylabel("起動1万回あたりの落ちる件数")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("戻した人を元の版に入れると、新しい版は下がり、元の版は上がる", fontsize=11.5)
    save(fig, "a1491_rates.png", "出典：" + SRC + "。各100回の平均")

    # 図3：27通りのうち人の揺れ1.0
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, r in zip(axes, [1.0, 1.5, 2.0]):
        sub = g[(g.true_ratio == r) & (g.user_spread == 1.0)]
        for k, m, c in zip(KEYS, METHODS, [BLUE, GRAY, ORANGE, LIGHT]):
            ax.plot(sub.rollback_per_crash, sub[f"ratio_{k}"], marker="o", color=c, label=m)
        ax.axhline(r, color=INK, lw=1, ls="--")
        ax.set_title(f"本当の倍率 {r}倍", fontsize=11)
        ax.set_xlabel("1回落ちたとき戻す確率")
        ax.set_xticks([0.1, 0.3, 0.6]); ax.set_ylim(0, 2.4)
    axes[0].set_ylabel("見かけの倍率（各20回の平均）")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("戻す人が多いほど③④は下に寄り、①②は本当の倍率の近くに残る（人ごとの落ちやすさの揺れ1.0）", fontsize=11.5, y=1.02)
    save(fig, "a1491_grid.png", "出典：" + SRC + "。各20回", y=-0.06)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
