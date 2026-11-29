"""1496 落ちやすい端末の人ほど使うのをやめていくと、新しい版の落ちる率は日を追って下がって見えるが、そのうち版が良くなった分ではないのはどれだけか？（架空のデータ）

作成者が置いた架空の写真整理のアプリ。新しい版を全員に配った日を1日目とし、28日を1日ずつ動かす。利用者15万人。
・端末の種類 A〜F の割合 25・25・20・15・10・5%。起動1万回あたりの落ちる件数の置き値 A 10・B 15・C 20・D 40・E 100・F 300
・同じ端末の種類の中でも、利用者ごとに落ちやすさが違う（置き値×その人の倍率。倍率は平均1の右に長い形、ばらつきの大きさ〔標準偏差÷平均〕1.0）
・1日に開く回数の平均は利用者ごとに違う（平均3回、ばらつきの大きさ1.0の右に長い形）。その日の回数は、それを平均とする数の乱数
・落ちた1回ごとに、その人が使うのをやめる確からしさ h（基本30%）。落ちなくても1日0.2%の人がやめる。やめた人は戻らない
・場面：S0 版は良くならない（28日とも同じ）／S1 15日目に直した版を出し、F の落ちる件数が半分になる（ほかは同じ）
数える値：1〜7日目と22〜28日目の、起動1万回あたりの落ちる件数（見かけ）と、その下がり幅
         「版が良くなった分」＝1日目の利用者が全員そのまま使い続けたときの見込み（起動の回数で重みを付けた置き値の平均）の下がり幅
         「版が良くなった分ではない分」＝見かけの下がり幅−版が良くなった分（やめた人で顔ぶれが変わった分）
         端末の種類ごとの率を1〜7日目の起動の割合で重みを付けてそろえた率でも、同じ下がり幅を数える（端末の種類でそろえても残る分）
基本は10回くり返して平均と範囲。確かめ：h 10・20・30・50% × 同じ端末の中のばらつき 0・1.0・2.0（S0・S1、各2回）
seed 1496
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1496
SRC = "架空の写真整理のアプリの利用者（作成者が置いた端末の種類・落ちる件数・やめる確からしさからの乱数、seed 1496）"
N = 150_000
DAYS = 28
DEV = list("ABCDEF")
DEV_SHARE = np.array([0.25, 0.25, 0.20, 0.15, 0.10, 0.05])
DEV_RATE = np.array([10, 15, 20, 40, 100, 300]) / 10_000
OPEN_MEAN, OPEN_CV = 3.0, 1.0
H_BASE, CV_BASE = 0.30, 1.0
QUIT_BASE = 0.002
FIX_DAY, FIX_DEV, FIX_MULT = 15, 5, 0.5
HS = [0.10, 0.20, 0.30, 0.50]
CVS = [0.0, 1.0, 2.0]
REPS_BASE, REPS_GRID = 10, 2


def r(x, d=3):
    return round(float(x), d) + 0.0


def right_long(rng, mean, cv, n):
    if cv == 0:
        return np.full(n, mean)
    k = 1 / cv ** 2
    return rng.gamma(k, mean / k, n)


def dev_mult(day, scenario):
    m = np.ones(len(DEV))
    if scenario == "S1" and day >= FIX_DAY:
        m[FIX_DEV] = FIX_MULT
    return m


def simulate(rng, h, cv, scenario, keep_daily=False):
    dev = rng.choice(len(DEV), N, p=DEV_SHARE)
    um = right_long(rng, 1.0, cv, N)
    lam = right_long(rng, OPEN_MEAN, OPEN_CV, N)
    base_p = DEV_RATE[dev] * um
    alive = np.ones(N, bool)
    daily = []
    for day in range(1, DAYS + 1):
        p = np.minimum(base_p * dev_mult(day, scenario)[dev], 1.0)
        L = np.where(alive, rng.poisson(lam), 0)
        C = rng.binomial(L, p)
        rec = {"day": day, "users": int(alive.sum()), "launches": int(L.sum()), "crashes": int(C.sum())}
        for j, d in enumerate(DEV):
            sel = dev == j
            rec[f"launch_{d}"] = int(L[sel].sum()); rec[f"crash_{d}"] = int(C[sel].sum()); rec[f"users_{d}"] = int((alive & sel).sum())
        # 1日目の利用者が全員そのまま使い続けたときの見込み（乱数の振れなし）
        rec["fixed_per10k"] = float((lam * p).sum() / lam.sum() * 1e4)
        daily.append(rec)
        quit_p = 1 - (1 - h) ** C * (1 - QUIT_BASE)
        alive &= ~(rng.random(N) < quit_p)
    dd = pd.DataFrame(daily)
    dd["obs_per10k"] = dd["crashes"] / dd["launches"] * 1e4
    return dd, dev, um, lam


def decompose(dd):
    w1, w4 = dd[dd.day <= 7], dd[dd.day >= 22]
    obs1 = w1["crashes"].sum() / w1["launches"].sum() * 1e4
    obs4 = w4["crashes"].sum() / w4["launches"].sum() * 1e4
    fx1 = (w1["fixed_per10k"] * w1["launches"]).sum() / w1["launches"].sum()   # 週の中で日ごとの見込みを起動で重み
    fx4 = (w4["fixed_per10k"] * w4["launches"]).sum() / w4["launches"].sum()
    # 端末の種類でそろえた率（1〜7日目の起動の割合で重み）
    wt = np.array([w1[f"launch_{d}"].sum() for d in DEV], float); wt /= wt.sum()
    rd1 = np.array([w1[f"crash_{d}"].sum() / w1[f"launch_{d}"].sum() for d in DEV]) * 1e4
    rd4 = np.array([w4[f"crash_{d}"].sum() / max(w4[f"launch_{d}"].sum(), 1) for d in DEV]) * 1e4
    std1, std4 = (wt * rd1).sum(), (wt * rd4).sum()
    drop = obs1 - obs4
    ver = fx1 - fx4
    std_drop = std1 - std4
    first = dd[dd.day == 1].iloc[0]; last = dd[dd.day == DAYS].iloc[0]
    return {"obs_w1_per10k": obs1, "obs_w4_per10k": obs4, "obs_drop": drop,
            "fixed_w1_per10k": fx1, "fixed_w4_per10k": fx4, "version_drop": ver,
            "not_version_drop": drop - ver, "not_version_share_pct": (drop - ver) / drop * 100 if drop > 0 else np.nan,
            "std_w1_per10k": std1, "std_w4_per10k": std4, "std_drop": std_drop,
            "std_not_version_drop": std_drop - ver,
            "std_not_version_share_of_not_version_pct": (std_drop - ver) / (drop - ver) * 100 if drop - ver > 0 else np.nan,
            "users_left_pct": last["users"] / first["users"] * 100,
            "users_left_F_pct": last["users_F"] / first["users_F"] * 100,
            "users_left_A_pct": last["users_A"] / first["users_A"] * 100,
            "F_launch_share_w1_pct": w1["launch_F"].sum() / w1["launches"].sum() * 100,
            "F_launch_share_w4_pct": w4["launch_F"].sum() / w4["launches"].sum() * 100}


def main():
    rng = np.random.default_rng(SEED)

    # ① 基本（h 10%、ばらつき 0.8）、S0・S1 を10回ずつ
    brows, daily_keep = [], {}
    for sc in ("S0", "S1"):
        for rep in range(REPS_BASE):
            dd, dev, um, lam = simulate(rng, H_BASE, CV_BASE, sc)
            res = decompose(dd); res.update({"scenario": sc, "rep": rep + 1})
            brows.append(res)
            if rep == 0:
                daily_keep[sc] = dd
                if sc == "S0":
                    pd.DataFrame({"user": np.arange(3000), "device": np.array(DEV)[dev[:3000]],
                                  "user_crash_mult": np.round(um[:3000], 4), "opens_per_day_mean": np.round(lam[:3000], 4)}
                                 ).to_csv(DATA / "users_first3000.csv", index=False)
    bd = pd.DataFrame(brows)
    cols = ["scenario", "rep"] + [c for c in bd.columns if c not in ("scenario", "rep")]
    bd = bd[cols].round(4)
    bd.to_csv(RES / "base_reps.csv", index=False)
    for sc, dd in daily_keep.items():
        out = dd.copy(); out["fixed_per10k"] = out["fixed_per10k"].round(4); out["obs_per10k"] = out["obs_per10k"].round(4)
        out.to_csv(RES / f"daily_{sc}_rep1.csv", index=False)

    summ = []
    for sc, g in bd.groupby("scenario"):
        row = {"scenario": sc}
        for c in ["obs_w1_per10k", "obs_w4_per10k", "obs_drop", "version_drop", "not_version_drop", "not_version_share_pct",
                  "std_drop", "std_not_version_drop", "std_not_version_share_of_not_version_pct",
                  "users_left_pct", "users_left_F_pct", "users_left_A_pct", "F_launch_share_w1_pct", "F_launch_share_w4_pct"]:
            row[c + "_mean"] = r(g[c].mean(), 3)
            row[c + "_min"] = r(g[c].min(), 3)
            row[c + "_max"] = r(g[c].max(), 3)
        summ.append(row)
    sm = pd.DataFrame(summ)
    sm.to_csv(RES / "base_summary.csv", index=False)

    # ② 確かめ：h × ばらつき
    grows = []
    for sc in ("S0", "S1"):
        for h in HS:
            for cv in CVS:
                vals = [decompose(simulate(rng, h, cv, sc)[0]) for _ in range(REPS_GRID)]
                g = pd.DataFrame(vals).mean()
                grows.append({"scenario": sc, "h_pct": r(h * 100, 0), "within_cv": cv,
                              **{k: r(v, 3) for k, v in g.items()}})
    gd = pd.DataFrame(grows)
    gd.to_csv(RES / "grid_h_cv.csv", index=False)

    s0 = sm[sm.scenario == "S0"].iloc[0]; s1 = sm[sm.scenario == "S1"].iloc[0]
    g1 = gd[gd.scenario == "S1"]; g0 = gd[gd.scenario == "S0"]
    main_json = {
        "setting": {"users": N, "days": DAYS, "device_share": dict(zip(DEV, DEV_SHARE.tolist())),
                    "device_per10k": dict(zip(DEV, (DEV_RATE * 1e4).round(1).tolist())), "quit_per_crash_base": H_BASE,
                    "within_cv_base": CV_BASE, "quit_daily_base": QUIT_BASE, "fix_day": FIX_DAY, "fix": "F を半分",
                    "reps_base": REPS_BASE, "reps_grid": REPS_GRID},
        "S0": s0.drop("scenario").to_dict(), "S1": s1.drop("scenario").to_dict(),
        "grid_S1_not_version_share_pct_range": [r(g1["not_version_share_pct"].min(), 2), r(g1["not_version_share_pct"].max(), 2)],
        "grid_S0_obs_drop_range": [r(g0["obs_drop"].min(), 3), r(g0["obs_drop"].max(), 3)],
        "grid_S1_std_left_share_range_pct": [r(g1["std_not_version_share_of_not_version_pct"].min(), 2),
                                             r(g1["std_not_version_share_of_not_version_pct"].max(), 2)],
    }
    (RES / "a1496_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：日ごとの見かけの率と、全員が使い続けたときの見込み（1回目）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    for ax, sc, ttl in ((axes[0], "S0", "S0：版は良くならない"), (axes[1], "S1", "S1：15日目に F を半分に直す")):
        dd = daily_keep[sc]
        ax.plot(dd["day"], dd["obs_per10k"], color=ORANGE, marker="o", ms=3, label="見かけ（その日の落ちた件数÷起動）")
        ax.plot(dd["day"], dd["fixed_per10k"], color=BLUE, lw=2, label="1日目の利用者が全員使い続けたときの見込み")
        ax.set_title(ttl, fontsize=11.5); ax.set_xlabel("新しい版を全員に配ってからの日")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("起動1万回あたりの落ちる件数")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("落ちやすい人がやめていくと、版が同じでも率は下がって見える（1回目）", fontsize=12.5, y=1.03)
    save(fig, "a1496_daily.png", SRC + "\n落ちた1回ごとに30%でやめる、同じ端末の中のばらつき1.0と置いた")

    # 図2：下がり幅の内訳（10回の平均）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    x = np.arange(2)
    ver = [s0["version_drop_mean"], s1["version_drop_mean"]]
    nv_std = [s0["std_not_version_drop_mean"], s1["std_not_version_drop_mean"]]
    nv_dev = [a - b for a, b in zip([s0["not_version_drop_mean"], s1["not_version_drop_mean"]], nv_std)]
    ax.bar(x, ver, 0.5, color=BLUE, label="版が良くなった分")
    ax.bar(x, nv_dev, 0.5, bottom=ver, color=ORANGE, label="やめた人の分のうち、端末の種類でそろえると消える分")
    ax.bar(x, nv_std, 0.5, bottom=np.array(ver) + np.array(nv_dev), color=LIGHT, label="やめた人の分のうち、端末でそろえても残る分")
    for i in range(2):
        tot = ver[i] + nv_dev[i] + nv_std[i]
        sh = [s0, s1][i]["not_version_share_pct_mean"]
        ax.text(i, tot + 0.15, f"下がり幅 {tot:.3f}件\n版が良くなった分ではない {sh:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["S0：版は良くならない", "S1：15日目に F を半分に直す"])
    ax.set_ylim(0, (max(ver[i] + nv_dev[i] + nv_std[i] for i in range(2))) * 1.45)
    ax.set_ylabel("下がり幅（起動1万回あたりの件数）", fontsize=10)
    ax.set_title("1〜7日目から22〜28日目への見かけの下がり幅の内訳（10回の平均）", fontsize=11.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1496_breakdown.png", SRC + "\n版が良くなった分は、1日目の利用者が全員使い続けたときの見込みの下がり幅（置いた値からの計算）")

    # 図3：h ごとの、版が良くなった分ではない割合（S1）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xx = np.arange(len(HS)); w = 0.26
    for j, (cv, col) in enumerate(zip(CVS, (GREEN, BLUE, ORANGE))):
        v = [g1[(g1.h_pct == h * 100) & (g1.within_cv == cv)]["not_version_share_pct"].iloc[0] for h in HS]
        ax.bar(xx + (j - 1) * w, v, w, color=col, label=f"同じ端末の中のばらつき {cv:g}")
        for i, vv in enumerate(v):
            ax.text(i + (j - 1) * w, vv + 1.5, f"{vv:.3f}", ha="center", fontsize=7)
    ax.set_xticks(xx); ax.set_xticklabels([f"{int(h*100)}%" for h in HS])
    ax.set_ylim(0, 100)
    ax.set_xlabel("落ちた1回ごとに使うのをやめる確からしさ")
    ax.set_ylabel("下がり幅のうち、版が良くなった分ではない割合（%）", fontsize=10)
    ax.set_title("S1 で、見かけの下がり幅のうち版のおかげでない割合（各2回の平均）", fontsize=12)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1496_grid.png", SRC)


if __name__ == "__main__":
    main()
