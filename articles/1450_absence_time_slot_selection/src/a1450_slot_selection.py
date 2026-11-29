"""1450 時間を指定した荷物の不在率が低いのは、指定したからか、家にいる時間の決まった人ほど指定するからか？（架空のデータ）

作成者が置いた架空の配送の記録。届け先は2万、1届け先あたり荷物10個（1個ごとに1回目の訪問だけを数える）。
届け先 i の「家にいる時間の決まらなさ」z_i を平均0・標準偏差1の山の形で置く（小さいほど決まった時間に家にいる）。
指定のない荷物の不在の確率：logit(0.2)＋sigma×z_i＋その日の振れ d（平均0・標準偏差 tau）を 0〜1 に直したもの。
荷物ごとに時間を指定する確率：logit(0.25)−gamma×z_i＋lam×d を 0〜1 に直したもの（基本 gamma＝1、lam＝0）。
指定した荷物の不在の確率は、指定のないときの (1−eff) 倍（指定の効き目 eff：基本0、確かめで0.25・0.5）。
比べ方：①指定なしの荷物の不在率−指定ありの荷物の不在率、②同じ届け先の中で、指定なしと指定ありの不在率の差を
指定ありの荷物の数で重みづけて平均（両方の荷物がある届け先だけ）。本当の効き目は、指定した荷物で減った不在の確率の平均。
基本は sigma＝1、tau＝0.5、2万届け先×20回。確かめ：gamma（0・0.5・1・1.5）×sigma（0.5・1・1.5）の12通り（効き目0、各5回）、
その日に家にいない見込みの日ほど指定する（lam＝1）置き方。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1450
SRC = "架空の配送の記録（作成者が置いた届け先ごとの不在の確率と指定のしやすさからの乱数、seed 1450）"
N, PER, REPS = 20000, 10, 20
L_ABS, L_SPEC = np.log(0.2 / 0.8), np.log(0.25 / 0.75)
TAU = 0.5
EFFS = [0.0, 0.25, 0.5]


def r(x, d=4):
    return round(float(x), d) + 0.0


def sig(x):
    return 1 / (1 + np.exp(-x))


def run(rng, eff, gamma=1.0, sigma=1.0, lam=0.0, keep=False):
    z = rng.standard_normal(N)
    d = rng.normal(0, TAU, (N, PER))
    a = sig(L_ABS + sigma * z[:, None] + d)
    sp = rng.random((N, PER)) < sig(L_SPEC - gamma * z[:, None] + lam * d)
    p = np.where(sp, a * (1 - eff), a)
    ab = rng.random((N, PER)) < p
    un = ~sp
    rate_un, rate_sp = ab[un].mean(), ab[sp].mean()
    true_eff = (a[sp] * eff).mean()
    n_sp, n_un = sp.sum(1), un.sum(1)
    both = (n_sp > 0) & (n_un > 0)
    ru = (ab & un).sum(1)[both] / n_un[both]
    rs = (ab & sp).sum(1)[both] / n_sp[both]
    within = np.sum(n_sp[both] * (ru - rs)) / n_sp[both].sum()
    out = {"share_specified": sp.mean(), "absent_unspecified": rate_un, "absent_specified": rate_sp,
           "simple_diff": rate_un - rate_sp, "true_effect": true_eff, "within_diff": within,
           "share_dest_both": both.mean(),
           "share_spec_parcels_in_both": n_sp[both].sum() / n_sp.sum(),
           "base_absent_specified": a[sp].mean(), "base_absent_unspecified": a[un].mean()}
    if keep:
        out["_keep"] = (z, sp, ab, a)
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_destinations": N, "parcels_per_destination": PER, "reps": REPS, "tau_day": TAU}

    rows, keep = [], None
    for eff in EFFS:
        for rep in range(REPS):
            o = run(rng, eff, keep=(eff == 0 and rep == 0))
            if "_keep" in o:
                keep = o.pop("_keep")
            rows.append({"eff": eff, "rep": rep, **o})
    df = pd.DataFrame(rows)
    g, lo, hi = df.groupby("eff").mean(), df.groupby("eff").min(), df.groupby("eff").max()
    base = []
    for eff in EFFS:
        x = g.loc[eff]
        base.append({"eff": eff, "share_specified": r(x.share_specified), "absent_unspecified": r(x.absent_unspecified),
                     "absent_specified": r(x.absent_specified), "simple_diff": r(x.simple_diff),
                     "simple_diff_min": r(lo.loc[eff].simple_diff), "simple_diff_max": r(hi.loc[eff].simple_diff),
                     "true_effect": r(x.true_effect), "selection_part": r(x.simple_diff - x.true_effect),
                     "within_diff": r(x.within_diff), "within_minus_true": r(x.within_diff - x.true_effect),
                     "simple_over_true": r(x.simple_diff / x.true_effect, 2) if x.true_effect > 0 else None,
                     "within_diff_min": r(lo.loc[eff].within_diff),
                     "within_diff_max": r(hi.loc[eff].within_diff),
                     "ratio_specified_to_unspecified": r(x.absent_specified / x.absent_unspecified, 3),
                     "base_absent_specified": r(x.base_absent_specified),
                     "base_absent_unspecified": r(x.base_absent_unspecified),
                     "share_dest_both": r(x.share_dest_both), "share_spec_parcels_in_both": r(x.share_spec_parcels_in_both)})
    pd.DataFrame(base).to_csv(RES / "by_effect.csv", index=False)
    res["by_effect"] = base

    # 確かめ1：gamma × sigma の12通り（効き目0）
    grid = []
    for gamma in [0.0, 0.5, 1.0, 1.5]:
        for sigma in [0.5, 1.0, 1.5]:
            s = pd.DataFrame([run(rng, 0.0, gamma=gamma, sigma=sigma) for _ in range(5)]).mean()
            grid.append({"gamma": gamma, "sigma": sigma, "share_specified": r(s.share_specified),
                         "absent_unspecified": r(s.absent_unspecified), "absent_specified": r(s.absent_specified),
                         "simple_diff": r(s.simple_diff), "within_diff": r(s.within_diff)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid12.csv", index=False)
    sel = gd[gd.gamma > 0]
    res["grid12"] = {"simple_diff_min_gamma_pos": float(sel.simple_diff.min()),
                     "simple_diff_max_gamma_pos": float(sel.simple_diff.max()),
                     "simple_diff_gamma0": [float(v) for v in gd[gd.gamma == 0].simple_diff],
                     "within_abs_max": float(gd.within_diff.abs().max())}

    # 確かめ2：その日に家にいない見込みの日ほど指定する（lam＝1）
    day = []
    for eff in EFFS:
        s = pd.DataFrame([run(rng, eff, lam=1.0) for _ in range(10)]).mean()
        day.append({"eff": eff, "lam": 1.0, "simple_diff": r(s.simple_diff), "true_effect": r(s.true_effect),
                    "within_diff": r(s.within_diff)})
    pd.DataFrame(day).to_csv(RES / "day_selection.csv", index=False)
    res["day_selection"] = day

    # data：効き目0の1回目、届け先ごとのまとめ
    z, sp, ab, a = keep
    pd.DataFrame({"dest_id": np.arange(1, N + 1), "regularity_z": np.round(z, 4),
                  "mean_absent_prob": np.round(a.mean(1), 4), "n_specified": sp.sum(1),
                  "absent_specified": (ab & sp).sum(1), "n_unspecified": (~sp).sum(1),
                  "absent_unspecified": (ab & ~sp).sum(1)}).to_csv(DATA / "destinations_one_run.csv", index=False)
    # 指定のしやすさの5段ごと（効き目0の1回目）
    qz = pd.qcut(z, 5, labels=False)
    rows5 = []
    for k in range(5):
        m = qz == k
        rows5.append({"group": k + 1, "z_mean": r(z[m].mean(), 3), "share_specified": r(sp[m].mean()),
                      "absent_unspecified": r(ab[m][~sp[m]].mean()), "absent_specified": r(ab[m][sp[m]].mean()),
                      "diff": r(ab[m][~sp[m]].mean() - ab[m][sp[m]].mean())})
    pd.DataFrame(rows5).to_csv(RES / "by_regularity5_one_run.csv", index=False)
    res["by_regularity5_one_run"] = rows5

    # 図1：効き目0でも指定ありの不在率は低い
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x0 = g.loc[0.0]
    vals = [x0.absent_unspecified, x0.absent_specified]
    ax.bar([0, 1], vals, 0.55, color=[GRAY, BLUE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v*100:.2f}%", ha="center", fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["時間の指定なしの荷物", "時間を指定した荷物"])
    ax.set_ylim(0, 0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("1回目の訪問の不在率")
    ax.set_title("指定の効き目を0と置いても、指定した荷物の不在率は低く出た")
    save(fig, "a1450_simple_gap.png", "出典：" + SRC + "。効き目0、2万届け先×10個×20回の平均")

    # 図2：比べ方ごとの差と本当の効き目
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    w = 0.26
    labs = ["①指定なし−指定あり", "②同じ届け先の中で比べる", "本当の効き目"]
    cols = [ORANGE, BLUE, INK]
    for j, key in enumerate(["simple_diff", "within_diff", "true_effect"]):
        vals = [g.loc[e][key] for e in EFFS]
        xs = np.arange(3) + (j - 1) * w
        ax.bar(xs, vals, w, color=cols[j], label=labs[j])
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.002, f"{v*100:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"効き目 {e:g}\n（不在が{int(e*100)}%減る）" for e in EFFS])
    ax.set_ylim(0, 0.235)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_ylabel("不在率の差（ポイント）")
    ax.set_title("①の差には、指定する人の違いの分が上乗せされた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1450_methods.png", "出典：" + SRC + "。2万届け先×10個×20回の平均")

    # 図3：選び方の強さと①の差（効き目0）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for k, sigma in enumerate([0.5, 1.0, 1.5]):
        sub = gd[gd.sigma == sigma]
        xs = np.arange(4) + (k - 1) * w
        ax.bar(xs, sub.simple_diff, w, color=[LIGHT, BLUE, INK][k], label=f"届け先どうしの差 {sigma:g}")
        for xx, v in zip(xs, sub.simple_diff):
            ax.text(xx, max(v, 0) + 0.002, f"{v*100:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["0（無関係）", "0.5", "1（基本）", "1.5"])
    ax.set_xlabel("家にいる時間の決まった人ほど指定する度合い")
    ax.set_ylabel("①指定なし−指定あり（ポイント）")
    ax.set_ylim(0, 0.245)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}"))
    ax.set_title("指定の効き目0でも、①の差は選び方と届け先どうしの差で大きくなった")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1450_grid.png", "出典：" + SRC + "。効き目0、12通り各5回の平均")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1450_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
