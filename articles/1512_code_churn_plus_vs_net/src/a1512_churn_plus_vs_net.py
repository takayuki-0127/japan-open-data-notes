"""A1512 変更の量を「足した行＋消した行」で数えるか「足した行−消した行」で数えるかで、書き直しの多い月と新しく書き足した月はどちらが大きく見えるのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SRC = "出典：架空のアプリの変更の記録（作成者が置いた月ごとの変更の中身からの乱数、seed 1512）"
SEED = 1512
# 月ごとの変更の中身（1か所の手入れが 書き足し・書き直し・削る のどれか）の割合。作成者が置いた値
MIX = {"書き足し中心": (0.75, 0.20, 0.05), "書き直し中心": (0.20, 0.70, 0.10), "整理（削る）中心": (0.15, 0.35, 0.50)}
MONTH_TYPE = ["書き足し中心", "書き足し中心", "書き足し中心", "書き直し中心", "書き直し中心", "整理（削る）中心",
              "書き足し中心", "書き足し中心", "書き直し中心", "書き直し中心", "書き足し中心", "整理（削る）中心"]
PARTS = list("ABCDEFGH")
CHANGES_PER_MONTH = 80
SIZE_MED, SIZE_SD = 12.0, 0.9      # 書き足す・削る行の数（中央値12行、対数の標準偏差0.9）
REW_MED, REW_SD = 12.0, 0.8        # 書き直す前の行の数
RATIO_SD = 0.3                     # 書き直したあとの行の数÷前の行の数 の散らばり（対数の標準偏差）
MEASURES = ["truth", "plus", "net", "added", "bigger"]
LABEL = {"truth": "手を入れた行（作成者の物差し）", "plus": "足した行＋消した行", "net": "足した行−消した行",
         "added": "足した行だけ", "bigger": "変更ごとに大きい方"}


def lognorm(rng, med, sd, n):
    return np.maximum(1, np.round(np.exp(np.log(med) + sd * rng.standard_normal(n)))).astype(int)


def make_year(rng, mix_rew=None, ratio_med=1.0, hunks_mean=2.5, months=MONTH_TYPE):
    """1年分の変更の記録。1行＝1つの変更（どの部分に何行足し何行消したか）"""
    rows = []
    cid = 0
    for m, mt in enumerate(months, start=1):
        p = np.array(MIX[mt], dtype=float)
        if mix_rew is not None and mt == "書き直し中心":
            rest = p[[0, 2]] / p[[0, 2]].sum() * (1 - mix_rew)
            p = np.array([rest[0], mix_rew, rest[1]])
        nchg = rng.poisson(CHANGES_PER_MONTH)
        nh = 1 + rng.poisson(hunks_mean - 1, nchg)
        tot = nh.sum()
        kind = rng.choice(3, size=tot, p=p)
        add_sz = lognorm(rng, SIZE_MED, SIZE_SD, tot)
        del_sz = lognorm(rng, SIZE_MED, SIZE_SD, tot)
        rk = lognorm(rng, REW_MED, REW_SD, tot)
        rnew = np.maximum(1, np.round(rk * np.exp(np.log(ratio_med) + RATIO_SD * rng.standard_normal(tot)))).astype(int)
        a = np.where(kind == 0, add_sz, np.where(kind == 1, rnew, 0))
        d = np.where(kind == 2, del_sz, np.where(kind == 1, rk, 0))
        t = np.maximum(a, d)
        idx = np.repeat(np.arange(nchg), nh)
        A = np.bincount(idx, a, nchg).astype(int); D = np.bincount(idx, d, nchg).astype(int); T = np.bincount(idx, t, nchg).astype(int)
        R = np.bincount(idx, kind == 1, nchg).astype(int)
        part = rng.choice(len(PARTS), size=nchg)
        for i in range(nchg):
            cid += 1
            rows.append((cid, m, mt, PARTS[part[i]], int(nh[i]), int(R[i]), int(A[i]), int(D[i]), int(T[i])))
    df = pd.DataFrame(rows, columns=["change_id", "month", "month_type", "part", "spots", "rewrite_spots", "added", "deleted", "true_touched"])
    return df


def monthly(df):
    g = df.assign(plus=df.added + df.deleted, net=df.added - df.deleted, bigger=np.maximum(df.added, df.deleted))
    mo = g.groupby(["month", "month_type"]).agg(truth=("true_touched", "sum"), plus=("plus", "sum"), net=("net", "sum"),
                                                added=("added", "sum"), bigger=("bigger", "sum"), changes=("change_id", "size")).reset_index()
    return mo


def type_ratio(mo):
    """書き直し中心の月の平均 ÷ 書き足し中心の月の平均（物差しごと）"""
    r = mo[mo.month_type == "書き直し中心"][MEASURES].mean(); a = mo[mo.month_type == "書き足し中心"][MEASURES].mean()
    return {k: float(r[k] / a[k]) for k in MEASURES}


def ranks(x):
    return pd.Series(x).rank().to_numpy()


def rank_corr(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def r3(x):
    return round(float(x), 3)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"setup": {"months": 12, "month_type": MONTH_TYPE, "mix_add_rewrite_delete": {k: list(v) for k, v in MIX.items()},
                     "changes_per_month_mean": CHANGES_PER_MONTH, "spots_per_change_mean": 2.5,
                     "add_delete_size_median": SIZE_MED, "add_delete_size_logsd": SIZE_SD,
                     "rewrite_before_median": REW_MED, "rewrite_before_logsd": REW_SD,
                     "rewrite_after_over_before_median": 1.0, "rewrite_after_over_before_logsd": RATIO_SD}}
    df = make_year(rng)
    df.to_csv(DATA / "changes.csv", index=False)
    mo = monthly(df)
    for k in ["plus", "net", "added", "bigger"]:
        mo[f"{k}_over_truth"] = (mo[k] / mo.truth).round(3)
    mo.to_csv(RES / "monthly.csv", index=False)
    res["base_year"] = {"changes": int(len(df)), "truth_total": int(mo.truth.sum()), "plus_total": int(mo.plus.sum()),
                        "net_total": int(mo.net.sum()), "added_total": int(mo.added.sum()), "bigger_total": int(mo.bigger.sum())}
    by_type = mo.groupby("month_type")[MEASURES].mean().round(1)
    res["base_type_mean"] = {t: {k: float(by_type.loc[t, k]) for k in MEASURES} for t in by_type.index}
    res["base_type_ratio_rewrite_over_add"] = {k: r3(v) for k, v in type_ratio(mo).items()}
    res["base_rank_corr_vs_truth"] = {k: r3(rank_corr(mo[k], mo.truth)) for k in ["plus", "net", "added", "bigger"]}
    res["base_top_month"] = {k: int(mo.loc[mo[k].idxmax(), "month"]) for k in MEASURES}
    res["base_top_month_type"] = {k: str(mo.loc[mo[k].idxmax(), "month_type"]) for k in MEASURES}
    # 書き直しだけの手入れ（前と後が同じ行数）なら、式どおり 足した＋消した＝2倍、足した−消した＝0
    res["formula_pure_rewrite_same_size"] = {"plus_over_truth": 2.0, "net_over_truth": 0.0}
    # 変更ごとに大きい方：手入れが1か所の変更ではちょうど手を入れた行と同じ、何か所もまざると小さく出る
    one = df[df.spots == 1]; many = df[df.spots >= 3]
    res["bigger_over_truth_by_spots"] = {"spots1": r3(np.maximum(one.added, one.deleted).sum() / one.true_touched.sum()),
                                         "spots3plus": r3(np.maximum(many.added, many.deleted).sum() / many.true_touched.sum())}
    # くり返し（1年を作り直して300回）
    reps = []
    for i in range(300):
        mo_i = monthly(make_year(rng))
        tr = type_ratio(mo_i)
        reps.append({**{f"ratio_{k}": tr[k] for k in MEASURES},
                     **{f"rho_{k}": rank_corr(mo_i[k], mo_i.truth) for k in ["plus", "net", "added", "bigger"]},
                     **{f"top_is_rewrite_{k}": float(mo_i.loc[mo_i[k].idxmax(), "month_type"] == "書き直し中心") for k in MEASURES}})
    rp = pd.DataFrame(reps)
    rp.round(4).to_csv(RES / "replicates.csv", index=False)
    res["reps"] = {"n": 300,
                   "ratio_mean": {k: r3(rp[f"ratio_{k}"].mean()) for k in MEASURES},
                   "ratio_p05": {k: r3(rp[f"ratio_{k}"].quantile(0.05)) for k in MEASURES},
                   "ratio_p95": {k: r3(rp[f"ratio_{k}"].quantile(0.95)) for k in MEASURES},
                   "rewrite_bigger_pct": {k: r3(100 * (rp[f"ratio_{k}"] > 1).mean()) for k in MEASURES},
                   "rho_mean": {k: r3(rp[f"rho_{k}"].mean()) for k in ["plus", "net", "added", "bigger"]},
                   "top_month_is_rewrite_pct": {k: r3(100 * rp[f"top_is_rewrite_{k}"].mean()) for k in MEASURES}}
    # 確かめ：27通り
    grid = []
    for ratio_med in (0.7, 1.0, 1.4):
        for mix_rew in (0.5, 0.7, 0.9):
            for hm in (1.0, 2.5, 5.0):
                acc = []
                for i in range(60):
                    acc.append(type_ratio(monthly(make_year(rng, mix_rew=mix_rew, ratio_med=ratio_med, hunks_mean=hm))))
                a = pd.DataFrame(acc).mean()
                grid.append({"rewrite_after_over_before": ratio_med, "rewrite_share_in_rewrite_months": mix_rew, "spots_per_change": hm,
                             **{f"ratio_{k}": r3(a[k]) for k in MEASURES}})
    g = pd.DataFrame(grid); g["plus_ratio_over_truth_ratio"] = (g.ratio_plus / g.ratio_truth).round(3); g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"n": len(g), **{f"ratio_{k}_min": r3(g[f"ratio_{k}"].min()) for k in MEASURES},
                           **{f"ratio_{k}_max": r3(g[f"ratio_{k}"].max()) for k in MEASURES},
                           "plus_over_truth_ratio_min": r3((g.ratio_plus / g.ratio_truth).min()),
                           "plus_over_truth_ratio_max": r3((g.ratio_plus / g.ratio_truth).max()),
                           "n_plus_rewrite_bigger": int((g.ratio_plus > 1).sum()), "n_truth_rewrite_bigger": int((g.ratio_truth > 1).sum()),
                           "n_net_rewrite_bigger": int((g.ratio_net > 1).sum())}
    figs(mo, res, g)
    (RES / "a1512_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("done", round(time.time() - t0, 1), "sec")


def figs(mo, res, g):
    # 図1：月ごとの4つの物差し
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(12); w = 0.2
    cols = {"truth": INK, "plus": ORANGE, "bigger": GREEN, "net": BLUE}
    for j, k in enumerate(["truth", "plus", "bigger", "net"]):
        ax.bar(x + (j - 1.5) * w, mo[k], w, color=cols[k], label=LABEL[k])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{m}月\n{t[:4] if t.startswith('書き') else '整理'}" for m, t in zip(mo.month, mo.month_type)], fontsize=8)
    ax.set_ylabel("月の変更の量（行）")
    ax.set_title("書き直し中心の月（4・5・9・10月）は、足した＋消したで大きく、足した−消したで小さく出た", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    save(fig, "a1512_monthly.png", SRC, y=-0.1)
    # 図2：書き直し中心の月 ÷ 書き足し中心の月（300回の平均と5〜95%）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ks = ["truth", "plus", "bigger", "added", "net"]
    m = [res["reps"]["ratio_mean"][k] for k in ks]
    lo = [res["reps"]["ratio_mean"][k] - res["reps"]["ratio_p05"][k] for k in ks]
    hi = [res["reps"]["ratio_p95"][k] - res["reps"]["ratio_mean"][k] for k in ks]
    ax.barh(np.arange(len(ks)), m, xerr=[lo, hi], color=[INK, ORANGE, GREEN, LIGHT, BLUE], capsize=3)
    for i, v in enumerate(m):
        ax.text(max(v, 0) + 0.08, i + 0.25, f"{v:.3f}倍", fontsize=9)
    ax.axvline(1, color=GRAY, lw=0.8, ls="--"); ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(ks))); ax.set_yticklabels([LABEL[k] for k in ks]); ax.invert_yaxis()
    ax.set_xlabel("書き直し中心の月の平均 ÷ 書き足し中心の月の平均（倍）")
    ax.set_title("1を超えると書き直し中心の月が大きく見える（1年を作り直して300回、線は5〜95%）", fontsize=10.5)
    save(fig, "a1512_ratio.png", SRC)
    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    for ax, rm in zip(axes, (0.7, 1.0, 1.4)):
        d = g[g.rewrite_after_over_before == rm].reset_index(drop=True)
        xx = np.arange(len(d))
        for k, c, mk in (("truth", INK, "o"), ("plus", ORANGE, "s"), ("bigger", GREEN, "^"), ("net", BLUE, "D")):
            ax.plot(xx, d[f"ratio_{k}"], mk, color=c, label=LABEL[k], ms=5)
        ax.axhline(1, color=GRAY, lw=0.8, ls="--"); ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(xx); ax.set_xticklabels([f"{r.rewrite_share_in_rewrite_months:g}/{r.spots_per_change:g}" for r in d.itertuples()], rotation=60, fontsize=8)
        ax.set_title(f"書き直したあと÷前の行数：{rm:g}", fontsize=10)
    axes[0].set_ylabel("書き直し中心の月 ÷ 書き足し中心の月（倍）")
    axes[1].set_xlabel("書き直し中心の月の書き直しの割合／1つの変更の手入れの数")
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("27通り：足した＋消したは書き直し中心の月をいつも大きく、足した−消したは小さく見せた", fontsize=11.5, y=1.03)
    save(fig, "a1512_grid.png", SRC, y=-0.13)


if __name__ == "__main__":
    main()
