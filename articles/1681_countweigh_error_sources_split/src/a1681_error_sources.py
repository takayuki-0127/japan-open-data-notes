"""1681 5,000個の個数のずれは、見本の誤差・数える品の個体差・はかりの目盛りのどれからどれだけ来るか（重さで数える個数）

企画74の共通の場（種1677）：架空の部品Aのロット20個（平均2.00g・ロットの標準偏差0.02g）、1個の個体差0.06g。
1回ごとに、ロット → 5,000個の重さ → 見本10個の位置 の順に引き（場面の乱数 seed 1681）、同じ引きから4通りの個数を出す。
  ①見本だけ：数える品の合計を μ×n に置きかえる（全体の読み1g・見本の読み0.01gは既定のまま）
  ②個体差だけ：1個の重さに μ を使う（全体は本当の合計を1gで読む）
  ③目盛りだけ：1個の重さに数える品の本当の平均（合計÷n、丸めなし）を使い、全体だけ1gで読む
  ④全部：既定（全体1g、見本0.01g）
10,000回。確かめに、見本の個数（5・20・50・100）、数える量（500・50,000個）、全体の目盛り10g を並べる。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, SD_A, N_DEFAULT, M_DEFAULT, U_TOTAL, U_SAMPLE)

SEED = 1681
REPS = 10_000
SRC = "出典：架空の部品の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1681 で10,000回）"
WAYS = [("sample_only", "①見本だけ"), ("indiv_only", "②個体差だけ"), ("scale_only", "③目盛りだけ"), ("all", "④全部")]


def fmt(v):
    """図の数字：results と同じ小数第4位まで（末尾の0は省く）"""
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


def r4(x):
    return float(round(float(x), 4))


def simulate(lots, n=N_DEFAULT, m=M_DEFAULT, u_total=U_TOTAL, keep=False):
    rng = np.random.default_rng(SEED)
    dev = {k: np.empty(REPS, dtype=np.int64) for k, _ in WAYS}
    dev["sample_only_noround"] = np.empty(REPS, dtype=np.int64)
    rows = []
    for i in range(REPS):
        k = int(rng.integers(0, 20))
        mu = lots[k]
        w = rng.normal(mu, SD_A, n)
        idx = rng.choice(n, m, replace=False)
        t = w.sum()
        s = w[idx].sum()
        tr = float(read(t, u_total))
        sr = float(read(s, U_SAMPLE))
        c = {"sample_only": int(count_from(float(read(mu * n, u_total)), sr / m)),
             "indiv_only": int(count_from(tr, mu)),
             "scale_only": int(count_from(tr, t / n)),
             "all": int(count_from(tr, sr / m)),
             "sample_only_noround": int(count_from(mu * n, s / m))}
        for key, v in c.items():
            dev[key][i] = v - n
        if keep:
            rows.append({"rep": i + 1, "lot": k + 1, "true_total_g": round(float(t), 4),
                         "true_sample_g": round(float(s), 4), "total_read_g": tr, "sample_read_g": round(sr, 2),
                         **{f"dev_{key}": v - n for key, v in c.items()}})
    return dev, rows


def summarize(dev, n):
    va = float(dev["all"].astype(float).var(ddof=1))
    out = {}
    for key in list(dev):
        mt = metrics(dev[key], n)
        v = float(dev[key].astype(float).var(ddof=1))
        out[key] = {**{k: (r4(x) if isinstance(x, float) else x) for k, x in mt.items()},
                    "var": r4(v), "share_of_all_var": r4(v / va) if va > 0 else None}
    s3 = sum(float(dev[k].astype(float).var(ddof=1)) for k in ("sample_only", "indiv_only", "scale_only"))
    out["sum_of_three_var"] = r4(s3)
    out["sum_of_three_over_all"] = r4(s3 / va)
    out["corr_sample_only_vs_all"] = r4(np.corrcoef(dev["sample_only"], dev["all"])[0, 1])
    out["share_runs_scale_only_nonzero"] = r4((dev["scale_only"] != 0).mean())
    out["share_runs_all_eq_sample_only"] = r4((dev["all"] == dev["sample_only"]).mean())
    out["abs_all_minus_sample_only_max"] = int(np.abs(dev["all"] - dev["sample_only"]).max())
    return out


def guide(n, m, u_total):
    """式からの目安（個）：見本 n×0.06÷√m÷2.00、個体差 √n×0.06÷2.00、目盛り（丸めの幅÷2.00 の一様）"""
    return {"sample_sd": r4(n * SD_A / np.sqrt(m) / 2.0), "indiv_sd": r4(np.sqrt(n) * SD_A / 2.0),
            "scale_halfwidth_pieces": r4(u_total / 2 / 2.0),
            "all_sd_sample_from_counted": r4(n * SD_A / 2.0 * np.sqrt(1 / m - 1 / n)),
            "all_sd_sample_from_other_box": r4(n * SD_A / 2.0 * np.sqrt(1 / m + 1 / n))}


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    lots = field["lots_a"]
    pd.DataFrame({"lot": np.arange(1, 21), "mean_g": np.round(lots, 6)}).to_csv(DATA / "field_lots_a.csv", index=False)

    dev, rows = simulate(lots, keep=True)
    pd.DataFrame(rows).to_csv(DATA / "runs_default.csv", index=False)
    main_s = summarize(dev, N_DEFAULT)

    conds = [("m5", N_DEFAULT, 5, 1.0), ("m10", N_DEFAULT, 10, 1.0), ("m20", N_DEFAULT, 20, 1.0),
             ("m50", N_DEFAULT, 50, 1.0), ("m100", N_DEFAULT, 100, 1.0),
             ("n500", 500, 10, 1.0), ("n50000", 50_000, 10, 1.0), ("scale10g", N_DEFAULT, 10, 10.0)]
    crow = []
    cres = {}
    for lab, n, m, u in conds:
        if lab == "m10":
            s = main_s
        else:
            d, _ = simulate(lots, n=n, m=m, u_total=u)
            s = summarize(d, n)
        cres[lab] = s
        g = guide(n, m, u)
        crow.append({"case": lab, "n": n, "m": m, "total_unit_g": u,
                     **{f"sd_{k}": s[k]["sd"] for k, _ in WAYS},
                     **{f"share_{k}": s[k]["share_of_all_var"] for k, _ in WAYS[:3]},
                     "sum_three_over_all": s["sum_of_three_over_all"],
                     "share_over_1pct_all": s["all"]["share_over_1pct"],
                     "abs_q90_all": s["all"]["abs_q90"],
                     "share_runs_scale_only_nonzero": s["share_runs_scale_only_nonzero"],
                     "guide_sample_sd": g["sample_sd"], "guide_indiv_sd": g["indiv_sd"],
                     "guide_scale_halfwidth_pieces": g["scale_halfwidth_pieces"]})
    pd.DataFrame(crow).to_csv(RES / "conditions.csv", index=False)
    tab = pd.DataFrame([{"way": k, "way_ja": j, **{x: main_s[k][x] for x in
                         ("mean", "sd", "var", "share_of_all_var", "abs_median", "abs_q90", "share_over_1pct", "min", "max")}}
                        for k, j in WAYS + [("sample_only_noround", "①見本だけ（読みの丸めもなし）")]])
    tab.to_csv(RES / "ways_default.csv", index=False)

    out = {"field_check": {"got": got, "matches_expected": ok},
           "setting": {"n": N_DEFAULT, "m": M_DEFAULT, "reps": REPS, "scene_seed": SEED, "field_seed": 1677},
           "guide_default": guide(N_DEFAULT, M_DEFAULT, 1.0),
           "default": main_s,
           "conditions": cres}
    out["rounded"] = {"share_sample_pct": round(100 * main_s["sample_only"]["share_of_all_var"], 2),
                      "share_indiv_pct": round(100 * main_s["indiv_only"]["share_of_all_var"], 2),
                      "share_scale_pct": round(100 * main_s["scale_only"]["share_of_all_var"], 2)}

    # 図1：4通りの標準偏差
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    labels = [j for _, j in WAYS]
    sds = [main_s[k]["sd"] for k, _ in WAYS]
    cols = [BLUE, GREEN, GRAY, ORANGE]
    bars = ax.bar(labels, sds, 0.6, color=cols)
    for b, (k, _) in zip(bars, WAYS):
        sh = main_s[k]["share_of_all_var"]
        txt = f"{fmt(b.get_height())}個" + (f"\n（④の分散の{fmt(100 * sh)}%）" if k != "all" else "")
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, txt, ha="center", fontsize=9)
    ax.set_ylabel("ずれの標準偏差（個）")
    ax.set_ylim(0, max(sds) * 1.25)
    ax.set_title("5,000個・見本10個：ずれのほとんどは見本の誤差から")
    save(fig, "a1681_sources.png", SRC)

    # 図2：①見本だけ と ④全部 の1回ごとのずれ
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    ax.scatter(dev["sample_only"], dev["all"], s=4, color=BLUE, alpha=0.35, lw=0)
    lim = [min(dev["all"].min(), dev["sample_only"].min()) - 10, max(dev["all"].max(), dev["sample_only"].max()) + 10]
    ax.plot(lim, lim, color=GRAY, lw=1, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("①見本だけで出したずれ（個）")
    ax.set_ylabel("④全部で出したずれ（個）")
    ax.set_title(f"同じ回の①と④はほぼ重なる（相関 {main_s['corr_sample_only_vs_all']:.4f}）", fontsize=12)
    save(fig, "a1681_scatter.png", SRC)

    # 図3：見本の個数・数える量で、個体差の分の割合
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    keys = ["m5", "m10", "m20", "m50", "m100", "n500", "n50000"]
    xl = ["見本5個", "見本10個", "見本20個", "見本50個", "見本100個", "数える量500個\n（見本10個）", "数える量50,000個\n（見本10個）"]
    ind = [100 * cres[k]["indiv_only"]["share_of_all_var"] for k in keys]
    bars = ax.bar(range(len(keys)), ind, 0.6, color=GREEN)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(keys)), xl, fontsize=8.5)
    ax.set_ylabel("④の分散に対する②の分散（%）")
    ax.set_ylim(0, max(ind) * 1.2)
    ax.set_title("個体差の分は、見本を増やすか数える量を減らすと少し増える")
    save(fig, "a1681_robust.png", SRC)

    rs = round(time.time() - t0, 1)
    (RES / "a1681_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"default": main_s, "rounded": out["rounded"]}, ensure_ascii=False, indent=1))
    print("sec", rs)


if __name__ == "__main__":
    main()
