"""1590 やり直した1個の時間を記録から除くか、やり直しの時間もその1個に入れるかで、減り方の見込みはどれだけ違うのか
企画66の共通の場：1個目60分、作った数の累計が2倍になるごとに8割。記録の振れは本当の時間×exp(平均0・標準偏差0.15)。
注文1回100個、1日6時間。減り方の式は、両方の目盛りを対数にした図の直線として記録に当てて決める。各1万回。seed 1590
共通の場にないやり直しの置き方（作成者が置いた）：1個ごとに確率 p（基本10%）でやり直しになり、やり直しはその1個の本当の時間の k 倍（基本1倍）
の時間を足す（振れは同じ形で別に引く）。やり直しは累計の個数を進めない（良品になった1個を1個と数える）。
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1590
REPS = 10000
T1 = 60.0
NOISE = 0.15
ORDER = 100
DAY_MIN = 360.0
SRC = "出典：架空の工房の作業の記録（作成者が置いた慣れの式・振れ・やり直しの確率からの乱数、seed 1590）"

SETTINGS = [
    # key, 説明, rate, p0, decline(やり直しの確率も2倍ごとに8割で減る), k
    ("base", "やり直し10%（一定）・やり直しは1個分", 0.8, 0.10, False, 1.0),
    ("p05", "やり直し5%（一定）", 0.8, 0.05, False, 1.0),
    ("p20", "やり直し20%（一定）", 0.8, 0.20, False, 1.0),
    ("k05", "やり直しは半個分", 0.8, 0.10, False, 0.5),
    ("decline", "やり直し1個目20%→2倍ごとに8割で減る", 0.8, 0.20, True, 1.0),
    ("rate09", "減り方9割・やり直し10%（一定）", 0.9, 0.10, False, 1.0),
    ("none", "やり直しなし（くらべの基準）", 0.8, 0.0, False, 1.0),
]


def fit(logn, y, mask):
    """mask の点だけで y＝c＋s×log n を当てる（回ごと）。s・c を返す"""
    w = mask.astype(float)
    nw = w.sum(1, keepdims=True)
    mx = (w * logn).sum(1, keepdims=True) / nw
    my = (w * y).sum(1, keepdims=True) / nw
    s = (w * (logn - mx) * (y - my)).sum(1) / (w * (logn - mx) ** 2).sum(1)
    c = my[:, 0] - s * mx[:, 0]
    return s, c


def r(v, k=3):
    return round(float(v), k)


def run(rng, rate, p0, decline, k):
    b = np.log2(rate)
    n = np.arange(1, 2 * ORDER + 1)
    true = T1 * n ** b
    p = p0 * n ** np.log2(0.8) if decline else np.full(n.shape, p0)
    first = true * np.exp(rng.normal(0, NOISE, (REPS, n.size)))
    flag = rng.random((REPS, n.size)) < p
    extra = flag * k * true * np.exp(rng.normal(0, NOISE, (REPS, n.size)))
    rec = first + extra
    logn = np.log(n[:ORDER])[None, :]
    one = np.ones((REPS, ORDER), dtype=bool)
    s1, c1 = fit(logn, np.log(first[:, :ORDER]), ~flag[:, :ORDER])   # ① やり直した1個を除く
    s2, c2 = fit(logn, np.log(rec[:, :ORDER]), one)                   # ② やり直しの時間もその1個に入れる
    nn = n[ORDER:]
    pred1 = (np.exp(c1)[:, None] * nn[None, :] ** s1[:, None]).sum(1)
    pred2 = (np.exp(c2)[:, None] * nn[None, :] ** s2[:, None]).sum(1)
    # ③ ①で当てた式に、1回目の注文で記録したやり直しの時間の割合を掛ける（くらべのため）
    fac = rec[:, :ORDER].sum(1) / first[:, :ORDER].sum(1)
    pred3 = pred1 * fac
    actual = rec[:, ORDER:].sum(1)
    actual_first_only = first[:, ORDER:].sum(1)
    out = {"redo_share_first_order_pct": r(flag[:, :ORDER].mean() * 100, 2),
           "redo_share_next_order_pct": r(flag[:, ORDER:].mean() * 100, 2),
           "redo_time_share_next_order_pct": r(((actual - actual_first_only) / actual).mean() * 100, 2),
           "actual_next_order_min": r(actual.mean(), 1), "actual_next_order_days": r(actual.mean() / DAY_MIN, 3)}
    for name, s, pred in (("exclude", s1, pred1), ("include", s2, pred2), ("exclude_plus_share", s1, pred3)):
        rr = 2 ** s
        err = (pred / actual - 1) * 100
        out[name] = {"rate_mean": r(rr.mean(), 4), "rate_p10": r(np.percentile(rr, 10), 4), "rate_p90": r(np.percentile(rr, 90), 4),
                     "pred_next_days_mean": r(pred.mean() / DAY_MIN, 3),
                     "pred_minus_actual_days_mean": r((pred - actual).mean() / DAY_MIN, 3),
                     "err_pct_mean": r(err.mean(), 2), "err_pct_p10": r(np.percentile(err, 10), 2), "err_pct_p90": r(np.percentile(err, 90), 2),
                     "under_pct": r((pred < actual).mean() * 100, 2)}
    out["sample"] = (n, true, first[0], rec[0], flag[0], (s1[0], c1[0]), (s2[0], c2[0]))
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {}
    rows = []
    for key, lab, rate, p0, dec, k in SETTINGS:
        o = run(rng, rate, p0, dec, k)
        smp = o.pop("sample")
        if key in ("base", "decline"):
            res[key + "_sample"] = smp
        res[key] = {"label": lab, "rate": rate, "p0": p0, "decline": dec, "k": k, **o}
        for m in ("exclude", "include", "exclude_plus_share"):
            rows.append({"setting": key, "label": lab, "true_rate": rate, "redo_p_first": p0, "redo_declines": dec, "redo_size": k,
                         "method": m, **o[m], "actual_next_order_days": o["actual_next_order_days"],
                         "redo_share_first_order_pct": o["redo_share_first_order_pct"],
                         "redo_share_next_order_pct": o["redo_share_next_order_pct"],
                         "redo_time_share_next_order_pct": o["redo_time_share_next_order_pct"]})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_setting.csv", index=False)

    # data：基本の置き方の最初の1回の記録
    n, true, first, rec, flag, _, _ = res["base_sample"]
    pd.DataFrame({"piece": n, "true_min": np.round(true, 3), "first_try_min": np.round(first, 3),
                  "redo": flag.astype(int), "recorded_with_redo_min": np.round(rec, 3),
                  "order": np.where(n <= ORDER, 1, 2)}).to_csv(DATA / "base_first_rep_records.csv", index=False)

    main_js = {"log_fit_bias_pct_by_formula": r((np.exp(-NOISE ** 2 / 2) - 1) * 100, 2), "seed": SEED, "reps": REPS, "first_piece_min": T1, "noise_sd": NOISE, "order": ORDER, "day_min": DAY_MIN,
               "base_first_rep_rate_exclude": r(2 ** res["base_sample"][5][0], 3),
               "base_first_rep_rate_include": r(2 ** res["base_sample"][6][0], 3),
               "results": {k: v for k, v in res.items() if not k.endswith("_sample")}}
    with open(RES / "a1590_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 図1：1回分の記録（基本）
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    m = n <= ORDER
    nf = n[m]
    ax.scatter(nf[~flag[m]], first[m][~flag[m]], s=12, color=BLUE, label="やり直しのない1個")
    ax.scatter(nf[flag[m]], rec[m][flag[m]], s=26, color=ORANGE, marker="^", label="やり直した1個（やり直しの時間も入れた記録）")
    ax.plot(nf, true[m], color=INK, lw=1.2, ls="--", label="本当の時間（2倍ごとに8割）")
    (s1, c1), (s2, c2) = res["base_sample"][5], res["base_sample"][6]
    ax.plot(nf, np.exp(c1) * nf ** s1, color=BLUE, lw=1.8, label=f"①除いて当てた式（2倍ごとに{main_js['base_first_rep_rate_exclude']}）")
    ax.plot(nf, np.exp(c2) * nf ** s2, color=ORANGE, lw=1.8, label=f"②入れて当てた式（2倍ごとに{main_js['base_first_rep_rate_include']}）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("1回目の注文100個の記録の例（やり直し10%・一定）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "a1590_records.png", SRC + "。基本の置き方の最初の1回")

    # 図2：次の100個の日数の見込みの外れ（平均と10〜90%）
    keys = ["base", "p05", "p20", "k05", "decline", "rate09"]
    labs = ["10%・一定\n（基本）", "5%・一定", "20%・一定", "10%・一定\nやり直し半個分", "20%から\n2倍ごとに8割", "10%・一定\n減り方9割"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(keys))
    for off, mth, col, lab in [(-0.27, "exclude", BLUE, "①除いて当てる"), (0.0, "include", ORANGE, "②入れて当てる"),
                               (0.27, "exclude_plus_share", GREEN, "③除いて当て、やり直しの時間の割合を掛ける")]:
        v = [res[kk][mth]["err_pct_mean"] for kk in keys]
        lo = [res[kk][mth]["err_pct_mean"] - res[kk][mth]["err_pct_p10"] for kk in keys]
        hi = [res[kk][mth]["err_pct_p90"] - res[kk][mth]["err_pct_mean"] for kk in keys]
        ax.bar(x + off, v, width=0.26, color=col, label=lab)
        ax.errorbar(x + off, v, yerr=[lo, hi], fmt="none", ecolor=GRAY, elinewidth=1, capsize=2)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + (1.2 if vi >= 0 else -1.2), f"{vi}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=7.5,
                    bbox=dict(fc="white", ec="none", pad=0.2), zorder=5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("次の100個の時間の見込みの外れ（%）"); ax.set_xlabel("やり直しの確率の置き方")
    ax.set_title("次の注文（101〜200個目）の時間の見込みの外れ（平均。線は10〜90%の範囲）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "a1590_next_order_error.png", SRC + "。1回目の注文100個の記録で式を当てた。各1万回")

    # 図3：当てた減り方（2倍ごとに何割）
    keys3 = ["none", "base", "p20", "decline", "rate09"]
    labs3 = ["やり直しなし", "10%・一定", "20%・一定", "20%から\n2倍ごとに8割", "10%・一定\n減り方9割"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(keys3))
    for off, mth, col, lab in [(-0.08, "exclude", BLUE, "①除いて当てる"), (0.08, "include", ORANGE, "②入れて当てる")]:
        v = np.array([res[kk][mth]["rate_mean"] for kk in keys3])
        lo = v - np.array([res[kk][mth]["rate_p10"] for kk in keys3])
        hi = np.array([res[kk][mth]["rate_p90"] for kk in keys3]) - v
        ax.errorbar(x + off, v, yerr=[lo, hi], fmt="o", color=col, ecolor=col, capsize=3, label=lab)
        for xi, vi in zip(x + off, v):
            ax.text(xi + (-0.06 if off < 0 else 0.06), vi, f"{vi}", fontsize=8, va="center", ha="right" if off < 0 else "left",
                    bbox=dict(fc="white", ec="none", pad=0.2), zorder=5)
    for xi, kk in zip(x, keys3):
        ax.plot([xi - 0.45, xi + 0.45], [res[kk]["rate"]] * 2, color=INK, lw=1, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(labs3, fontsize=9)
    ax.set_ylim(0.72, 0.95)
    ax.set_ylabel("当てた減り方（2倍ごとに何割）"); ax.set_xlabel("やり直しの確率の置き方（点線は置いた本当の減り方）")
    ax.set_title("当てた減り方の平均と10〜90%の範囲")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    save(fig, "a1590_rate.png", SRC + "。1回目の注文100個の記録で当てた。各1万回")

    for kk, v in main_js["results"].items():
        print(kk, json.dumps(v, ensure_ascii=False, default=str))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
