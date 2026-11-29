"""1592 1回に作る数の違う注文（25個・100個・400個）の記録を、累計の個数で並べるか注文の回で並べるかで、減り方はどれだけ違って見えるのか
企画66の共通の場：1個目60分、作った数の累計が2倍になるごとに8割（確かめで85%・90%）。記録の振れは本当の時間×exp(平均0・標準偏差0.15)。
1日6時間。減り方の式は、両方の目盛りを対数にした図の直線として記録に当てて決める。各1万回。
共通の場から変えた所（場面の問いのため）：注文を3回（25・100・400個の順、400・100・25個の順、175個ずつ）続けて作り、
その次の4回目の注文（100個）の時間を見込む。注文のあいだはあけない（5 の「作らない間」の戻りは置かない）。seed 1592
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1592
REPS = 10000
T1 = 60.0
NOISE = 0.15
DAY_MIN = 360.0
NEXT = 100
SEQS = [("small_first", "25→100→400個", [25, 100, 400]),
        ("large_first", "400→100→25個", [400, 100, 25]),
        ("equal", "175個ずつ3回", [175, 175, 175])]
RATES = [0.8, 0.85, 0.9]
METHODS = [("cum", "①累計の個数で並べる"), ("order", "②注文の回で並べる（回ごとの平均）"), ("restart", "③注文ごとに1個目から数え直して並べる")]
SRC = "出典：架空の工房の作業の記録（作成者が置いた慣れの式と振れからの乱数、seed 1592）"


def r(v, k=3):
    return round(float(v), k)


def linfit(x, y):
    """x は (k,) か (回, k)、y は (回, k)。回ごとに y＝c＋s×x を当てる"""
    if x.ndim == 1:
        x = np.broadcast_to(x, y.shape)
    mx = x.mean(1, keepdims=True)
    my = y.mean(1, keepdims=True)
    s = ((x - mx) * (y - my)).sum(1) / ((x - mx) ** 2).sum(1)
    c = my[:, 0] - s * mx[:, 0]
    return s, c


def run(rng, rate, sizes):
    b = np.log2(rate)
    tot = sum(sizes)
    n = np.arange(1, tot + NEXT + 1)
    true = T1 * n ** b
    rec = true[None, :] * np.exp(rng.normal(0, NOISE, (REPS, n.size)))
    past = rec[:, :tot]
    actual = rec[:, tot:].sum(1)
    bounds = np.cumsum([0] + sizes)
    order_id = np.concatenate([np.full(sz, i + 1) for i, sz in enumerate(sizes)])
    within = np.concatenate([np.arange(1, sz + 1) for sz in sizes])
    # ① 累計の個数
    s1, c1 = linfit(np.log(n[:tot]), np.log(past))
    nn = n[tot:]
    p1 = (np.exp(c1)[:, None] * nn[None, :] ** s1[:, None]).sum(1)
    # ② 注文の回ごとの1個の平均を、回の番号で並べる
    means = np.stack([past[:, bounds[i]:bounds[i + 1]].mean(1) for i in range(len(sizes))], 1)
    s2, c2 = linfit(np.log(np.arange(1, len(sizes) + 1).astype(float)), np.log(means))
    p2 = np.exp(c2 + s2 * np.log(len(sizes) + 1)) * NEXT
    # ③ 注文ごとに1個目から数え直す
    s3, c3 = linfit(np.log(within.astype(float)), np.log(past))
    p3 = (np.exp(c3)[:, None] * np.arange(1, NEXT + 1)[None, :] ** s3[:, None]).sum(1)
    out = {"total_pieces": tot, "actual_next_days_mean": r(actual.mean() / DAY_MIN, 3),
           "order_mean_min": [r(v, 2) for v in means.mean(0)],
           "order_days_mean": [r(past[:, bounds[i]:bounds[i + 1]].sum(1).mean() / DAY_MIN, 3) for i in range(len(sizes))]}
    for key, s, p in (("cum", s1, p1), ("order", s2, p2), ("restart", s3, p3)):
        rr = 2 ** s
        err = (p / actual - 1) * 100
        out[key] = {"rate_mean": r(rr.mean(), 4), "rate_p10": r(np.percentile(rr, 10), 4), "rate_p90": r(np.percentile(rr, 90), 4),
                    "pred_next_days_mean": r(p.mean() / DAY_MIN, 3), "pred_minus_actual_days_mean": r((p - actual).mean() / DAY_MIN, 3),
                    "err_pct_mean": r(err.mean(), 2), "err_pct_p10": r(np.percentile(err, 10), 2), "err_pct_p90": r(np.percentile(err, 90), 2)}
    return out, (n[:tot], past[0], order_id, within, means[0])


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res, rows, samples = {}, [], {}
    for rate in RATES:
        for key, lab, sizes in SEQS:
            o, smp = run(rng, rate, sizes)
            k = f"{key}_rate{rate}"
            res[k] = {"label": lab, "sizes": sizes, "true_rate": rate, **o}
            if rate == 0.8:
                samples[key] = smp
            for m, mlab in METHODS:
                rows.append({"setting": k, "sequence": lab, "true_rate": rate, "method": m, "method_label": mlab, **o[m],
                             "actual_next_days_mean": o["actual_next_days_mean"]})
    pd.DataFrame(rows).to_csv(RES / "by_setting.csv", index=False)
    om = []
    for k, v in res.items():
        for i, (sz, mm, dd) in enumerate(zip(v["sizes"], v["order_mean_min"], v["order_days_mean"])):
            om.append({"setting": k, "sequence": v["label"], "true_rate": v["true_rate"], "order_no": i + 1, "pieces": sz,
                       "mean_min_per_piece": mm, "order_days": dd})
    pd.DataFrame(om).to_csv(RES / "order_means.csv", index=False)
    recs = []
    for key, (n, past, oid, wi, _) in samples.items():
        for a, b_, c, d in zip(n, past, oid, wi):
            recs.append({"sequence": key, "cum_piece": int(a), "order_no": int(c), "piece_in_order": int(d), "recorded_min": round(float(b_), 3)})
    pd.DataFrame(recs).to_csv(DATA / "first_rep_records.csv", index=False)

    main_js = {"log_fit_bias_pct_by_formula": r((np.exp(-NOISE ** 2 / 2) - 1) * 100, 2), "seed": SEED, "reps": REPS, "first_piece_min": T1, "noise_sd": NOISE, "next_order": NEXT, "day_min": DAY_MIN, "results": res}
    with open(RES / "a1592_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 図1：同じ記録（25→100→400個）を2つの並べ方で
    n, past, oid, wi, _ = samples["small_first"]
    cols = {1: ORANGE, 2: GREEN, 3: BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True)
    for ax, x, ttl in [(axes[0], n, "①累計の個数で並べる"), (axes[1], wi, "③注文ごとに1個目から数え直す")]:
        for i, sz in enumerate([25, 100, 400]):
            m = oid == i + 1
            ax.scatter(x[m], past[m], s=5 if sz == 400 else 9, color=cols[i + 1], label=f"{i + 1}回目（{sz}個）", alpha=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks([1, 10, 25, 125, 525] if ax is axes[0] else [1, 10, 25, 100, 400])
        ax.set_xticklabels(["1", "10", "25", "125", "525"] if ax is axes[0] else ["1", "10", "25", "100", "400"], fontsize=8.5)
        ax.set_yticks([5, 10, 20, 40, 80]); ax.set_yticklabels(["5", "10", "20", "40", "80"])
        ax.set_title(ttl); ax.set_xlabel("何個目か（対数の目盛り）")
    axes[0].set_ylabel("1個の時間（分、対数の目盛り）")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("25→100→400個の注文の記録（同じ1回分）", y=1.0)
    fig.tight_layout()
    save(fig, "a1592_records.png", SRC + "。減り方は2倍ごとに8割、最初の1回")

    # 図2：注文の回ごとの1個の平均（減り方8割）
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for (key, lab, sizes), col, dy3 in zip(SEQS, [ORANGE, BLUE, GRAY], [1.3, -1.3, 0.0]):
        v = res[f"{key}_rate0.8"]
        ax.plot([1, 2, 3], v["order_mean_min"], "o-", color=col, lw=2, label=f"{lab}（②で2倍ごとに{v['order']['rate_mean']}）")
        for i, mm in enumerate(v["order_mean_min"]):
            ax.text(i + 1.05, mm + (dy3 if i == 2 else 0.0), f"{mm}", fontsize=8, va="center", color=col,
                    bbox=dict(fc="white", ec="none", pad=0.2))
    ax.set_xticks([1, 2, 3]); ax.set_xlim(0.8, 3.5); ax.set_ylim(0, 40)
    ax.set_xlabel("注文の回"); ax.set_ylabel("その回の1個の平均の時間（分）")
    ax.set_title("注文の回ごとの1個の平均（本当の減り方は累計が2倍ごとに8割）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save(fig, "a1592_order_means.png", SRC + "。各1万回の平均")

    # 図3：当てた減り方（2倍ごとに何割）、減り方8割
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(SEQS))
    for off, (m, mlab), col in zip([-0.25, 0.0, 0.25], METHODS, [BLUE, ORANGE, GREEN]):
        v = [res[f"{key}_rate0.8"][m]["rate_mean"] for key, _, _ in SEQS]
        ax.bar(x + off, v, width=0.24, color=col, label=mlab)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 0.015, f"{vi}", ha="center", fontsize=8, bbox=dict(fc="white", ec="none", pad=0.2), zorder=5)
    ax.axhline(0.8, color=INK, lw=1, ls="--", label="本当（累計が2倍ごとに8割）")
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab, _ in SEQS])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("当てた減り方（2倍ごとに何割、平均）")
    ax.set_title("並べ方ごとの当てた減り方（②は「回の番号が2倍ごと」）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout()
    save(fig, "a1592_rate.png", SRC + "。減り方は2倍ごとに8割、各1万回")

    # 図4：4回目の注文（100個）の日数の見込み
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    for off, (m, mlab), col in zip([-0.25, 0.0, 0.25], METHODS, [BLUE, ORANGE, GREEN]):
        v = [res[f"{key}_rate0.8"][m]["pred_next_days_mean"] for key, _, _ in SEQS]
        ax.bar(x + off, v, width=0.24, color=col, label=mlab)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi / 2, f"{vi}", ha="center", fontsize=8.5, color="white", zorder=5)
    for xi, (key, _, _) in zip(x, SEQS):
        av = res[f"{key}_rate0.8"]["actual_next_days_mean"]
        ax.plot([xi - 0.4, xi + 0.4], [av, av], color=INK, lw=1.5)
        ax.text(xi - 0.4, av + 0.05, f"本当 {av}", fontsize=8, ha="left", va="bottom", bbox=dict(fc="white", ec="none", pad=0.2), zorder=6)
    ax.set_xticks(x); ax.set_xticklabels([lab for _, lab, _ in SEQS])
    ax.set_ylim(0, 6.5)
    ax.set_ylabel("4回目の注文（100個）の日数（1日6時間）")
    ax.set_title("4回目の注文の日数の見込み（平均）と本当の日数（黒い線）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)
    fig.tight_layout()
    save(fig, "a1592_next_days.png", SRC + "。減り方は2倍ごとに8割、各1万回")

    for k, v in res.items():
        print(k, v["order_mean_min"], v["actual_next_days_mean"], {m: (v[m]["rate_mean"], v[m]["pred_next_days_mean"], v[m]["err_pct_mean"]) for m, _ in METHODS})
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
