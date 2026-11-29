"""1591 本当は「1個ごとに一定の割合で下限に近づく」形の記録でも、両方の目盛りを対数にした図で直線に見えるのは何個目までで、
直線に見えることは「2倍ごとに何割」の式が合っている印になるのか
企画66の共通の場：1個目60分、記録の振れは本当の時間×exp(平均0・標準偏差0.15)、1日6時間、注文100個、各1万回。
共通の場から変えた所（場面の問いのため）：本当の時間の形を「2倍ごとに8割」ではなく、
t(n)＝下限15分＋45分×0.9^(n−1)（1個ごとに、下限より上の分が9割になる）と置いた。くらべに共通の場どおりの「2倍ごとに8割」の記録も作る。
seed 1591
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1591
REPS = 10000
T1 = 60.0
NOISE = 0.15
DAY_MIN = 360.0
NMAX = 400
NS = [5, 10, 15, 20, 30, 50, 100, 200, 400]
SRC = "出典：架空の工房の作業の記録（作成者が置いた本当の時間の形と振れからの乱数、seed 1591）"

SETTINGS = [
    # key, 説明, 下限, 1個ごとの割合, 振れ
    ("base", "下限15分・1個ごとに9割（基本）", 15.0, 0.90, 0.15),
    ("r085", "下限15分・1個ごとに85%", 15.0, 0.85, 0.15),
    ("r095", "下限15分・1個ごとに95%", 15.0, 0.95, 0.15),
    ("f10", "下限10分・1個ごとに9割", 10.0, 0.90, 0.15),
    ("f20", "下限20分・1個ごとに9割", 20.0, 0.90, 0.15),
    ("noise03", "下限15分・1個ごとに9割・振れ0.3", 15.0, 0.90, 0.30),
]


def r(v, k=3):
    return round(float(v), k)


def fit_first(logn, y, N):
    x = logn[:N]
    yy = y[:, :N]
    mx = x.mean()
    my = yy.mean(1)
    s = ((x - mx)[None, :] * (yy - my[:, None])).sum(1) / ((x - mx) ** 2).sum()
    c = my - s * mx
    res = yy - (c[:, None] + s[:, None] * x[None, :])
    rmse = np.sqrt((res ** 2).mean(1))
    r2 = 1 - (res ** 2).sum(1) / ((yy - my[:, None]) ** 2).sum(1)
    return s, c, rmse, r2


def curved(n, floor, q):
    return floor + (T1 - floor) * q ** (n - 1)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    n = np.arange(1, NMAX + 1)
    logn = np.log(n)
    power = T1 * n ** np.log2(0.8)
    out = {}
    rows_n, rows_pred = [], []
    curves = {}
    sample = None
    for key, lab, floor, q, sd in SETTINGS:
        true_c = curved(n, floor, q)
        yc = np.log(true_c)[None, :] + rng.normal(0, sd, (REPS, NMAX))
        yp = np.log(power)[None, :] + rng.normal(0, sd, (REPS, NMAX))
        o = {"label": lab, "floor": floor, "per_piece": q, "noise_sd": sd,
             "true_10th": r(true_c[9], 2), "true_30th": r(true_c[29], 2), "true_100th": r(true_c[99], 2), "true_400th": r(true_c[399], 2),
             "power_10th": r(power[9], 2), "power_30th": r(power[29], 2), "power_100th": r(power[99], 2), "power_400th": r(power[399], 2),
             "by_n": {}, "pred": {}}
        share = []
        for N in NS:
            sc, cc, rm_c, r2_c = fit_first(logn, yc, N)
            sp, cp, rm_p, r2_p = fit_first(logn, yp, N)
            thr = np.percentile(rm_p, 95)
            sh = (rm_c <= thr).mean() * 100
            share.append(sh)
            d = {"N": N, "r2_curved_mean": r(r2_c.mean(), 4), "r2_power_mean": r(r2_p.mean(), 4),
                 "rmse_curved_mean": r(rm_c.mean(), 4), "rmse_power_mean": r(rm_p.mean(), 4), "rmse_power_p95": r(thr, 4),
                 "looks_straight_pct": r(sh, 2),
                 "rate_curved_mean": r((2 ** sc).mean(), 4), "rate_curved_p10": r(np.percentile(2 ** sc, 10), 4),
                 "rate_curved_p90": r(np.percentile(2 ** sc, 90), 4), "rate_power_mean": r((2 ** sp).mean(), 4)}
            o["by_n"][N] = d
            rows_n.append({"setting": key, "label": lab, **d})
            if N in (10, 30, 100):
                for tgt in (100, 200, 400):
                    if tgt <= N:
                        continue
                    pc = np.exp(cc + sc * np.log(tgt))
                    pp = np.exp(cp + sp * np.log(tgt))
                    e = {"fit_first_N": N, "target_piece": tgt,
                         "true_curved_min": r(true_c[tgt - 1], 2), "pred_curved_min_mean": r(pc.mean(), 2),
                         "pred_curved_p10": r(np.percentile(pc, 10), 2), "pred_curved_p90": r(np.percentile(pc, 90), 2),
                         "err_curved_pct": r((pc.mean() / true_c[tgt - 1] - 1) * 100, 2),
                         "true_power_min": r(power[tgt - 1], 2), "pred_power_min_mean": r(pp.mean(), 2),
                         "err_power_pct": r((pp.mean() / power[tgt - 1] - 1) * 100, 2)}
                    o["pred"][f"N{N}_t{tgt}"] = e
                    rows_pred.append({"setting": key, "label": lab, **e})
                # 次の注文（101〜200個目）の日数（N が100以下のとき）
                if N <= 100:
                    nn = n[100:200]
                    pc = (np.exp(cc)[:, None] * nn[None, :] ** sc[:, None]).sum(1)
                    actual = (true_c[100:200][None, :] * np.exp(yc[:, 100:200] - np.log(true_c[100:200])[None, :])).sum(1)
                    o["pred"][f"N{N}_next_order"] = {"fit_first_N": N, "pred_days_mean": r(pc.mean() / DAY_MIN, 3),
                                                     "actual_days_mean": r(actual.mean() / DAY_MIN, 3),
                                                     "err_pct_mean": r(((pc / actual) - 1).mean() * 100, 2),
                                                     "under_pct": r((pc < actual).mean() * 100, 2)}
                if key == "base" and N == 30:
                    sample = (true_c, np.exp(yc[0]), sc[0], cc[0])
        # 直線に見える（真の直線の記録と見分けにくい）割合が5割を切る最初の N
        first_below = next((N for N, sh in zip(NS, share) if sh < 50), None)
        o["first_N_looks_straight_below50"] = first_below
        out[key] = o
        curves[key] = true_c
    pd.DataFrame(rows_n).to_csv(RES / "by_n.csv", index=False)
    pd.DataFrame(rows_pred).to_csv(RES / "extrapolation.csv", index=False)
    nxt = pd.DataFrame([{"setting": k, "label": v["label"], **v["pred"][f"N{N}_next_order"]} for k, v in out.items() for N in (10, 30, 100)])
    nxt.to_csv(RES / "next_order.csv", index=False)

    true_c, rec, s0, c0 = sample
    pd.DataFrame({"piece": n, "true_curved_min": np.round(true_c, 3), "recorded_min": np.round(rec, 3),
                  "power_rule_min": np.round(power, 3)}).to_csv(DATA / "base_first_rep_records.csv", index=False)

    main_js = {"seed": SEED, "reps": REPS, "first_piece_min": T1, "day_min": DAY_MIN,
               "looks_straight_rule": "当てた直線からの外れ（対数のまま、2乗平均の平方根）が、同じ個数の『2倍ごとに8割』の記録の95%点以下なら『直線と見分けにくい』と数える",
               "base_first_rep_fit30_rate": r(2 ** s0, 4),
               "results": out}
    with open(RES / "a1591_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 図1：対数の図の例
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    ax.scatter(n[:30], rec[:30], s=14, color=ORANGE, zorder=4, label="記録（最初の30個）")
    ax.scatter(n[30:], rec[30:], s=6, color=LIGHT, zorder=3, label="記録（31個目から、当てるのに使っていない）")
    ax.plot(n, true_c, color=INK, lw=1.6, label="本当の時間（下限15分・1個ごとに9割）")
    ax.plot(n, np.exp(c0) * n ** s0, color=BLUE, lw=1.6, ls="--", label=f"最初の30個で当てた直線（2倍ごとに{main_js['base_first_rep_fit30_rate']}）")
    ax.plot(n, power, color=GRAY, lw=1.2, ls=":", label="くらべ：2倍ごとに8割")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 2, 5, 10, 30, 100, 400]); ax.set_xticklabels(["1", "2", "5", "10", "30", "100", "400"])
    ax.set_yticks([5, 10, 15, 20, 30, 60, 100]); ax.set_yticklabels(["5", "10", "15", "20", "30", "60", "100"])
    ax.set_xlabel("何個目か（対数の目盛り）"); ax.set_ylabel("1個の時間（分、対数の目盛り）")
    ax.set_title("下限に近づく形の記録を、最初の30個で直線として当てた例")
    ax.legend(frameon=False, fontsize=8.3, loc="lower left")
    fig.tight_layout()
    save(fig, "a1591_example.png", SRC + "。基本の置き方の最初の1回")

    # 図2：直線と見分けにくい割合
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    cols = {"base": INK, "r085": BLUE, "r095": ORANGE, "f10": GREEN, "f20": GRAY, "noise03": LIGHT}
    for key, *_ in SETTINGS:
        v = [out[key]["by_n"][N]["looks_straight_pct"] for N in NS]
        ax.plot(NS, v, "o-", color=cols[key], lw=2 if key == "base" else 1.3, ms=4, label=out[key]["label"])
    ax.axhline(50, color=GRAY, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(x) for x in NS])
    ax.set_ylim(0, 100)
    ax.set_xlabel("式を当てるのに使った最初の個数（対数の目盛り）")
    ax.set_ylabel("直線の記録と見分けにくい割合（%）")
    ax.set_title("下限に近づく形の記録が、対数の図で直線と見分けにくい割合")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "a1591_looks_straight.png", SRC + "。外れの大きさが「2倍ごとに8割」の記録の95%点以下なら見分けにくいと数えた。各1万回")

    # 図3：400個目の時間の見込み
    keys = [k for k, *_ in SETTINGS]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(keys))
    for off, N, col in [(-0.2, 10, LIGHT), (0.0, 30, BLUE), (0.2, 100, ORANGE)]:
        v = [out[k]["pred"][f"N{N}_t400"]["pred_curved_min_mean"] for k in keys]
        ax.bar(x + off, v, width=0.19, color=col, label=f"最初の{N}個で当てた見込み")
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 0.4, f"{vi}", ha="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.2), zorder=5)
    for xi, k in zip(x, keys):
        tv = out[k]["true_400th"]
        ax.plot([xi - 0.32, xi + 0.32], [tv, tv], color=INK, lw=1.5)
        ax.text(xi + 0.32, tv + 0.3, f"本当 {tv}", fontsize=7.5, va="bottom", ha="right")
    ax.set_xticks(x); ax.set_xticklabels([out[k]["label"].replace("・", "\n", 1) for k in keys], fontsize=8.5)
    ax.set_ylim(0, 32)
    ax.set_ylabel("400個目の1個の時間（分）")
    ax.set_title("400個目の時間の見込み（平均）と本当の時間（黒い線）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    fig.tight_layout()
    save(fig, "a1591_pred400.png", SRC + "。両方の目盛りを対数にした直線として当てた。各1万回")

    for k, v in out.items():
        print(k, v["first_N_looks_straight_below50"], {N: (v["by_n"][N]["looks_straight_pct"], v["by_n"][N]["rate_curved_mean"], v["by_n"][N]["r2_curved_mean"], v["by_n"][N]["r2_power_mean"]) for N in NS})
        print("   ", {kk: (vv.get("pred_curved_min_mean"), vv.get("true_curved_min"), vv.get("err_curved_pct"), vv.get("err_power_pct"), vv.get("err_pct_mean")) for kk, vv in v["pred"].items()})
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
