"""1367 全社の売上が過去最高の年に、店ごとに見て過去最高だった店は何割あり、
全社が過去最高でない年にも過去最高の店はどれだけ出るのか？（架空のデータ）

作成者が置いた架空の会社（B社）の30店・20年。店の年の売上＝平均1億円＋標準偏差1,000万円×
（√ρ×その年の全店に共通の振れ＋√(1−ρ)×その店だけの振れ）。振れはどれも正規分布で、年どうし・店どうしは
共通の振れのほかは関係なし（力が同じ・伸びの流れなし）。ρ（店どうしの動きのそろい方）は基本0.3。
全社の売上＝30店の合計。過去最高＝それまでのどの年よりも大きい年（2年目から数える）。
確かめ：ρ 5通り × 店の数 3通り、店の大きさが違う形（いちばん大きい店が全社の約3割）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1367
SRC = "架空の会社の店の年の売上（作成者が置いた分布からの乱数、seed 1367）"
YEARS, STORES, RHO, SIMS = 20, 30, 0.3, 20_000
MEAN, SD = 10000.0, 1000.0  # 万円


def rec_flags(x, axis_year):
    """x の year 軸で、それまでの最高を上回ったか（1年目は False にして2年目から数える）"""
    prev = np.maximum.accumulate(x, axis=axis_year)
    f = np.zeros_like(x, dtype=bool)
    sl_now = [slice(None)] * x.ndim
    sl_prev = [slice(None)] * x.ndim
    sl_now[axis_year] = slice(1, None)
    sl_prev[axis_year] = slice(0, -1)
    f[tuple(sl_now)] = x[tuple(sl_now)] > prev[tuple(sl_prev)]
    return f


def simulate(rng, sims, stores, rho, weights=None):
    c = rng.standard_normal((sims, YEARS, 1))
    e = rng.standard_normal((sims, YEARS, stores))
    z = np.sqrt(rho) * c + np.sqrt(1 - rho) * e
    if weights is None:
        x = MEAN + SD * z
    else:
        w = np.asarray(weights)[None, None, :]
        x = w * (MEAN + SD * z)
    total = x.sum(2)
    fs = rec_flags(x, 1)          # (sims, years, stores)
    fc = rec_flags(total, 1)      # (sims, years)
    return fs, fc


def summarize(fs, fc, label=None, years=slice(1, None)):
    fs = fs[:, years, :]
    fc = fc[:, years]
    share = fs.mean(2) * 100      # その年に過去最高だった店の割合（%）
    anyrec = fs.any(2)
    d = {
        "company_record_years_per_company": round(float(fc.sum(1).mean()), 4),
        "store_share_in_company_record_years_pct": round(float(share[fc].mean()), 3),
        "store_share_in_other_years_pct": round(float(share[~fc].mean()), 3),
        "company_record_years_with_store_share_under_half_pct": round(float((share[fc] < 50).mean() * 100), 3),
        "company_record_years_with_no_store_record_pct": round(float((~anyrec[fc]).mean() * 100), 3),
        "other_years_with_any_store_record_pct": round(float(anyrec[~fc].mean() * 100), 3),
        "other_years_store_records_mean": round(float(fs.sum(2)[~fc].mean()), 4),
        "company_record_years_store_records_mean": round(float(fs.sum(2)[fc].mean()), 4),
    }
    if label:
        d.update(label)
    return d


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}

    fs, fc = simulate(rng, SIMS, STORES, RHO)
    base = summarize(fs, fc)
    base_late = summarize(fs, fc, years=slice(10, None))
    out["base"] = {"stores": STORES, "rho": RHO, "years": YEARS, "sims": SIMS, "years_2_20": base, "years_11_20": base_late,
                   "store_record_pct_all_years_2_20": round(float(fs[:, 1:, :].mean() * 100), 3),
                   "formula_store_record_pct_years_2_20": round(float(np.mean([100 / k for k in range(2, YEARS + 1)])), 3)}

    # 年ごと
    rows = []
    for k in range(2, YEARS + 1):
        s = fs[:, k - 1, :].mean(1) * 100
        c = fc[:, k - 1]
        rows.append({"year": k, "company_record_pct": round(float(c.mean() * 100), 3),
                     "store_share_if_company_record_pct": round(float(s[c].mean()), 3),
                     "store_share_if_not_pct": round(float(s[~c].mean()), 3),
                     "formula_store_pct": round(100 / k, 3),
                     "any_store_if_not_pct": round(float(fs[:, k - 1, :].any(1)[~c].mean() * 100), 3)})
    by_year = pd.DataFrame(rows)
    by_year.to_csv(RES / "by_year.csv", index=False)

    # 全社の過去最高の年（2〜20年目）の、過去最高の店の割合の分布
    share_cr = (fs[:, 1:, :].mean(2) * 100)[fc[:, 1:]]
    hist_bins = np.arange(0, 101, 10)
    h, _ = np.histogram(share_cr, bins=hist_bins)
    hist = pd.DataFrame({"from_pct": hist_bins[:-1], "to_pct": hist_bins[1:],
                         "share_of_company_record_years_pct": np.round(h / h.sum() * 100, 3)})
    hist.to_csv(RES / "share_hist.csv", index=False)
    out["share_hist"] = hist.to_dict("records")
    out["base"]["store_share_in_company_record_years_median_pct"] = round(float(np.median(share_cr)), 3)

    # 確かめ：ρ × 店の数
    rows = []
    for n in [5, 30, 100]:
        for rho in [0.0, 0.1, 0.3, 0.6, 0.9]:
            sims = 6000 if n == 100 else 10000
            a, b = simulate(rng, sims, n, rho)
            rows.append(summarize(a, b, {"stores": n, "rho": rho}))
    grid = pd.DataFrame(rows)
    cols = ["stores", "rho"] + [c for c in grid.columns if c not in ("stores", "rho")]
    grid = grid[cols]
    grid.to_csv(RES / "grid_rho_stores.csv", index=False)

    # 確かめ：店の大きさが違う（1店が約3割）
    w = np.ones(STORES)
    w[0] = 12.5  # 12.5/(12.5+29) ≈ 30.1%
    a, b = simulate(rng, SIMS, STORES, RHO, weights=w)
    big = summarize(a, b, {"setting": "1店が全社の約3割"})
    big["big_store_share_of_total_pct"] = round(float(w[0] / w.sum() * 100), 3)
    big["big_store_record_in_company_record_years_pct"] = round(float(a[:, 1:, 0][b[:, 1:]].mean() * 100), 3)
    big["big_store_record_in_other_years_pct"] = round(float(a[:, 1:, 0][~b[:, 1:]].mean() * 100), 3)
    out["big_store"] = big

    out["by_year"] = by_year.to_dict("records")
    out["grid_rho_stores"] = grid.to_dict("records")

    # data：1社の例（30店×20年の売上と過去最高の印）
    ex_rng = np.random.default_rng(SEED + 1)
    c = ex_rng.standard_normal((YEARS, 1))
    e = ex_rng.standard_normal((YEARS, STORES))
    x = np.round(MEAN + SD * (np.sqrt(RHO) * c + np.sqrt(1 - RHO) * e), 1)
    tot = x.sum(1)
    fxs = rec_flags(x, 0)
    fxc = rec_flags(tot, 0)
    df = pd.DataFrame(x, columns=[f"store{i+1:02d}" for i in range(STORES)])
    df.insert(0, "year", np.arange(1, YEARS + 1))
    df["company_total"] = np.round(tot, 1)
    df["company_record"] = fxc.astype(int)
    df["stores_with_record"] = fxs.sum(1)
    df.to_csv(DATA / "example_company.csv", index=False)
    out["example"] = {"company_record_years": [int(k) for k in np.where(fxc)[0] + 1],
                      "stores_with_record_in_those_years": [int(v) for v in fxs.sum(1)[fxc]],
                      "max_stores_with_record_in_other_years": int(fxs.sum(1)[1:][~fxc[1:]].max()),
                      "other_years_with_any_store_record": int(fxs[1:][~fxc[1:]].any(1).sum()),
                      "other_years": int((~fxc[1:]).sum())}

    # 図1：年ごと
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.plot(by_year.year, by_year.store_share_if_company_record_pct, "o-", color=ORANGE, label="全社が過去最高の年")
    ax.plot(by_year.year, by_year.store_share_if_not_pct, "o-", color=BLUE, label="全社が過去最高でない年")
    ax.plot(by_year.year, by_year.formula_store_pct, "x", color=INK, label="1店だけで見た式 1/k")
    for k in [2, 10, 20]:
        r = by_year[by_year.year == k].iloc[0]
        ax.text(k, r.store_share_if_company_record_pct + 2.5, f"{r.store_share_if_company_record_pct:.3f}%", ha="center", fontsize=8.5, color=ORANGE)
        if k == 2:
            ax.text(1.75, r.store_share_if_not_pct, f"{r.store_share_if_not_pct:.3f}%", ha="right", va="center", fontsize=8.5, color=BLUE)
        if k == 20:
            ax.text(20.3, r.store_share_if_not_pct, f"{r.store_share_if_not_pct:.3f}%", ha="left", va="center", fontsize=8.5, color=BLUE)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(2, 21))
    ax.set_xlim(0.2, 22)
    ax.set_xlabel("何年目か")
    ax.set_ylabel("その年に過去最高だった店の割合（%）")
    ax.set_title("全社が過去最高の年でも、過去最高の店は一部（30店・そろい方0.3）")
    ax.legend(frameon=False)
    save(fig, "a1367_by_year.png", SRC)

    # 図2：分布
    fig, ax = plt.subplots(figsize=(7.5, 4))
    lab = [f"{a}〜{b}" for a, b in zip(hist.from_pct, hist.to_pct)]
    ax.bar(lab, hist.share_of_company_record_years_pct, color=ORANGE)
    for i, v in enumerate(hist.share_of_company_record_years_pct):
        ax.text(i, v + 0.6, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, hist.share_of_company_record_years_pct.max() * 1.15)
    ax.set_xlabel("その年に過去最高だった店の割合（%、右端は100を含む）")
    ax.set_ylabel("全社が過去最高の年のうちの割合（%）")
    ax.set_title("全社が過去最高の年の、過去最高の店の割合（2〜20年目）")
    plt.xticks(fontsize=9)
    save(fig, "a1367_hist.png", SRC)

    # 図3：そろい方 × 店の数
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    colors = {5: GREEN, 30: ORANGE, 100: BLUE}
    for n in [5, 30, 100]:
        g = grid[grid.stores == n]
        axes[0].plot(g.rho, g.store_share_in_company_record_years_pct, "o-", color=colors[n], label=f"{n}店")
        axes[1].plot(g.rho, g.other_years_with_any_store_record_pct, "o-", color=colors[n], label=f"{n}店")
    axes[0].set_title("全社が過去最高の年：過去最高だった店の割合")
    axes[1].set_title("全社が過去最高でない年：過去最高の店が1店以上")
    axes[0].set_ylabel("割合（%、2〜20年目）")
    for ax in axes:
        ax.set_xlabel("店どうしの動きのそろい方")
        ax.set_xticks([0, 0.1, 0.3, 0.6, 0.9])
        ax.set_ylim(0, 100)
    axes[0].legend(frameon=False)
    axes[1].legend(frameon=False, loc="lower left")
    save(fig, "a1367_grid.png", SRC)

    with open(RES / "a1367_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["base", "big_store", "example", "share_hist"]}, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))
    print(grid.to_string())
    print(by_year.to_string())


if __name__ == "__main__":
    main()
