"""1365 毎年同じ力・同じばらつきの数字でも、「過去最高」は20年のうち何回出て、何年目に出やすいのか？（架空のデータ）

作成者が置いた架空の店（A店）の年の売上。毎年の売上は平均5,000万円・標準偏差300万円の正規分布から
互いに関係なく引く（力が同じ・ばらつきが同じ・伸びの流れなし）。1年目はそれまでの記録がないので
「過去最高」に数え、2年目からは、それまでのどの年よりも大きい年を「過去最高（更新）」に数える。
式：k年目が過去最高になる確率は 1/k、20年の過去最高の回数の平均は 1＋1/2＋…＋1/20。
確かめ：分布の形（4通り）、前の年の振れを引き継ぐ割合（5通り）、数える年数（5通り）。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1365
SRC = "架空の店の年の売上（作成者が置いた分布からの乱数、seed 1365）"
YEARS, SIMS = 20, 200_000
MEAN, SD = 5000.0, 300.0


def record_flags(x):
    """x: (sims, years)。各年がそれまでの最高を上回ったか（1年目は True）"""
    prev = np.maximum.accumulate(x, axis=1)
    flag = np.ones_like(x, dtype=bool)
    flag[:, 1:] = x[:, 1:] > prev[:, :-1]
    return flag


def harmonic(n):
    return sum(1.0 / k for k in range(1, n + 1))


def exact_count_dist(n):
    """n年で過去最高が r 回になる確率（式）：各年が独立に確率 1/k で記録になる"""
    p = np.zeros(n + 1)
    p[0] = 1.0
    for k in range(1, n + 1):
        q = 1.0 / k
        p[1:] = p[1:] * (1 - q) + p[:-1] * q
        p[0] *= (1 - q)
    return p


def ar_series(rng, sims, years, a):
    """前の年の振れを割合 a で引き継ぐ。どの年も平均・ばらつきは同じ（1年目から定常）"""
    z = rng.standard_normal((sims, years))
    e = np.empty_like(z)
    e[:, 0] = z[:, 0]
    s = math.sqrt(1 - a * a)
    for t in range(1, years):
        e[:, t] = a * e[:, t - 1] + s * z[:, t]
    return MEAN + SD * e


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}

    # 基本
    x = MEAN + SD * rng.standard_normal((SIMS, YEARS))
    f = record_flags(x)
    cnt = f.sum(1)
    h20 = harmonic(YEARS)
    by_year = pd.DataFrame({
        "year": np.arange(1, YEARS + 1),
        "record_pct": np.round(f.mean(0) * 100, 3),
        "formula_pct": np.round(100 / np.arange(1, YEARS + 1), 3),
    })
    by_year.to_csv(RES / "by_year.csv", index=False)
    ex = exact_count_dist(YEARS)
    dist = pd.DataFrame({"records": np.arange(1, 10),
                         "share_pct": [round(float((cnt == r).mean() * 100), 3) for r in range(1, 10)],
                         "formula_pct": [round(float(ex[r] * 100), 3) for r in range(1, 10)]})
    dist.to_csv(RES / "count_dist.csv", index=False)
    last = YEARS - np.argmax(f[:, ::-1], axis=1)  # いちばん新しい過去最高の年
    last_share = [round(float((last == k).mean() * 100), 3) for k in range(1, YEARS + 1)]
    upd = cnt - 1
    out["base"] = {
        "years": YEARS, "sims": SIMS,
        "records_mean_incl_year1": round(float(cnt.mean()), 4),
        "formula_incl_year1": round(h20, 4),
        "updates_mean_year2plus": round(float(upd.mean()), 4),
        "formula_updates": round(h20 - 1, 4),
        "records_median": float(np.median(cnt)),
        "records_p10": float(np.percentile(cnt, 10)), "records_p90": float(np.percentile(cnt, 90)),
        "only_year1_pct": round(float((cnt == 1).mean() * 100), 3),
        "formula_only_year1_pct": round(100 / YEARS, 3),
        "records_2_to_5_pct": round(float(((cnt >= 2) & (cnt <= 5)).mean() * 100), 3),
        "records_6plus_pct": round(float((cnt >= 6).mean() * 100), 3),
        "formula_6plus_pct": round(float(ex[6:].sum() * 100), 3),
        "updates_years2_5_mean": round(float(f[:, 1:5].sum(1).mean()), 4),
        "formula_years2_5": round(sum(1 / k for k in range(2, 6)), 4),
        "updates_years11_20_mean": round(float(f[:, 10:].sum(1).mean()), 4),
        "formula_years11_20": round(sum(1 / k for k in range(11, 21)), 4),
        "share_of_updates_in_years2_5_pct": round(float(f[:, 1:5].sum() / f[:, 1:].sum() * 100), 3),
        "no_record_years11_20_pct": round(float((f[:, 10:].sum(1) == 0).mean() * 100), 3),
        "year20_record_pct": round(float(f[:, -1].mean() * 100), 3),
        "last_record_year_share_pct_min": min(last_share), "last_record_year_share_pct_max": max(last_share),
        "last_record_year_formula_pct": round(100 / YEARS, 3),
        "last_record_in_years1_10_pct": round(float((last <= 10).mean() * 100), 3),
    }
    pd.DataFrame({"year": np.arange(1, YEARS + 1), "last_record_share_pct": last_share}).to_csv(
        RES / "last_record_year.csv", index=False)

    # 確かめ1：分布の形
    n2 = 100_000
    shapes = {
        "正規分布（基本）": lambda: rng.standard_normal((n2, YEARS)),
        "右に長い（大きい年がまれに大きく出る）": lambda: np.exp(0.6 * rng.standard_normal((n2, YEARS))),
        "まれに大きく外れる（5%の年だけばらつき5倍）": lambda: rng.standard_normal((n2, YEARS)) * np.where(rng.random((n2, YEARS)) < 0.05, 5.0, 1.0),
        "一様（決まった幅のどこでも同じ）": lambda: rng.random((n2, YEARS)),
    }
    rows = []
    for name, g in shapes.items():
        ff = record_flags(g())
        rows.append({"shape": name, "records_mean": round(float(ff.sum(1).mean()), 4),
                     "year2_5_updates": round(float(ff[:, 1:5].sum(1).mean()), 4),
                     "year11_20_updates": round(float(ff[:, 10:].sum(1).mean()), 4),
                     "formula": round(h20, 4)})
    shp = pd.DataFrame(rows)
    shp.to_csv(RES / "shapes.csv", index=False)

    # 確かめ2：前の年の振れを引き継ぐ割合
    rows = []
    for a in [0.0, 0.3, 0.6, 0.8, 0.95]:
        ff = record_flags(ar_series(rng, n2, YEARS, a))
        c = ff.sum(1)
        rows.append({"carryover": a, "records_mean": round(float(c.mean()), 4),
                     "records_p90": float(np.percentile(c, 90)),
                     "year2_5_updates": round(float(ff[:, 1:5].sum(1).mean()), 4),
                     "year11_20_updates": round(float(ff[:, 10:].sum(1).mean()), 4),
                     "no_record_years11_20_pct": round(float((ff[:, 10:].sum(1) == 0).mean() * 100), 3),
                     "formula_independent": round(h20, 4)})
    car = pd.DataFrame(rows)
    car.to_csv(RES / "carryover.csv", index=False)

    # 確かめ3：数える年数
    rows = []
    for n in [10, 20, 30, 50, 100]:
        ff = record_flags(rng.standard_normal((50_000, n)))
        rows.append({"years": n, "records_mean": round(float(ff.sum(1).mean()), 4),
                     "formula": round(harmonic(n), 4),
                     "last_half_updates": round(float(ff[:, n // 2:].sum(1).mean()), 4),
                     "formula_last_half": round(harmonic(n) - harmonic(n // 2), 4)})
    hor = pd.DataFrame(rows)
    hor.to_csv(RES / "horizon.csv", index=False)

    out["shapes"] = shp.to_dict("records")
    out["carryover"] = car.to_dict("records")
    out["horizon"] = hor.to_dict("records")
    out["by_year"] = by_year.to_dict("records")
    out["count_dist"] = dist.to_dict("records")

    # data：1本の例（20年）と、最初の2,000本の過去最高の年
    ex_rng = np.random.default_rng(SEED + 1)
    one = np.round(MEAN + SD * ex_rng.standard_normal(YEARS), 1)
    one_f = record_flags(one[None, :])[0]
    pd.DataFrame({"year": np.arange(1, YEARS + 1), "sales_man_yen": one, "record": one_f.astype(int)}).to_csv(
        DATA / "example_store.csv", index=False)
    pd.DataFrame(f[:2000].astype(int), columns=[f"y{k}" for k in range(1, YEARS + 1)]).to_csv(
        DATA / "record_flags_2000.csv", index=False)
    out["example"] = {"records": int(one_f.sum()), "record_years": [int(k) for k in np.where(one_f)[0] + 1]}

    # 図1：何年目に過去最高が出るか
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(by_year.year, by_year.record_pct, color=BLUE, label="乱数（20万本）")
    ax.plot(by_year.year, by_year.formula_pct, "o", color=ORANGE, ms=5, label="式 1/k")
    for k in [2, 5, 10, 20]:
        v = by_year.record_pct[k - 1]
        ax.text(k, v + 2, f"{v:.3f}%", ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(1, 21))
    ax.set_xlabel("何年目か")
    ax.set_ylabel("その年が過去最高になった割合（%）")
    ax.set_title("毎年同じ力でも、過去最高は初めの数年に集まる（作りどおり）")
    ax.legend(frameon=False)
    save(fig, "a1365_by_year.png", SRC)

    # 図2：20年の過去最高の回数
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(dist.records, dist.share_pct, color=BLUE, label="乱数（20万本）")
    ax.plot(dist.records, dist.formula_pct, "o", color=ORANGE, ms=5, label="式")
    for r, v in zip(dist.records, dist.share_pct):
        ax.text(r, v + 0.8, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, max(dist.share_pct) * 1.15)
    ax.set_xticks(dist.records)
    ax.set_xlabel("20年の過去最高の回数（1年目を含む）")
    ax.set_ylabel("割合（%）")
    ax.set_title(f"20年の過去最高の回数（平均{out['base']['records_mean_incl_year1']}回）")
    ax.legend(frameon=False)
    save(fig, "a1365_count_dist.png", SRC)

    # 図3：確かめ（形と引き継ぎ）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    labels = ["正規", "右に長い", "まれに大きく\n外れる", "一様"]
    axes[0].bar(labels, shp.records_mean, color=LIGHT)
    for i, v in enumerate(shp.records_mean):
        axes[0].text(i, v + 0.05, f"{v:.4f}", ha="center", fontsize=9)
    axes[0].axhline(h20, color=ORANGE, lw=1, ls="--")
    axes[0].set_title("分布の形を変える")
    axes[0].set_ylabel("20年の過去最高の回数（平均）")
    axes[1].bar([str(a) for a in car.carryover], car.records_mean, color=BLUE)
    for i, v in enumerate(car.records_mean):
        axes[1].text(i, v + 0.05, f"{v:.4f}", ha="center", fontsize=9)
    axes[1].axhline(h20, color=ORANGE, lw=1, ls="--")
    axes[0].text(-0.4, h20 - 0.25, f"式 {h20:.4f}（独立のとき）", ha="left", color=ORANGE, fontsize=9)
    axes[1].set_title("前の年の振れを引き継ぐ割合を変える")
    axes[1].set_xlabel("引き継ぐ割合")
    axes[0].set_ylim(0, 5)
    save(fig, "a1365_checks.png", SRC)

    with open(RES / "a1365_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["base", "shapes", "carryover", "horizon"]}, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
