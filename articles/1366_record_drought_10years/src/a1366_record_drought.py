"""1366 10年続けて記録が出ていないのは、力が落ちたからなのか、力が同じでもどれくらい起きることなのか？（架空のデータ）

作成者が置いた架空の催し（年1回）の来場者数。毎年の来場者数は平均10,000人・標準偏差800人の正規分布から
互いに関係なく引く（力が同じ）。20年のうち11〜20年目に一度も過去最高（それまでのどの年よりも多い年）が
出ない割合を数える。式：初めの n 年のあとの m 年に一度も記録が出ない確率は n/(n+m)（n=m=10 で 1/2）。
力が落ちた場合：11年目から平均が d×標準偏差 下がる（d=0〜2）。
見比べ：11〜20年目の平均が1〜10年目の平均よりどれだけ下がったか（力が同じときに5%しか越えない線を使う）。
確かめ：前の年の振れを引き継ぐ割合、分布の形、n と m の組み合わせ、落ちた催しのまざる割合。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1366
SRC = "架空の催しの来場者数（作成者が置いた分布からの乱数、seed 1366）"
N1, N2, SIMS = 10, 10, 200_000
MEAN, SD = 10000.0, 800.0
DROPS = [0.0, 0.25, 0.5, 1.0, 2.0]


def no_record_after(x, n1):
    """初めの n1 年の最高を、あとの年が一度も上回らなかったか"""
    return x[:, n1:].max(1) <= x[:, :n1].max(1)


def ar_noise(rng, sims, years, a):
    z = rng.standard_normal((sims, years))
    e = np.empty_like(z)
    e[:, 0] = z[:, 0]
    s = math.sqrt(1 - a * a)
    for t in range(1, years):
        e[:, t] = a * e[:, t - 1] + s * z[:, t]
    return e


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}
    years = N1 + N2

    # 基本：力が同じ
    e0 = rng.standard_normal((SIMS, years))
    x0 = MEAN + SD * e0
    dr0 = no_record_after(x0, N1)
    diff0 = x0[:, N1:].mean(1) - x0[:, :N1].mean(1)
    line = float(np.percentile(diff0, 5))  # 力が同じときに5%しか下回らない線
    out["base"] = {
        "sims": SIMS, "first_years": N1, "later_years": N2,
        "no_record_pct": round(float(dr0.mean() * 100), 3),
        "formula_pct": round(N1 / (N1 + N2) * 100, 3),
        "mean_drop_line_people": round(line, 1),
        "mean_drop_line_formula_people": round(-1.6449 * SD * math.sqrt(2 / N1), 1),
        "drought_and_mean_alarm_pct": round(float((dr0 & (diff0 < line)).mean() * 100), 3),
        "mean_alarm_among_drought_pct": round(float((diff0[dr0] < line).mean() * 100), 3),
        "later_mean_minus_first_mean_among_drought_people": round(float(diff0[dr0].mean()), 1),
        "later_mean_minus_first_mean_among_not_drought_people": round(float(diff0[~dr0].mean()), 1),
    }

    # 力が落ちた場合
    rows = []
    for d in DROPS:
        if d == 0.0:
            x = x0  # 力が同じ場合は基本と同じ乱数
        else:
            x = MEAN + SD * rng.standard_normal((SIMS, years))
            x[:, N1:] -= d * SD
        dr = no_record_after(x, N1)
        diff = x[:, N1:].mean(1) - x[:, :N1].mean(1)
        rows.append({"drop_sd": d, "drop_people": round(d * SD, 1),
                     "no_record_pct": round(float(dr.mean() * 100), 3),
                     "mean_alarm_pct": round(float((diff < line).mean() * 100), 3),
                     "ratio_vs_same": None})
    drops = pd.DataFrame(rows)
    base_p = drops.loc[0, "no_record_pct"]
    drops["ratio_vs_same"] = (drops.no_record_pct / base_p).round(4)
    drops.to_csv(RES / "drops.csv", index=False)

    # 落ちた催しがまざる割合（作成者が置く）と、10年記録なしの催しのうち本当に落ちていた割合
    mix = []
    for share in [0.1, 0.3, 0.5]:
        for d in [0.5, 1.0]:
            p1 = float(drops.loc[drops.drop_sd == d, "no_record_pct"].iloc[0]) / 100
            p0 = base_p / 100
            post = share * p1 / (share * p1 + (1 - share) * p0)
            m1 = float(drops.loc[drops.drop_sd == d, "mean_alarm_pct"].iloc[0]) / 100
            m0 = float(drops.loc[0, "mean_alarm_pct"]) / 100
            postm = share * m1 / (share * m1 + (1 - share) * m0)
            mix.append({"dropped_share_pct": share * 100, "drop_sd": d,
                        "dropped_among_drought_pct": round(post * 100, 3),
                        "dropped_among_mean_alarm_pct": round(postm * 100, 3)})
    mixdf = pd.DataFrame(mix)
    mixdf.to_csv(RES / "mix.csv", index=False)

    # n と m の組み合わせ（力が同じ）
    rows = []
    for n in [5, 10, 20, 30]:
        for m in [5, 10, 15, 20]:
            x = rng.standard_normal((50_000, n + m))
            rows.append({"first_years": n, "later_years": m,
                         "no_record_pct": round(float(no_record_after(x, n).mean() * 100), 3),
                         "formula_pct": round(n / (n + m) * 100, 3)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid_n_m.csv", index=False)

    # 前の年の振れを引き継ぐ・分布の形（力が同じ）
    rows = []
    for a in [0.0, 0.3, 0.6, 0.8]:
        x = ar_noise(rng, 100_000, years, a)
        diff = x[:, N1:].mean(1) - x[:, :N1].mean(1)
        rows.append({"setting": f"引き継ぐ割合{a}", "no_record_pct": round(float(no_record_after(x, N1).mean() * 100), 3),
                     "mean_alarm_pct_with_base_line": round(float((diff < line / SD).mean() * 100), 3)})
    xs = np.exp(0.6 * rng.standard_normal((100_000, years)))
    rows.append({"setting": "右に長い形", "no_record_pct": round(float(no_record_after(xs, N1).mean() * 100), 3),
                 "mean_alarm_pct_with_base_line": ""})
    chk = pd.DataFrame(rows)
    chk.to_csv(RES / "checks.csv", index=False)

    out["drops"] = drops.to_dict("records")
    out["mix"] = mixdf.to_dict("records")
    out["grid_n_m"] = grid.to_dict("records")
    out["checks"] = chk.to_dict("records")

    # data：力が同じで、11〜20年目に記録が出なかった例（最初に見つかった1本）と、最初の2,000本の要約
    idx = int(np.argmax(dr0))
    ex = np.round(x0[idx], 1)
    run = np.maximum.accumulate(ex)
    rec = np.r_[True, ex[1:] > run[:-1]]
    pd.DataFrame({"year": np.arange(1, years + 1), "visitors": ex, "record": rec.astype(int)}).to_csv(
        DATA / "example_event.csv", index=False)
    pd.DataFrame({"no_record_11_20": dr0[:2000].astype(int),
                  "later_minus_first_mean": np.round(diff0[:2000], 1)}).to_csv(DATA / "same_power_2000.csv", index=False)
    out["example"] = {"index": idx, "record_years": [int(k) for k in np.where(rec)[0] + 1],
                      "first_max": float(ex[:N1].max()), "later_max": float(ex[N1:].max()),
                      "later_minus_first_mean": round(float(ex[N1:].mean() - ex[:N1].mean()), 1)}

    # 図1：例
    fig, ax = plt.subplots(figsize=(8, 4))
    yrs = np.arange(1, years + 1)
    ax.plot(yrs, ex, "-o", color=GRAY, ms=4, lw=1)
    ax.plot(yrs[rec], ex[rec], "o", color=ORANGE, ms=8, label="過去最高")
    ax.step(yrs, run, where="post", color=BLUE, lw=1.2, label="その年までの最高")
    ax.axvspan(10.5, 20.5, color=LIGHT, alpha=0.3)
    ax.text(15.5, ex.max() + 60, "11〜20年目：記録なし", ha="center", fontsize=10)
    ax.axhline(MEAN, color=INK, lw=0.6, ls=":")
    ax.set_xticks(yrs)
    ax.set_xlabel("何年目か")
    ax.set_ylabel("来場者数（人）")
    ax.set_ylim(ex.min() - 300, ex.max() + 250)
    ax.set_title("力を毎年同じに置いた1本の例（平均10,000人・点線）")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "a1366_example.png", SRC)

    # 図2：力が落ちたとき、記録なしと平均の比べ
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    xx = np.arange(len(DROPS))
    ax.bar(xx - w / 2, drops.no_record_pct, w, color=BLUE, label="11〜20年目に記録なし")
    ax.bar(xx + w / 2, drops.mean_alarm_pct, w, color=ORANGE, label="後の10年の平均が線より下")
    for i in range(len(DROPS)):
        ax.text(i - w / 2, drops.no_record_pct[i] + 1.5, f"{drops.no_record_pct[i]:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, drops.mean_alarm_pct[i] + 1.5, f"{drops.mean_alarm_pct[i]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{d}\n（{int(d*SD)}人）" for d in DROPS])
    ax.set_xlabel("11年目から下がった平均（標準偏差の何倍か）")
    ax.set_ylabel("割合（%）")
    ax.set_ylim(0, 112)
    ax.set_title("力が同じでも半分は「10年記録なし」になる")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1366_drop.png", SRC, y=-0.07)

    # 図3：n と m
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cols = [BLUE, ORANGE, GREEN, GRAY]
    for c, n in zip(cols, [5, 10, 20, 30]):
        g = grid[grid.first_years == n]
        ax.plot(g.later_years, g.no_record_pct, "o-", color=c, label=f"初めの年数 n={n}")
        ax.plot(g.later_years, g.formula_pct, "x", color=INK, ms=6)
    ax.set_ylim(0, 100)
    ax.set_xticks([5, 10, 15, 20])
    ax.set_xlabel("その後、記録の出ない年数 m")
    ax.set_ylabel("一度も記録が出ない割合（%）")
    ax.set_title("初めの n 年のあと m 年、一度も記録が出ない割合（×は式 n/(n+m)）")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "a1366_grid.png", SRC)

    with open(RES / "a1366_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["base", "drops", "mix", "checks", "example"]}, ensure_ascii=False, indent=1))
    print("run_sec", round(time.time() - t0, 1))
    print(grid)


if __name__ == "__main__":
    main()
