"""1500 平均の待ちが30秒でも、2分以上待つ人は何%いて、それは時間帯と力の高さでどれだけ違うのか？（架空のデータ）

作成者が置いた、名前を付けない架空の1対1の対戦ゲームの、オンラインで相手を探す場。
・遊ぶ人の力の点数は平均1500・標準偏差200の正規分布を±3標準偏差で切ったもの（基本）。1人ずつ来るたびに引く
・来る人の数は時刻で変わる：1秒あたりの来る数 = 尺度 × (1 + a×cos(2π(時−21)/24))。夜21時が山、朝9時が谷。基本 a=0.6
・来る間隔は、時刻の山で伸び縮みさせた時計の上ででたらめ（指数分布）。列は1秒ずつ動かす：来た人は、待っている人のうち
  力の幅（基本 ±100点）の中にいる人で、いちばん長く待っている人と、その秒の終わりに組む。いなければ列に加わって待つ
  （幅は待っても変えない。途中でやめる人はいない）
・待ち = 組めた秒の終わり − 来た時刻（秒）
・尺度は、全員の平均の待ちがちょうど30秒になるよう、少しずつ合わせて探す（対数どうしの直線で詰める）
・基本は29日動かし、最初の1日を捨てた28日分の人で数える。確かめは 力の幅（±50・±100・±150）×時刻の山（a=0・0.6・0.85）
  ×力の点数の標準偏差（150・200・250）の27通りを、それぞれ平均30秒に合わせて、8日動かし最初の1日を捨てた7日分で数える
seed 1500
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1500
SRC = "架空の対戦ゲームの相手探しの場（作成者が置いた来る人の数と力の点数からの乱数、seed 1500）"
BASE = {"w": 100, "a": 0.6, "sd": 200}
TARGET = 30.0
DAY = 86400


def r(x, d=2):
    return round(float(x), d) + 0.0


def profile(a):
    h = (np.arange(DAY) + 0.5) / 3600
    p = 1 + a * np.cos(2 * np.pi * (h - 21) / 24)
    return p / p.mean()


def simulate(scale, w, a, sd, days, seed):
    """1秒ずつ列を動かす。返り値：来た時刻・点数・待ち（捨てる日を除かない全員）
    来る時刻は、時刻の山で伸び縮みさせた時計の上で間隔がでたらめ（指数分布）になるように作る。
    尺度を変えても同じ乱数の並びを使うので、尺度と平均の待ちの関係がなめらかになる"""
    horizon = days * DAY
    cum = np.concatenate([[0.0], np.cumsum(np.tile(profile(a), days))])
    need = int(scale * horizon * 1.03 + 2000)
    e = np.cumsum(np.random.default_rng(seed).standard_exponential(need)) / scale
    e = e[e < cum[-1]]
    arr = np.interp(e, cum, np.arange(horizon + 1, dtype=float))
    n = len(arr)
    z = np.random.default_rng(seed + 1).standard_normal(int(n * 1.01) + 1000)
    z = z[np.abs(z) <= 3][:n]                   # ±3標準偏差で切る
    rating = 1500 + sd * z
    wait = np.full(n, np.nan)
    arr_l, rat_l = arr.tolist(), rating.tolist()
    qi, qr = [], []                             # 待っている人（来た順）とその点数
    for idx in range(n):
        ri = rat_l[idx]
        k = -1
        for kk in range(len(qr)):
            if -w <= qr[kk] - ri <= w:
                k = kk
                break
        if k >= 0:
            j = qi.pop(k); qr.pop(k)
            ti = arr_l[idx]
            tend = float(int(ti)) + 1.0          # その秒の終わりに組む
            wait[j] = tend - arr_l[j]; wait[idx] = tend - ti
        else:
            qi.append(idx); qr.append(ri)
    return arr, rating, wait


def run(scale, w, a, sd, days, seed):
    arr, rating, wait = simulate(scale, w, a, sd, days, seed)
    m = (arr >= DAY) & ~np.isnan(wait)          # 最初の1日を捨てる。最後まで組めなかった人（ごく少数）は除く
    unm = int(((arr >= DAY) & np.isnan(wait)).sum())
    return arr[m] - DAY, rating[m], wait[m], unm


def calibrate(w, a, sd, days, seed, s0=0.1):
    """平均の待ちが30秒になる尺度を、log(尺度) と log(平均の待ち) の直線で詰める"""
    pts = []
    s = s0
    for it in range(12):
        _, _, wt, _ = run(s, w, a, sd, days, seed)
        mw = wt.mean()
        pts.append((np.log(s), np.log(mw)))
        if abs(mw - TARGET) < 0.02:
            break
        if len(pts) == 1:
            s = s * (mw / TARGET)
        else:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            b = (y1 - y0) / (x1 - x0) if x1 != x0 else -1.0
            if not np.isfinite(b) or b > -0.2:
                b = -1.0
            s = float(np.exp(x1 + (np.log(TARGET) - y1) / b))
    return s, it + 1


def summarize(t, rating, wait, sd):
    pct = np.percentile(rating, [10, 30, 70, 90])
    return {
        "people": int(len(wait)),
        "mean_wait_sec": r(wait.mean(), 3),
        "median_wait_sec": r(np.median(wait), 2),
        "share_within_1sec_pct": r((wait <= 1).mean() * 100),
        "share_ge_60sec_pct": r((wait >= 60).mean() * 100),
        "share_ge_120sec_pct": r((wait >= 120).mean() * 100),
        "share_ge_300sec_pct": r((wait >= 300).mean() * 100),
        "p90_wait_sec": r(np.percentile(wait, 90), 1),
        "p99_wait_sec": r(np.percentile(wait, 99), 1),
        "max_wait_sec": r(wait.max(), 1),
        "mean_wait_of_over1sec": r(wait[wait > 1].mean(), 2),
    }


def bands(rating):
    pct = np.percentile(rating, [10, 30, 70, 90])
    b = np.digitize(rating, pct)
    return b, ["下位10%", "10〜30%", "真ん中の40%", "70〜90%", "上位10%"]


def main():
    t0 = time.time()
    # ---- 基本 ----
    scale, iters = calibrate(BASE["w"], BASE["a"], BASE["sd"], 29, SEED)
    t, rating, wait, unm = run(scale, BASE["w"], BASE["a"], BASE["sd"], 29, SEED)
    base = summarize(t, rating, wait, BASE["sd"])
    base["arrivals_per_sec_mean"] = r(scale, 4)
    base["arrivals_per_day_mean"] = r(scale * DAY, 0)
    base["calibration_runs"] = iters
    base["unmatched_at_end"] = unm
    base["formula_exp_same_mean_ge120_pct"] = r(np.exp(-120 / TARGET) * 100)
    base["ge120_vs_exp_ratio"] = r((wait >= 120).mean() / np.exp(-120 / TARGET))
    hour = (t % DAY // 3600).astype(int)
    b, blab = bands(rating)

    rows = []
    for h in range(24):
        m = hour == h
        rows.append({"hour": h, "arrivals_share_pct": r(m.mean() * 100), "arrivals_per_sec": r(m.sum() / (28 * 3600), 4), "arrivals_per_min": r(m.sum() / (28 * 60), 2),
                     "mean_wait_sec": r(wait[m].mean()), "median_wait_sec": r(np.median(wait[m])),
                     "share_ge_120sec_pct": r((wait[m] >= 120).mean() * 100),
                     "share_of_all_ge120_pct": r(((wait >= 120) & m).sum() / (wait >= 120).sum() * 100)})
    by_hour = pd.DataFrame(rows)
    by_hour.to_csv(RES / "by_hour.csv", index=False)

    rows = []
    for k, lab in enumerate(blab):
        m = b == k
        rows.append({"band": lab, "rating_min": r(rating[m].min(), 0), "rating_max": r(rating[m].max(), 0),
                     "people_share_pct": r(m.mean() * 100), "mean_wait_sec": r(wait[m].mean()),
                     "median_wait_sec": r(np.median(wait[m])), "share_ge_120sec_pct": r((wait[m] >= 120).mean() * 100),
                     "share_of_all_ge120_pct": r(((wait >= 120) & m).sum() / (wait >= 120).sum() * 100)})
    by_band = pd.DataFrame(rows)
    by_band.to_csv(RES / "by_rating_band.csv", index=False)

    # 時間帯（4つ）×力の高さ
    tz = [("朝（6〜12時）", (hour >= 6) & (hour < 12)), ("昼（12〜18時）", (hour >= 12) & (hour < 18)),
          ("夜（18〜24時）", hour >= 18), ("深夜（0〜6時）", hour < 6)]
    rows = []
    for zl, zm in tz:
        for k, lab in enumerate(blab):
            m = zm & (b == k)
            rows.append({"time_zone": zl, "band": lab, "people": int(m.sum()), "mean_wait_sec": r(wait[m].mean()),
                         "share_ge_120sec_pct": r((wait[m] >= 120).mean() * 100)})
    cross = pd.DataFrame(rows)
    cross.to_csv(RES / "zone_by_band.csv", index=False)

    quiet = by_hour.sort_values("arrivals_per_sec").head(6).hour.tolist()
    qm = np.isin(hour, quiet)
    ends_m = (b == 0) | (b == 4)
    ge = wait >= 120
    base["quiet6_hours"] = sorted(int(x) for x in quiet)
    base["quiet6_arrivals_share_pct"] = r(qm.mean() * 100)
    base["quiet6_share_of_ge120_pct"] = r((ge & qm).sum() / ge.sum() * 100)
    base["ends20_share_of_ge120_pct"] = r((ge & ends_m).sum() / ge.sum() * 100)
    base["mid40_busy_ge120_pct"] = r((wait[(b == 2) & ~qm] >= 120).mean() * 100)
    base["top10_quiet_ge120_pct"] = r((wait[(b == 4) & qm] >= 120).mean() * 100)
    base["max_hour_ge120"] = by_hour.loc[by_hour.share_ge_120sec_pct.idxmax(), ["hour", "share_ge_120sec_pct"]].to_dict()
    base["min_hour_ge120"] = by_hour.loc[by_hour.share_ge_120sec_pct.idxmin(), ["hour", "share_ge_120sec_pct"]].to_dict()
    base["max_hour_ge120"] = {k: (int(v) if k == "hour" else r(v)) for k, v in base["max_hour_ge120"].items()}
    base["min_hour_ge120"] = {k: (int(v) if k == "hour" else r(v)) for k, v in base["min_hour_ge120"].items()}

    # 日ごとの振れ
    day = (t // DAY).astype(int)
    dg = pd.DataFrame({"day": day, "ge": ge}).groupby("day").ge.mean() * 100
    base["daily_ge120_min_pct"] = r(dg.min()); base["daily_ge120_max_pct"] = r(dg.max())
    # 10分以上待った人（幅を広げない置き方の長い端）が平均30秒のうちに占める分（レビューで追加）
    base["share_ge_600sec_pct"] = r((wait >= 600).mean() * 100)
    base["share_ge_3600sec_pct"] = r((wait >= 3600).mean() * 100, 3)
    base["wait_sum_share_from_ge600_pct"] = r(wait[wait >= 600].sum() / wait.sum() * 100)
    base["mean_wait_if_capped600_sec"] = r(np.minimum(wait, 600).mean())

    # 1人ずつの待ちが同じ平均の指数の形なら（式）
    formula = {"exp_mean30_ge120_pct": r(np.exp(-4) * 100), "exp_mean30_ge60_pct": r(np.exp(-2) * 100),
               "exp_mean30_median_sec": r(30 * np.log(2))}

    pd.DataFrame({"hour_of_day": (t[:20000] % DAY / 3600).round(4), "day": day[:20000], "rating": rating[:20000].round(1),
                  "wait_sec": wait[:20000].round(3)}).to_csv(DATA / "players_first20000.csv", index=False)

    # ---- 確かめ：27通り ----
    rows = []
    settings = [(w, a, sd) for w in (50, 100, 150) for a in (0.0, 0.6, 0.85) for sd in (150, 200, 250)]
    if True:
        for w, a, sd in settings:
                sc, it = calibrate(w, a, sd, 8, SEED + 7, s0=scale * (100 / w) ** 1.1)
                tt, rr, ww, un = run(sc, w, a, sd, 8, SEED + 7)
                hh = (tt % DAY // 3600).astype(int)
                bb, _ = bands(rr)
                hm = pd.Series(ww >= 120).groupby(hh).mean() * 100
                bm = pd.Series(ww >= 120).groupby(bb).mean() * 100
                rows.append({"width": w, "peak_a": a, "rating_sd": sd, "arrivals_per_day": r(sc * DAY, 0),
                             "mean_wait_sec": r(ww.mean(), 2), "median_wait_sec": r(np.median(ww), 2),
                             "within_1sec_pct": r((ww <= 1).mean() * 100), "ge_60sec_pct": r((ww >= 60).mean() * 100),
                             "ge_120sec_pct": r((ww >= 120).mean() * 100), "ge_300sec_pct": r((ww >= 300).mean() * 100),
                             "hour_ge120_min_pct": r(hm.min()), "hour_ge120_max_pct": r(hm.max()),
                             "mid40_ge120_pct": r(bm.loc[2]), "max_wait_sec": r(ww.max(), 1), "top10_ge120_pct": r(bm.loc[4]), "bottom10_ge120_pct": r(bm.loc[0]),
                             "unmatched_at_end": un})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "grid.csv", index=False)
    gsum = {"ge120_min_pct": r(grid.ge_120sec_pct.min()), "ge120_max_pct": r(grid.ge_120sec_pct.max()),
            "median_min_sec": r(grid.median_wait_sec.min()), "median_max_sec": r(grid.median_wait_sec.max()),
            "within1_min_pct": r(grid.within_1sec_pct.min()), "within1_max_pct": r(grid.within_1sec_pct.max()),
            "ge300_min_pct": r(grid.ge_300sec_pct.min()), "ge300_max_pct": r(grid.ge_300sec_pct.max()),
            "mean_wait_min": r(grid.mean_wait_sec.min(), 2), "mean_wait_max": r(grid.mean_wait_sec.max(), 2),
            "top_over_mid_all": bool((grid.top10_ge120_pct > grid.mid40_ge120_pct).all()),
            "ratio_top_mid_min": r((grid.top10_ge120_pct / grid.mid40_ge120_pct).min()),
            "ratio_top_mid_max": r((grid.top10_ge120_pct / grid.mid40_ge120_pct).max()),
            "flat_ge120_min_pct": r(grid[grid.peak_a == 0].ge_120sec_pct.min()), "flat_ge120_max_pct": r(grid[grid.peak_a == 0].ge_120sec_pct.max()),
            "strong_ge120_min_pct": r(grid[grid.peak_a == 0.85].ge_120sec_pct.min()), "strong_ge120_max_pct": r(grid[grid.peak_a == 0.85].ge_120sec_pct.max()),
            "hour_max_ge120_by_peak": {str(a): [r(grid[grid.peak_a == a].hour_ge120_max_pct.min()), r(grid[grid.peak_a == a].hour_ge120_max_pct.max())] for a in (0.0, 0.6, 0.85)},
            "hour_min_ge120_by_peak": {str(a): [r(grid[grid.peak_a == a].hour_ge120_min_pct.min()), r(grid[grid.peak_a == a].hour_ge120_min_pct.max())] for a in (0.0, 0.6, 0.85)},
            "mid40_ge120_range": [r(grid.mid40_ge120_pct.min()), r(grid.mid40_ge120_pct.max())],
            "top10_ge120_range": [r(grid.top10_ge120_pct.min()), r(grid.top10_ge120_pct.max())],
            "bottom10_ge120_range": [r(grid.bottom10_ge120_pct.min()), r(grid.bottom10_ge120_pct.max())],
            "max_wait_max_sec": r(grid.max_wait_sec.max(), 1)}

    out = {"base_setting": BASE, "base": base, "formula": formula, "grid_summary": gsum,
           "note": "待ちの単位は秒。share_ は全員のうちの割合。band は力の点数の順位（その回の人の中）"}
    with open(RES / "a1500_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図 ----
    # 図1 待ちの分かれ方
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    edges = [0, 1, 10, 30, 60, 120, 300, np.inf]
    labs = ["1秒以内", "1〜10秒", "10〜30秒", "30秒〜1分", "1〜2分", "2〜5分", "5分以上"]
    sh = [((wait > lo) & (wait <= hi)).mean() * 100 if lo > 0 else (wait <= hi).mean() * 100 for lo, hi in zip(edges[:-1], edges[1:])]
    cols = [LIGHT] * 5 + [ORANGE] * 2
    ax.bar(range(7), sh, 0.65, color=cols)
    for i, v in enumerate(sh):
        ax.text(i, v + 1, f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(range(7)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, max(sh) * 1.18); ax.set_ylabel("人の割合（%）")
    ax.set_title(f"平均{base['mean_wait_sec']:.1f}秒でも、半分ほどは1秒以内、2分以上は{base['share_ge_120sec_pct']:.2f}%", fontsize=12)
    save(fig, "a1500_wait_split.png", "出典：" + SRC + f"。基本（力の幅±100点）、28日分{base['people']:,}人")

    # 図2 時間帯
    fig, ax1 = plt.subplots(figsize=(7.8, 4.2))
    ax1.bar(by_hour.hour, by_hour.share_ge_120sec_pct, 0.7, color=BLUE, label="2分以上待った人の割合（%、左の軸）")
    ax1.set_ylim(0, by_hour.share_ge_120sec_pct.max() * 1.2)
    ax1.set_xlabel("来た時刻（時）"); ax1.set_ylabel("2分以上待った人の割合（%）")
    ax1.set_xticks(range(0, 24, 2))
    ax2 = ax1.twinx()
    ax2.plot(by_hour.hour, by_hour.arrivals_per_min, color=ORANGE, marker="o", ms=3, label="1分あたりに来る人（人、右の軸）")
    ax2.set_ylim(0, by_hour.arrivals_per_min.max() * 1.25); ax2.set_ylabel("1分あたりに来る人（人）")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax1.set_title("人の少ない朝ほど、2分以上待つ人が多い", fontsize=12, pad=18)
    save(fig, "a1500_by_hour.png", "出典：" + SRC + "。基本、28日分")

    # 図3 力の高さ×時間帯
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    zl = [z for z, _ in tz]
    xx = np.arange(5)
    colz = [LIGHT, BLUE, GREEN, ORANGE]
    for j, z in enumerate(zl):
        sub = cross[cross.time_zone == z]
        ax.bar(xx + (j - 1.5) * 0.2, sub.share_ge_120sec_pct, 0.2, color=colz[j], label=z)
    ax.set_xticks(xx); ax.set_xticklabels(blab, fontsize=9.5)
    ax.set_xlabel("力の点数の順位（来た人全体の中）"); ax.set_ylabel("2分以上待った人の割合（%）")
    ax.set_ylim(0, cross.share_ge_120sec_pct.max() * 1.15)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center")
    ax.set_title("2分以上待つのは、力の両端の人と人の少ない時間帯に集まる", fontsize=12)
    save(fig, "a1500_band_zone.png", "出典：" + SRC + "。基本、28日分")

    print(json.dumps(base, ensure_ascii=False))
    print(json.dumps(gsum, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
