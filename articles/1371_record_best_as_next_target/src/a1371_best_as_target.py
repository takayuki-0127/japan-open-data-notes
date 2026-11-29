"""1371 過去最高を次の年の目標にすると、力が同じとき、目標に届く年は何年に1回になるのか？（架空のデータ）

作成者が置いた架空の店（A店）の年の売上。毎年の売上は、平均6,000万円・標準偏差400万円の正規分布から
毎年べつべつに引く（力が同じ＝毎年同じ分布）。2年目からは「それまでの過去最高」を次の年の目標にし、
その年の売上が目標を上回った年を「届いた年」と数える。
式：n年分の記録の最高を、次の1年が上回る確率は 1/(n+1)。届くまでの年数が k年を超える確率は n/(n+k)。
比べる目標：前年の値、過去3年の平均、過去3年の最高、過去最高（4〜20年目の17年で比べる）。
確かめ：伸びの流れ（毎年 標準偏差の0〜0.5倍）× 前の年に引っぱられる度合い（0・0.5・0.8）の15通り、
売上の分布の形（正規・右に裾の長い形・平らな形）の3通り。seed 1371
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1371
SRC = "架空の店の年の売上（作成者が置いた分布からの乱数、seed 1371）"
MU, SD, T, R = 6000.0, 400.0, 20, 200_000
TRENDS = [0.0, 0.05, 0.1, 0.25, 0.5]
PHIS = [0.0, 0.5, 0.8]
SHAPES = {"normal": "正規（左右対称）", "skew": "右に裾の長い形", "flat": "平らな形"}
WAIT_N = [3, 5, 10, 19]
WAIT_R, WAIT_CAP = 40_000, 2000


def harmonic(a, b):
    return sum(1.0 / t for t in range(a, b + 1))


def std_noise(rng, shape, size):
    if shape == "normal":
        return rng.standard_normal(size)
    if shape == "skew":
        s = 0.8
        x = rng.lognormal(0.0, s, size)
        m = np.exp(s * s / 2)
        v = (np.exp(s * s) - 1) * np.exp(s * s)
        return (x - m) / np.sqrt(v)
    if shape == "flat":
        return (rng.random(size) - 0.5) * np.sqrt(12)
    raise ValueError(shape)


def make_series(rng, r, t, trend=0.0, phi=0.0, shape="normal"):
    z = std_noise(rng, shape, (r, t))
    if phi > 0:
        e = np.empty_like(z)
        e[:, 0] = z[:, 0]
        a = np.sqrt(1 - phi * phi)
        for j in range(1, t):
            e[:, j] = phi * e[:, j - 1] + a * z[:, j]
        z = e
    years = np.arange(1, t + 1)
    return MU + SD * (z + trend * years)


def hits_vs_best(x):
    """2年目〜T年目：それまでの最高を上回ったか（r×(T-1)）"""
    prev_max = np.maximum.accumulate(x, axis=1)[:, :-1]
    return x[:, 1:] > prev_max


def summarize(x):
    h = hits_vs_best(x)
    cnt = h.sum(1)
    by_year = h.mean(0)
    return {
        "hits_years2_20_mean": round(float(cnt.mean()), 4),
        "hits_years2_20_share_pct": round(float(cnt.mean() / (T - 1) * 100), 2),
        "no_hit_pct": round(float((cnt == 0).mean() * 100), 2),
        "hit_rate_year11_pct": round(float(by_year[9] * 100), 2),
        "hit_rate_year20_pct": round(float(by_year[18] * 100), 2),
    }, by_year, cnt


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}

    # ---- 基本：力が同じ・正規 ----
    x = make_series(rng, R, T)
    base, by_year, cnt = summarize(x)
    base["formula_hits_years2_20"] = round(harmonic(2, T), 4)
    base["formula_hits_share_pct"] = round(harmonic(2, T) / (T - 1) * 100, 2)
    base["formula_no_hit_pct"] = round(100 / T, 2)
    base["formula_year11_pct"] = round(100 / 11, 2)
    base["formula_year20_pct"] = round(100 / 20, 2)
    base["years_per_hit_formula"] = round((T - 1) / harmonic(2, T), 2)
    dist = np.bincount(cnt, minlength=8)[:8] / R * 100
    base["hit_count_dist_pct"] = {str(k): round(float(v), 2) for k, v in enumerate(dist)}
    base["hit_count_ge3_pct"] = round(float((cnt >= 3).mean() * 100), 2)
    out["base"] = base
    yr = pd.DataFrame({"year": np.arange(2, T + 1), "past_years": np.arange(1, T),
                       "hit_rate_pct": np.round(by_year * 100, 2),
                       "formula_pct": np.round(100 / np.arange(2, T + 1), 2)})
    yr.to_csv(RES / "hit_rate_by_year.csv", index=False)
    out["hit_rate_by_year"] = yr.to_dict("records")

    # ---- 目標の種類（4〜20年目の17年） ----
    j = np.arange(3, T)  # 0始まり：4年目〜20年目
    prev = x[:, j - 1]
    avg3 = (x[:, j - 1] + x[:, j - 2] + x[:, j - 3]) / 3
    max3 = np.maximum(np.maximum(x[:, j - 1], x[:, j - 2]), x[:, j - 3])
    best = np.maximum.accumulate(x, axis=1)[:, j - 1]
    cur = x[:, j]
    nyr = len(j)
    tg = []
    for key, name, tv, f in [("prev", "前年の値", prev, nyr / 2), ("avg3", "過去3年の平均", avg3, nyr / 2),
                             ("max3", "過去3年の最高", max3, nyr / 4), ("best", "過去最高", best, harmonic(4, T))]:
        hc = (cur > tv).sum(1)
        tg.append({"target": key, "name": name, "years": nyr,
                   "hits_mean": round(float(hc.mean()), 4), "formula_hits": round(f, 4),
                   "hit_share_pct": round(float(hc.mean() / nyr * 100), 2),
                   "years_per_hit": round(float(nyr / hc.mean()), 2),
                   "no_hit_pct": round(float((hc == 0).mean() * 100), 2)})
    tgd = pd.DataFrame(tg)
    tgd.to_csv(RES / "target_types.csv", index=False)
    out["target_types"] = tg

    # ---- 届くまでの年数（n年分の最高を目標に、そのあと毎年） ----
    wrows = []
    surv = {}
    for n in WAIT_N:
        hist = make_series(rng, WAIT_R, n)
        tgt = hist.max(1)
        wait = np.full(WAIT_R, WAIT_CAP + 1)
        left = np.arange(WAIT_R)
        done = 0
        while left.size and done < WAIT_CAP:
            step = min(100, WAIT_CAP - done)
            y = MU + SD * rng.standard_normal((left.size, step))
            hit = y > tgt[left, None]
            anyh = hit.any(1)
            first = hit.argmax(1)
            wait[left[anyh]] = done + first[anyh] + 1
            left = left[~anyh]
            done += step
        ks = np.arange(0, 61)
        surv[n] = [(wait > k).mean() * 100 for k in ks]
        capped = np.minimum(wait, WAIT_CAP)
        wrows.append({"past_years": n,
                      "within_1yr_pct": round(float((wait <= 1).mean() * 100), 2), "formula_within_1yr_pct": round(100 / (n + 1), 2),
                      "within_n_pct": round(float((wait <= n).mean() * 100), 2), "formula_within_n_pct": 50.0,
                      "over_2n_pct": round(float((wait > 2 * n).mean() * 100), 2), "formula_over_2n_pct": round(100 / 3, 2),
                      "over_20_pct": round(float((wait > 20).mean() * 100), 2), "formula_over_20_pct": round(100 * n / (n + 20), 2),
                      "over_100_pct": round(float((wait > 100).mean() * 100), 2), "formula_over_100_pct": round(100 * n / (n + 100), 2),
                      "median_wait": float(np.median(wait)),
                      "mean_wait_cap100": round(float(np.minimum(wait, 100).mean()), 2),
                      "mean_wait_cap2000": round(float(capped.mean()), 2)})
    wd = pd.DataFrame(wrows)
    wd.to_csv(RES / "wait_years.csv", index=False)
    out["wait_years"] = wrows

    # ---- 確かめ：伸びの流れ × 前の年に引っぱられる度合い ----
    grows = []
    for g in TRENDS:
        for phi in PHIS:
            xs = make_series(rng, 50_000, T, trend=g, phi=phi)
            s, _, _ = summarize(xs)
            grows.append({"trend_sd": g, "carry": phi, **s})
    gd = pd.DataFrame(grows)
    gd.to_csv(RES / "grid_trend_carry.csv", index=False)
    out["grid_trend_carry"] = grows

    srows = []
    for key, name in SHAPES.items():
        xs = make_series(rng, 100_000, T, shape=key)
        s, _, _ = summarize(xs)
        srows.append({"shape": key, "name": name, **s})
    sd_ = pd.DataFrame(srows)
    sd_.to_csv(RES / "shapes.csv", index=False)
    out["shapes"] = srows

    # ---- 例：A店の20年 ----
    ex_rng = np.random.default_rng(SEED + 1)
    ex = make_series(ex_rng, 1, T)[0]
    tgt_ex = np.concatenate([[np.nan], np.maximum.accumulate(ex)[:-1]])
    exd = pd.DataFrame({"year": np.arange(1, T + 1), "sales_10k_yen": np.round(ex, 1),
                        "target_best_so_far": np.round(tgt_ex, 1),
                        "reached": np.r_[0, (ex[1:] > tgt_ex[1:]).astype(int)]})
    exd.to_csv(DATA / "store_a_20years.csv", index=False)
    out["example"] = {"reached_years": exd.year[exd.reached == 1].tolist(),
                      "reached_count": int(exd.reached.sum()),
                      "final_target_10k_yen": float(round(ex.max(), 1)),
                      "final_target_year": int(ex.argmax() + 1),
                      "years_not_reached_after": int(T - (ex.argmax() + 1))}

    # ---- 図1：年ごとの届く割合 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(yr.year, yr.formula_pct, color=INK, lw=1, ls="--", label="式 1÷（それまでの年数＋1）")
    ax.plot(yr.year, yr.hit_rate_pct, "o", color=BLUE, ms=5, label="乱数（20万回）")
    ax.axhline(50, color=ORANGE, lw=1.2)
    ax.text(20, 51.5, "目標が前年の値なら50%", color=ORANGE, ha="right", fontsize=9)
    ax.set_ylim(0, 60); ax.set_xticks(range(2, 21, 2))
    ax.set_xlabel("年（2年目から、それまでの過去最高が目標）"); ax.set_ylabel("目標に届いた割合（%）")
    ax.set_title("過去最高を目標にすると、届く割合は年を追って下がる")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, "a1371_by_year.png", SRC + "。毎年同じ分布（伸びの流れなし）")

    # ---- 図2：届くまでの年数 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ks = np.arange(0, 61)
    cols = {3: LIGHT, 5: GREEN, 10: BLUE, 19: ORANGE}
    for n in WAIT_N:
        ax.plot(ks, surv[n], color=cols[n], lw=2, label=f"{n}年分の過去最高")
        ax.plot(ks, 100 * n / (n + ks), color=INK, lw=.7, ls=":")
    ax.axhline(50, color=GRAY, lw=.8)
    ax.set_ylim(0, 100); ax.set_xlim(0, 60)
    ax.set_xlabel("目標を置いてからの年数"); ax.set_ylabel("まだ一度も届いていない割合（%）")
    ax.set_title("届くまでの年数：半分はそれまでの年数より長くかかる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1371_wait.png", SRC + f"。各{WAIT_R:,}回。点線は式 n÷（n＋年数）")

    # ---- 図3：伸びの流れと引っぱられる度合い ----
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    w = 0.26
    pcol = {0.0: BLUE, 0.5: GREEN, 0.8: ORANGE}
    for i, phi in enumerate(PHIS):
        d = gd[gd.carry == phi]
        ax.bar(np.arange(len(TRENDS)) + (i - 1) * w, d.hits_years2_20_mean, width=w, color=pcol[phi],
               label=f"前の年に引っぱられる度合い {phi}")
    ax.axhline(harmonic(2, T), color=INK, lw=.8, ls="--")
    ax.set_xticks(range(len(TRENDS))); ax.set_xticklabels([f"{g}" for g in TRENDS])
    ax.set_ylim(0, max(gd.hits_years2_20_mean) * 1.15)
    ax.set_xlabel("伸びの流れ（1年あたり、標準偏差の何倍）"); ax.set_ylabel("19年のうち届いた年数（平均）")
    ax.set_title("伸びの流れがあると、届く年は増える")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1371_trend.png", SRC + "。2〜20年目の19年。各5万回。破線は流れなしの式の値")

    (RES / "a1371_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["base", "target_types", "wait_years", "example"]}, ensure_ascii=False, indent=1))
    print(gd.to_string()); print(sd_.to_string())
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
