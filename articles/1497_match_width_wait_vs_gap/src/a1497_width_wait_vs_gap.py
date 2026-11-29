"""1497 組む相手の力の幅を「±50点」から「±150点」に広げると、平均の待ちはどれだけ縮み、
組んだ2人の力の差と、力の上の人が勝つ割合はどれだけ広がるのか？（架空のデータ）

作成者が置いた、名前を付けない架空の1対1の対戦ゲームの、オンラインで相手を探す場。
・時間帯ごとに来る人の数を置く（いちばん混む19〜21時で1時間1,200人、いちばん少ない4〜5時で96人）。
  1時間の人数はその平均のまわりでばらつき、1時間の中ではでたらめな時刻に来る
・来た人の本当の力は平均1500・標準偏差200。運営が見る「力の点数」は本当の力に見込みの誤差（標準偏差60）を足したもの
・待っている人の列を1秒ずつ動かす。来た人は次の1秒の区切りで、待っている人の中から力の点数がいちばん近い人を探し、
  差が力の幅（±W点）の中なら組む。いなければ列に入って待つ（幅は待っても広げない。途中でやめる人は置かない）。
  ただし10分待っても相手がいなければ、幅の外でも力の点数がいちばん近い待っている人と組む（どの幅でも同じ決まり）
・組んだ2人のうち本当の力の上の人が勝つ見込みは 1÷(1＋10^(−本当の力の差÷400))。勝ち負けは乱数で決める
・8日動かし、1日目を慣らしとして除き、2〜8日目に来た人で数える
確かめ：来る人の数（0.5・1・2倍）×見込みの誤差（30・60・120）×本当の力の散らばり（150・200・250）の27通りで、
幅±50と±150を比べる（各4日、1日目を除く）。
seed 1497
"""
import json
from bisect import bisect_left
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1497
SRC = "架空の1対1の対戦ゲームの相手探し（作成者が置いた来る人の数・力・誤差からの乱数、seed 1497）"
PEAK = 1200
REL = [0.55, 0.35, 0.2, 0.12, 0.08, 0.08, 0.12, 0.2, 0.3, 0.35, 0.4, 0.45,
       0.55, 0.5, 0.45, 0.5, 0.6, 0.75, 0.9, 1.0, 1.0, 1.0, 0.95, 0.8]
MEAN_TRUE, SD_TRUE, ERR_SD = 1500.0, 200.0, 60.0
GUARD = 600.0   # 10分待っても幅の中に相手がいなければ、幅の外でもいちばん近い人と組む
WIDTHS = [25, 50, 75, 100, 150, 200, 300]
BASE_W = (50, 150)


def r(x, d=2):
    return round(float(x), d) + 0.0


def simulate(rng, days, width, rel=None, volume=1.0, sd_true=SD_TRUE, err_sd=ERR_SD):
    rel = REL if rel is None else rel
    lam = np.tile(np.asarray(rel) * PEAK * volume, days)
    cnt = rng.poisson(lam)
    t = np.concatenate([h * 3600 + np.sort(rng.random(c)) * 3600 for h, c in enumerate(cnt)])
    n = len(t)
    true = rng.normal(MEAN_TRUE, sd_true, n)
    rating = true + rng.normal(0, err_sd, n)
    tick = np.floor(t) + 1.0
    deadline = np.floor(t + GUARD) + 1.0                 # 10分を過ぎた最初の1秒の区切り
    mt = np.full(n, np.nan)
    opp = np.full(n, -1, dtype=np.int64)
    fb = np.zeros(n, dtype=bool)                           # 10分の決まりで組んだか
    qr, qi = [], []
    rt = rating.tolist(); tk = tick.tolist(); dl = deadline.tolist()
    head = 0                                               # 締め切りを見る位置（来た順＝締め切りの順）
    alone = []                                             # 10分を過ぎても列に1人だけで残った人

    def pop(pos):
        j = qi[pos]
        del qr[pos]; del qi[pos]
        return j

    def find(j):
        p = bisect_left(qr, rt[j])
        while qi[p] != j:
            p += 1
        return p

    for i in range(n):
        T = tk[i]
        while head < i and dl[head] <= T:
            j = head; head += 1
            if not np.isnan(mt[j]):
                continue
            pj = find(j)
            pop(pj)
            if len(qr) == 0:
                qr.insert(0, rt[j]); qi.insert(0, j); alone.append(j)
                continue
            p = bisect_left(qr, rt[j])
            cands = [c for c in (p - 1, p) if 0 <= c < len(qr)]
            c = min(cands, key=lambda c_: abs(qr[c_] - rt[j]))
            k = pop(c)
            mt[j] = mt[k] = dl[j]; opp[j] = k; opp[k] = j; fb[j] = fb[k] = True
        x = rt[i]
        p = bisect_left(qr, x)
        best, bd = -1, width + 1e-9
        if p > 0 and x - qr[p - 1] <= bd:
            best, bd = p - 1, x - qr[p - 1]
        if p < len(qr) and qr[p] - x <= bd:
            if best < 0 or qr[p] - x < bd:
                best = p
        if best < 0:
            while alone and not np.isnan(mt[alone[0]]):
                alone.pop(0)
            if alone:
                best = find(alone.pop(0))
                fb[i] = fb[qi[best]] = True
        if best >= 0:
            j = pop(best)
            mt[i] = mt[j] = T
            opp[i] = j; opp[j] = i
        else:
            qr.insert(p, x); qi.insert(p, i)
    u = rng.random(n)                                      # 勝ち負けを決める乱数
    return dict(t=t, true=true, rating=rating, wait=mt - t, opp=opp, n=n, mt=mt, fb=fb, u=u)


def summarize(s, rng_none=None):
    t, true, wait, opp = s["t"], s["true"], s["wait"], s["opp"]
    day0 = t >= 86400
    meas = day0 & ~np.isnan(wait)
    # 試合：後から来た人（組んだ側）で1試合を数える
    later = (opp >= 0) & (np.arange(s["n"]) > opp) & day0
    i = np.where(later)[0]; j = opp[i]
    d = np.abs(true[i] - true[j])
    pwin = 1 / (1 + 10 ** (-d / 400))
    win = s["u"][i] < pwin
    return {
        "arrivals": int(day0.sum()),
        "unmatched_at_end": int((day0 & np.isnan(wait)).sum()),
        "wait_mean_s": r(np.nanmean(wait[meas]), 2),
        "wait_median_s": r(np.median(wait[meas]), 2),
        "wait_p90_s": r(np.percentile(wait[meas], 90), 2),
        "queued_share_pct": r((wait[meas] >= 1).mean() * 100, 2),
        "wait_mean_queued_s": r(wait[meas][wait[meas] >= 1].mean(), 2),
        "matches": int(len(i)),
        "fallback_match_pct": r(s["fb"][i].mean() * 100, 3),
        "true_gap_mean": r(d.mean(), 2),
        "true_gap_median": r(np.median(d), 2),
        "true_gap_over100_pct": r((d > 100).mean() * 100, 2),
        "rating_gap_mean": r(np.abs(s["rating"][i] - s["rating"][j]).mean(), 2),
        "stronger_win_expected_pct": r(pwin.mean() * 100, 2),
        "stronger_win_observed_pct": r(win.mean() * 100, 2),
    }, i, j, d


def main():
    rng = np.random.default_rng(SEED)
    rows, sims = [], {}
    for w in WIDTHS:
        s = simulate(rng, 8, w)
        res, i, j, d = summarize(s)
        res["width"] = w
        rows.append(res)
        sims[w] = (s, i, j, d)
    tab = pd.DataFrame(rows)[["width", "arrivals", "unmatched_at_end", "wait_mean_s", "wait_median_s", "wait_p90_s", "queued_share_pct", "wait_mean_queued_s", "matches", "fallback_match_pct",
                              "true_gap_mean", "true_gap_median", "true_gap_over100_pct", "rating_gap_mean",
                              "stronger_win_expected_pct", "stronger_win_observed_pct"]]
    tab.to_csv(RES / "by_width.csv", index=False)

    # 時間帯ごと（幅50・150）
    hr_rows = []
    for w in BASE_W:
        s = sims[w][0]
        day0 = s["t"] >= 86400
        hour = (s["t"] // 3600 % 24).astype(int)
        for h in range(24):
            m = day0 & (hour == h) & ~np.isnan(s["wait"])
            hr_rows.append({"width": w, "hour": h, "arrivals_per_day": r(m.sum() / 7, 1),
                            "wait_mean_s": r(s["wait"][m].mean(), 2)})
    hr = pd.DataFrame(hr_rows)
    hr.to_csv(RES / "by_hour.csv", index=False)

    # data：幅50と150の2日目に来た人
    for w in BASE_W:
        s = sims[w][0]
        m = (s["t"] >= 86400) & (s["t"] < 2 * 86400)
        idx = np.where(m)[0]
        o = s["opp"][idx]
        pd.DataFrame({"arrive_s": np.round(s["t"][idx] - 86400, 3), "true_strength": np.round(s["true"][idx], 1),
                      "rating": np.round(s["rating"][idx], 1), "wait_s": np.round(s["wait"][idx], 3),
                      "opponent_true_gap": np.round(np.where(o >= 0, s["true"][idx] - s["true"][np.maximum(o, 0)], np.nan), 1)}
                     ).to_csv(DATA / f"day2_width{w}.csv", index=False)

    # 式：本当の力の差ごとの、力の上の人が勝つ見込み
    pd.DataFrame({"true_gap": [0, 25, 50, 100, 150, 200, 300, 400],
                  "stronger_win_pct": [r(100 / (1 + 10 ** (-d_ / 400)), 2) for d_ in [0, 25, 50, 100, 150, 200, 300, 400]]}
                 ).to_csv(RES / "formula_win.csv", index=False)

    # 確かめ：27通り
    g_rows = []
    for vol in [0.5, 1.0, 2.0]:
        for err in [30.0, 60.0, 120.0]:
            for sd in [150.0, 200.0, 250.0]:
                out = {"volume": vol, "err_sd": err, "sd_true": sd}
                for w in BASE_W:
                    res, *_ = summarize(simulate(rng, 4, w, volume=vol, sd_true=sd, err_sd=err))
                    out[f"wait_mean_s_w{w}"] = res["wait_mean_s"]
                    out[f"true_gap_mean_w{w}"] = res["true_gap_mean"]
                    out[f"stronger_win_expected_pct_w{w}"] = res["stronger_win_expected_pct"]
                out["wait_ratio_150_over_50"] = r(out["wait_mean_s_w150"] / out["wait_mean_s_w50"], 3)
                out["gap_ratio_150_over_50"] = r(out["true_gap_mean_w150"] / out["true_gap_mean_w50"], 3)
                out["stronger_win_diff_pt"] = r(out["stronger_win_expected_pct_w150"] - out["stronger_win_expected_pct_w50"], 2)
                g_rows.append(out)
    grid = pd.DataFrame(g_rows)
    grid.to_csv(RES / "grid.csv", index=False)

    b50 = tab[tab.width == 50].iloc[0]; b150 = tab[tab.width == 150].iloc[0]
    h50 = hr[hr.width == 50].set_index("hour"); h150 = hr[hr.width == 150].set_index("hour")
    main_res = {
        "setting": {"peak_per_hour": PEAK, "trough_per_hour": r(min(REL) * PEAK, 0), "mean_true": MEAN_TRUE, "sd_true": SD_TRUE,
                    "err_sd": ERR_SD, "days": 8, "measured_days": 7},
        "w50": b50.to_dict(), "w150": b150.to_dict(),
        "wait_mean_ratio_150_over_50": r(b150.wait_mean_s / b50.wait_mean_s, 3),
        "wait_mean_cut_pct": r((1 - b150.wait_mean_s / b50.wait_mean_s) * 100, 2),
        "true_gap_ratio_150_over_50": r(b150.true_gap_mean / b50.true_gap_mean, 3),
        "stronger_win_expected_diff_pt": r(b150.stronger_win_expected_pct - b50.stronger_win_expected_pct, 2),
        "quiet_hour_4_wait_w50": r(h50.loc[4, "wait_mean_s"], 2), "quiet_hour_4_wait_w150": r(h150.loc[4, "wait_mean_s"], 2),
        "peak_hour_20_wait_w50": r(h50.loc[20, "wait_mean_s"], 2), "peak_hour_20_wait_w150": r(h150.loc[20, "wait_mean_s"], 2),
        "quiet_hour_4_cut_s": r(h50.loc[4, "wait_mean_s"] - h150.loc[4, "wait_mean_s"], 2),
        "quiet_hour_4_cut_pct": r((1 - h150.loc[4, "wait_mean_s"] / h50.loc[4, "wait_mean_s"]) * 100, 2),
        "peak_hour_20_cut_s": r(h50.loc[20, "wait_mean_s"] - h150.loc[20, "wait_mean_s"], 2),
        "peak_hour_20_cut_pct": r((1 - h150.loc[20, "wait_mean_s"] / h50.loc[20, "wait_mean_s"]) * 100, 2),
        "grid_wait_ratio_range": [r(grid.wait_ratio_150_over_50.min(), 3), r(grid.wait_ratio_150_over_50.max(), 3)],
        "grid_gap_ratio_range": [r(grid.gap_ratio_150_over_50.min(), 3), r(grid.gap_ratio_150_over_50.max(), 3)],
        "grid_stronger_win_diff_range_pt": [r(grid.stronger_win_diff_pt.min(), 2), r(grid.stronger_win_diff_pt.max(), 2)],
        "grid_wait_cut_pct_range": [r((1 - grid.wait_ratio_150_over_50.max()) * 100, 2), r((1 - grid.wait_ratio_150_over_50.min()) * 100, 2)],
        "grid_by_err_sd": {str(int(e)): {"gap_ratio_range": [r(gg.gap_ratio_150_over_50.min(), 3), r(gg.gap_ratio_150_over_50.max(), 3)],
                                         "stronger_win_diff_range_pt": [r(gg.stronger_win_diff_pt.min(), 2), r(gg.stronger_win_diff_pt.max(), 2)],
                                         "stronger_win_w50_range_pct": [r(gg.stronger_win_expected_pct_w50.min(), 2), r(gg.stronger_win_expected_pct_w50.max(), 2)]}
                           for e, gg in grid.groupby("err_sd")},
        "grid_wait_mean_w50_range": [r(grid.wait_mean_s_w50.min(), 2), r(grid.wait_mean_s_w50.max(), 2)],
        "grid_wait_mean_w150_range": [r(grid.wait_mean_s_w150.min(), 2), r(grid.wait_mean_s_w150.max(), 2)],
    }
    for k in ("w50", "w150"):
        main_res[k] = {kk: (int(v) if kk in ("width", "arrivals", "unmatched_at_end", "matches") else r(v, 2)) for kk, v in main_res[k].items()}
    with open(RES / "a1497_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)

    # 図1：幅ごとの待ちと力の差
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.plot(tab.width, tab.wait_mean_s, "o-", color=BLUE, lw=2)
    for w_, v_ in zip(tab.width, tab.wait_mean_s):
        ax.text(w_ + 6, v_ + tab.wait_mean_s.max() * 0.02, f"{v_:.2f}秒", ha="left", fontsize=8.5)
    ax.set_ylim(0, tab.wait_mean_s.max() * 1.2); ax.set_xlabel("組む相手の力の幅（±点）"); ax.set_ylabel("平均の待ち（秒）")
    ax.set_title("平均の待ち", fontsize=11.5)
    ax = axs[1]
    ax.plot(tab.width, tab.true_gap_mean, "o-", color=ORANGE, lw=2, label="組んだ2人の本当の力の差（平均）")
    ax.plot(tab.width, tab.rating_gap_mean, "s--", color=GRAY, lw=1.5, label="力の点数の差（平均）")
    for w_, v_ in zip(tab.width, tab.true_gap_mean):
        ax.text(w_, v_ + 5, f"{v_:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, max(tab.true_gap_mean.max(), tab.rating_gap_mean.max()) * 1.2); ax.set_xlabel("組む相手の力の幅（±点）"); ax.set_ylabel("差（点）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_title("組んだ2人の力の差", fontsize=11.5)
    fig.suptitle("幅を広げると待ちは縮み、力の差は広がる（基本の置き方、7日分）", fontsize=12.5, y=1.03)
    save(fig, "a1497_width.png", "出典：" + SRC + "。見込みの誤差60点を置いたので、点数の差より本当の力の差が大きい")

    # 図2：時間帯ごとの平均の待ち
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(24)
    ax.bar(x - 0.2, h50.wait_mean_s, width=0.4, color=ORANGE, label="幅±50")
    ax.bar(x + 0.2, h150.wait_mean_s, width=0.4, color=BLUE, label="幅±150")
    ax.set_xticks(x); ax.set_xticklabels([str(h) for h in x], fontsize=8.5)
    ax.set_xlabel("来た時刻（時）"); ax.set_ylabel("平均の待ち（秒）"); ax.set_ylim(0, h50.wait_mean_s.max() * 1.15)
    ax.legend(frameon=False)
    ax.set_title("明け方は縮む秒数が大きく、混む夜は縮む割合が大きい", fontsize=11.5)
    save(fig, "a1497_hour.png", "出典：" + SRC + "。2〜8日目に来た人の時間帯ごとの平均")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    cols = {30.0: GREEN, 60.0: BLUE, 120.0: ORANGE}
    for err, c in cols.items():
        gg = grid[grid.err_sd == err]
        ax.scatter((1 - gg.wait_ratio_150_over_50) * 100, gg.stronger_win_diff_pt, color=c, s=40, label=f"見込みの誤差{err:.0f}点")
    ax.set_xlim(0, 100); ax.set_ylim(0, grid.stronger_win_diff_pt.max() * 1.25)
    ax.set_xlabel("±50→±150で平均の待ちが縮んだ割合（%）"); ax.set_ylabel("力の上の人が勝つ見込みの増え（ポイント）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("27通り：待ちはどれも約6割縮み、勝つ見込みの増えは誤差で決まる", fontsize=11.5)
    save(fig, "a1497_grid.png", "出典：" + SRC + "。来る人の数0.5〜2倍・誤差30〜120点・力の散らばり150〜250点の27通り、各3日")


if __name__ == "__main__":
    main()
