"""1499 力の点数がいちばん上の1%の人は、真ん中の人と比べて何倍待ち、同じ幅で組むと相手との力の差はどれだけ大きくなるのか？（架空のデータ）

作成者が置いた、名前を付けない架空の1対1の対戦ゲームの、オンラインで相手を探す場。
・時間帯ごとに来る人の数を置く（いちばん混む19〜21時で1時間1,200人、いちばん少ない4〜5時で96人）
・本当の力は平均1500・標準偏差200、力の点数は本当の力に見込みの誤差（標準偏差60）を足したもの
・待っている人の列を1秒ずつ動かす。来た人は次の1秒の区切りで、力の点数がいちばん近い人を探し、
  差が±100点の中なら組む。いなければ列に入って待つ（幅は広げない。途中でやめる人は置かない）。
  ただし10分待っても相手がいなければ、幅の外でも力の点数がいちばん近い待っている人と組む
・8日動かし、1日目を慣らしとして除き、2〜8日目に来た人を、力の点数の順で分ける
  （いちばん上の1%、上の1〜5%、真ん中（45〜55%）、いちばん下の1%）
・組んだ2人のうち本当の力の上の人が勝つ見込みは 1÷(1＋10^(−本当の力の差÷400))
確かめ：力の幅（±50・100・200）×来る人の数（0.5・1・2倍）×本当の力の散らばり（150・200・250）の27通り（各4日、1日目を除く）と、
10分の決まりの長さ（5・10・20分）の3通り。
seed 1499
"""
import json
from bisect import bisect_left
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1499
SRC = "架空の1対1の対戦ゲームの相手探し（作成者が置いた来る人の数・力・誤差からの乱数、seed 1499）"
PEAK = 1200
REL = np.array([0.55, 0.35, 0.2, 0.12, 0.08, 0.08, 0.12, 0.2, 0.3, 0.35, 0.4, 0.45,
                0.55, 0.5, 0.45, 0.5, 0.6, 0.75, 0.9, 1.0, 1.0, 1.0, 0.95, 0.8])
QUIET = [2, 3, 4, 5, 6, 7]
BUSY = [18, 19, 20, 21, 22, 23]
MEAN_TRUE, SD_TRUE, ERR_SD = 1500.0, 200.0, 60.0
GUARD = 600.0   # 10分待っても幅の中に相手がいなければ、幅の外でもいちばん近い人と組む
WIDTH = 100
GROUPS = [("いちばん上の1%", 99, 100), ("上の1〜5%", 95, 99), ("真ん中（45〜55%）", 45, 55), ("いちばん下の1%", 0, 1)]


def r(x, d=2):
    return round(float(x), d) + 0.0


def simulate(rng, days, width, rel=None, volume=1.0, sd_true=SD_TRUE, err_sd=ERR_SD, guard=GUARD):
    rel = REL if rel is None else rel
    lam = np.tile(np.asarray(rel) * PEAK * volume, days)
    cnt = rng.poisson(lam)
    t = np.concatenate([h * 3600 + np.sort(rng.random(c)) * 3600 for h, c in enumerate(cnt)])
    n = len(t)
    true = rng.normal(MEAN_TRUE, sd_true, n)
    rating = true + rng.normal(0, err_sd, n)
    tick = np.floor(t) + 1.0
    deadline = np.floor(t + guard) + 1.0                 # 10分を過ぎた最初の1秒の区切り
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
    return dict(t=t, true=true, rating=rating, wait=mt - t, opp=opp, n=n, mt=mt, fb=fb)


def groups(s):
    t, wait, opp, true, rating = s["t"], s["wait"], s["opp"], s["true"], s["rating"]
    ok = (t >= 86400) & ~np.isnan(wait) & (opp >= 0)
    hour = (t // 3600 % 24).astype(int)
    pct = np.full(s["n"], np.nan)
    rk = rating[ok].argsort().argsort()
    pct[ok] = (rk + 0.5) / ok.sum() * 100
    gap = np.where(opp >= 0, true[np.maximum(opp, 0)] - true, np.nan)   # 相手−自分（本当の力）
    out = []
    for name, lo, hi in GROUPS:
        m = ok & (pct >= lo) & (pct < hi)
        g = gap[m]; d = np.abs(g)
        p_up = 1 / (1 + 10 ** (-d / 400))
        out.append({"group": name, "people": int(m.sum()),
                    "rating_min": r(rating[m].min(), 1), "rating_max": r(rating[m].max(), 1),
                    "wait_mean_s": r(wait[m].mean(), 2), "wait_median_s": r(np.median(wait[m]), 2),
                    "wait_p90_s": r(np.percentile(wait[m], 90), 2),
                    "queued_share_pct": r((wait[m] >= 1).mean() * 100, 2),
                    "fallback_pct": r(s["fb"][m].mean() * 100, 2),
                    "true_gap_mean": r(d.mean(), 2), "true_gap_median": r(np.median(d), 2),
                    "true_gap_mean_within_width": r(d[~s["fb"][m]].mean(), 2),
                    "true_gap_mean_by_10min_rule": r(d[s["fb"][m]].mean(), 2) if s["fb"][m].any() else None,
                    "true_gap_over150_pct": r((d > 150).mean() * 100, 2),
                    "opponent_lower_pct": r((g < 0).mean() * 100, 2),
                    "stronger_win_expected_pct": r(p_up.mean() * 100, 2),
                    "wait_mean_quiet_s": r(wait[m & np.isin(hour, QUIET)].mean(), 2),
                    "wait_mean_busy_s": r(wait[m & np.isin(hour, BUSY)].mean(), 2),
                    "people_quiet": int((m & np.isin(hour, QUIET)).sum())})
    return pd.DataFrame(out), pct, gap, ok


def main():
    rng = np.random.default_rng(SEED)
    s = simulate(rng, 8, WIDTH)
    tab, pct, gap, ok = groups(s)
    mid = tab.iloc[2]
    tab["wait_mean_ratio_to_middle"] = [r(v / mid.wait_mean_s, 3) for v in tab.wait_mean_s]
    tab["true_gap_ratio_to_middle"] = [r(v / mid.true_gap_mean, 3) for v in tab.true_gap_mean]
    tab.to_csv(RES / "by_group.csv", index=False)

    # 点数の順位ごと（2%きざみ）
    bins = np.arange(0, 102, 2)
    b_rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (pct >= lo) & (pct < hi)
        b_rows.append({"pct_lo": int(lo), "pct_hi": int(hi), "wait_mean_s": r(s["wait"][m].mean(), 2),
                       "true_gap_mean": r(np.abs(gap[m]).mean(), 2)})
    bp = pd.DataFrame(b_rows)
    bp.to_csv(RES / "by_percentile.csv", index=False)

    # data：2日目に来た人
    m = (s["t"] >= 86400) & (s["t"] < 2 * 86400)
    idx = np.where(m)[0]
    pd.DataFrame({"arrive_s": np.round(s["t"][idx] - 86400, 3), "true_strength": np.round(s["true"][idx], 1),
                  "rating": np.round(s["rating"][idx], 1), "rating_percentile_7days": np.round(pct[idx], 3),
                  "wait_s": np.round(s["wait"][idx], 3), "opponent_minus_self_true": np.round(gap[idx], 1),
                  "matched_by_10min_rule": s["fb"][idx].astype(int)}).to_csv(DATA / "day2_arrivals.csv", index=False)

    # 確かめ：27通り
    g = []
    for w in [50, 100, 200]:
        for vol in [0.5, 1.0, 2.0]:
            for sd in [150.0, 200.0, 250.0]:
                tb, *_ = groups(simulate(rng, 4, w, volume=vol, sd_true=sd))
                top, md = tb.iloc[0], tb.iloc[2]
                g.append({"width": w, "volume": vol, "sd_true": sd,
                          "top1_wait_mean_s": top.wait_mean_s, "middle_wait_mean_s": md.wait_mean_s,
                          "wait_ratio_top1_to_middle": r(top.wait_mean_s / md.wait_mean_s, 3),
                          "top1_true_gap_mean": top.true_gap_mean, "middle_true_gap_mean": md.true_gap_mean,
                          "gap_ratio_top1_to_middle": r(top.true_gap_mean / md.true_gap_mean, 3),
                          "top1_fallback_pct": top.fallback_pct, "top1_opponent_lower_pct": top.opponent_lower_pct})
    grid = pd.DataFrame(g)
    grid.to_csv(RES / "grid.csv", index=False)

    # 確かめ：10分の決まりの長さ（5・10・20分、基本の置き方、各4日）
    gd = []
    for gs in [300.0, 600.0, 1200.0]:
        tb, *_ = groups(simulate(rng, 4, WIDTH, guard=gs))
        top, md = tb.iloc[0], tb.iloc[2]
        gd.append({"guard_min": int(gs // 60), "top1_wait_mean_s": top.wait_mean_s, "middle_wait_mean_s": md.wait_mean_s,
                   "wait_ratio_top1_to_middle": r(top.wait_mean_s / md.wait_mean_s, 3),
                   "top1_true_gap_mean": top.true_gap_mean, "middle_true_gap_mean": md.true_gap_mean,
                   "gap_ratio_top1_to_middle": r(top.true_gap_mean / md.true_gap_mean, 3), "top1_fallback_pct": top.fallback_pct})
    guard_tab = pd.DataFrame(gd)
    guard_tab.to_csv(RES / "guard.csv", index=False)

    top = tab.iloc[0]
    main_res = {"setting": {"peak_per_hour": PEAK, "trough_per_hour": r(REL.min() * PEAK, 0), "width": WIDTH, "sd_true": SD_TRUE,
                            "err_sd": ERR_SD, "guard_s": GUARD, "days": 8, "measured_days": 7},
                "groups": tab.to_dict(orient="records"),
                "top1_wait_ratio_to_middle": tab.wait_mean_ratio_to_middle.iloc[0],
                "top1_gap_ratio_to_middle": tab.true_gap_ratio_to_middle.iloc[0],
                "bottom1_wait_ratio_to_middle": tab.wait_mean_ratio_to_middle.iloc[3],
                "top1_quiet_over_busy_wait": r(top.wait_mean_quiet_s / top.wait_mean_busy_s, 3),
                "grid_wait_ratio_range": [r(grid.wait_ratio_top1_to_middle.min(), 3), r(grid.wait_ratio_top1_to_middle.max(), 3)],
                "grid_gap_ratio_range": [r(grid.gap_ratio_top1_to_middle.min(), 3), r(grid.gap_ratio_top1_to_middle.max(), 3)],
                "grid_top1_fallback_range_pct": [r(grid.top1_fallback_pct.min(), 2), r(grid.top1_fallback_pct.max(), 2)],
                "guard_wait_ratio_range": [r(guard_tab.wait_ratio_top1_to_middle.min(), 3), r(guard_tab.wait_ratio_top1_to_middle.max(), 3)],
                "guard_gap_ratio_range": [r(guard_tab.gap_ratio_top1_to_middle.min(), 3), r(guard_tab.gap_ratio_top1_to_middle.max(), 3)],
                "grid_top1_opponent_lower_range_pct": [r(grid.top1_opponent_lower_pct.min(), 2), r(grid.top1_opponent_lower_pct.max(), 2)]}
    with open(RES / "a1499_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 図1：点数の順位ごとの待ちと力の差
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    xm = (bp.pct_lo + bp.pct_hi) / 2
    ax = axs[0]
    ax.bar(xm, bp.wait_mean_s, width=1.8, color=[ORANGE if v >= 98 or v <= 2 else BLUE for v in xm])
    ax.set_ylim(0, bp.wait_mean_s.max() * 1.15); ax.set_xlabel("力の点数の順位（下から、%）"); ax.set_ylabel("平均の待ち（秒）")
    ax.set_title("平均の待ち", fontsize=11.5)
    ax = axs[1]
    ax.bar(xm, bp.true_gap_mean, width=1.8, color=[ORANGE if v >= 98 or v <= 2 else BLUE for v in xm])
    ax.set_ylim(0, bp.true_gap_mean.max() * 1.15); ax.set_xlabel("力の点数の順位（下から、%）"); ax.set_ylabel("相手との本当の力の差の平均（点）")
    ax.set_title("組んだ相手との力の差", fontsize=11.5)
    fig.suptitle("点数の両端の人ほど、長く待ち、力の離れた相手と組む（幅±100点、2%きざみ）", fontsize=12.5, y=1.03)
    save(fig, "a1499_percentile.png", "出典：" + SRC + "。2〜8日目に来た人。橙は上下の2%")

    # 図2：上の1%と真ん中の、相手との差（相手−自分）の分布
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins2 = np.arange(-400, 410, 20)
    for (name, lo, hi), c in zip([GROUPS[0], GROUPS[2]], [ORANGE, BLUE]):
        m = ok & (pct >= lo) & (pct < hi)
        h, _ = np.histogram(np.clip(gap[m], -399, 399), bins=bins2)
        ax.plot((bins2[:-1] + bins2[1:]) / 2, h / m.sum() * 100, "-", color=c, lw=2, label=name)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_ylim(0, None); ax.set_xlabel("相手の本当の力 − 自分の本当の力（点、20点きざみ）"); ax.set_ylabel("その組の人に占める割合（%）")
    ax.legend(frameon=False)
    ax.set_title(f"上の1%の相手は{tab.opponent_lower_pct.iloc[0]:.2f}%が自分より下（真ん中は{tab.opponent_lower_pct.iloc[2]:.2f}%）。左端は10分の決まりで組んだ遠い相手", fontsize=10.5)
    save(fig, "a1499_gapdist.png", "出典：" + SRC + "。幅±100点、2〜8日目。±400点の外は端に入れた")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    mk = {50: "o", 100: "s", 200: "^"}; cc = {0.5: GREEN, 1.0: BLUE, 2.0: ORANGE}
    for _, rw in grid.iterrows():
        ax.scatter(rw.wait_ratio_top1_to_middle, rw.gap_ratio_top1_to_middle, marker=mk[rw.width], color=cc[rw.volume], s=42)
    for v, c in cc.items():
        ax.scatter([], [], color=c, label=f"来る人の数 {v}倍")
    for w, m_ in mk.items():
        ax.scatter([], [], marker=m_, color=GRAY, label=f"幅±{w}")
    ax.set_xlim(0, grid.wait_ratio_top1_to_middle.max() * 1.15); ax.set_ylim(0, grid.gap_ratio_top1_to_middle.max() * 1.15)
    ax.set_xlabel("上の1%の平均の待ち ÷ 真ん中の平均の待ち（倍）"); ax.set_ylabel("上の1%の相手との力の差 ÷ 真ん中の差（倍）")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower right")
    ax.set_title("27通り：上の1%は、どの置き方でも長く待ち、差も大きい", fontsize=11)
    save(fig, "a1499_grid.png", "出典：" + SRC + "。幅×来る人の数0.5〜2倍×力の散らばり150〜250点の27通り、各3日")


if __name__ == "__main__":
    main()
