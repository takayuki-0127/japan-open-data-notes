"""1498 1日の平均の待ちを組んだ試合の数で出すと、試合の多い混む時間帯に重みが寄り、
人の少ない時間帯に来た人の待ちはどれだけ見えなくなるのか？（架空のデータ）

作成者が置いた、名前を付けない架空の1対1の対戦ゲームの、オンラインで相手を探す場。
・時間帯ごとに来る人の数を置く（いちばん混む19〜21時で1時間1,200人、いちばん少ない4〜5時で96人）
・本当の力は平均1500・標準偏差200、力の点数は本当の力に見込みの誤差（標準偏差60）を足したもの
・待っている人の列を1秒ずつ動かす。来た人は次の1秒の区切りで、力の点数がいちばん近い人を探し、
  差が±100点の中なら組む。いなければ列に入って待つ（幅は広げない。途中でやめる人は置かない）。
  ただし10分待っても相手がいなければ、幅の外でも力の点数がいちばん近い待っている人と組む
・8日動かし、1日目を慣らしとして除く
数え方：
 ① 試合で数える：組んだ試合ごとに待ちを1つ出し（2人の待ちの平均、または2人のうち長いほう）、全試合で平均する
 ② 時間帯で数える：来た時刻の1時間ごとに来た人の待ちを平均し、24の時間帯を同じ重みで平均する
 ③ 人の少ない時間帯（2〜7時の6時間）に来た人だけの平均
確かめ：時間帯の山の強さ（来る人の数の比を0.5乗・1乗・1.5乗）×力の幅（±50・100・200）×来る人の数（0.5・1・2倍）の27通り（各4日、1日目を除く）。
seed 1498
"""
import json
from bisect import bisect_left
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1498
SRC = "架空の1対1の対戦ゲームの相手探し（作成者が置いた来る人の数・力・誤差からの乱数、seed 1498）"
PEAK = 1200
REL = np.array([0.55, 0.35, 0.2, 0.12, 0.08, 0.08, 0.12, 0.2, 0.3, 0.35, 0.4, 0.45,
                0.55, 0.5, 0.45, 0.5, 0.6, 0.75, 0.9, 1.0, 1.0, 1.0, 0.95, 0.8])
QUIET = [2, 3, 4, 5, 6, 7]
BUSY = [18, 19, 20, 21, 22, 23]
MEAN_TRUE, SD_TRUE, ERR_SD = 1500.0, 200.0, 60.0
GUARD = 600.0   # 10分待っても幅の中に相手がいなければ、幅の外でもいちばん近い人と組む
WIDTH = 100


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
    return dict(t=t, true=true, rating=rating, wait=mt - t, opp=opp, n=n, mt=mt, fb=fb)


def measures(s, days):
    t, wait, opp = s["t"], s["wait"], s["opp"]
    day0 = t >= 86400
    ok = day0 & ~np.isnan(wait)
    hour = (t // 3600 % 24).astype(int)
    later = (opp >= 0) & (np.arange(s["n"]) > opp) & day0
    i = np.where(later)[0]; j = opp[i]
    m_mean = (wait[i] + wait[j]) / 2
    m_long = np.maximum(wait[i], wait[j])
    m_hour = (s["mt"][i] // 3600 % 24).astype(int)          # 組んだ時刻の時間帯
    hours = []
    for h in range(24):
        mh = ok & (hour == h)
        hours.append({"hour": h, "arrivals_per_day": r(mh.sum() / (days - 1), 1),
                      "matches_per_day": r((m_hour == h).sum() / (days - 1), 1),
                      "match_share_pct": r((m_hour == h).mean() * 100, 2),
                      "wait_mean_s": r(wait[mh].mean(), 2),
                      "wait_p90_s": r(np.percentile(wait[mh], 90), 2)})
    hours = pd.DataFrame(hours)
    q = ok & np.isin(hour, QUIET); b = ok & np.isin(hour, BUSY)
    res = {
        "by_match_mean_of_two_s": r(m_mean.mean(), 2),
        "by_match_longer_of_two_s": r(m_long.mean(), 2),
        "by_person_s": r(wait[ok].mean(), 2),
        "by_hour_equal_s": r(hours.wait_mean_s.mean(), 2),
        "quiet_arrivals_mean_s": r(wait[q].mean(), 2),
        "busy_arrivals_mean_s": r(wait[b].mean(), 2),
        "quiet_match_share_pct": r(np.isin(m_hour, QUIET).mean() * 100, 2),
        "busy_match_share_pct": r(np.isin(m_hour, BUSY).mean() * 100, 2),
        "quiet_person_share_pct": r(q.sum() / ok.sum() * 100, 2),
        "quiet_share_of_total_wait_pct": r(wait[q].sum() / wait[ok].sum() * 100, 2),
        "unmatched_at_end": int((day0 & np.isnan(wait)).sum()),
        "fallback_match_pct": r(s["fb"][i].mean() * 100, 3),
        "quiet_fallback_match_pct": r(s["fb"][i][np.isin(m_hour, QUIET)].mean() * 100, 3),
    }
    res["quiet_over_by_match"] = r(res["quiet_arrivals_mean_s"] / res["by_match_mean_of_two_s"], 3)
    res["by_hour_equal_over_by_match"] = r(res["by_hour_equal_s"] / res["by_match_mean_of_two_s"], 3)
    # 人の少ない時間帯の待ちが2倍になったとき、①がどれだけ動くか（式：①の増え＝少ない時間帯の待ちの合計÷全員の数）
    res["by_match_if_quiet_doubled_s"] = r((wait[ok].sum() + wait[q].sum()) / ok.sum(), 2)
    res["by_hour_if_quiet_doubled_s"] = r((hours.wait_mean_s.sum() + hours.wait_mean_s[QUIET].sum()) / 24, 2)
    return res, hours, m_hour


def main():
    rng = np.random.default_rng(SEED)
    s = simulate(rng, 8, WIDTH, REL)
    base, hours, m_hour = measures(s, 8)
    hours.to_csv(RES / "by_hour.csv", index=False)

    # data：2日目に来た人
    m = (s["t"] >= 86400) & (s["t"] < 2 * 86400)
    idx = np.where(m)[0]
    pd.DataFrame({"arrive_s": np.round(s["t"][idx] - 86400, 3), "hour": (s["t"][idx] // 3600 % 24).astype(int),
                  "true_strength": np.round(s["true"][idx], 1), "rating": np.round(s["rating"][idx], 1),
                  "wait_s": np.round(s["wait"][idx], 3)}).to_csv(DATA / "day2_arrivals.csv", index=False)

    # 時間帯をまとめた表
    def band(h):
        return "少ない（2〜7時）" if h in QUIET else ("混む（18〜23時）" if h in BUSY else "その間（0〜1時・8〜17時）")
    hours["band"] = hours.hour.map(band)
    bt = hours.groupby("band", sort=False).agg(hours_n=("hour", "size"), match_share_pct=("match_share_pct", "sum")).reset_index()
    t = s["t"]; ok = (t >= 86400) & ~np.isnan(s["wait"]); hr = (t // 3600 % 24).astype(int)
    bt["wait_mean_s"] = [r(s["wait"][ok & np.isin(hr, hours.hour[hours.band == b_].tolist())].mean(), 2) for b_ in bt.band]
    bt["hour_share_pct"] = [r(n_ / 24 * 100, 2) for n_ in bt.hours_n]
    bt["match_share_pct"] = [r(np.isin(m_hour, hours.hour[hours.band == b_].tolist()).mean() * 100, 2) for b_ in bt.band]
    bt.to_csv(RES / "by_band.csv", index=False)

    # 確かめ：27通り
    g = []
    for a in [0.5, 1.0, 1.5]:
        rel = REL ** a
        for w in [50, 100, 200]:
            for vol in [0.5, 1.0, 2.0]:
                res, hh, _ = measures(simulate(rng, 4, w, rel, vol), 4)
                g.append({"peak_power": a, "width": w, "volume": vol, "trough_over_peak": r(rel.min() / rel.max(), 3),
                          **{k: res[k] for k in ("by_match_mean_of_two_s", "by_match_longer_of_two_s", "by_hour_equal_s",
                                                 "quiet_arrivals_mean_s", "quiet_match_share_pct", "quiet_over_by_match",
                                                 "by_hour_equal_over_by_match", "quiet_share_of_total_wait_pct")}})
    grid = pd.DataFrame(g)
    grid.to_csv(RES / "grid.csv", index=False)

    main_res = {"setting": {"peak_per_hour": PEAK, "trough_per_hour": r(REL.min() * PEAK, 0), "width": WIDTH, "sd_true": SD_TRUE,
                            "err_sd": ERR_SD, "days": 8, "measured_days": 7, "quiet_hours": "2-7", "busy_hours": "18-23"},
                "base": base,
                "max_hour_wait_s": r(hours.wait_mean_s.max(), 2), "max_hour": int(hours.wait_mean_s.idxmax()),
                "min_hour_wait_s": r(hours.wait_mean_s.min(), 2), "min_hour": int(hours.wait_mean_s.idxmin()),
                "grid_order_quiet_gt_hour_gt_match_all": bool(((grid.quiet_arrivals_mean_s > grid.by_hour_equal_s) & (grid.by_hour_equal_s > grid.by_match_mean_of_two_s)).all()),
                "grid_by_peak_power": {str(a_): {"quiet_match_share_range_pct": [r(gg.quiet_match_share_pct.min(), 2), r(gg.quiet_match_share_pct.max(), 2)],
                                                 "quiet_over_by_match_range": [r(gg.quiet_over_by_match.min(), 3), r(gg.quiet_over_by_match.max(), 3)],
                                                 "by_hour_equal_over_by_match_range": [r(gg.by_hour_equal_over_by_match.min(), 3), r(gg.by_hour_equal_over_by_match.max(), 3)],
                                                 "trough_over_peak": r(gg.trough_over_peak.iloc[0], 3)}
                                       for a_, gg in grid.groupby("peak_power")},
                "grid_quiet_over_by_match_range": [r(grid.quiet_over_by_match.min(), 3), r(grid.quiet_over_by_match.max(), 3)],
                "grid_by_hour_equal_over_by_match_range": [r(grid.by_hour_equal_over_by_match.min(), 3), r(grid.by_hour_equal_over_by_match.max(), 3)],
                "grid_quiet_match_share_range_pct": [r(grid.quiet_match_share_pct.min(), 2), r(grid.quiet_match_share_pct.max(), 2)],
                "grid_quiet_share_of_total_wait_range_pct": [r(grid.quiet_share_of_total_wait_pct.min(), 2), r(grid.quiet_share_of_total_wait_pct.max(), 2)]}
    with open(RES / "a1498_main.json", "w", encoding="utf-8") as f:
        json.dump(main_res, f, ensure_ascii=False, indent=1)

    # 図1：時間帯ごとの試合の割合と待ち
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(24)
    cols = [ORANGE if h in QUIET else (BLUE if h in BUSY else LIGHT) for h in x]
    ax.bar(x, hours.wait_mean_s, color=cols)
    ax.axhline(base["by_match_mean_of_two_s"], color=INK, lw=1.5, ls="--")
    ax.text(23.6, base["by_match_mean_of_two_s"] + 4, f"①試合で数えた平均 {base['by_match_mean_of_two_s']:.2f}秒", ha="right", fontsize=9)
    ax.axhline(base["by_hour_equal_s"], color=GREEN, lw=1.5, ls=":")
    ax.text(23.6, base["by_hour_equal_s"] + 4, f"②時間帯を同じ重みで平均 {base['by_hour_equal_s']:.2f}秒", ha="right", fontsize=9, color=GREEN)
    ax.set_xticks(x); ax.set_xticklabels([str(h) for h in x], fontsize=8.5)
    ax.set_ylim(0, hours.wait_mean_s.max() * 1.15)
    ax.set_xlabel("来た時刻（時）　橙＝人の少ない2〜7時、青＝混む18〜23時"); ax.set_ylabel("来た人の平均の待ち（秒）")
    ax.set_title("試合で数えた1日の平均は、混む時間帯の短い待ちに引っぱられる", fontsize=11.5)
    save(fig, "a1498_hour.png", "出典：" + SRC + "。幅±100点、2〜8日目に来た人")

    # 図2：時間帯のまとまりごとの、時間の割合・試合の割合・待ち
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    labs = bt.band.tolist(); xx = np.arange(len(labs))
    ax = axs[0]
    ax.bar(xx - 0.2, bt.hour_share_pct, width=0.4, color=GRAY, label="1日の時間に占める割合")
    ax.bar(xx + 0.2, bt.match_share_pct, width=0.4, color=BLUE, label="試合の数に占める割合")
    for xi, a_, b_ in zip(xx, bt.hour_share_pct, bt.match_share_pct):
        ax.text(xi - 0.2, a_ + 1, f"{a_:.2f}%", ha="center", fontsize=8); ax.text(xi + 0.2, b_ + 1, f"{b_:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels([l.replace("（", "\n（") for l in labs], fontsize=8.5)
    ax.set_ylim(0, 75); ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8.5); ax.set_title("重み", fontsize=11.5)
    ax = axs[1]
    ax.bar(xx, bt.wait_mean_s, color=[ORANGE if "少ない" in l else (BLUE if "混む" in l else LIGHT) for l in labs])
    for xi, v_ in zip(xx, bt.wait_mean_s):
        ax.text(xi, v_ + 3, f"{v_:.2f}秒", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels([l.replace("（", "\n（") for l in labs], fontsize=8.5)
    ax.set_ylim(0, bt.wait_mean_s.max() * 1.2); ax.set_ylabel("来た人の平均の待ち（秒）"); ax.set_title("待ち", fontsize=11.5)
    fig.suptitle("人の少ない6時間は、1日の4分の1でも試合では数%しかない", fontsize=12.5, y=1.03)
    save(fig, "a1498_band.png", "出典：" + SRC + "。幅±100点、2〜8日目")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    mk = {50: "o", 100: "s", 200: "^"}
    cc = {0.5: GREEN, 1.0: BLUE, 1.5: ORANGE}
    for _, rw in grid.iterrows():
        ax.scatter(rw.quiet_match_share_pct, rw.quiet_over_by_match, marker=mk[rw.width], color=cc[rw.peak_power], s=42)
    for a, c in cc.items():
        ax.scatter([], [], color=c, label=f"山の強さ {a}乗")
    for w, m_ in mk.items():
        ax.scatter([], [], marker=m_, color=GRAY, label=f"幅±{w}")
    ax.set_xlim(0, grid.quiet_match_share_pct.max() * 1.2); ax.set_ylim(0, grid.quiet_over_by_match.max() * 1.15)
    ax.set_xlabel("人の少ない2〜7時の試合が、試合全体に占める割合（%）"); ax.set_ylabel("2〜7時に来た人の待ち÷①試合で数えた平均（倍）")
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    ax.set_title("27通り：少ない時間帯の試合の割合が小さいほど、待ちの開きが大きい", fontsize=11)
    save(fig, "a1498_grid.png", "出典：" + SRC + "。山の強さ（来る人の数の比を0.5〜1.5乗）×幅×来る人の数0.5〜2倍の27通り、各3日")


if __name__ == "__main__":
    main()
