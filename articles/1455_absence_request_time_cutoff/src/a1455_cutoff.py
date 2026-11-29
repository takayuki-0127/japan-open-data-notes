"""1455 再配達の依頼が来る時刻の分布で、その日のうちに届く割合は、依頼を受け付ける締め切りの時刻をずらすとどれだけ動くのか？（架空のデータ）

作成者が置いた架空の配送の拠点の、不在で持ち帰った荷物と、その日の再配達の依頼。
置いたもの（基本）：
  - 1日の不在の荷物：平均300個（まれに起きることの回数の散らばり方の乱数）、200日
  - 1回目の訪問の時刻：9時〜17時に平らに散らばる
  - 知らせに気づく時刻：昼に家に戻る組（25%）は訪問の0.5〜4時間後に平らに、夕方に帰る組（75%）は18時30分を山とする
    左右対称の山の形の乱数（散らばり1時間）。訪問より前にはならない（訪問の15分後より前なら15分後にする）
  - 気づいてから依頼するまで：平均30分の、短いほど多い形の乱数
  - その日のうちの再配達を望む荷物：65%（残りは次の日以降を頼む）
  - 夜の再配達の便で回れる数：1日110個（依頼の来た順に受け、超えた分は次の日へ）
  - 依頼が24時を過ぎたら、その日のうちには届かない。受け付けた荷物は、回れる数の中なら届くと置く
締め切りの時刻を15時〜21時の30分おきに変え、その日のうちを望んだ荷物のうち、その日のうちに届いた割合を数える。
比べ：依頼が9時〜24時に平らに来ると見た見込み（締め切りまでの長さに比例）。
確かめ：夕方の山の時刻（18時・18時30分・19時）× 山の散らばり（0.5・1・1.5時間）× 回れる数（上限なし・110個・80個）の27通り、各200日。seed 1455
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1455
SRC = "出典：架空の配送の拠点（作成者が置いた訪問の時刻・帰る時刻・依頼までの時間・回れる数からの乱数、seed 1455）"
DAYS, MEAN_ABS = 200, 300
CUTS = np.round(np.arange(15.0, 21.01, 0.5), 2)


def r(x, d=4):
    return round(float(x), d) + 0.0


def hm(c):
    h = int(c); m = int(round((c - h) * 60))
    return f"{h}時" if m == 0 else f"{h}時{m}分"


def make_days(rng, peak=18.5, sd=1.0, day_share=0.25, want=0.65):
    days = []
    for d in range(DAYS):
        n = rng.poisson(MEAN_ABS)
        v = rng.uniform(9, 17, n)
        day = rng.random(n) < day_share
        h = np.where(day, v + rng.uniform(0.5, 4, n), rng.normal(peak, sd, n))
        h = np.maximum(h, v + 0.25)
        req = h + rng.exponential(0.5, n)
        wt = rng.random(n) < want
        days.append(dict(day=d, visit=v, group_day=day, found=h, req=req, want=wt))
    return days


def same_day(days, cut, cap):
    share, acc, over = [], [], []
    for dd in days:
        rq = np.sort(dd["req"][dd["want"]])
        nw = len(rq)
        a = int(np.sum((rq <= cut) & (rq < 24)))
        dl = a if cap is None else min(a, cap)
        share.append(dl / nw); acc.append(a / nw); over.append((a - dl) / nw)
    return np.array(share), np.array(acc), np.array(over)


def uniform_line(cut):
    return (cut - 9) / 15


def main():
    rng = np.random.default_rng(SEED)
    base = make_days(rng)
    # データ：1日目の記録
    d0 = base[0]
    pd.DataFrame({"visit_hour": np.round(d0["visit"], 3), "home_in_daytime": d0["group_day"].astype(int),
                  "found_hour": np.round(d0["found"], 3), "request_hour": np.round(d0["req"], 3),
                  "want_same_day": d0["want"].astype(int)}).to_csv(DATA / "absent_parcels_day1.csv", index=False)
    allreq = np.concatenate([dd["req"][dd["want"]] for dd in base])
    n_want = np.array([dd["want"].sum() for dd in base])
    rows = []
    for c in CUTS:
        s, a, o = same_day(base, c, 110)
        s_inf, _, _ = same_day(base, c, None)
        rows.append(dict(cutoff_hour=r(c, 2), cutoff=hm(c), same_day_pct=r(100 * s.mean(), 2),
                         same_day_p05_pct=r(100 * np.percentile(s, 5), 2), same_day_p95_pct=r(100 * np.percentile(s, 95), 2),
                         accepted_pct=r(100 * a.mean(), 2), accepted_not_delivered_pct=r(100 * o.mean(), 2),
                         same_day_no_cap_pct=r(100 * s_inf.mean(), 2), uniform_guess_pct=r(100 * uniform_line(c), 2),
                         days_cap_full_pct=r(100 * np.mean(o > 0), 1)))
    tab = pd.DataFrame(rows)
    tab["gain_next_30min_pt"] = (tab["same_day_pct"].shift(-1) - tab["same_day_pct"]).round(2)
    tab.to_csv(RES / "by_cutoff.csv", index=False)
    # 依頼の時刻の分布
    bins = np.arange(9, 25.01, 0.5)
    hist, _ = np.histogram(np.minimum(allreq, 24.999), bins=bins)
    hdf = pd.DataFrame({"from_hour": bins[:-1], "to_hour": bins[1:], "requests": hist,
                        "share_pct": np.round(100 * hist / len(allreq), 2)})
    hdf.to_csv(RES / "request_time_hist.csv", index=False)
    t = tab.set_index("cutoff_hour")
    g = lambda a, b, col="same_day_pct": r(t.loc[b, col] - t.loc[a, col], 2)
    main_ = dict(
        days=DAYS, want_same_day_per_day_mean=r(n_want.mean(), 2),
        request_mean_hour=r(allreq.mean(), 3), request_median_hour=r(np.median(allreq), 3),
        request_after_24_pct=r(100 * np.mean(allreq >= 24), 2),
        request_by_cut_pct={hm(c): r(100 * np.mean(allreq <= c), 2) for c in [16, 17, 18, 19, 20, 21]},
        busiest_30min=dict(from_hour=float(hdf.loc[hdf.requests.idxmax(), "from_hour"]),
                           share_pct=float(hdf.share_pct.max())),
        gain_16_to_17_pt=g(16, 17), gain_17_to_18_pt=g(17, 18), gain_18_to_19_pt=g(18, 19), gain_19_to_20_pt=g(19, 20),
        gain_20_to_21_pt=g(20, 21),
        gain_18_to_19_no_cap_pt=g(18, 19, "same_day_no_cap_pct"), gain_19_to_20_no_cap_pt=g(19, 20, "same_day_no_cap_pct"),
        gain_20_to_21_no_cap_pt=g(20, 21, "same_day_no_cap_pct"),
        uniform_gain_per_hour_pt=r(100 / 15, 2),
        max_gain_30min=dict(cutoff_from=hm(float(t["gain_next_30min_pt"].idxmax())), pt=r(t["gain_next_30min_pt"].max(), 2)),
        note="same_day_pct はその日のうちを望んだ荷物のうちその日のうちに届いた割合（200日の平均）。回れる数110個",
    )
    # 確かめ：27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for pk in [18.0, 18.5, 19.0]:
        for sd in [0.5, 1.0, 1.5]:
            dd = make_days(rg, peak=pk, sd=sd)
            for cap in [None, 110, 80]:
                res = {c: same_day(dd, c, cap)[0].mean() * 100 for c in [16, 17, 18, 19, 20, 21]}
                gains = {f"gain_{a}_{a+1}_pt": r(res[a + 1] - res[a], 2) for a in [16, 17, 18, 19, 20]}
                best = max(gains, key=gains.get)
                grid.append(dict(peak_hour=pk, peak_sd_hour=sd, capacity="上限なし" if cap is None else cap,
                                 **{f"same_day_{c}h_pct": r(res[c], 2) for c in [16, 17, 18, 19, 20, 21]}, **gains,
                                 largest_gain_hour=best.replace("gain_", "").replace("_pt", "")))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    gcols = [c for c in gdf.columns if c.startswith("gain_")]
    main_["grid"] = dict(
        gain_18_19_min_pt=r(gdf.gain_18_19_pt.min(), 2), gain_18_19_max_pt=r(gdf.gain_18_19_pt.max(), 2),
        gain_16_17_min_pt=r(gdf.gain_16_17_pt.min(), 2), gain_16_17_max_pt=r(gdf.gain_16_17_pt.max(), 2),
        gain_20_21_min_pt=r(gdf.gain_20_21_pt.min(), 2), gain_20_21_max_pt=r(gdf.gain_20_21_pt.max(), 2),
        largest_gain_counts=gdf.largest_gain_hour.value_counts().to_dict(),
        largest_gain_min_pt=r(gdf[gcols].max(1).min(), 2), largest_gain_max_pt=r(gdf[gcols].max(1).max(), 2),
        same_day_21h_cap80_min_pct=r(gdf[gdf.capacity == 80].same_day_21h_pct.min(), 2),
        same_day_21h_cap80_max_pct=r(gdf[gdf.capacity == 80].same_day_21h_pct.max(), 2),
        same_day_21h_nocap_min_pct=r(gdf[gdf.capacity == "上限なし"].same_day_21h_pct.min(), 2),
        same_day_21h_nocap_max_pct=r(gdf[gdf.capacity == "上限なし"].same_day_21h_pct.max(), 2),
    )
    with open(RES / "a1455_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：依頼の時刻の分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(hdf.from_hour + 0.25, hdf.share_pct, width=0.45, color=LIGHT, edgecolor=BLUE)
    for c, col, dx, ha in [(18, ORANGE, -0.1, "right"), (19, INK, 0.1, "left")]:
        ax.axvline(c, color=col, ls="--", lw=1.2)
        ax.text(c + dx, hdf.share_pct.max() * 1.05, f"締め切り{hm(c)}", color=col, fontsize=9, va="top", ha=ha)
    ax.set_xlabel("その日のうちを望んだ再配達の依頼が来た時刻（30分ごと）")
    ax.set_ylabel("依頼の割合（%）")
    ax.set_xticks(range(9, 25, 1)); ax.set_xlim(8.5, 24.5); ax.set_ylim(0, hdf.share_pct.max() * 1.1)
    ax.set_title("依頼は夕方の帰る時刻のあとに集まる（200日分）")
    save(fig, "a1455_request_time.png", SRC + "　200日・その日のうちを望んだ依頼")
    # 図2：締め切りとその日のうちに届いた割合
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tab.cutoff_hour, tab.same_day_no_cap_pct, "-o", color=GREEN, ms=4, label="回れる数に上限なし")
    ax.plot(tab.cutoff_hour, tab.same_day_pct, "-o", color=BLUE, ms=4, label="回れる数1日110個（基本）")
    ax.plot(tab.cutoff_hour, tab.uniform_guess_pct, "--", color=GRAY, label="依頼が9〜24時に平らに来ると見た見込み")
    ax.fill_between(tab.cutoff_hour, tab.same_day_p05_pct, tab.same_day_p95_pct, color=LIGHT, alpha=0.5, lw=0,
                    label="基本の日ごとの幅（下から5%〜95%の日）")
    ax.set_xticks(CUTS[::2]); ax.set_xticklabels([hm(c) for c in CUTS[::2]])
    ax.set_ylim(0, 100); ax.set_xlabel("依頼を受け付ける締め切りの時刻"); ax.set_ylabel("その日のうちに届いた割合（%）")
    ax.set_title("締め切りを1時間ずらしたときの動きは、時刻によって違う")
    ax.legend(fontsize=8.5, loc="upper left", frameon=False)
    save(fig, "a1455_cutoff_share.png", SRC + "　200日の平均。分母はその日のうちを望んだ荷物")
    # 図3：27通りの1時間ごとの増え
    fig, ax = plt.subplots(figsize=(9, 4.8))
    lab = [f"{a}→{a+1}時" for a in [16, 17, 18, 19, 20]]
    x = np.arange(len(gdf))
    cols = [GRAY, LIGHT, BLUE, ORANGE, GREEN]
    for i, (gc, lb) in enumerate(zip(gcols, lab)):
        ax.bar(x + (i - 2) * 0.16, gdf[gc], width=0.16, color=cols[i], label=lb)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{hm(p)}/{s:g}/{c}" for p, s, c in zip(gdf.peak_hour, gdf.peak_sd_hour, gdf.capacity)],
                       rotation=90, fontsize=7)
    ax.set_ylim(0, gdf[gcols].max().max() * 1.1)
    ax.set_ylabel("締め切りを1時間遅らせた増え（ポイント）")
    ax.set_xlabel("夕方の山の時刻 / 山の散らばり（時間） / 1日に回れる数")
    ax.set_title("27通りの置き方で、どの1時間がいちばん効くか")
    ax.legend(fontsize=8, ncol=5, frameon=False, loc="upper left")
    save(fig, "a1455_grid.png", SRC + "　27通り、各200日", y=-0.22)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(tab.to_string())


if __name__ == "__main__":
    main()
