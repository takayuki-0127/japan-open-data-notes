"""1459 荷物の多い日ほど不在率が低く見えるのは、多い日のほうが受け取られやすいからか、回り終わる時刻が遅くなって夕方の訪問が増えるからか？（架空のデータ）

作成者が置いた架空の配送の記録（1台・1日ごと、2,000日、1回目の訪問だけ）。
置いたもの（基本）：
  - 1日の荷物の数：60〜140個に平らに散らばる（日ごとに引く）。届け先はどれも家宛てで、荷物の数によらず同じ顔ぶれから選ぶ
  - 9時に出て、1つの訪問に3〜5分（平均4分、平らに散らばる）。12時を過ぎたら1回だけ60分の休み。全部回り終えたら終わり
  - 訪問の時刻ごとの不在の確率（作成者が置いた値）：9〜12時 25%、12〜14時 27%、14〜17時 24%、17〜19時 15%、19時以降 11%
  - 世界A（量の効き目なし）：不在の確率は時刻だけで決まる
  - 世界B（多い日ほど受け取られやすい）：時刻の確率 ×（1 − 0.2 ×（荷物の数 − 100）÷ 40）
  - 世界C（多い日ほど受け取られにくい）：時刻の確率 ×（1 + 0.2 ×（荷物の数 − 100）÷ 40）
数えるもの：1日ごとの不在率と荷物の数の傾き（10個あたり）、17時以降の訪問の割合、
  「時刻でそろえた見込み」（記録全体から数えた1時間ごとの不在率を、その日の訪問の時刻に当てはめた見込み）との差の傾き。
確かめ：1訪問の平均の時間（3.5・4・4.5分）× 夕方の不在（17〜19時 20・15・10%、19時以降はそこから4ポイント低い）× 荷物の数の幅（90〜110・70〜130・50〜150個）の27通り（世界A）。
  世界Bの効き目の強さ（0.1・0.2・0.4）。seed 1459
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1459
SRC = "出典：架空の配送の記録（作成者が置いた時刻ごとの不在の確率・荷物の数・訪問の時間からの乱数、seed 1459）"
NDAYS = 2000
EDGES = [9, 12, 14, 17, 19, 99]
BANDS = [(60, 79), (80, 99), (100, 119), (120, 140)]


def r(x, d=2):
    return round(float(x), d) + 0.0


def curve(evening=0.15):
    return np.array([0.25, 0.27, 0.24, evening, evening - 0.04])


def slot_of(h):
    return np.searchsorted(EDGES, h, side="right") - 1


def simulate(rng, world="A", beta=0.2, mean_min=4.0, evening=0.15, lo=60, hi=140):
    pc = curve(evening)
    rows, visits = [], []
    for d in range(1, NDAYS + 1):
        n = int(rng.integers(lo, hi + 1))
        dur = rng.uniform(mean_min - 1, mean_min + 1, n)
        t = 9 * 60 + np.cumsum(dur) - dur  # 訪問の始まりの時刻（分）
        noon = t >= 12 * 60
        t = t + np.where(noon, 60, 0)  # 12時を過ぎたら1回だけ60分の休み
        h = t / 60
        p = pc[slot_of(h)]
        k = (n - 100) / 40
        if world == "B":
            p = p * (1 - beta * k)
        elif world == "C":
            p = p * (1 + beta * k)
        ab = rng.random(n) < p
        end = (t[-1] + dur[-1]) / 60
        rows.append(dict(day=d, parcels=n, absent=int(ab.sum()), absent_pct=r(100 * ab.mean()),
                         after17_pct=r(100 * np.mean(h >= 17)), end_hour=r(end, 3)))
        visits.append(pd.DataFrame(dict(day=d, hour=np.floor(h).astype(int), absent=ab.astype(int))))
    return pd.DataFrame(rows), pd.concat(visits, ignore_index=True)


def adjust(days, vis):
    """記録全体から1時間ごとの不在率を数え、その日の訪問の時刻に当てはめた見込み"""
    hr = vis.groupby("hour").absent.mean()
    vis = vis.assign(expected=vis.hour.map(hr))
    e = vis.groupby("day").expected.mean()
    days = days.copy()
    days["expected_by_time_pct"] = [r(100 * e[d]) for d in days.day]
    days["minus_expected_pt"] = [r(a - b) for a, b in zip(days.absent_pct, days.expected_by_time_pct)]
    return days, hr


def wavg(s):
    """その日の荷物の数で重みづけた（不在率 − 時刻でそろえた見込み）"""
    return (s.minus_expected_pt * s.parcels).sum() / s.parcels.sum()


def per10(x, y):
    return 10 * np.polyfit(x, y, 1)[0]


def bands(days):
    out = []
    for lo, hi in BANDS:
        s = days[(days.parcels >= lo) & (days.parcels <= hi)]
        out.append(dict(parcels_band=f"{lo}〜{hi}個", days=len(s),
                        absent_pct=r(100 * s.absent.sum() / s.parcels.sum()),
                        after17_pct=r((s.after17_pct * s.parcels).sum() / s.parcels.sum()),
                        end_hour_mean=r(s.end_hour.mean()),
                        expected_by_time_pct=r((s.expected_by_time_pct * s.parcels).sum() / s.parcels.sum())))
    return out


def true_per10(beta, world, evening=0.15):
    # 本当の効き目：同じ時刻の訪問で、荷物10個あたり不在の確率が何ポイント動くか（その日の時刻の平均の確率に掛けた値）
    sgn = {"A": 0, "B": -1, "C": 1}[world]
    return sgn * beta * 10 / 40


def main():
    rng = np.random.default_rng(SEED)
    worlds = {"A": "A 量の効き目なし", "B": "B 多い日ほど受け取られやすい", "C": "C 多い日ほど受け取られにくい"}
    res, band_rows, day_tabs = {}, [], {}
    for w, name in worlds.items():
        days, vis = simulate(rng, world=w)
        days, hr = adjust(days, vis)
        day_tabs[w] = days
        raw = per10(days.parcels, days.absent_pct)
        adj = per10(days.parcels, days.minus_expected_pt)
        # 本当の効き目（ポイント）：その日の時刻の確率の平均 × 効き目の係数 の傾き
        res[name] = dict(raw_per10_pt=r(raw, 3), time_adjusted_per10_pt=r(adj, 3),
                         time_part_per10_pt=r(raw - adj, 3),
                         mean_absent_pct=r(100 * days.absent.sum() / days.parcels.sum()),
                         after17_per10_pt=r(per10(days.parcels, days.after17_pct), 3),
                         hourly_absent_pct={str(k): r(100 * v) for k, v in hr.items()})
        for b in bands(days):
            b.update(world=name)
            band_rows.append(b)
        if w == "A":
            days.to_csv(DATA / "days_world_A.csv", index=False)
    # 世界Bの本当の効き目（ポイント/10個）：時刻だけの確率の平均の水準で
    dA = day_tabs["A"]
    base_level = dA.absent_pct.mean()
    for w, name in worlds.items():
        res[name]["true_effect_per10_pt_approx"] = r(true_per10(0.2, w) * base_level, 3)
    bdf = pd.DataFrame(band_rows)[["world", "parcels_band", "days", "absent_pct", "after17_pct", "end_hour_mean", "expected_by_time_pct"]]
    bdf.to_csv(RES / "by_parcels_band.csv", index=False)
    pd.DataFrame([dict(world=k, **{kk: vv for kk, vv in v.items() if kk != "hourly_absent_pct"}) for k, v in res.items()]).to_csv(
        RES / "slopes_by_world.csv", index=False)

    # 世界Bの効き目の強さ
    rb = np.random.default_rng(SEED + 2)
    beta_rows = []
    for beta in [0.1, 0.2, 0.4]:
        days, vis = simulate(rb, world="B", beta=beta)
        days, _ = adjust(days, vis)
        raw = per10(days.parcels, days.absent_pct); adj = per10(days.parcels, days.minus_expected_pt)
        beta_rows.append(dict(effect_strength=beta, raw_per10_pt=r(raw, 3), time_adjusted_per10_pt=r(adj, 3),
                              true_effect_per10_pt_approx=r(-beta * 10 / 40 * base_level, 3)))
    pd.DataFrame(beta_rows).to_csv(RES / "world_B_strength.csv", index=False)

    # 確かめ 27通り（世界A）
    rg = np.random.default_rng(SEED + 1)
    grid = []
    for mm in [3.5, 4.0, 4.5]:
        for ev in [0.20, 0.15, 0.10]:
            for lo, hi in [(90, 110), (70, 130), (50, 150)]:
                days, vis = simulate(rg, world="A", mean_min=mm, evening=ev, lo=lo, hi=hi)
                days, _ = adjust(days, vis)
                raw = per10(days.parcels, days.absent_pct); adj = per10(days.parcels, days.minus_expected_pt)
                sm = days[days.parcels <= lo + (hi - lo) // 4]; bg = days[days.parcels >= hi - (hi - lo) // 4]
                grid.append(dict(minutes_per_visit=mm, absent_17_19_pct=r(100 * ev, 0), parcels_range=f"{lo}〜{hi}",
                                 raw_per10_pt=r(raw, 3), time_adjusted_per10_pt=r(adj, 3),
                                 small_quarter_absent_pct=r(100 * sm.absent.sum() / sm.parcels.sum()),
                                 big_quarter_absent_pct=r(100 * bg.absent.sum() / bg.parcels.sum()),
                                 big_minus_small_pt=r(100 * bg.absent.sum() / bg.parcels.sum() - 100 * sm.absent.sum() / sm.parcels.sum()),
                                 big_minus_small_adjusted_pt=r(wavg(bg) - wavg(sm)),
                                 big_end_hour_mean=r(bg.end_hour.mean())))
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid27.csv", index=False)
    for name in res:
        bb = bdf[bdf.world == name]
        res[name]["band_120_140_minus_60_79_pt"] = r(bb.absent_pct.iloc[-1] - bb.absent_pct.iloc[0])
    main_ = dict(days=NDAYS, worlds=res, base_level_absent_pct=r(base_level),
                 world_B_strength=beta_rows,
                 grid=dict(raw_min=r(g.raw_per10_pt.min(), 3), raw_max=r(g.raw_per10_pt.max(), 3),
                           adj_min=r(g.time_adjusted_per10_pt.min(), 3), adj_max=r(g.time_adjusted_per10_pt.max(), 3),
                           big_minus_small_min_pt=r(g.big_minus_small_pt.min()), big_minus_small_max_pt=r(g.big_minus_small_pt.max()),
                           big_minus_small_adj_min_pt=r(g.big_minus_small_adjusted_pt.min()), big_minus_small_adj_max_pt=r(g.big_minus_small_adjusted_pt.max()),
                           narrow_raw_min=r(g[g.parcels_range == "90〜110"].raw_per10_pt.min(), 3),
                           narrow_raw_max=r(g[g.parcels_range == "90〜110"].raw_per10_pt.max(), 3),
                           ev20_raw_min=r(g[g.absent_17_19_pct == 20].raw_per10_pt.min(), 3),
                           ev20_raw_max=r(g[g.absent_17_19_pct == 20].raw_per10_pt.max(), 3),
                           ev10_raw_min=r(g[g.absent_17_19_pct == 10].raw_per10_pt.min(), 3),
                           ev10_raw_max=r(g[g.absent_17_19_pct == 10].raw_per10_pt.max(), 3)))
    with open(RES / "a1459_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：世界Aの日ごとの不在率と荷物の数
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    ax.scatter(dA.parcels, dA.absent_pct, s=6, color=LIGHT)
    bA = bdf[bdf.world == worlds["A"]]
    mids = [(lo + hi) / 2 for lo, hi in BANDS]
    ax.plot(mids, bA.absent_pct, "-o", color=BLUE, label="荷物の数の帯ごと")
    for x_, v in zip(mids, bA.absent_pct):
        ax.text(x_, v + 1.0, f"{v:g}", ha="center", fontsize=8, color=BLUE)
    ax.set_ylim(0, dA.absent_pct.max() * 1.1)
    ax.set_xlabel("その日の荷物の数（個）"); ax.set_ylabel("1日の不在率（%）")
    ax.set_title("世界A：量の効き目なしでも、多い日ほど低い", fontsize=11)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax = axs[1]
    ax.bar(range(4), bA.after17_pct, color=ORANGE)
    for i, v in enumerate(bA.after17_pct):
        ax.text(i, v + 0.5, f"{v:g}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(bA.parcels_band, fontsize=9)
    ax.set_ylim(0, bA.after17_pct.max() * 1.2); ax.set_ylabel("17時以降の訪問の割合（%）")
    ax.set_title("多い日ほど夕方の訪問が増える", fontsize=11)
    fig.tight_layout()
    save(fig, "a1459_world_a.png", SRC + "　世界A、2,000日")
    # 図2：3つの世界の傾き
    fig, ax = plt.subplots(figsize=(8, 4.3))
    names = list(res)
    x = np.arange(3); w_ = 0.27
    vals = [[res[n]["raw_per10_pt"] for n in names], [res[n]["time_adjusted_per10_pt"] for n in names],
            [res[n]["true_effect_per10_pt_approx"] for n in names]]
    labs = ["そのままの傾き", "時刻でそろえた見込みとの差の傾き", "置いた量の効き目（目安）"]
    cols = [GRAY, BLUE, ORANGE]
    for i in range(3):
        ax.bar(x + (i - 1) * w_, vals[i], w_, color=cols[i], label=labs[i])
        for xi, v in zip(x, vals[i]):
            ax.text(xi + (i - 1) * w_, v + (0.05 if v >= 0 else -0.05), f"{v:g}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    lo_ = min(min(v) for v in vals); hi_ = max(max(v) for v in vals)
    ax.set_ylim(lo_ - 0.4, hi_ + 0.4)
    ax.set_ylabel("荷物10個あたりの不在率の変わり（ポイント）")
    ax.set_title("時刻でそろえると、置いた量の効き目の向きに近づく")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1459_worlds.png", SRC + "　各2,000日")
    # 図3：27通り
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xx = np.arange(len(g))
    ax.bar(xx - 0.2, g.big_minus_small_pt, 0.4, color=GRAY, label="そのままの不在率の差")
    ax.bar(xx + 0.2, g.big_minus_small_adjusted_pt, 0.4, color=BLUE, label="時刻でそろえた見込みとの差どうしの差")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{a:g}分/{b:g}%/{c}個" for a, b, c in zip(g.minutes_per_visit, g.absent_17_19_pct, g.parcels_range)], rotation=90, fontsize=7)
    ax.set_ylabel("多い日の4分の1 − 少ない日の4分の1（ポイント）")
    ax.set_xlabel("1訪問の平均の時間 / 17〜19時の不在 / 荷物の数の幅（世界A：量の効き目なし）")
    ax.set_title("27通りの置き方での、荷物の多い日と少ない日の不在率の差")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, "a1459_grid.png", SRC + "　27通り、各2,000日", y=-0.22)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(bdf.to_string()); print(g.to_string())


if __name__ == "__main__":
    main()
