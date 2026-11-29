"""1458 時間帯ごとの不在率の差は、その時間帯に家にいる人の割合の違いなのか、回る順で時間帯ごとに回る届け先の顔ぶれ（会社宛て・家宛て）が違うからなのか？（架空のデータ）

作成者が置いた架空の配送の記録（1つの置き方ごとに200日×1日200回の訪問＝40,000回、1回目の訪問だけ）。
置いたもの（基本）：
  - 時間帯：午前（9〜12時）・昼（12〜14時）・午後（14〜17時）・夕方（17〜20時）。訪問の数の割合は 30%・15%・30%・25%
  - 会社宛ての訪問は全体の20%。会社宛ての不在の確率は、開いている午前・昼・午後はどれも3%。夕方は閉まっているので、どの回る順でも会社宛ては夕方に回らない
  - 回る順：「寄せる」は会社宛ての 80%・15%・5%・0% を各時間帯で回る。「まぜる」は会社宛てを午前・昼・午後に訪問の数の割合どおり（40%・20%・40%・0%）に回る
  - 世界ア（家にいる割合の差が主）：回る順は「まぜる」。家宛ての不在の確率は、世界イと時間帯ごとの不在率の見込みが同じになるように作成者が逆算した値
  - 世界イ（顔ぶれの差だけ）：回る順は「寄せる」。家宛ての不在の確率はどの時間帯も25%
  - 世界ウ（両方）：回る順は「寄せる」。家宛ての不在の確率は 28%・27%・25%・15%
時間帯ごとの不在率と、会社宛て・家宛てに分けた不在率を数え、夕方−午前の差を「家宛てだけの差」と「顔ぶれの分」（残り）に分ける。
確かめ：会社宛ての割合（10・20・30%）× 会社宛てを午前に回る割合（40%＝まぜる・60%・80%）× 家宛ての時間帯の差（なし・弱い・強い）の27通り。seed 1458
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1458
SRC = "出典：架空の配送の記録（作成者が置いた時間帯ごとの不在の確率・回る順からの乱数、seed 1458）"
DAYS, PER_DAY = 200, 200
SLOTS = ["午前", "昼", "午後", "夕方"]
SLOTS_L = ["午前（9〜12時）", "昼（12〜14時）", "午後（14〜17時）", "夕方（17〜20時）"]
T = np.array([0.30, 0.15, 0.30, 0.25])
BUS_P = np.array([0.03, 0.03, 0.03, 0.03])
QB_NEAR = np.array([0.80, 0.15, 0.05, 0.0])
QB_MIX = np.array([0.40, 0.20, 0.40, 0.0])
HOME_FLAT = np.full(4, 0.25)
HOME_BOTH = np.array([0.28, 0.27, 0.25, 0.15])
HOME_PAT = {"なし": HOME_FLAT, "弱い": np.array([0.27, 0.26, 0.25, 0.20]), "強い": np.array([0.30, 0.28, 0.26, 0.12])}


def r(x, d=2):
    return round(float(x), d) + 0.0


def bus_share(b, qb):
    return b * qb / T


def expected_rate(b, qb, home):
    s = bus_share(b, qb)
    return s * BUS_P + (1 - s) * home


def qb_morning(m):
    """会社宛てを午前に回る割合 m、残りを 昼:午後 = 1:2 に分ける（夕方は0）。m=0.4 は「まぜる」"""
    return np.array([m, (1 - m) / 3, 2 * (1 - m) / 3, 0.0])


def simulate(rng, b, qb, home):
    n = DAYS * PER_DAY
    slot = rng.choice(4, size=n, p=T)
    s = bus_share(b, qb)
    is_bus = rng.random(n) < s[slot]
    p = np.where(is_bus, BUS_P[slot], home[slot])
    absent = rng.random(n) < p
    day = np.repeat(np.arange(1, DAYS + 1), PER_DAY)
    return pd.DataFrame(dict(day=day, slot=slot, business=is_bus.astype(int), absent=absent.astype(int)))


def summarize(df, b):
    rows = []
    for k in range(4):
        d = df[df.slot == k]
        bus, home = d[d.business == 1], d[d.business == 0]
        br = bus.absent.mean() if len(bus) else np.nan
        rows.append(dict(slot=SLOTS[k], visits=len(d), business_share_pct=r(100 * d.business.mean()),
                         absent_pct=r(100 * d.absent.mean()), business_visits=len(bus),
                         business_absent_pct=r(100 * br), home_absent_pct=r(100 * home.absent.mean())))
    return rows


def main():
    rng = np.random.default_rng(SEED)
    b = 0.2
    exp_B = expected_rate(b, QB_NEAR, HOME_FLAT)
    home_A = (exp_B - bus_share(b, QB_MIX) * BUS_P) / (1 - bus_share(b, QB_MIX))
    worlds = {"ア 家にいる割合の差が主": (QB_MIX, home_A, "まぜる"),
              "イ 顔ぶれの差だけ": (QB_NEAR, HOME_FLAT, "寄せる"),
              "ウ 両方": (QB_NEAR, HOME_BOTH, "寄せる")}
    rows, sets = [], []
    dfs = {}
    for w, (qb, home, route) in worlds.items():
        df = simulate(rng, b, qb, home)
        dfs[w] = df
        ex = expected_rate(b, qb, home)
        for k, row in enumerate(summarize(df, b)):
            row.update(world=w, route=route, home_absent_set_pct=r(100 * home[k]),
                       business_absent_set_pct=r(100 * BUS_P[k]), absent_expected_pct=r(100 * ex[k]))
            rows.append(row)
        for k in range(4):
            sets.append(dict(world=w, route=route, slot=SLOTS[k], visit_share_pct=r(100 * T[k]),
                             business_route_share_pct=r(100 * qb[k]), business_share_in_slot_pct=r(100 * bus_share(b, qb)[k]),
                             business_absent_set_pct=r(100 * BUS_P[k]), home_absent_set_pct=r(100 * home[k])))
    tab = pd.DataFrame(rows)[["world", "route", "slot", "visits", "business_share_pct", "absent_pct", "absent_expected_pct",
                              "business_visits", "business_absent_pct", "home_absent_pct",
                              "business_absent_set_pct", "home_absent_set_pct"]]
    tab.to_csv(RES / "by_world_slot.csv", index=False)
    pd.DataFrame(sets).to_csv(RES / "settings_by_world.csv", index=False)
    dfs["ウ 両方"].head(2000).assign(slot=lambda d: d.slot.map(dict(enumerate(SLOTS)))).to_csv(
        DATA / "visits_world_both_first2000.csv", index=False)

    main_ = dict(visits_per_world=DAYS * PER_DAY, business_share_set_pct=20.0,
                 max_abs_diff_from_expected_pt=r((tab.absent_pct - tab.absent_expected_pct).abs().max()), worlds={})
    for w in worlds:
        t = tab[tab.world == w].set_index("slot")
        gap = t.absent_pct["夕方"] - t.absent_pct["午前"]
        hg = t.home_absent_pct["夕方"] - t.home_absent_pct["午前"]
        main_["worlds"][w] = dict(
            absent_pct=t.absent_pct.to_dict(), absent_expected_pct=t.absent_expected_pct.to_dict(),
            business_share_pct=t.business_share_pct.to_dict(),
            home_absent_pct=t.home_absent_pct.to_dict(), business_absent_pct=t.business_absent_pct.to_dict(),
            evening_minus_morning_pt=r(gap), home_evening_minus_morning_pt=r(hg), mix_part_pt=r(gap - hg),
            morning_slot_rate_minus_home_morning_pt=r(t.absent_pct["午前"] - t.home_absent_pct["午前"]))
    main_["home_absent_set_world_A_pct"] = {SLOTS[k]: r(100 * home_A[k]) for k in range(4)}

    # 確かめ 27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for bb in [0.1, 0.2, 0.3]:
        for m in [0.40, 0.60, 0.80]:
            for hp, home in HOME_PAT.items():
                qb = qb_morning(m)
                df = simulate(rg, bb, qb, home)
                t = pd.DataFrame(summarize(df, bb)).set_index("slot")
                gap = t.absent_pct["夕方"] - t.absent_pct["午前"]
                hg = t.home_absent_pct["夕方"] - t.home_absent_pct["午前"]
                grid.append(dict(business_share_pct=r(100 * bb, 0), business_morning_route_pct=r(100 * m, 0),
                                 home_slot_gap=hp, morning_absent_pct=t.absent_pct["午前"], evening_absent_pct=t.absent_pct["夕方"],
                                 evening_minus_morning_pt=r(gap), home_gap_pt=r(hg), mix_part_pt=r(gap - hg), home_morning_absent_pct=t.home_absent_pct["午前"],
                                 morning_slot_minus_home_pt=r(t.absent_pct["午前"] - t.home_absent_pct["午前"])))
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid27.csv", index=False)
    opp = g[np.sign(g.evening_minus_morning_pt) != np.sign(g.home_gap_pt)]
    main_["grid"] = dict(
        mix_part_min_pt=r(g.mix_part_pt.min()), mix_part_max_pt=r(g.mix_part_pt.max()),
        mix_part_by_route={str(k): dict(min=r(v.mix_part_pt.min()), max=r(v.mix_part_pt.max())) for k, v in g.groupby("business_morning_route_pct")},
        morning_slot_minus_home_min_pt=r(g.morning_slot_minus_home_pt.min()), morning_slot_minus_home_max_pt=r(g.morning_slot_minus_home_pt.max()),
        n_sign_differs_from_home=int(len(opp)),
        n_sign_differs_with_home_gap_set=int((opp.home_slot_gap != "なし").sum()),
        n_with_home_gap_set=int((g.home_slot_gap != "なし").sum()),
        sign_differs_cases=opp[["business_share_pct", "business_morning_route_pct", "home_slot_gap", "evening_minus_morning_pt", "home_gap_pt"]].to_dict("records"),
        flat_home_evening_minus_morning_min_pt=r(g[g.home_slot_gap == "なし"].evening_minus_morning_pt.min()),
        flat_home_evening_minus_morning_max_pt=r(g[g.home_slot_gap == "なし"].evening_minus_morning_pt.max()))
    with open(RES / "a1458_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：3つの世界の時間帯ごとの不在率
    W = list(worlds)
    COLW = [GREEN, BLUE, ORANGE]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(4); w_ = 0.27
    for i, w in enumerate(W):
        s = tab[tab.world == w]
        ax.bar(x + (i - 1) * w_, s.absent_pct, w_, color=COLW[i], label=w)
        for xi, v in zip(x, s.absent_pct):
            ax.text(xi + (i - 1) * w_, v + 0.4, f"{v:g}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(SLOTS_L)
    ax.set_ylim(0, tab.absent_pct.max() * 1.18); ax.set_ylabel("1回目の訪問の不在率（%）")
    ax.set_title("アとイは、時間帯ごとの不在率がほぼ同じ形になるように置いた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1458_slot_rates.png", SRC + "　各40,000回の訪問")
    # 図2：家宛てだけの不在率
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for i, w in enumerate(W):
        s = tab[tab.world == w]
        ax.bar(x + (i - 1) * w_, s.home_absent_pct, w_, color=COLW[i], label=w)
        for xi, v in zip(x, s.home_absent_pct):
            ax.text(xi + (i - 1) * w_, v + 0.4, f"{v:g}", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(SLOTS_L)
    ax.set_ylim(0, tab.home_absent_pct.max() * 1.25); ax.set_ylabel("家宛ての訪問だけの不在率（%）")
    ax.set_title("家宛てだけで数えると、3つの世界の時間帯の差はまったく違う")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", ncol=3)
    save(fig, "a1458_home_only.png", SRC + "　各40,000回の訪問のうち家宛て")
    # 図3：27通りの 夕方−午前 の差と、そのうち顔ぶれの分
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xx = np.arange(len(g))
    ax.bar(xx - 0.2, g.evening_minus_morning_pt, 0.4, color=GRAY, label="時間帯ごとの不在率の差（夕方−午前）")
    ax.bar(xx + 0.2, g.mix_part_pt, 0.4, color=BLUE, label="そのうち顔ぶれの分")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{a:g}%/{m:g}%/{h}" for a, m, h in zip(g.business_share_pct, g.business_morning_route_pct, g.home_slot_gap)],
                       rotation=90, fontsize=7)
    ax.set_ylabel("ポイント")
    ax.set_xlabel("会社宛ての割合 / 会社宛てを午前に回る割合 / 家宛ての時間帯の差")
    ax.set_title("27通りの置き方での、夕方−午前の不在率の差と顔ぶれの分")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1458_grid.png", SRC + "　27通り、各40,000回の訪問", y=-0.22)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(tab.to_string())
    print(g.to_string())


if __name__ == "__main__":
    main()
