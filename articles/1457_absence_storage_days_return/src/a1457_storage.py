"""1457 保管の期限を7日にするか5日にするかで、送り主に戻る荷物は何%増え、その増え方は依頼までの日数の分布でどう変わるのか？（架空のデータ）

作成者が置いた架空の配送の拠点の、不在で持ち帰った荷物（1つの置き方ごとに40,000個）。
置いたもの（基本）：
  - 再配達を頼まない荷物（宛先の人が受け取らないまま）：3%。期限が来れば必ず戻る
  - ほかの荷物は、不在の日（0日目）から依頼までの日数 D（続いた値）で依頼し、floor(D)+1 日目に届けに行く
  - 届けに行って受け取れる割合：90%。受け取れなければ、もう一度の依頼までの日数を平均1日の短いほど多い形の乱数で引き直す
  - 保管の期限 L 日：L 日目までに受け取れなければ送り主に戻る
  - 依頼までの日数の形（平均はどれも3日）：
      ア 早い山：すぐ頼む人ほど多い、短いほど多い形の乱数（平均3日）
      イ 平ら：0〜6日に平らに散らばる
      ウ 2つの組：4分の3は短いほど多い形（平均1.33日）、4分の1は家を空けていて6〜10日に平らに散らばる
期限を3〜10日に変え、戻る荷物の割合を数える。7日と5日の比べは、ポイントの差と倍率（何%増えたか）の両方で書く。
確かめ：形（3つ）× 依頼までの平均（2・3・4日）× 頼まない荷物（1・3・6%）の27通り。seed 1457
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1457
SRC = "出典：架空の配送の拠点（作成者が置いた依頼までの日数・受け取れる割合・頼まない割合からの乱数、seed 1457）"
N = 40000
LS = list(range(3, 11))
SHAPES = {"early": "ア 早い山", "flat": "イ 平ら", "two": "ウ 2つの組"}
COL = {"early": BLUE, "flat": GREEN, "two": ORANGE}


def r(x, d=4):
    return round(float(x), d) + 0.0


def draw_D(rng, shape, mean, n):
    if shape == "early":
        return rng.exponential(mean, n)
    if shape == "flat":
        return rng.uniform(0, 2 * mean, n)
    # 2つの組：4分の1は 平均+5日 を中心に±2日（mean=3 で6〜10日）、残りで平均を合わせる
    away = rng.random(n) < 0.25
    lo, hi = mean + 3, mean + 7
    m1 = (mean - 0.25 * (lo + hi) / 2) / 0.75
    m1 = max(m1, 0.05)
    return np.where(away, rng.uniform(lo, hi, n), rng.exponential(m1, n))


def simulate(rng, shape="early", mean=3.0, never=0.03, ok=0.9, maxL=10):
    """荷物ごとの受け取った日（受け取らなければ inf）と、最初の依頼までの日数"""
    nev = rng.random(N) < never
    D = draw_D(rng, shape, mean, N)
    day = np.floor(D) + 1
    got = np.full(N, np.inf)
    alive = ~nev
    cur = day.copy()
    for _ in range(30):
        idx = alive & (cur <= maxL)
        if not idx.any():
            break
        succ = rng.random(N) < ok
        s = idx & succ
        got[s] = cur[s]
        alive = alive & ~s
        f = idx & ~succ
        cur[f] = cur[f] + np.floor(rng.exponential(1.0, N)[f]) + 1
    return got, D, nev


def returns_by_L(got):
    return {L: float(np.mean(got > L)) for L in LS}


def main():
    rng = np.random.default_rng(SEED)
    base = {}
    rows = []
    for sh in SHAPES:
        got, D, nev = simulate(rng, shape=sh)
        base[sh] = (got, D, nev)
        rb = returns_by_L(got)
        for L in LS:
            rows.append(dict(shape=SHAPES[sh], storage_days=L, returned_pct=r(100 * rb[L], 3),
                             returned_never_request_pct=r(100 * nev.mean(), 3)))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "returned_by_storage_days.csv", index=False)
    # データ：荷物ごと（ア の先頭2,000個）
    got, D, nev = base["early"]
    pd.DataFrame({"parcel_id": np.arange(1, 2001), "never_request": nev[:2000].astype(int),
                  "days_to_request": np.round(D[:2000], 3),
                  "received_day": np.where(np.isinf(got[:2000]), -1, got[:2000]).astype(int)}).to_csv(
        DATA / "parcels_shape_early_first2000.csv", index=False)
    # 依頼までの日数の分布（日ごと）
    dist = []
    for sh in SHAPES:
        Dv = base[sh][1][~base[sh][2]]
        for k in range(0, 11):
            dist.append(dict(shape=SHAPES[sh], day=k, request_on_day_pct=r(100 * np.mean(np.floor(Dv) == k), 3),
                             requested_by_end_of_day_pct=r(100 * np.mean(np.floor(Dv) <= k), 3)))
    pd.DataFrame(dist).to_csv(RES / "request_day_dist.csv", index=False)
    t = tab.set_index(["shape", "storage_days"]).returned_pct
    main_ = dict(parcels_per_setting=N, mean_days_to_request_set=3.0,
                 mean_days_to_request_drawn={SHAPES[s]: r(base[s][1].mean(), 3) for s in SHAPES})
    cmp = {}
    for sh in SHAPES:
        a7, a5 = t[(SHAPES[sh], 7)], t[(SHAPES[sh], 5)]
        Dv = base[sh][1][~base[sh][2]]
        cmp[SHAPES[sh]] = dict(returned_7d_pct=r(a7, 3), returned_5d_pct=r(a5, 3), diff_pt=r(a5 - a7, 3),
                               ratio_5_over_7=r(a5 / a7, 3), increase_pct=r(100 * (a5 / a7 - 1), 1),
                               first_request_day5_6_pct=r(100 * np.mean((np.floor(Dv) >= 5) & (np.floor(Dv) <= 6)), 3),
                               first_request_after_day4_pct=r(100 * np.mean(np.floor(Dv) >= 5), 3))
    main_["seven_vs_five"] = cmp
    # 確かめ 27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for sh in SHAPES:
        for mn in [2.0, 3.0, 4.0]:
            for nv in [0.01, 0.03, 0.06]:
                got, D, nev = simulate(rg, shape=sh, mean=mn, never=nv)
                rb = returns_by_L(got)
                grid.append(dict(shape=SHAPES[sh], mean_days=mn, never_request_pct=r(100 * nv, 1),
                                 returned_7d_pct=r(100 * rb[7], 3), returned_5d_pct=r(100 * rb[5], 3),
                                 diff_pt=r(100 * (rb[5] - rb[7]), 3), ratio_5_over_7=r(rb[5] / rb[7], 3),
                                 increase_pct=r(100 * (rb[5] / rb[7] - 1), 1)))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    main_["grid"] = dict(
        diff_min_pt=r(gdf.diff_pt.min(), 3), diff_max_pt=r(gdf.diff_pt.max(), 3),
        increase_min_pct=r(gdf.increase_pct.min(), 1), increase_max_pct=r(gdf.increase_pct.max(), 1),
        by_shape={s: dict(diff_min_pt=r(g.diff_pt.min(), 3), diff_max_pt=r(g.diff_pt.max(), 3),
                          increase_min_pct=r(g.increase_pct.min(), 1), increase_max_pct=r(g.increase_pct.max(), 1))
                  for s, g in gdf.groupby("shape", sort=False)},
        by_never={str(k): dict(increase_min_pct=r(g.increase_pct.min(), 1), increase_max_pct=r(g.increase_pct.max(), 1),
                               diff_min_pt=r(g.diff_pt.min(), 3), diff_max_pt=r(g.diff_pt.max(), 3))
                  for k, g in gdf.groupby("never_request_pct")},
    )
    # 同じ形・同じ平均で、頼まない割合だけを変えたとき（ア・平均3日）
    sub = gdf[(gdf["shape"] == SHAPES["early"]) & (gdf.mean_days == 3.0)]
    main_["early_mean3_by_never"] = sub[["never_request_pct", "diff_pt", "increase_pct"]].to_dict("records")
    with open(RES / "a1457_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：依頼までの日数の分布
    dd = pd.DataFrame(dist)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    w = 0.27
    for i, sh in enumerate(SHAPES):
        s = dd[dd["shape"] == SHAPES[sh]]
        ax.bar(s.day + (i - 1) * w, s.request_on_day_pct, w, color=COL[sh], label=SHAPES[sh])
    for L, c in [(5, INK), (7, GRAY)]:
        ax.axvline(L - 0.5, color=c, ls="--", lw=1)
        ax.text(L - 0.45, dd.request_on_day_pct.max() * 0.95, f"期限{L}日では\nここから先の\n依頼に届けられない", fontsize=7.5, color=c, va="top")
    ax.set_xticks(range(0, 11)); ax.set_xlabel("不在の日から最初の依頼までの日数（0は同じ日）")
    ax.set_ylabel("依頼した荷物の割合（%）"); ax.set_ylim(0, dd.request_on_day_pct.max() * 1.1)
    ax.set_title("平均はどれも3日だが、5〜6日目の依頼の多さが違う")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1457_request_days.png", SRC + "　各40,000個のうち依頼した荷物")
    # 図2：期限と戻る割合
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for sh in SHAPES:
        s = tab[tab["shape"] == SHAPES[sh]]
        ax.plot(s.storage_days, s.returned_pct, "-o", color=COL[sh], ms=4, label=SHAPES[sh])
    ax.axhline(3, color=GRAY, ls=":", lw=1); ax.text(3.0, 3.6, "頼まない荷物3%（どの期限でも戻る）", fontsize=7.5, color=GRAY, va="bottom")
    ax.set_ylim(0, tab.returned_pct.max() * 1.1); ax.set_xticks(LS)
    ax.set_xlabel("保管の期限（日）"); ax.set_ylabel("送り主に戻る荷物（%）")
    ax.set_title("期限を短くしたときの戻る荷物の増え方は、依頼までの日数の形で違う")
    ax.legend(fontsize=8.5, frameon=False)
    save(fig, "a1457_by_storage_days.png", SRC + "　各40,000個")
    # 図3：27通りの増え（ポイント）
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(gdf))
    cmap = {SHAPES[k]: COL[k] for k in SHAPES}
    ax.bar(xx, gdf.diff_pt, color=[cmap[s] for s in gdf["shape"]])
    for xi, (d, inc) in enumerate(zip(gdf.diff_pt, gdf.increase_pct)):
        ax.text(xi, d + 0.2, f"{inc:g}%", ha="center", fontsize=6, rotation=90, va="bottom")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{s[0]}/{m:g}日/{n:g}%" for s, m, n in zip(gdf["shape"], gdf.mean_days, gdf.never_request_pct)],
                       rotation=90, fontsize=7)
    ax.set_ylim(0, gdf.diff_pt.max() * 1.3)
    ax.set_ylabel("期限7日→5日で増えた戻る荷物（ポイント）")
    ax.set_xlabel("形 / 依頼までの平均 / 頼まない荷物の割合（棒の上は7日に比べた増えの%）")
    ax.set_title("27通りの置き方で、期限を7日から5日にしたときの増え")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COL[k], label=SHAPES[k]) for k in SHAPES], fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1457_grid.png", SRC + "　27通り、各40,000個", y=-0.2)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(tab.pivot(index="storage_days", columns="shape", values="returned_pct"))
    print(gdf.to_string())


if __name__ == "__main__":
    main()
