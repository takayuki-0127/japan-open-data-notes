"""1469 人の手間を「人に回った欄の数」で見込むのと、「人に回った欄を1つでも含む書類の枚数」で見込むのとで、手間の見込みは何倍違うのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1つの置き方ごとに20,000枚）。欄の値はすべて架空の品番と数字で、ここでは欄の中身は使わない。
置いたもの（基本）：
  - 1枚に20欄
  - 読み取りの仕組みが欄ごとに出す自信の値は、紙の読みにくさ（紙ごと）と欄ごとの揺れの和で下がる
    （紙ごとの読みにくさの強さ 1.0、欄ごとの揺れ 1.0。紙ごとの強さ 0 なら欄どうしは結びつかない）
  - 自信の値の低い順に、全部の欄の5%を人に回す（回す割合はちょうど5%になるように線を決める）
  - 人の手間（作成者が置いた式）：人に回った欄を1つでも含む伝票を1枚開くのに40秒、回った欄1つを確かめるのに10秒
  - 見込み①欄の数：人に回った欄の数 × 50秒（1枚に1欄だけのときの1件の時間）
  - 見込み②枚数：人に回った欄を含む伝票の枚数 × 50秒
確かめ：紙ごとの読みにくさの強さ（0・1・2）× 人に回す割合（2・5・10%）× 1枚の欄の数（10・20・40）の27通り。
1枚を開く時間（20・40・80秒）も変えた。seed 1469
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1469
SRC = "出典：架空の紙の伝票（作成者が置いた紙ごとの読みにくさ・欄ごとの揺れ・手間の式からの乱数、seed 1469）"
N = 20000
T_OPEN, T_FIELD = 40.0, 10.0


def r(x, d=4):
    return round(float(x), d) + 0.0


def difficulty(rng, sigma=1.0, fields=20):
    z = rng.normal(0, 1, N) * sigma
    e = rng.normal(0, 1, (N, fields))
    return z[:, None] + e, z


def route(h, share):
    """読みにくさ h の高い順に、全部の欄の share を人に回す"""
    k = int(round(share * h.size))
    thr = np.partition(h.ravel(), h.size - k)[h.size - k]
    out = h >= thr
    assert out.sum() == k
    return out


def count(routed, t_open=T_OPEN, t_field=T_FIELD):
    n_fields = int(routed.sum())
    per = routed.sum(axis=1)
    n_slips = int((per > 0).sum())
    unit = t_open + t_field
    true_sec = n_slips * t_open + n_fields * t_field
    return dict(routed_fields=n_fields, routed_slips=n_slips, routed_slips_pct=r(100 * n_slips / routed.shape[0], 3),
                fields_per_routed_slip=r(n_fields / n_slips, 3),
                effort_true_hours=r(true_sec / 3600, 2), estimate_fields_hours=r(n_fields * unit / 3600, 2),
                estimate_slips_hours=r(n_slips * unit / 3600, 2),
                estimate_fields_over_slips=r(n_fields / n_slips, 3),
                estimate_fields_over_true=r(n_fields * unit / true_sec, 3), estimate_slips_over_true=r(n_slips * unit / true_sec, 3))


def main():
    rng = np.random.default_rng(SEED)
    h, z = difficulty(rng)
    routed = route(h, 0.05)
    base = count(routed)
    indep_pct = 100 * (1 - (1 - 0.05) ** 20)
    base["routed_slips_pct_if_fields_unlinked_formula"] = r(indep_pct, 3)
    per = routed.sum(axis=1)
    dist = pd.Series(per[per > 0]).value_counts().sort_index()
    dist_df = pd.DataFrame({"routed_fields_in_slip": dist.index, "slips": dist.values,
                            "slips_pct_of_routed": np.round(100 * dist.values / dist.sum(), 3)})
    dist_df.to_csv(RES / "routed_fields_per_slip.csv", index=False)
    base["routed_slips_with_1_field_pct"] = r(dist_df.loc[dist_df.routed_fields_in_slip == 1, "slips_pct_of_routed"].sum(), 3)
    base["routed_slips_with_5plus_fields_pct"] = r(dist_df.loc[dist_df.routed_fields_in_slip >= 5, "slips_pct_of_routed"].sum(), 3)
    top = np.sort(per)[::-1]
    base["top10pct_slips_share_of_routed_fields_pct"] = r(100 * top[:N // 10].sum() / per.sum(), 3)
    main_ = dict(setting=dict(slips=N, fields_per_slip=20, paper_strength=1.0, routed_share_pct=5.0,
                              open_sec=T_OPEN, field_sec=T_FIELD, unit_sec_for_estimates=T_OPEN + T_FIELD), base=base)
    pd.DataFrame({"slip": np.arange(1, 2001), "paper_difficulty": np.round(z[:2000], 3),
                  "routed_fields": per[:2000]}).to_csv(DATA / "slips_first2000.csv", index=False)
    # 人に回す割合を変えたとき（同じ伝票）
    sh = []
    for s in [0.01, 0.02, 0.05, 0.1, 0.2]:
        c = count(route(h, s))
        sh.append(dict(routed_share_pct=r(100 * s, 1), **c,
                       routed_slips_pct_if_fields_unlinked_formula=r(100 * (1 - (1 - s) ** 20), 3)))
    shdf = pd.DataFrame(sh)
    shdf.to_csv(RES / "by_routed_share.csv", index=False)
    a, b = shdf.set_index("routed_share_pct").loc[5.0], shdf.set_index("routed_share_pct").loc[10.0]
    main_["share_5_to_10"] = dict(fields_ratio=r(b.routed_fields / a.routed_fields, 3), slips_ratio=r(b.routed_slips / a.routed_slips, 3),
                                  true_effort_ratio=r(b.effort_true_hours / a.effort_true_hours, 3))
    # 1枚を開く時間を変えたとき（同じ回し方）
    op = []
    for t0 in [20.0, 40.0, 80.0]:
        c = count(routed, t_open=t0)
        op.append(dict(open_sec=t0, unit_sec=t0 + T_FIELD, **{k: c[k] for k in ["effort_true_hours", "estimate_fields_hours", "estimate_slips_hours",
                                                                               "estimate_fields_over_true", "estimate_slips_over_true"]}))
    pd.DataFrame(op).to_csv(RES / "by_open_time.csv", index=False)
    main_["by_open_time"] = op
    # 確かめ 27通り
    grid = []
    rg = np.random.default_rng(SEED + 1)
    for sg in [0.0, 1.0, 2.0]:
        for s in [0.02, 0.05, 0.1]:
            for F in [10, 20, 40]:
                hh, _ = difficulty(rg, sigma=sg, fields=F)
                c = count(route(hh, s))
                grid.append(dict(paper_strength=sg, routed_share_pct=r(100 * s, 1), fields_per_slip=F,
                                 routed_slips_pct=c["routed_slips_pct"],
                                 routed_slips_pct_if_fields_unlinked_formula=r(100 * (1 - (1 - s) ** F), 3),
                                 estimate_fields_over_slips=c["estimate_fields_over_slips"],
                                 estimate_fields_over_true=c["estimate_fields_over_true"],
                                 estimate_slips_over_true=c["estimate_slips_over_true"]))
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid27.csv", index=False)
    main_["grid"] = dict(
        ratio_min=r(gdf.estimate_fields_over_slips.min(), 3), ratio_max=r(gdf.estimate_fields_over_slips.max(), 3),
        fields_over_true_min=r(gdf.estimate_fields_over_true.min(), 3), fields_over_true_max=r(gdf.estimate_fields_over_true.max(), 3),
        slips_over_true_min=r(gdf.estimate_slips_over_true.min(), 3), slips_over_true_max=r(gdf.estimate_slips_over_true.max(), 3),
        by_strength={str(k): dict(ratio_min=r(g.estimate_fields_over_slips.min(), 3), ratio_max=r(g.estimate_fields_over_slips.max(), 3))
                     for k, g in gdf.groupby("paper_strength")},
    )
    with open(RES / "a1469_main.json", "w", encoding="utf-8") as f:
        json.dump(main_, f, ensure_ascii=False, indent=1)

    # 図1：人に回る伝票1枚あたりの欄の数の分布
    fig, ax = plt.subplots(figsize=(8, 4.3))
    dd = dist_df[dist_df.routed_fields_in_slip <= 20]
    ax.bar(dd.routed_fields_in_slip, dd.slips, color=BLUE)
    ax.set_xticks(range(1, 21))
    ax.set_ylim(0, dd.slips.max() * 1.15)
    ax.set_xlabel("1枚の中で人に回った欄の数")
    ax.set_ylabel("伝票の枚数")
    ax.set_title(f"人に回った欄を含む{base['routed_slips']:,}枚：1枚あたり平均{base['fields_per_routed_slip']:g}欄")
    ax.text(0.98, 0.95, f"欄が結びつかなければ（式どおり）\n人に回る伝票は{indep_pct:.3f}%\nここでは{base['routed_slips_pct']:g}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5)
    save(fig, "a1469_fields_per_slip.png", SRC + "　基本の置き方、20,000枚・各20欄、全部の欄の5%を人に回す")
    # 図2：回す割合と手間（時間）
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(shdf.routed_share_pct, shdf.estimate_fields_hours, "-o", color=ORANGE, ms=4, label="見込み①欄の数×50秒")
    ax.plot(shdf.routed_share_pct, shdf.effort_true_hours, "-o", color=INK, ms=4, label="置いた手間（1枚40秒＋1欄10秒）")
    ax.plot(shdf.routed_share_pct, shdf.estimate_slips_hours, "-o", color=BLUE, ms=4, label="見込み②枚数×50秒")
    for x, y1, y2, y3 in zip(shdf.routed_share_pct, shdf.estimate_fields_hours, shdf.effort_true_hours, shdf.estimate_slips_hours):
        if x < 5:
            continue
        ax.text(x + 0.3, y1, f"{y1:g}", ha="left", va="center", fontsize=7.5, color=ORANGE)
        ax.text(x + 0.3, y2, f"{y2:g}", ha="left", va="center", fontsize=7.5, color=INK)
        ax.text(x + 0.3, y3 - 12, f"{y3:g}", ha="left", va="top", fontsize=7.5, color=BLUE)
    ax.set_ylim(0, shdf.estimate_fields_hours.max() * 1.12)
    ax.set_xticks(shdf.routed_share_pct); ax.set_xlim(0, 23)
    ax.set_xlabel("全部の欄のうち人に回す割合（%）")
    ax.set_ylabel("人の手間（時間）")
    ax.set_title("回す割合を上げるほど、欄の数の見込みと枚数の見込みは離れた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1469_by_share.png", SRC + "　同じ20,000枚・各20欄で回す割合だけを変えた")
    # 図3：27通りの比
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xx = np.arange(len(gdf))
    cmap = {0.0: LIGHT, 1.0: BLUE, 2.0: INK}
    ax.bar(xx, gdf.estimate_fields_over_slips, color=[cmap[v] for v in gdf.paper_strength])
    ax.axhline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{a:g}/{b:g}%/{c}欄" for a, b, c in zip(gdf.paper_strength, gdf.routed_share_pct, gdf.fields_per_slip)], rotation=90, fontsize=7)
    ax.set_ylim(0, gdf.estimate_fields_over_slips.max() * 1.15)
    ax.set_ylabel("見込み①欄の数 ÷ 見込み②枚数（倍）")
    ax.set_xlabel("紙ごとの読みにくさの強さ / 人に回す割合 / 1枚の欄の数")
    ax.set_title("27通りの置き方で、欄の数の見込みが枚数の見込みの何倍か")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cmap[k], label=f"紙ごとの強さ{k:g}" + ("（欄どうしは結びつかない）" if k == 0 else "")) for k in cmap],
              fontsize=8, frameon=False, loc="upper left")
    save(fig, "a1469_grid.png", SRC + "　27通り、各20,000枚", y=-0.2)
    print(json.dumps(main_, ensure_ascii=False, indent=1))
    print(shdf.to_string())
    print(gdf.to_string())


if __name__ == "__main__":
    main()
