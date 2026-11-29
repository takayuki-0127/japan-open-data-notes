"""1535 前の列から端に詰めて案内する決まりと、客が好きな並びを選ぶ決まりとで、同じ客が来たとき、売れる人数と座れずに帰る組はどれだけ違うのか？（架空のデータ）

架空のホール（20列×30席＝600席、各列は通路で左8・中14・右8席の3区画）。組の人数・来る組の数・席の選び方・案内して詰める決まりは企画62の共通の場のとおり。
同じ公演の同じ来る組（人数と来る順）を、2つの決まりで座らせて比べる。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import make_groups, simulate_choice, simulate_pack, run_lengths, seat_score, SEATS, ROWS, COLS

SEED = 1535
SRC = "出典：架空のホールの指定席（作成者が置いた組の人数・来る組・席の選び方からの乱数、seed 1535）"
P_BASE, P_ROB = 10000, 1000


def stats(empty, sold, turned, frag, came):
    taken = ~empty
    sc = seat_score(0.3)[None, :, :]
    rows = np.arange(1, ROWS + 1)[None, :, None]
    rl = run_lengths(empty)
    return {"sold_people_mean": round(sold.mean(), 2), "fill_pct": round(sold.mean() / SEATS * 100, 3),
            "turned_groups_mean": round(turned.sum(1).mean(), 2),
            "turned_people_mean": round((turned * np.arange(5)[None, :]).sum(1).mean(), 2),
            "turned_with_seats_left_mean": round(frag.sum(1).mean(), 2),
            "turned_when_full_mean": round((turned - frag).sum(1).mean(), 2),
            **{f"turned_size{s}_mean": round(turned[:, s].mean(), 2) for s in (1, 2, 3, 4)},
            **{f"turned_with_seats_left_size{s}_mean": round(frag[:, s].mean(), 2) for s in (1, 2, 3, 4)},
            "single_seats_end_mean": round(rl[:, 1].mean(), 3),
            "seated_mean_row": round(float((taken * rows).sum() / taken.sum()), 3),
            "seated_mean_seat_score": round(float((taken * sc).sum() / taken.sum()), 3)}


def main():
    rng = np.random.default_rng(SEED)
    k, coin = make_groups(rng, P_BASE)
    ec, sc_, tc, fc, cc, _ = simulate_choice(k, coin)
    ep, sp, tp, fp, cp = simulate_pack(k)
    base = pd.DataFrame([{"rule": "客が選ぶ（基本）", **stats(ec, sc_, tc, fc, cc)},
                         {"rule": "前の列から端に詰めて案内", **stats(ep, sp, tp, fp, cp)}])
    base.to_csv(RES / "base_compare.csv", index=False)
    d_sold = sp - sc_
    d_turn = tp.sum(1) - tc.sum(1)
    pair = {"sold_diff_mean": round(d_sold.mean(), 3), "sold_diff_p10": float(np.quantile(d_sold, 0.1)),
            "sold_diff_p90": float(np.quantile(d_sold, 0.9)),
            "pack_more_pct": round((d_sold > 0).mean() * 100, 2), "same_pct": round((d_sold == 0).mean() * 100, 2),
            "choice_more_pct": round((d_sold < 0).mean() * 100, 2),
            "turned_diff_mean": round(d_turn.mean(), 3),
            "groups_came_mean": round(cc.sum(1).mean(), 2), "people_came_mean": round((cc * np.arange(5)).sum(1).mean(), 2)}
    pd.DataFrame({"show": np.arange(1, 1001), "groups_came": cc.sum(1)[:1000], "people_came": (cc * np.arange(5)).sum(1)[:1000],
                  "sold_choice": sc_[:1000], "sold_pack": sp[:1000],
                  "turned_choice": tc.sum(1)[:1000], "turned_pack": tp.sum(1)[:1000]}).to_csv(DATA / "shows_first1000.csv", index=False)

    # 確かめ：来る人の多さ×客の選び方（同じ置き方ごとに 1,000公演、同じ来る組を2つの決まりで）
    rows = []
    for di, dem in enumerate([0.9, 1.0, 1.1, 1.3]):
        k2, coin2 = make_groups(np.random.default_rng([SEED, 1, di]), P_ROB, demand=dem)
        p = simulate_pack(k2)
        ps = stats(*p)
        for i, (name, rule, sg) in enumerate([("全員同じ好み（基本）", "best", 0.0), ("好みの振れ2列", "noisy", 2.0),
                                              ("座れる並びからでたらめ", "random", 0.0)]):
            if rule == "random" and dem != 1.1:
                continue
            c = simulate_choice(k2, coin2, rule=rule, sigma=sg, rng=np.random.default_rng([SEED, 100 + i, di]))
            cs = stats(*c[:4], c[4])
            rows.append({"demand_ratio": dem, "choice_way": name,
                         "sold_choice": cs["sold_people_mean"], "sold_pack": ps["sold_people_mean"],
                         "sold_diff_pack_minus_choice": round(float((p[1] - c[1]).mean()), 2),
                         "fill_choice_pct": cs["fill_pct"], "fill_pack_pct": ps["fill_pct"],
                         "turned_choice": cs["turned_groups_mean"], "turned_pack": ps["turned_groups_mean"],
                         "turned_with_seats_left_choice": cs["turned_with_seats_left_mean"],
                         "turned_with_seats_left_pack": ps["turned_with_seats_left_mean"]})
    rob = pd.DataFrame(rows)
    rob.to_csv(RES / "robust.csv", index=False)

    main_json = {"seed": SEED, "shows": P_BASE, "seats": SEATS, "pair": pair,
                 "choice": base.iloc[0].drop("rule").to_dict(), "pack": base.iloc[1].drop("rule").to_dict(),
                 "robust_diff_range_taste2": [float(rob[rob.choice_way == "好みの振れ2列"].sold_diff_pack_minus_choice.min()),
                                              float(rob[rob.choice_way == "好みの振れ2列"].sold_diff_pack_minus_choice.max())],
                 "robust_diff_range_same": [float(rob[rob.choice_way == "全員同じ好み（基本）"].sold_diff_pack_minus_choice.min()),
                                            float(rob[rob.choice_way == "全員同じ好み（基本）"].sold_diff_pack_minus_choice.max())]}
    (RES / "a1535_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    # 図1：座れずに帰った組（大きさ別、席が空いていたのに帰った分と満席で帰った分）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    x = np.arange(4)
    for ax, (i, ttl) in zip(axes, [(0, "客が選ぶ（基本）"), (1, "前の列から端に詰めて案内")]):
        b = base.iloc[i]
        fr = [b[f"turned_with_seats_left_size{s}_mean"] for s in (1, 2, 3, 4)]
        tot = [b[f"turned_size{s}_mean"] for s in (1, 2, 3, 4)]
        full = [t - f for t, f in zip(tot, fr)]
        ax.bar(x, full, 0.6, color=LIGHT, label="満席（残りが組の人数より少ない）で帰った")
        ax.bar(x, fr, 0.6, bottom=full, color=ORANGE, label="空きの数は足りたが並びがなく帰った")
        for xi, t in zip(x, tot):
            ax.text(xi, t, f"{t:g}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(["1人", "2人", "3人", "4人"])
        ax.set_title(f"{ttl}：計{b.turned_groups_mean:g}組")
    axes[0].set_ylabel("座れずに帰った組（10,000公演の平均）")
    axes[0].set_ylim(0, max(base[[f"turned_size{s}_mean" for s in (1, 2, 3, 4)]].max()) * 1.3)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("同じ客が来たときの、座れずに帰った組（組の大きさ別）", fontsize=13)
    fig.tight_layout()
    save(fig, "a1535_turned.png", SRC)

    # 図2：公演ごとの売れた人数の差
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vals, cnts = np.unique(d_sold, return_counts=True)
    ax.bar(vals, cnts / P_BASE * 100, color=BLUE, width=0.8)
    ax.set_xlabel("案内で詰めたときの売れた人数 − 客が選んだときの売れた人数（人）")
    ax.set_ylabel("公演の割合（%）")
    ax.set_title(f"公演ごとの差（10,000公演）：同じ{pair['same_pct']:g}%、詰めたほうが多い{pair['pack_more_pct']:g}%、少ない{pair['choice_more_pct']:g}%",
                 fontsize=11)
    save(fig, "a1535_diff.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    dems = [0.9, 1.0, 1.1, 1.3]
    x = np.arange(len(dems))
    for off, name, col in [(-0.2, "全員同じ好み（基本）", BLUE), (0.2, "好みの振れ2列", ORANGE)]:
        v = [float(rob[(rob.demand_ratio == dm) & (rob.choice_way == name)].sold_diff_pack_minus_choice.iloc[0]) for dm in dems]
        ax.bar(x + off, v, 0.4, color=col, label=f"客の選び方：{name}")
        for xi, vv in zip(x, v):
            ax.text(xi + off, vv, f"{vv:g}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"席の{dm:g}倍" for dm in dems])
    ax.set_xlabel("来る人数の合計の平均")
    ax.set_ylabel("案内で詰めて増えた売れた人数（人、平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("来る人の多さと客の選び方を変えると（1,000公演）")
    save(fig, "a1535_robust.png", SRC)


if __name__ == "__main__":
    main()
