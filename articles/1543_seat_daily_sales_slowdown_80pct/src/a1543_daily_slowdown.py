"""1543 埋まり率が8割を過ぎて1日に売れる席が減るのを、買いたい人が減ったと読むと、どれだけ鈍って見えるか（架空のデータ）

共通の場（企画62）のホール・組・来る組の数・席の選び方・売り出しの日付をそのまま使う。
売り出しは30日間。来る組の数の平均は、初日に2割、2〜30日目は残りの8割を29日で同じ割合（毎日同じ）。
日ごとの組の数はその平均で振れる。座れる並びがない組は買わずに帰り、売れた記録には残らない。
"""
import json, time
import numpy as np
import pandas as pd
from numba import njit
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import ROWS, COLS, BLOCKS, DPRE, CENTER_W, PEOPLE, SIZES, PROBS, best_run, place, empty_seats

SEED = 1543
N_REP = 10000
N_REP_ROB = 2000       # 確かめは計算の時間のため2,000回（共通の場から変えた所）
DAYS = 30
BINS = np.array([0, 50, 60, 70, 80, 85, 90, 95, 100.01])
SRC = "出典：架空のホールの指定席（作成者が置いた組・席の点・日ごとの来る組からの乱数、seed 1543）"


def make_days(rng, n_rep, people, sizes, probs):
    lam = people / float((sizes * probs).sum())
    mean_day = np.r_[0.2 * lam, np.full(DAYS - 1, 0.8 * lam / (DAYS - 1))]
    n = rng.poisson(mean_day, size=(n_rep, DAYS))
    off = np.concatenate([[0], np.cumsum(n.ravel())]).astype(np.int64)
    g = rng.choice(sizes, size=int(off[-1]), p=probs).astype(np.int64)
    u = rng.random(g.shape[0])
    return g, u, off, mean_day


@njit(cache=False)
def simulate(g, u, off, n_rep, days, blocks, dpre, cw):
    arr_p = np.zeros((n_rep, days))
    arr_g = np.zeros((n_rep, days))
    sold = np.zeros((n_rep, days))
    away_frag = np.zeros((n_rep, days))      # 席の数は足りるのに並びがなくて帰った組
    away_short = np.zeros((n_rep, days))     # 残りの席の数が組の人数より少なくて帰った組
    away_frag_p = np.zeros((n_rep, days))
    away_short_p = np.zeros((n_rep, days))
    fill0 = np.zeros((n_rep, days))          # その日の初めの埋まり率
    first_away = np.full(n_rep, -1.0)        # 初めて座れずに帰る組が出たときの埋まり率
    occ = np.zeros((ROWS, COLS), dtype=np.int64)
    for i in range(n_rep):
        occ[:, :] = 0
        filled = 0
        for d in range(days):
            fill0[i, d] = filled / 600.0
            q = i * days + d
            for j in range(off[q], off[q + 1]):
                k = g[j]
                arr_p[i, d] += k
                arr_g[i, d] += 1
                pos = best_run(occ, k, u[j], blocks, dpre, cw)
                if pos < 0:
                    if first_away[i] < 0:
                        first_away[i] = filled / 600.0
                    if 600 - filled >= k:
                        away_frag[i, d] += 1
                        away_frag_p[i, d] += k
                    else:
                        away_short[i, d] += 1
                        away_short_p[i, d] += k
                    continue
                place(occ, pos, k, 1)
                filled += k
                sold[i, d] += k
    return arr_p, arr_g, sold, away_frag, away_short, away_frag_p, away_short_p, fill0, first_away


def run(rng, people, sizes, probs, n_rep):
    g, u, off, mean_day = make_days(rng, n_rep, people, sizes, probs)
    out = simulate(g, u, off, n_rep, DAYS, BLOCKS, DPRE, CENTER_W)
    return out, g, off


def by_bin(out):
    arr_p, arr_g, sold, af, ash, afp, ashp, fill0, fa = out
    f = 100 * fill0[:, 1:].ravel()                    # 2〜30日目（来る組の平均が毎日同じ日）
    idx = np.digitize(f, BINS) - 1
    rows = []
    for b in range(len(BINS) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        ap, s = arr_p[:, 1:].ravel()[m].sum(), sold[:, 1:].ravel()[m].sum()
        rows.append({"fill_from_pct": BINS[b], "fill_to_pct": min(BINS[b + 1], 100),
                     "days": int(m.sum()),
                     "arrived_people_per_day": round(ap / m.sum(), 2),
                     "sold_seats_per_day": round(s / m.sum(), 2),
                     "sold_over_arrived_pct": round(100 * s / ap, 2),
                     "away_frag_people_pct": round(100 * afp[:, 1:].ravel()[m].sum() / ap, 2),
                     "away_short_people_pct": round(100 * ashp[:, 1:].ravel()[m].sum() / ap, 2),
                     "away_groups_per_day": round((af[:, 1:].ravel()[m].sum() + ash[:, 1:].ravel()[m].sum()) / m.sum(), 3)})
    return pd.DataFrame(rows)


def split80(out, th=0.8):
    """2〜30日目を、その日の初めの埋まり率が8割未満の日と8割以上の日に分ける"""
    arr_p, arr_g, sold, af, ash, afp, ashp, fill0, fa = out
    f = fill0[:, 1:].ravel()
    ap, s = arr_p[:, 1:].ravel(), sold[:, 1:].ravel()
    afp_, ashp_ = afp[:, 1:].ravel(), ashp[:, 1:].ravel()
    lo, hi = f < th, f >= th
    r = {}
    for nm, m in (("below", lo), ("above", hi)):
        r[nm] = {"days_share_pct": round(100 * m.mean(), 2),
                 "arrived_people_per_day": round(ap[m].mean(), 2) if m.any() else None,
                 "sold_seats_per_day": round(s[m].mean(), 2) if m.any() else None,
                 "sold_over_arrived_pct": round(100 * s[m].sum() / ap[m].sum(), 2) if m.any() else None,
                 "away_frag_people_pct": round(100 * afp_[m].sum() / ap[m].sum(), 2) if m.any() else None,
                 "away_short_people_pct": round(100 * ashp_[m].sum() / ap[m].sum(), 2) if m.any() else None}
    if hi.any() and lo.any():
        r["sold_drop_pct"] = round(100 * (1 - r["above"]["sold_seats_per_day"] / r["below"]["sold_seats_per_day"]), 2)
        r["arrived_change_pct"] = round(100 * (r["above"]["arrived_people_per_day"] / r["below"]["arrived_people_per_day"] - 1), 2)
    # 8割を初めて超えた日（その日の終わりで）
    fill_end = np.c_[fill0[:, 1:], (fill0[:, -1] * 600 + sold[:, -1]) / 600]
    reach = (fill_end >= th)
    day = np.where(reach.any(axis=1), reach.argmax(axis=1) + 1, 0)
    r["reach_share_pct"] = round(100 * reach.any(axis=1).mean(), 2)
    r["reach_day_median"] = float(np.median(day[day > 0])) if (day > 0).any() else None
    r["final_fill_pct"] = round(100 * fill_end[:, -1].mean(), 2)
    v = fa[fa >= 0]
    r["first_away_share_pct"] = round(100 * (fa >= 0).mean(), 2)
    r["first_away_fill_median_pct"] = round(100 * float(np.median(v)), 2) if v.size else None
    r["first_away_fill_p10_pct"] = round(100 * float(np.quantile(v, 0.1)), 2) if v.size else None
    r["first_away_fill_p90_pct"] = round(100 * float(np.quantile(v, 0.9)), 2) if v.size else None
    return r


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out, g, off = run(rng, PEOPLE, SIZES, PROBS, N_REP)
    arr_p, arr_g, sold, af, ash, afp, ashp, fill0, fa = out
    daily = pd.DataFrame({"day": np.arange(1, DAYS + 1),
                          "arrived_people": np.round(arr_p.mean(0), 2),
                          "arrived_groups": np.round(arr_g.mean(0), 3),
                          "sold_seats": np.round(sold.mean(0), 2),
                          "away_frag_people": np.round(afp.mean(0), 2),
                          "away_short_people": np.round(ashp.mean(0), 2),
                          "fill_start_pct": np.round(100 * fill0.mean(0), 2),
                          "fill_end_pct": np.round(100 * (fill0.mean(0) + sold.mean(0) / 600), 2)})
    daily.to_csv(RES / "by_day.csv", index=False)
    bins = by_bin(out)
    bins.to_csv(RES / "by_fill.csv", index=False)
    base = split80(out)

    # 確かめ：来る人の多さ × 組の人数の割合
    mixes = {"基本（1人25%・2人45%・3人10%・4人20%）": PROBS,
             "大きい組が多い（1人15%・2人35%・3人10%・4人40%）": np.array([0.15, 0.35, 0.10, 0.40]),
             "1人と2人だけ（1人40%・2人60%）": np.array([0.40, 0.60, 0.0, 0.0])}
    rob = []
    for mi, (mn, pr) in enumerate(mixes.items()):
        for mult in (0.9, 1.1, 1.3, 1.5):
            if mi == 0 and mult == 1.1:
                r = base
            else:
                o, _, _ = run(np.random.default_rng(SEED + 10 * mi + int(mult * 10)), 600 * mult, SIZES, pr, N_REP_ROB)
                r = split80(o)
            rob.append({"mix": mn, "people_over_seats": mult,
                        "reach80_share_pct": r["reach_share_pct"], "reach80_day_median": r["reach_day_median"],
                        "sold_per_day_below80": r["below"]["sold_seats_per_day"],
                        "sold_per_day_above80": r["above"]["sold_seats_per_day"],
                        "arrived_per_day_below80": r["below"]["arrived_people_per_day"],
                        "arrived_per_day_above80": r["above"]["arrived_people_per_day"],
                        "sold_drop_pct": r.get("sold_drop_pct"),
                        "sold_over_arrived_above80_pct": r["above"]["sold_over_arrived_pct"],
                        "away_frag_above80_pct": r["above"]["away_frag_people_pct"],
                        "away_short_above80_pct": r["above"]["away_short_people_pct"],
                        "first_away_fill_median_pct": r["first_away_fill_median_pct"],
                        "final_fill_pct": r["final_fill_pct"]})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    main_json = {"seed": SEED, "n_rep": N_REP, "n_rep_robust": N_REP_ROB, "days": DAYS, "people_mean": PEOPLE,
                 "groups_per_day_2to30": round(float(arr_g[:, 1:].mean()), 3),
                 "people_per_day_2to30": round(float(arr_p[:, 1:].mean()), 2),
                 "people_day1": round(float(arr_p[:, 0].mean()), 2),
                 "split80": base,
                 "robust_sold_drop_min_pct": float(rob.sold_drop_pct.min()), "robust_sold_drop_max_pct": float(rob.sold_drop_pct.max()),
                 "robust_frag_above80_min_pct": float(rob.away_frag_above80_pct.min()), "robust_frag_above80_max_pct": float(rob.away_frag_above80_pct.max())}
    with open(RES / "a1543_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # データ：1公演目の日ごと
    pd.DataFrame({"day": np.arange(1, DAYS + 1), "arrived_groups": arr_g[0].astype(int), "arrived_people": arr_p[0].astype(int),
                  "sold_seats": sold[0].astype(int), "away_groups": (af[0] + ash[0]).astype(int),
                  "fill_start_pct": np.round(100 * fill0[0], 2)}).to_csv(DATA / "perf1_by_day.csv", index=False)
    figures(daily, bins, rob)
    print("done", round(time.time() - t0, 1), "sec")


def figures(daily, bins, rob):
    # 図1：日ごとの来た人と売れた席（2〜30日目）
    d = daily[daily.day >= 2]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    ax.bar(d.day, d.sold_seats, color=BLUE, label="売れた席（記録に残る）", width=0.75)
    ax.plot(d.day, d.arrived_people, color=INK, marker="o", ms=3, lw=1.5, label="来た組の人数（記録に残らない）")
    ax.set_ylim(0, max(d.arrived_people.max(), d.sold_seats.max()) * 1.35)
    ax.set_xlabel("売り出しの日（2〜30日目。来る組の平均は毎日同じ）")
    ax.set_ylabel("1日あたり（人・席、1万公演の平均）")
    ax2 = ax.twinx()
    ax2.plot(d.day, d.fill_end_pct, color=ORANGE, lw=1.5, ls="--", label="その日の終わりの埋まり率")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("埋まり率（%）", color=ORANGE)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=False, loc="upper left", ncol=1)
    ax.set_title("1万公演の平均：来る組は毎日同じでも、売れる席は終わりにかけて減る")
    save(fig, "a1543_daily.png", SRC)

    # 図2：その日の初めの埋まり率ごとの、来た人のうち売れた割合と帰った理由
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    lab = [f"{int(a)}〜{int(b)}%" if a > 0 else f"{int(b)}%未満" for a, b in zip(bins.fill_from_pct, bins.fill_to_pct)]
    x = np.arange(len(bins))
    ax.bar(x, bins.sold_over_arrived_pct, color=BLUE, label="売れた")
    ax.bar(x, bins.away_frag_people_pct, bottom=bins.sold_over_arrived_pct, color=ORANGE, label="席は足りるのに並びがなく帰った")
    ax.bar(x, bins.away_short_people_pct, bottom=bins.sold_over_arrived_pct + bins.away_frag_people_pct, color=GRAY, label="残りの席が人数より少なく帰った")
    for i in range(len(bins)):
        ax.text(x[i], bins.sold_over_arrived_pct[i] / 2, f"{bins.sold_over_arrived_pct[i]:.2f}", ha="center", color="white", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_xlabel("その日の初めの埋まり率（2〜30日目）")
    ax.set_ylabel("来た組の人数のうちの割合（%）")
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("埋まり率ごとの、来た人のうち売れた割合")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    save(fig, "a1543_by_fill.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    cols = [BLUE, ORANGE, GREEN]
    mixes = list(dict.fromkeys(rob["mix"]))
    w = 0.26
    mults = sorted(rob.people_over_seats.unique())
    for mi, mn in enumerate(mixes):
        q = rob[rob["mix"] == mn].set_index("people_over_seats").loc[mults]
        xs = np.arange(len(mults)) + (mi - 1) * w
        ax.bar(xs, q.sold_drop_pct, w, color=cols[mi], label=mn)
        for xx, v in zip(xs, q.sold_drop_pct):
            ax.text(xx, v + 1, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(mults)))
    ax.set_xticklabels([f"席の{m:g}倍" for m in mults])
    ax.set_xlabel("来る組の人数の合計（平均）")
    ax.set_ylabel("8割を過ぎた日の、1日に売れる席の減り（%）")
    ax.set_ylim(0, 100)
    ax.set_title("来る人の多さと組の人数の割合を変えた確かめ")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    save(fig, "a1543_robust.png", SRC)


if __name__ == "__main__":
    main()
