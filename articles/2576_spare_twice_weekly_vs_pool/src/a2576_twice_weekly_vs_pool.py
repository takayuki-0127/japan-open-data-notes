"""2576 補充を週1回から週2回にすると、足りない日2%に要る予備は何%減り、1か所にまとめる効き目とくらべてどちらが大きいのか？（予備の置き分け）

企画148の共通の場（場の種2565）。頼む曜日を (0, 3)（日 mod 7 が0と3、間が3日と4日）にした「週2回」と、
週1回のまま1か所にまとめる置き方、両方を入れた置き方を、分けて置く週1回（共通の場）と比べる。
S は式（common.need_S）で決め、シミュレーション（common.short_days、360日を1,000回）で確かめる。
確かめ：届くまで1〜14日、上限1%・5%。場面の乱数（種2576）は使っていない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, need_S, short_rate, short_days, field_check, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, REVIEW, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2576
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
TWICE = (0, 3)


def compare(lead=LEAD, target=TARGET):
    a1 = need_S(MU, lead, REVIEW, target)                  # 分けて・週1回
    a2 = need_S(MU, lead, TWICE, target)                   # 分けて・週2回
    b1 = need_S(MU * N_SITES, lead, REVIEW, target)        # まとめて・週1回
    b2 = need_S(MU * N_SITES, lead, TWICE, target)         # まとめて・週2回
    base = N_SITES * a1
    k1, k2 = protect(lead, REVIEW), protect(lead, TWICE)
    return {"lead": lead, "target_pct": 100 * target, "protect_mean_weekly": float(k1.mean()),
            "protect_mean_twice": float(k2.mean()),
            "S_site_weekly": a1, "S_site_twice": a2, "S_pool_weekly": b1, "S_pool_twice": b2,
            "sep_weekly_total": base, "sep_twice_total": N_SITES * a2,
            "cut_twice_pct": 100 * (1 - N_SITES * a2 / base), "cut_pool_pct": 100 * (1 - b1 / base),
            "cut_both_pct": 100 * (1 - b2 / base), "cut_twice_within_pool_pct": 100 * (1 - b2 / b1),
            "cut_pool_within_twice_pct": 100 * (1 - b2 / (N_SITES * a2)),
            "pool_minus_twice_pt": 100 * (1 - b1 / base) - 100 * (1 - N_SITES * a2 / base),
            "protect_mean_drop": float(k1.mean() - k2.mean()),
            "bigger": "まとめる" if b1 < N_SITES * a2 else ("週2回" if b1 > N_SITES * a2 else "同じ")}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    pool = dem.sum(axis=2)
    c = compare()
    k1, k2 = protect(review=REVIEW), protect(review=TWICE)
    sims = {
        "site_weekly": short_days(dem, c["S_site_weekly"]),
        "site_twice": short_days(dem, c["S_site_twice"], review=TWICE),
        "pool_weekly": short_days(pool, c["S_pool_weekly"]),
        "pool_twice": short_days(pool, c["S_pool_twice"], review=TWICE),
    }
    main_ = dict(c)
    main_.update({
        "protect_weekly": [int(v) for v in k1], "protect_twice": [int(v) for v in k2],
        "rate_formula_pct": {"site_weekly": 100 * short_rate(c["S_site_weekly"], MU),
                             "site_twice": 100 * short_rate(c["S_site_twice"], MU, review=TWICE),
                             "site_twice_S_minus1": 100 * short_rate(c["S_site_twice"] - 1, MU, review=TWICE),
                             "pool_weekly": 100 * short_rate(c["S_pool_weekly"], MU * N_SITES),
                             "pool_twice": 100 * short_rate(c["S_pool_twice"], MU * N_SITES, review=TWICE),
                             "pool_twice_S_minus1": 100 * short_rate(c["S_pool_twice"] - 1, MU * N_SITES, review=TWICE)},
        "rate_sim_pct": {k: 100 * float(v.mean()) for k, v in sims.items()},
        "mean_need_protect_site_weekly": MU * float(k1.mean()), "mean_need_protect_site_twice": MU * float(k2.mean()),
        "buffer_site_weekly": c["S_site_weekly"] - MU * float(k1.mean()),
        "buffer_site_twice": c["S_site_twice"] - MU * float(k2.mean()),
    })
    out["main"] = main_
    wk = []
    d = np.arange(360) % 7
    for w in range(7):
        wk.append({"weekday": w, "protect_weekly": int(k1[w]), "protect_twice": int(k2[w]),
                   "site_weekly_sim_pct": 100 * float(sims["site_weekly"][:, d == w].mean()),
                   "site_twice_sim_pct": 100 * float(sims["site_twice"][:, d == w].mean())})
    out["by_weekday"] = wk
    del sims
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：届くまで1〜14日、上限1%・5% ----
    leads = [compare(lead=L) for L in range(1, 15)]
    out["by_lead"] = leads
    tg = [compare(target=t) for t in (0.01, 0.02, 0.05)]
    out["targets"] = tg
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[c]:.6f}" if isinstance(x[c], float) else str(x[c]) for c in ks) + "\n")
    wcsv(RES / "by_lead.csv", leads)
    wcsv(RES / "targets.csv", tg)
    wcsv(DATA / "protect_by_weekday.csv", wk)
    totals = [{"way": "分けて置く・週1回", "total": c["sep_weekly_total"]},
              {"way": "分けて置く・週2回", "total": c["sep_twice_total"]},
              {"way": "1か所にまとめる・週1回", "total": c["S_pool_weekly"]},
              {"way": "1か所にまとめる・週2回", "total": c["S_pool_twice"]}]
    wcsv(DATA / "totals.csv", totals)

    # ---- 図1：4つの置き方の予備の合計 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [t["total"] for t in totals]
    ax.bar(range(4), vals, color=[GRAY, BLUE, ORANGE, GREEN], width=0.58)
    cuts = [None, c["cut_twice_pct"], c["cut_pool_pct"], c["cut_both_pct"]]
    for i, (v, cu) in enumerate(zip(vals, cuts)):
        ax.text(i, v + 4, f"{v}個" + ("" if cu is None else f"\n（{cu:.2f}%減）"), ha="center", fontsize=9.5)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"分けて置く\n週1回（16×{c['S_site_weekly']}）", f"分けて置く\n週2回（16×{c['S_site_twice']}）",
                        "1か所にまとめる\n週1回", "1か所にまとめる\n週2回"], fontsize=9)
    ax.set_ylim(0, 330); ax.set_ylabel("足りない日2%以下に要る予備の合計（個）")
    ax.set_title("届くまで5日の場では、まとめるほうが週2回より多く減る", fontsize=11.5)
    save(fig, f"a{NO}_totals.png", SRC + "。どれも式で決めた S", y=-0.03)

    # ---- 図2：届くまでの日数と減る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    L = [r["lead"] for r in leads]
    ax.plot(L, [r["cut_twice_pct"] for r in leads], "o-", color=BLUE, ms=4, label="週2回にする（分けて置くまま）")
    ax.plot(L, [r["cut_pool_pct"] for r in leads], "s-", color=ORANGE, ms=4, label="1か所にまとめる（週1回のまま）")
    ax.axvline(LEAD, color=GRAY, ls="--", lw=0.8)
    ax.text(LEAD + 0.15, 2, "共通の場（5日）", color=GRAY, fontsize=8.5)
    ax.set_xticks(L); ax.set_xlabel("頼んでから届くまでの日数")
    ax.set_ylabel("分けて置く週1回からの減り（%）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("届くまで1日では週2回、2日以上ではまとめるほうが多く減る（2〜4日は差が小さい。上限2%）", fontsize=11)
    save(fig, f"a{NO}_cut_by_lead.png", SRC + "。どれも式で決めた S（1拠点の平均1、16拠点、2%）")

    # ---- 図3：曜日ごとの守る日数とシミュレーションの割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(7); h = 0.38
    axes[0].bar(x - h / 2, k1, width=h, color=GRAY, label=f"週1回（平均{k1.mean():.2f}日）")
    axes[0].bar(x + h / 2, k2, width=h, color=BLUE, label=f"週2回（平均{k2.mean():.2f}日）")
    axes[0].set_xticks(x); axes[0].set_xlabel("曜日（日 mod 7）"); axes[0].set_ylabel("守る日数（日）")
    axes[0].set_ylim(0, 14.5); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    axes[0].set_title("頼む日から届いた品で守る日数", fontsize=11)
    axes[1].bar(x - h / 2, [w["site_weekly_sim_pct"] for w in wk], width=h, color=GRAY, label=f"週1回・S＝{c['S_site_weekly']}")
    axes[1].bar(x + h / 2, [w["site_twice_sim_pct"] for w in wk], width=h, color=BLUE, label=f"週2回・S＝{c['S_site_twice']}")
    axes[1].axhline(2, color=GRAY, ls="--", lw=0.9)
    axes[1].set_xticks(x); axes[1].set_xlabel("曜日（日 mod 7）"); axes[1].set_ylabel("1拠点の足りない日の割合（%）")
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper left"); axes[1].set_ylim(0, None)
    axes[1].set_title("曜日ごとの足りない日（シミュレーション）", fontsize=11)
    save(fig, f"a{NO}_by_weekday.png", SRC + "。360日を1,000回、破線は2%", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
