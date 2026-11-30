"""1697 1件の品数を平均の3品と見て1日の道のりを見込むと、品数のばらつきでどれだけずれ、日ごとにどれだけ振れるのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文1組。置き方は品番の順、回り方は通路を全部通り抜ける回り方。
場面9：見込み＝品数がちょうど3の注文だけの1件あたりの道のり（k＝1）×800。実際＝その日の800件の道のりの合計（k＝1）。
日ごとの振れは、場面の乱数（seed 1697、場とは別の生成器）で同じ作り方の20日分を200組作り直して、200組×20日で見る
（品の順位と λ は場の値のまま）。確かめに出る割合の順の置き方。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    layout_by_number, layout_by_score, batch_fifo, per_order_distance, DAYS, PER_DAY, N_ORDERS)

SEED = 1697
SETS = 200
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直しの200組は seed 1697）"


def r4(x):
    return float(round(float(x), 4))


def per_order_k1(ptr, items, aisle, y):
    """k＝1 の1件ごとの道のり"""
    _, tl = per_order_distance(ptr, items, aisle, y, np.arange(len(ptr) - 1))
    return tl


def summ(v):
    v = np.asarray(v, dtype=float)
    return {"mean": r4(v.mean()), "sd": r4(v.std(ddof=1)), "min": r4(v.min()), "max": r4(v.max()),
            "q05": r4(np.quantile(v, 0.05)), "q95": r4(np.quantile(v, 0.95))}


def analyse(tl, lines):
    """見込みと実際：品数ごとの1件の道のり、品数3の見込み、日ごとの実際"""
    f3 = tl[lines == 3].mean()
    est_day = 800 * f3
    day = tl.reshape(-1, PER_DAY).sum(axis=1)
    by_n = []
    for n in range(1, int(lines.max()) + 1):
        sel = lines == n
        if sel.sum():
            by_n.append({"lines": n, "orders": int(sel.sum()), "share_pct": r4(100 * sel.mean()),
                         "per_order_m": r4(tl[sel].mean()), "per_line_m": r4(tl[sel].mean() / n)})
    return f3, est_day, day, by_n


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    a, y = layout_by_number()
    sa, sy = layout_by_score(f["p"])
    lines = np.diff(f["ptr"])

    res = {}
    for lay, (A, Y) in (("number", (a, y)), ("share", (sa, sy))):
        tl = per_order_k1(f["ptr"], f["items"], A, Y)
        f3, est, day, by_n = analyse(tl, lines)
        # 品数の分け方：1件あたりの実際＝Σ（品数 n の割合 × 品数 n の1件の道のり）
        res[lay] = {"tl": tl, "f3": f3, "est": est, "day": day, "by_n": by_n}

    # 200組×20日を作り直す（品の順位と λ は場の値のまま）
    rng = np.random.default_rng(SEED)
    day_rows, set_rows = [], []
    for s in range(SETS):
        ptr, items, qty = gen_orders(rng, f["p"], f["lam"], fast=True)
        ln = np.diff(ptr)
        for lay, (A, Y) in (("number", (a, y)), ("share", (sa, sy))):
            tl = per_order_k1(ptr, items, A, Y)
            f3s = tl[ln == 3].mean()
            day = tl.reshape(-1, PER_DAY).sum(axis=1)
            dl = ln.reshape(-1, PER_DAY).sum(axis=1)
            for d in range(DAYS):
                day_rows.append({"layout": lay, "set": s + 1, "day": d + 1, "lines_sum": int(dl[d]),
                                 "actual_m": r4(day[d])})
            set_rows.append({"layout": lay, "set": s + 1, "lines_mean": r4(ln.mean()), "per_order_m": r4(tl.mean()),
                             "per_order_3lines_m": r4(f3s), "own_est_vs_actual_pct": r4(100 * (800 * f3s / day.mean() - 1))})
    days = pd.DataFrame(day_rows)
    sets = pd.DataFrame(set_rows)
    days.to_csv(DATA / "days_200sets.csv", index=False)
    sets.to_csv(RES / "sets200.csv", index=False)

    out = {"field_check": {"got": got, "all_match": ok}, "seeds": {"field": 1689, "scene": SEED, "sets": SETS}}
    by_n_rows = []
    for lay in ("number", "share"):
        r = res[lay]
        est = r["est"]
        fd = r["day"]
        dd = days[days.layout == lay]
        act = dd.actual_m.to_numpy()
        gap = 100 * (act / est - 1)          # 実際の見込みからのずれ（%）。正なら実際のほうが長い
        mean_f = r["tl"].mean()
        # 品数の割合を場の注文の割合、品数ごとの道のりを場の値に置いた分け方
        by_n = r["by_n"]
        for b in by_n:
            by_n_rows.append({"layout": lay, **b})
        # 品数の平均（3.0114）の所の道のりを、品数2〜3・3〜4 の間の直線で読んだ値（確かめ）
        fn = {b["lines"]: b["per_order_m"] for b in by_n}
        lm = float(lines.mean())
        f_at_mean = fn[3] + (fn[4] - fn[3]) * (lm - 3)
        sel3 = sets[sets.layout == lay]
        out[lay] = {
            "per_order_3lines_m": r4(r["f3"]), "estimate_day_m": r4(est),
            "field_per_order_m": r4(mean_f), "field_day_mean_m": r4(fd.mean()),
            "field_est_over_actual_pct": r4(100 * (est / fd.mean() - 1)),
            "field_days": summ(fd), "field_days_gap_pct": summ(100 * (fd / est - 1)),
            "field_days_below_estimate": int(np.sum(fd < est)),
            "days4000": summ(act), "days4000_gap_pct": summ(gap),
            "days4000_share_below_estimate_pct": r4(100 * np.mean(act < est)),
            "days4000_share_gap_over_3pct_pct": r4(100 * np.mean(np.abs(gap) > 3)),
            "days4000_cv_pct": r4(100 * act.std(ddof=1) / act.mean()),
            "days4000_mean_gap_pct": r4(100 * (act.mean() / est - 1)),
            "corr_day_lines_actual": r4(np.corrcoef(dd.lines_sum, dd.actual_m)[0, 1]),
            "days_lines_over_2400": int(np.sum(dd.lines_sum > 2400)),
            "days_lines_over_2400_share_below_estimate_pct": r4(100 * np.mean(act[dd.lines_sum.to_numpy() > 2400] < est)),
            "per_order_at_mean_lines_linear_m": r4(f_at_mean),
            "sets_own_est_vs_actual_pct": summ(sel3.own_est_vs_actual_pct),
        }
    pd.DataFrame(by_n_rows).to_csv(RES / "by_lines.csv", index=False)

    # 品数ごとの「見込みとの差」の足し合わせ（品番の順）：Σ 割合 ×（品数 n の1件の道のり − 品数3の道のり）
    contrib = []
    f3 = res["number"]["f3"]
    for b in res["number"]["by_n"]:
        contrib.append({"lines": b["lines"], "share_pct": b["share_pct"],
                        "contrib_m_per_order": r4(b["share_pct"] / 100 * (b["per_order_m"] - f3))})
    out["contrib_vs_3lines_number"] = contrib
    out["contrib_sum_m_per_order"] = r4(sum(c["contrib_m_per_order"] for c in contrib))
    out["contrib_sum_exact_m_per_order"] = r4(res["number"]["tl"].mean() - f3)
    out["lines_mean_field"] = r4(lines.mean())
    out["lines_sd_field"] = r4(lines.std(ddof=1))
    out["lines_share_exactly3_pct"] = r4(100 * np.mean(lines == 3))
    with open(RES / "a1697_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：品数ごとの1件の道のり（品番の順、場の注文）
    bn = pd.DataFrame(res["number"]["by_n"])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(bn.lines, bn.per_order_m, color=[BLUE if n == 3 else LIGHT for n in bn.lines], width=0.7)
    for n, v, c in zip(bn.lines, bn.per_order_m, bn.orders):
        ax.text(n, v + 2, f"{v:.4f}\n({c:,}件)", ha="center", fontsize=7)
    ax.axhline(res["number"]["tl"].mean(), color=ORANGE, lw=1.2, ls="--")
    ax.text(10.4, res["number"]["tl"].mean() + 2, f"全件の平均 {res['number']['tl'].mean():.4f}m", color=ORANGE,
            fontsize=8.5, ha="right")
    ax.set_xticks(bn.lines)
    ax.set_ylim(0, 245)
    ax.set_xlabel("1件の品数")
    ax.set_ylabel("1件の道のりの平均（m、1件ずつ取るとき）")
    ax.set_title(f"品数3の注文の道のり {res['number']['f3']:.4f}m は全件の平均より長い")
    save(fig, "a1697_per_order_by_lines.png", SRC)

    # 図2：4,000日の実際の、見込みからのずれ（%）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for lay, col, lab in (("number", BLUE, "品番の順"), ("share", ORANGE, "出る割合の順（確かめ）")):
        est = res[lay]["est"]
        v = 100 * (days[days.layout == lay].actual_m.to_numpy() / est - 1)
        ax.hist(v, bins=np.arange(-12, 4.01, 0.25), color=col, alpha=0.55,
                label=f"{lab}：平均 {r4(v.mean()):+.4f}%、見込みより短い日 {r4(100 * np.mean(v < 0)):.4f}%")
    ax.axvline(0, color=INK, lw=0.9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.text(0.15, ax.get_ylim()[1] * 0.6, "見込みどおり", fontsize=8.5)
    ax.set_xlabel("その日の実際の道のりの、見込み（品数3の1件×800）からのずれ（%）")
    ax.set_ylabel("日の数（200組×20日＝4,000日）")
    ax.set_title("1日の道のりの、見込みからのずれ（4,000日）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1697_day_gap_hist.png", SRC)

    # 図3：その日の品数の合計と実際の道のり（品番の順、4,000日）
    dd = days[days.layout == "number"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(dd.lines_sum, dd.actual_m / 1000, s=4, color=BLUE, alpha=0.35, label="1日（4,000日）")
    ax.axhline(res["number"]["est"] / 1000, color=ORANGE, lw=1.2, ls="--",
               label=f"見込み {res['number']['est'] / 1000:.4f}km")
    ax.axvline(2400, color=GRAY, lw=0.8, ls=":")
    ax.text(2402, ax.get_ylim()[0] + 0.3, "品数3×800＝2,400", fontsize=8, color=GRAY)
    ax.set_xlabel("その日の800件の品数の合計")
    ax.set_ylabel("その日の道のりの合計（km）")
    o = out["number"]
    ax.set_title(f"品数の合計が2,400を超える{o['days_lines_over_2400']:,}日でも、見込みより短い日は"
                 f"{o['days_lines_over_2400_share_below_estimate_pct']:.4f}%", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1697_day_lines_scatter.png", SRC)

    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1)[:6000])
    print("ok", ok, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
