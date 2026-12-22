"""2692 預ける割合が日によって2〜4割と振れると、3割で用意した棚が足りなくなる日は何日に1日あるのか？（荷物の預かり）

企画158の共通の場の作り（iter_field の引く順）を、場面の種2692・1,000日で引き直す（iter_field(seed=2692, days=1000)）。
その日の預ける割合 r_day（一様0.2〜0.4）で、来る人5,000人のうち u_dep < r_day の人が預ける。
「3割で用意した棚」＝1,500個（75棚）。預けた人数が1,500を超えた日を足りない日とする。
比べる式：足りない日の割合＝（割合の振れ×来る人のばらつき）から出る、人数が用意を超える見込み（数値で積分）。
確かめ：用意を1,750・2,000個（と1,500〜2,100個を50個ごと）、割合の振れを2.5〜3.5割（r'＝0.3＋(r_day−0.3)÷2）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, field_check, q_inv, FIELD_EXPECTED, N_VISIT, DEP_P, DAY_P_RANGE,
                    SLOT_PER_DAN, DAN_PER_TANA, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SEED, DAYS8 = 2692, 1000
SRC = "出典：作成者が置いた架空のデータ（記事2692）。企画158の共通の場の作りを場面の種2692で1,000日引き直した"
PREP_MAIN = int(round(N_VISIT * DEP_P))          # 3割で用意した棚：1,500個
PREPS = list(range(1500, 2101, 50))
PER_TANA = SLOT_PER_DAN * DAN_PER_TANA           # 1棚20個


def formula_short(prep, lo, hi, n=N_VISIT, grid=2000):
    """式：その日の割合 r が一様 lo〜hi、人数が r で n 人から決まる（1人ずつ r で預ける）ときに、人数が prep を超える割合"""
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
    k = np.arange(n + 1)
    logc = lf[n] - lf[k] - lf[n - k]
    r = lo + (hi - lo) * (np.arange(grid) + 0.5) / grid
    tot = 0.0
    for rr in r:
        lp = logc + k * math.log(rr) + (n - k) * math.log1p(-rr)
        tot += float(np.exp(lp[k > prep]).sum())
    return tot / grid


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    nd, nd_narrow, rd = [], [], []
    for D in iter_field(seed=SEED, days=DAYS8):
        u = D["u_dep"][:N_VISIT]; r = D["r_day"]
        r2 = 0.3 + (r - 0.3) / 2                    # 振れを2.5〜3.5割にした置き方（同じ乱数）
        nd.append(int((u < r).sum())); nd_narrow.append(int((u < r2).sum())); rd.append(r)
    nd, nd_narrow, rd = np.array(nd), np.array(nd_narrow), np.array(rd)
    print("days", round(time.time() - t0, 1))

    def short_stats(x, prep):
        s = x > prep
        ex = x[s] - prep
        return {"prep": prep, "tana": prep / PER_TANA, "short_days": int(s.sum()), "short_pct": float(100 * s.mean()),
                "one_in_days": float(len(x) / s.sum()) if s.any() else None,
                "excess_mean": float(ex.mean()) if s.any() else 0.0, "excess_max": int(ex.max()) if s.any() else 0,
                "excess_tana_max": int(-(-ex.max() // PER_TANA)) if s.any() else 0}

    by_prep = []
    for p in PREPS:
        a = short_stats(nd, p); b = short_stats(nd_narrow, p)
        by_prep.append({"prep": p, "tana": p / PER_TANA, "short_pct": a["short_pct"], "short_days": a["short_days"],
                        "formula_pct": 100 * formula_short(p, *DAY_P_RANGE),
                        "short_pct_narrow": b["short_pct"], "short_days_narrow": b["short_days"],
                        "formula_pct_narrow": 100 * formula_short(p, 0.25, 0.35),
                        "excess_mean": a["excess_mean"], "excess_max": a["excess_max"]})
    print("formula", round(time.time() - t0, 1))
    for r_ in by_prep:
        r_["gap_pct"] = r_["short_pct"] - r_["formula_pct"]
        r_["gap_pct_narrow"] = r_["short_pct_narrow"] - r_["formula_pct_narrow"]
    fp = {r["prep"]: r for r in by_prep}

    def summ(x):
        return {"mean": float(x.mean()), "sd": float(x.std()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
                "q90": float(q_inv(x, 0.9)), "q99": float(q_inv(x, 0.99)), "min": int(x.min()), "max": int(x.max())}

    # 割合が3割を超えた日（作りどおりの目安）と、人数が1,500を超えた日の食い違い
    r_over = rd > 0.3
    s_main = nd > PREP_MAIN
    out["main"] = {
        "days": DAYS8, "seed": SEED, "prep_main": PREP_MAIN, "tana_main": PREP_MAIN / PER_TANA,
        "n_dep": summ(nd), "r_day": {"mean": float(rd.mean()), "min": float(rd.min()), "max": float(rd.max()),
                                      "over_30_pct": float(100 * r_over.mean())},
        "short_1500": short_stats(nd, PREP_MAIN), "short_1750": short_stats(nd, 1750), "short_2000": short_stats(nd, 2000),
        "formula_pct_1500": fp[1500]["formula_pct"], "formula_pct_1750": fp[1750]["formula_pct"],
        "formula_pct_2000": fp[2000]["formula_pct"],
        "short_but_r_le_30_days": int((s_main & ~r_over).sum()), "not_short_but_r_over_30_days": int((~s_main & r_over).sum()),
        "need_tana_q90": int(-(-int(q_inv(nd, 0.9)) // PER_TANA)), "need_tana_max": int(-(-int(nd.max()) // PER_TANA)),
        "narrow": {"n_dep": summ(nd_narrow), "short_1500": short_stats(nd_narrow, PREP_MAIN),
                   "short_1750": short_stats(nd_narrow, 1750), "short_2000": short_stats(nd_narrow, 2000),
                   "formula_pct_1500": fp[1500]["formula_pct_narrow"], "formula_pct_1750": fp[1750]["formula_pct_narrow"]},
    }
    g = max(by_prep, key=lambda x: abs(x["gap_pct"])); gn = max(by_prep, key=lambda x: abs(x["gap_pct_narrow"]))
    out["main"]["max_abs_gap"] = {"prep": g["prep"], "gap_pct": g["gap_pct"],
                                  "prep_narrow": gn["prep"], "gap_pct_narrow": gn["gap_pct_narrow"]}
    out["by_prep"] = by_prep

    with open(RES / "a2692_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_prep.csv", by_prep)
    wcsv(DATA / "daily_n.csv", [{"day": i + 1, "r_day": float(rd[i]), "n_dep": int(nd[i]), "n_dep_narrow": int(nd_narrow[i])}
                                for i in range(DAYS8)])

    # ---- 図1：1,000日の預けた人数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.arange(900, 2201, 50)
    ax.hist(nd, bins=bins, color=LIGHT, edgecolor="white", label="割合が2〜4割に振れる（主な比べ）")
    ax.hist(nd_narrow, bins=bins, histtype="step", color=GREEN, lw=1.6, label="振れを2.5〜3.5割にした置き方")
    ax.set_ylim(0, 155)
    for p, c, t, yy in [(1500, ORANGE, "1,500個（3割で用意）", 150), (1750, GRAY, "1,750個", 137), (2000, INK, "2,000個", 124)]:
        ax.axvline(p, color=c, lw=1.4, ls="--")
        ax.text(p + 8, yy, t, fontsize=8.5, color=c, va="top")
    ax.set_xlabel("その日に預けた人数"); ax.set_ylabel("日の数（1,000日のうち）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("3割で用意した1,500個を超える日は、ほぼ2日に1日")
    save(fig, "a2692_n_hist.png", SRC + "。来る人5,000人、50人ごとに数えた")

    # ---- 図2：用意した数ごとの足りない日の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xs = [r["prep"] for r in by_prep]
    ax.plot(xs, [r["short_pct"] for r in by_prep], "-o", color=BLUE, ms=4, label="数えた割合（2〜4割に振れる）")
    ax.plot(xs, [r["formula_pct"] for r in by_prep], "x", color=INK, ms=6, label="式の見込み")
    ax.plot(xs, [r["short_pct_narrow"] for r in by_prep], "-s", color=GREEN, ms=4, label="数えた割合（2.5〜3.5割に振れる）")
    for p in (1500, 1750, 2000):
        v = fp[p]["short_pct"]
        ax.text(p + 12, v + 1.5, f"{v:.1f}%", fontsize=8.5, color=BLUE)
    ax.set_xlabel("用意した場所の数（個。20個で1棚）"); ax.set_ylabel("足りない日の割合（%）"); ax.set_ylim(0, 56)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("用意を増やすと足りない日は減るが、振れの幅しだい")
    save(fig, "a2692_short_by_prep.png", SRC + "。足りない日＝預けた人数が用意した数を超えた日")

    # ---- 図3：その日の割合と預けた人数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    sc = nd > PREP_MAIN
    ax.scatter(rd[~sc], nd[~sc], s=6, color=BLUE, alpha=0.6, label="1,500個で足りた日")
    ax.scatter(rd[sc], nd[sc], s=6, color=ORANGE, alpha=0.6, label="足りなかった日")
    ax.axhline(PREP_MAIN, color=GRAY, lw=1, ls="--"); ax.axvline(0.3, color=GRAY, lw=1, ls=":")
    ax.set_xlabel("その日の預ける割合"); ax.set_ylabel("その日に預けた人数")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("足りるかどうかは、ほぼその日の割合が3割を超えるかで決まる")
    save(fig, "a2692_share_vs_n.png", SRC + "。点は1日")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
