"""2548 作物を2種だけにした畑と6種をまぜた畑とで、30日の収穫の合計と日ごとの収穫の振れは、
それぞれどれだけ違うのか？（畑の回し方）

企画146の共通の場（場の種2541）。2種＝C をマス1〜12、F をマス13〜24。6種＝基本の畑（A〜F を4マスずつ）。
毎日来る、上限8、30日。日ごとの振れ＝30日の日ごとの収穫の標準偏差（母標準偏差、ddof=0）。
収穫0の日の数と変動係数（標準偏差÷平均）も並べる。乱数は使わない（作りどおりに1通りに決まる）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, field_check, FIELD_EXPECTED, BASE_PLAN, CROPS, DAYS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2548
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"


def two(c1, c2):
    return [c1] * 12 + [c2] * 12


def stats(plan, label):
    r = base_field(plan)
    dly = r["daily"][0]
    late = dly[12:]
    sd = float(dly.std(ddof=0)); mean = float(dly.mean())
    return {"label": label, "plan": "".join(CROPS[c] for c in plan[::4]) if len(set(plan)) > 2 else
            f"{CROPS[plan[0]]}×12・{CROPS[plan[-1]]}×12",
            "total": int(r["total"][0]), "mean": mean, "sd": sd, "cv": sd / mean,
            "zero_days": int((dly == 0).sum()), "max_day": int(dly.max()),
            "sd_13_30": float(late.std(ddof=0)), "mean_13_30": float(late.mean()),
            "zero_days_13_30": int((late == 0).sum()),
            "by_crop": [int(x) for x in r["by_crop"][0, :6]], "plantings": int(r["plantings"][0].sum()),
            "lost": int(r["lost"][0].sum()), "daily": [int(x) for x in dly]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    s2 = stats(two(2, 5), "2種（C・F）")
    s6 = stats(list(BASE_PLAN), "6種（基本の畑）")
    out["main"] = {"two_CF": s2, "six": s6,
                   "total_diff": s2["total"] - s6["total"], "total_diff_pct": 100 * (s2["total"] / s6["total"] - 1),
                   "sd_ratio": s2["sd"] / s6["sd"], "sd_13_30_ratio": s2["sd_13_30"] / s6["sd_13_30"]}

    # ---- 確かめ：ほかの2種の組、並びを逆にした C・F ----
    pairs = [("A・F", two(0, 5)), ("C・D", two(2, 3)), ("C・E", two(2, 4)), ("B・F", two(1, 5)), ("D・E", two(3, 4)),
             ("F・C（F を先のマス）", two(5, 2))]
    rob = [s2, s6] + [stats(p, f"2種（{n}）") for n, p in pairs]
    out["robust"] = [{k: v for k, v in r.items() if k != "daily"} for r in rob]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", [{k: v for k, v in r.items() if k not in ("daily", "by_crop")} for r in rob])
    wcsv(DATA / "daily.csv", [{"day": d + 1, "two_CF": s2["daily"][d], "six": s6["daily"][d]} for d in range(DAYS)])

    # ---- 図1：日ごとの収穫 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.6), sharex=True, sharey=True)
    d = np.arange(1, DAYS + 1)
    for ax, s, col in [(axes[0], s2, ORANGE), (axes[1], s6, BLUE)]:
        ax.bar(d, s["daily"], color=col, width=0.7)
        ax.axhline(s["mean"], color=INK, lw=0.8, ls="--")
        ax.set_title(f"{s['label']}：合計{s['total']}個、標準偏差{s['sd']:.2f}、収穫0の日{s['zero_days']}日", fontsize=11)
        ax.set_ylabel("その日の収穫（個）")
    axes[0].text(DAYS + 0.6, s2["mean"], "平均", fontsize=8, va="center")
    axes[1].text(DAYS + 0.6, s6["mean"], "平均", fontsize=8, va="center")
    axes[1].set_xlabel("日"); axes[1].set_xlim(0.3, DAYS + 0.7)
    axes[0].set_ylim(0, max(s2["daily"] + s6["daily"]) * 1.12)
    fig.suptitle("2種の畑は合計が多いが、日ごとの収穫は大きく振れる", y=1.01)
    save(fig, f"a{NO}_daily.png", SRC + "。24マス・毎日来る・1日に植えるのは8マスまで・30日")

    # ---- 図2：合計と振れ（組ごと） ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for r in rob:
        main_ = r is s2 or r is s6
        col = ORANGE if r is s2 else (BLUE if r is s6 else GRAY)
        ax.scatter(r["total"], r["sd"], s=60 if main_ else 35, color=col, zorder=3)
        name = r["label"][3:-1] if not main_ else r["label"]
        dx, dy, ha = 6, 0.25, "left"
        if "F・C" in r["label"]:
            dy = 0.55
        if r is s2:
            dy = -0.75
        ax.text(r["total"] + dx, r["sd"] + dy, name, fontsize=8.5, ha=ha, color=INK)
    ax.set_xlabel("30日の収穫の合計（個）"); ax.set_ylabel("日ごとの収穫の標準偏差（個）")
    ax.set_xlim(380, 640); ax.set_ylim(14, 25.5)
    ax.set_title("合計も振れも2種の組で上下する（A・F は6種より振れが小さい）")
    save(fig, f"a{NO}_total_vs_sd.png", SRC + "。2種は先の作物をマス1〜12、後の作物をマス13〜24 に植える")

    # ---- 図3：振れの物差しを並べる ----
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9))
    items = [("標準偏差（30日）", "sd", "{:.2f}"), ("標準偏差（13〜30日）", "sd_13_30", "{:.2f}"),
             ("収穫0の日（30日）", "zero_days", "{:d}日")]
    for ax, (tt, k, fmt) in zip(axes, items):
        v = [s2[k], s6[k]]
        ax.bar([0, 1], v, color=[ORANGE, BLUE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["2種\n（C・F）", "6種"], fontsize=9)
        ax.set_ylim(0, max(v) * 1.2); ax.set_title(tt, fontsize=11)
    fig.suptitle("C・F の2種は、始めの空きを除いても6種より振れが大きい", y=1.03)
    save(fig, f"a{NO}_spread_measures.png", SRC + "。標準偏差は母標準偏差（ddof=0）")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
