"""2545 1日に植えられる上限が8マスで24マスを埋めるのに3日かかるとき、早く育つ作物から植えるのと
遅い作物から植えるのとで、30日の収穫はどれだけ違うのか？（畑の回し方）

企画146の共通の場（場の種2541）の基本の畑（マス1〜4 が A … 21〜24 が F、早く育つ順）と、
逆の並び（マス1〜4 が F … 21〜24 が A、遅い順）を、毎日来る・上限8・30日で回して比べる。
植える順はマスの番号順（共通の場のとおり）。乱数は使わない（作りどおりに1通りに決まる）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (base_field, field_check, FIELD_EXPECTED, BASE_PLAN, CROPS, DAYS, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2545
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画146の共通の場の基本の畑と、作物の並びを逆にした畑"
FAST = BASE_PLAN                                   # 早く育つ順（A→F）
SLOW = np.repeat(np.arange(6)[::-1], 4)            # 遅い順（F→A）


def run(plan, **kw):
    r = base_field(plan, **kw)
    days = kw.get("days", DAYS)
    # 日ごとの植えた回数（作物ごと）：d 日目で打ち切った畑の植えた回数の差
    cum_pl = []
    for d in range(1, days + 1):
        kw2 = dict(kw); kw2["days"] = d
        cum_pl.append(base_field(plan, **kw2)["plantings"][0, :6])
    cum_pl = np.array(cum_pl)
    per_day = np.diff(np.vstack([np.zeros(6, int), cum_pl]), axis=0)
    return {"total": int(r["total"][0]), "daily": [int(x) for x in r["daily"][0]],
            "cum": [int(x) for x in r["cum"][0]],
            "by_crop": [int(x) for x in r["by_crop"][0, :6]],
            "plantings": [int(x) for x in r["plantings"][0, :6]],
            "plantings_total": int(r["plantings"][0].sum()),
            "lost": int(r["lost"][0].sum()),
            "harvests_by_tile": [int(x) for x in r["harvests"][0]],
            "plantings_per_day_by_crop": per_day.tolist()}


def pct(a, b):
    return 100 * (a / b - 1)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 主：上限8・毎日・30日 ----
    f, s = run(FAST), run(SLOW)
    out["main"] = {
        "fast_first": f, "slow_first": s,
        "diff_fast_minus_slow": f["total"] - s["total"],
        "diff_pct_fast_over_slow": pct(f["total"], s["total"]),
        "by_crop_diff_fast_minus_slow": [a - b for a, b in zip(f["by_crop"], s["by_crop"])],
        "cum_day10": {"fast": f["cum"][9], "slow": s["cum"][9]},
    }

    # ---- 確かめ：上限・来方・日数 ----
    rob = []
    for name, kw in [("上限4", dict(plant_cap=4)), ("上限6", dict(plant_cap=6)),
                     ("上限8（主）", dict()), ("上限12", dict(plant_cap=12)), ("上限24", dict(plant_cap=24)),
                     ("2日に1回（奇数日）・上限8", dict(vtype=1, offset=0)),
                     ("40日・上限8", dict(days=40))]:
        a = base_field(FAST, **kw); b = base_field(SLOW, **kw)
        ta, tb = int(a["total"][0]), int(b["total"][0])
        rob.append({"variant": name, "fast_total": ta, "slow_total": tb, "diff": ta - tb,
                    "diff_pct": pct(ta, tb),
                    "fast_plantings": int(a["plantings"][0].sum()), "slow_plantings": int(b["plantings"][0].sum()),
                    "fast_cum_day10": int(a["cum"][0, 9]), "slow_cum_day10": int(b["cum"][0, 9]),
                    **{f"fast_{CROPS[c]}": int(a["by_crop"][0, c]) for c in range(6)},
                    **{f"slow_{CROPS[c]}": int(b["by_crop"][0, c]) for c in range(6)}})
    out["robust"] = rob
    # 上限を1〜24で並べる（図2）
    caps = []
    for cap in range(1, 25):
        a = base_field(FAST, plant_cap=cap); b = base_field(SLOW, plant_cap=cap)
        caps.append({"plant_cap": cap, "fast_total": int(a["total"][0]), "slow_total": int(b["total"][0]),
                     "diff": int(a["total"][0] - b["total"][0])})
    out["by_cap"] = caps

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_cap.csv", caps)
    days_rows = [{"day": d + 1, "fast_daily": f["daily"][d], "slow_daily": s["daily"][d],
                  "fast_cum": f["cum"][d], "slow_cum": s["cum"][d],
                  "fast_plantings": int(sum(f["plantings_per_day_by_crop"][d])),
                  "slow_plantings": int(sum(s["plantings_per_day_by_crop"][d])),
                  "fast_plant_A": f["plantings_per_day_by_crop"][d][0],
                  "slow_plant_A": s["plantings_per_day_by_crop"][d][0]} for d in range(DAYS)]
    wcsv(DATA / "daily.csv", days_rows)

    # ---- 図1：累計の動き ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    d = np.arange(1, DAYS + 1)
    ax.plot(d, f["cum"], color=BLUE, lw=2, label=f"早く育つ順（A→F）　30日で{f['total']}個")
    ax.plot(d, s["cum"], color=ORANGE, lw=2, label=f"遅い順（F→A）　30日で{s['total']}個")
    ax.axvline(10, color=GRAY, lw=0.8, ls=":")
    ax.text(16, 40, f"10日目までの累計\n早く育つ順 {f['cum'][9]}個\n遅い順 {s['cum'][9]}個", fontsize=8.5, color=INK)
    ax.set_xlim(1, DAYS); ax.set_ylim(0, None)
    ax.set_xlabel("日"); ax.set_ylabel("収穫の累計（個）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("上限8マスでは、途中は抜きつ抜かれつで、30日では早く育つ順が12個多い")
    save(fig, f"a{NO}_cum.png", SRC + "。毎日来る・1日に植えるのは8マスまで")

    # ---- 図2：上限ごとの30日の合計 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cc = [c["plant_cap"] for c in caps]
    ax.plot(cc, [c["fast_total"] for c in caps], "o-", color=BLUE, ms=4, label="早く育つ順（A→F）")
    ax.plot(cc, [c["slow_total"] for c in caps], "s-", color=ORANGE, ms=4, label="遅い順（F→A）")
    ax.axvline(8, color=GRAY, lw=0.8, ls=":")
    ax.text(8.3, 60, "上限8（主）", fontsize=8.5, color=INK)
    ax.set_xlim(0.5, 24.5); ax.set_ylim(0, None); ax.set_xticks([1, 4, 6, 8, 12, 16, 20, 24])
    ax.set_xlabel("1日に植えられる上限（マス）"); ax.set_ylabel("30日の収穫の合計（個）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("上限が小さいと向きが入れかわり、遅い順が多くなる")
    save(fig, f"a{NO}_by_cap.png", SRC + "。毎日来る・30日")

    # ---- 図3：作物ごとの30日の収穫 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(6)
    ax.bar(x - 0.2, f["by_crop"], width=0.38, color=BLUE, label="早く育つ順（A→F）")
    ax.bar(x + 0.2, s["by_crop"], width=0.38, color=ORANGE, label="遅い順（F→A）")
    for xi, a, b in zip(x, f["by_crop"], s["by_crop"]):
        ax.text(xi - 0.2, a + 1.5, str(a), ha="center", fontsize=8.5)
        ax.text(xi + 0.2, b + 1.5, str(b), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{CROPS[c]}" for c in range(6)])
    ax.set_xlabel("作物"); ax.set_ylabel("30日の収穫（個、4マスずつ）")
    ax.set_ylim(0, max(f["by_crop"] + s["by_crop"]) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("差は A だけ（遅い順では A のマスが後回しになる）")
    save(fig, f"a{NO}_by_crop.png", SRC + "。毎日来る・上限8・30日")
    print("done", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
