"""2492 すれ違える場所が車1台分の長さしかないと、2台目が来て通路の中で動けなくなる回は30日で何回あるのか？（狭い通路）

企画141の共通の場（場の種2481）：120m の通路・1時間20往復・先に待ち始めた方が先・30日。
すれ違える場所を1か所（60m）に置く。共通の場の作りでは、すれ違える場所に何台でも待てる。
「2台目が来て動けなくなる回」＝simulate_day の bay_second（ある車がすれ違える場所で待ち始めたとき、
そこにすでに待つ車が1台以上いた回。向きは問わない）。30日の合計を数える。そのあとの動き（下がる・抜け出す）は作らない。
確かめ：すれ違える場所2〜6か所（等間隔、全部の場所の合計）、30往復、同じ向きの間3・8秒、
場の種を変える（make_field(seed=249201〜249205)）。この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, arrivals, simulate_day, field_check, FIELD_EXPECTED, DAYS, LENGTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2492）。架空の倉庫の通路、企画141の共通の場（乱数 seed 2481）"


def eq(k, L=LENGTH):
    """k か所を等間隔に置く位置（m）"""
    return [L * (j + 1) / (k + 1) for j in range(k)]


def by_day(field, per_h=20, **kw):
    """日ごとの bay_second と、日ごとの台数・待ち時間の合計"""
    rows = []
    for d, (g, b) in enumerate(arrivals(field, per_h)):
        r = simulate_day(g, b, **kw)
        rows.append({"day": d + 1, "bay_second": int(r["bay_second"]), "cars": int(len(r["wait"])),
                     "mean_wait": float(r["wait"].mean())})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    days = by_day(F, bays=[60])
    r1 = run(F, bays=[60])
    c = np.array([x["bay_second"] for x in days])
    out["main"] = {"bays": [60], "bay_second_30days": int(c.sum()), "check_run_equal": int(r1["bay_second"]) == int(c.sum()),
                   "per_day_mean": float(c.mean()), "per_day_min": int(c.min()), "per_day_max": int(c.max()),
                   "days_zero": int((c == 0).sum()), "max_day": int(np.argmax(c)) + 1,
                   "cars_30days": int(len(r1["wait"])), "per_100_cars": float(100 * c.sum() / len(r1["wait"])),
                   "mean_wait": float(r1["wait"].mean()), "max_wait": int(r1["wait"].max())}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：すれ違える場所の数（等間隔） ----
    byk = []
    for k in range(1, 7):
        r = r1 if k == 1 else run(F, bays=eq(k))
        byk.append({"k": k, "bays_m": "・".join(f"{round(b, 1):g}" for b in eq(k)), "bay_second_30days": int(r["bay_second"]),
                    "per_bay": float(r["bay_second"] / k), "mean_wait": float(r["wait"].mean())})
        print("k", k, round(time.time() - t0, 1))
    out["by_k"] = byk

    # ---- 確かめ：来る量・同じ向きの間・場の種 ----
    rob = [{"variant": "共通の場の20往復・間5秒（主な比べ）", "bay_second_30days": int(c.sum()), "mean_wait": float(r1["wait"].mean()),
            "cars_30days": int(len(r1["wait"]))}]
    for name, fld, l, kw in ([("30往復", F, 30, {}), ("同じ向きの間3秒", F, 20, {"headway": 3}),
                              ("同じ向きの間8秒", F, 20, {"headway": 8})] +
                             [(f"場の種 {2492 * 100 + k}", make_field(2492 * 100 + k), 20, {}) for k in range(1, 6)]):
        r = run(fld, l, bays=[60], **kw)
        rob.append({"variant": name, "bay_second_30days": int(r["bay_second"]), "mean_wait": float(r["wait"].mean()),
                    "cars_30days": int(len(r["wait"]))})
        print(name, round(time.time() - t0, 1))
    for x in rob:
        x["per_100_cars"] = 100 * x["bay_second_30days"] / x["cars_30days"]
    out["robust"] = rob
    out["ratio_30_over_20"] = rob[1]["bay_second_30days"] / rob[0]["bay_second_30days"]
    seeds = [x for x in rob if x["variant"].startswith("場の種")]
    out["seed_range"] = {"min": min(x["bay_second_30days"] for x in seeds), "max": max(x["bay_second_30days"] for x in seeds)}

    # ---- 書き出し ----
    with open(RES / "a2492_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_k.csv", byk)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "bay_second_by_day.csv", days)

    # ---- 図1：日ごとの回数 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(1, DAYS + 1)
    ax.bar(x, c, color=BLUE, width=0.7)
    ax.axhline(c.mean(), color=ORANGE, lw=1.3, ls="--")
    ax.text(DAYS + 0.7, c.mean() + 0.4, f"1日の平均\n{c.mean():.1f}回", color=ORANGE, fontsize=9, va="bottom")
    ax.set_xlim(0.3, DAYS + 4); ax.set_ylim(0, c.max() * 1.2)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("日"); ax.set_ylabel("2台目が待ち始めた回")
    ax.set_title(f"すれ違える場所1か所（60m）では、30日で{c.sum()}回")
    save(fig, "a2492_by_day.png", SRC + "。1時間20往復。すれ違える場所で待ち始めたとき、そこにすでに待つ車がいた回")

    # ---- 図2：すれ違える場所の数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ks = [b["k"] for b in byk]; v = [b["bay_second_30days"] for b in byk]
    ax.bar(ks, v, color=[ORANGE] + [LIGHT] * 5, width=0.6, label="全部の場所の合計")
    ax.plot(ks, [b["per_bay"] for b in byk], "o-", color=INK, ms=5, lw=1, label="1か所あたり")
    for kk, vv, b in zip(ks, v, byk):
        ax.text(kk, vv + 11, f"{vv}回", ha="center", fontsize=9)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}か所" for k in ks])
    ax.set_ylabel("2台目が待ち始めた回（30日）"); ax.set_ylim(0, max(v) * 1.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("すれ違える場所を増やすと、2台目の待つ回は減る")
    save(fig, "a2492_by_k.png", SRC + "。1時間20往復、すれ違える場所は等間隔")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(rob))[::-1]
    vals = [x["bay_second_30days"] for x in rob]
    ax.barh(y, vals, color=[ORANGE] + [LIGHT] * (len(rob) - 1), height=0.6)
    for yi, x in zip(y, rob):
        ax.text(x["bay_second_30days"] + 15, yi, f"{x['bay_second_30days']:,}回（100台あたり{x['per_100_cars']:.2f}回）",
                va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([x["variant"] for x in rob], fontsize=9)
    ax.set_xlim(0, max(vals) * 1.5)
    ax.set_xlabel("2台目が待ち始めた回（30日、すれ違える場所1か所）")
    ax.set_title("来る量を1.5倍にすると、回の数は4倍あまりになる")
    save(fig, "a2492_robust.png", SRC + "。場の種を変えた5通りは場を作り直した")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
