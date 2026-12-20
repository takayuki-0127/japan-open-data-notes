"""2489 30日の平均の待ち時間が24秒でも、いちばん長く待った1回は何分なのか？（狭い通路）

企画141の共通の場（場の種2481）：120m の通路・すれ違える場所なし・1時間20往復・先に待ち始めた方が先・30日。
30日に来た9,575台の待ち時間のうち、いちばん長い1回、99%点・99.9%点、日ごとのいちばん長い待ちを数える。
確かめ：すれ違える場所1か所（60m）、30往復、場の種を変える（make_field(seed=248901〜248905)）。
この場面は場面の乱数を使わない（場面の種2489は、場の種を変える確かめの seed＝2489×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run, field_check, FIELD_EXPECTED, q_inv, DAYS, DAY_SEC,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2489）。架空の倉庫の通路、企画141の共通の場（乱数 seed 2481）"


def summary(r):
    w = r["wait"]; d = r["dir"]; day = r["day"]
    i = int(np.argmax(w))
    day_max = np.array([int(w[day == k].max()) for k in range(DAYS)])
    return {
        "n": int(len(w)), "mean": float(w.mean()), "mean_go": float(w[d == 1].mean()), "mean_back": float(w[d == -1].mean()),
        "max_s": int(w.max()), "max_min": float(w.max() / 60),
        "max_car": {"day": int(day[i]) + 1, "dir": "帰り" if d[i] == -1 else "行き", "arr": int(r["arr"][i]),
                    "stops": int(r["stops"][i])},
        "n_at_max": int((w == w.max()).sum()),
        "p50": int(q_inv(w, 0.5)), "p90": int(q_inv(w, 0.9)), "p99": int(q_inv(w, 0.99)), "p999": int(q_inv(w, 0.999)),
        "share_ge_120": float((w >= 120).mean()), "share_ge_180": float((w >= 180).mean()),
        "share_ge_300": float((w >= 300).mean()), "n_ge_300": int((w >= 300).sum()),
        "max_over_mean": float(w.max() / w.mean()),
        "day_max_mean": float(day_max.mean()), "day_max_min": int(day_max.min()), "day_max_max": int(day_max.max()),
        "day_max": day_max.tolist(),
        "day_mean": [float(w[day == k].mean()) for k in range(DAYS)],
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    base = run(F)
    s = summary(base)
    w = base["wait"]
    # 長い順の10台
    order = np.lexsort((base["arr"], base["day"], -w))[:10]
    top10 = [{"rank": k + 1, "day": int(base["day"][i]) + 1, "dir": "帰り" if base["dir"][i] == -1 else "行き",
              "arr": int(base["arr"][i]), "wait": int(w[i]), "stops": int(base["stops"][i])} for k, i in enumerate(order)]
    out["main"] = s
    out["main"]["top10"] = top10
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    variants = [("共通の場（すれ違える場所なし・20往復）", dict(), None),
                ("すれ違える場所1か所（60m）", dict(bays=[60]), None),
                ("30往復", dict(go_per_h=30), None)]
    variants += [(f"場の種 {2489 * 100 + k}", dict(), 2489 * 100 + k) for k in range(1, 6)]
    for name, kw, seed in variants:
        r = base if (not kw and seed is None) else run(make_field(seed) if seed else F, **kw)
        x = summary(r)
        rob.append({"variant": name, "n": x["n"], "mean": x["mean"], "max_s": x["max_s"], "max_min": x["max_min"],
                    "max_over_mean": x["max_over_mean"], "p99": x["p99"], "p999": x["p999"],
                    "day_max_mean": x["day_max_mean"], "day_max_min": x["day_max_min"], "day_max_max": x["day_max_max"],
                    "share_ge_120": x["share_ge_120"], "max_day": x["max_car"]["day"], "max_dir": x["max_car"]["dir"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob
    seeds = [x for x in rob if x["variant"].startswith("場の種")]
    out["seed_range"] = {"max_s_min": min(x["max_s"] for x in seeds), "max_s_max": max(x["max_s"] for x in seeds),
                         "mean_min": min(x["mean"] for x in seeds), "mean_max": max(x["mean"] for x in seeds),
                         "p99_min": min(x["p99"] for x in seeds), "p99_max": max(x["p99"] for x in seeds),
                         "p999_min": min(x["p999"] for x in seeds), "p999_max": max(x["p999"] for x in seeds)}

    # ---- 書き出し ----
    with open(RES / "a2489_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "top10.csv", top10)
    wcsv(DATA / "day_max_wait.csv", [{"day": k + 1, "max_wait_s": s["day_max"][k], "mean_wait_s": s["day_mean"][k]}
                                     for k in range(DAYS)])
    edges = np.arange(0, 420, 10)
    cnt = np.histogram(w, bins=edges)[0]
    wcsv(DATA / "wait_hist_10s.csv", [{"from_s": int(edges[k]), "to_s": int(edges[k + 1]), "cars": int(cnt[k])}
                                      for k in range(len(cnt))])

    # ---- 図1：待ち時間の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.bar(edges[:-1] + 5, cnt, width=9, color=LIGHT)
    ax.set_yscale("log")
    ax.set_ylim(0.7, cnt.max() * 3)
    marks = [(s["mean"], f"平均 {s['mean']:.1f}秒", INK), (s["p99"], f"99%点 {s['p99']}秒", BLUE),
             (s["p999"], f"99.9%点 {s['p999']}秒", GREEN), (s["max_s"], f"いちばん長い {s['max_s']}秒", ORANGE)]
    for k, (v, lab, c) in enumerate(marks):
        ax.axvline(v, color=c, lw=1.4, ls="--")
        ax.text(v + 4, cnt.max() * (1.6 / (2.2 ** k)), lab, color=c, fontsize=9, va="center")
    ax.set_xlim(0, 420)
    ax.set_xlabel("1台の待ち時間（秒、10秒ごと）"); ax.set_ylabel("台数（目盛りは10倍ごと）")
    ax.set_title("9,575台の待ち時間：ほとんどは短く、長い方に細い裾が伸びる")
    save(fig, "a2489_wait_hist.png", SRC + "。0秒の車も最初の棒に入る")

    # ---- 図2：日ごとのいちばん長い待ち ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(1, DAYS + 1)
    cols = [ORANGE if v == s["max_s"] else BLUE for v in s["day_max"]]
    ax.bar(x, s["day_max"], color=cols, width=0.7, label="その日のいちばん長い待ち")
    ax.plot(x, s["day_mean"], "o", color=INK, ms=3.5, label="その日の平均の待ち")
    ax.axhline(s["day_max_mean"], color=GRAY, lw=1.2, ls="--")
    ax.text(DAYS + 0.7, s["day_max_mean"] + 6, f"いちばん長い待ちの\n30日の平均 {s['day_max_mean']:.1f}秒",
            fontsize=8.5, color=GRAY, va="bottom")
    ax.set_xlim(0.3, DAYS + 6.5); ax.set_ylim(0, s["max_s"] * 1.12)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("日"); ax.set_ylabel("待ち時間（秒）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("どの日も、いちばん長い待ちは平均の何倍にもなる")
    save(fig, "a2489_day_max.png", SRC)

    # ---- 図3：置き方・場の種を変えたときのいちばん長い待ちと平均 ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(rob))[::-1]
    ax.barh(y, [x["max_s"] for x in rob], color=[ORANGE] + [LIGHT] * (len(rob) - 1), height=0.6, label="いちばん長い待ち")
    ax.plot([x["p99"] for x in rob], y, "|", color=BLUE, ms=14, mew=2, label="99%点")
    ax.plot([x["mean"] for x in rob], y, "o", color=INK, ms=5, label="平均")
    for yi, x in zip(y, rob):
        ax.text(x["max_s"] + 8, yi, f"{x['max_s']}秒（平均 {x['mean']:.1f}秒）", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([x["variant"] for x in rob], fontsize=9)
    ax.set_xlim(0, max(x["max_s"] for x in rob) * 1.45)
    ax.set_xlabel("待ち時間（秒）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("いちばん長い待ちは、置き方と乱数で大きく動く")
    save(fig, "a2489_robust.png", SRC + "。場の種を変えた5通りは場を作り直した")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
