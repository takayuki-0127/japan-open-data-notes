"""2376 試すたびに0.3cmずつ越えにくくなるとき、記録がいちばん高くなる刻みは何cmなのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の乱数をそのまま使う。始まり180cm のまま刻みを1〜10cm（整数）にして、
記録−本当の力 b の平均（24人×1,000大会、記録なしは除く）を数え、いちばん高くなる刻みを探す。
疲れ（試すたびに越えにくくなる幅）を0・0.3・0.6cm にして、いちばん高くなる刻みがどう動くかを並べる。
確かめ：疲れ0.1〜0.6cm（0.1cm ごと）、始まり170・190cm、毎回の振れ2cm・4cm
（毎回の振れは場を作り直さずに、共通の場の e（3cm）に 2/3・4/3 を掛けて作る）。
レビューで足した確かめ：場の種 237601〜237605 で場を作り直す（疲れ0.3cm）。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, heights, simulate, field_check, FIELD_EXPECTED, START, TRY_SD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2376
STEPS = list(range(1, 11))
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の跳ぶ競技、共通の場（24人・1,000大会、乱数 seed 2373）"


def curve(b, d, e, fatigue, start=START, label=None):
    rows = []
    for s in STEPS:
        r = simulate(b, d, e, hs=heights(start, s), fatigue=fatigue)
        ok = ~np.isnan(r["rec"])
        rows.append({"variant": label, "fatigue": fatigue, "start": start, "step": s,
                     "rec_minus_b": float((r["rec"] - b)[ok].mean()), "mean_rec": float(r["rec"][ok].mean()),
                     "no_rec": int((~ok).sum()), "att_per_jumper": float(r["att"].mean())})
    i = int(np.argmax([x["rec_minus_b"] for x in rows]))
    srt = sorted(rows, key=lambda x: -x["rec_minus_b"])
    return {"variant": label, "fatigue": fatigue, "start": start, "rows": rows,
            "best_step": rows[i]["step"], "best_rec_minus_b": rows[i]["rec_minus_b"],
            "second_step": srt[1]["step"], "second_rec_minus_b": srt[1]["rec_minus_b"],
            "best_minus_second": srt[0]["rec_minus_b"] - srt[1]["rec_minus_b"]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    main_c = {f: curve(b, d, e, f, label=f"疲れ{f}cm") for f in (0.0, 0.3, 0.6)}
    out["main"] = {f"fatigue{f}": main_c[f] for f in (0.0, 0.3, 0.6)}
    print("main", round(time.time() - t0, 1))

    rob = [main_c[0.0]]
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        rob.append(main_c[f] if f in main_c else curve(b, d, e, f, label=f"疲れ{f}cm"))
    out["by_fatigue"] = [{k: v for k, v in c.items() if k != "rows"} for c in rob]
    print("fatigue", round(time.time() - t0, 1))
    other = []
    for st in (170, 190):
        other.append(curve(b, d, e, 0.3, start=st, label=f"始まり{st}cm"))
    for sd in (2.0, 4.0):
        c = curve(b, d, e * (sd / TRY_SD), 0.3, label=f"毎回の振れ{sd:g}cm")
        c["try_sd"] = sd
        other.append(c)
    out["other_checks"] = other
    print("other", round(time.time() - t0, 1))
    # レビューで足した確かめ：場を作り直す（make_field(seed=記事番号×100＋k)、k＝1〜5、疲れ0.3cm）
    seeds = []
    for k in range(1, 6):
        sd_ = NO * 100 + k
        bb, dd, ee = make_field(seed=sd_)
        c = curve(bb, dd, ee, 0.3, label=f"場の種{sd_}")
        c["seed"] = sd_
        seeds.append(c)
        del bb, dd, ee
    out["by_seed"] = [{k: v for k, v in c.items() if k != "rows"} for c in seeds]
    print("seed", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    allrows = [r for c in rob + other + seeds for r in c["rows"]]
    with open(DATA / "rec_minus_b_by_step.csv", "w", encoding="utf-8") as f:
        ks = list(allrows[0].keys()); f.write(",".join(ks) + "\n")
        for x in allrows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    best = [{k: v for k, v in c.items() if k != "rows"} for c in rob + other + seeds]
    with open(RES / "best_step.csv", "w", encoding="utf-8") as f:
        ks = ["variant", "fatigue", "start", "best_step", "best_rec_minus_b", "second_step", "second_rec_minus_b", "best_minus_second"]
        f.write(",".join(ks) + "\n")
        for x in best:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    # ---- 図1：疲れ0・0.3・0.6 の刻みごとの記録−b ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for f, c in ((0.0, ORANGE), (0.3, BLUE), (0.6, GREEN)):
        cc = main_c[f]
        y = [r["rec_minus_b"] for r in cc["rows"]]
        ax.plot(STEPS, y, "o-", color=c, ms=4.5, label=f"疲れ{f:g}cm（いちばん高い刻み {cc['best_step']}cm）")
        ax.plot(cc["best_step"], cc["best_rec_minus_b"], "o", ms=12, mfc="none", mec=c, mew=2)
        ax.text(cc["best_step"], cc["best_rec_minus_b"] + 0.35, f"{cc['best_rec_minus_b']:+.3f}", ha="center", fontsize=8.5, color=c)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(STEPS); ax.set_xticklabels([f"{s}" for s in STEPS])
    ax.set_xlabel("高さの刻み（cm、始まり180cm）"); ax.set_ylabel("記録−本当の力 の平均（cm）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("疲れが大きいほど、記録がいちばん高くなる刻みは粗い側へ動く")
    save(fig, f"a{NO}_curves_fatigue.png", SRC + "。○がいちばん高い刻み。24人×1,000大会の平均（記録なしは除く）")

    # ---- 図2：疲れ0〜0.6cm ごとの、いちばん高くなる刻み ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    fx = [c["fatigue"] for c in rob]; by = [c["best_step"] for c in rob]
    ax.plot(fx, by, "o-", color=BLUE)
    for x0, y0, c in zip(fx, by, rob):
        ax.text(x0, y0 + 0.25, f"{y0}cm", ha="center", fontsize=9)
    ax.set_xticks(fx); ax.set_xticklabels([f"{x:g}" for x in fx])
    ax.set_yticks(range(0, 8)); ax.set_ylim(0, 7.5)
    ax.set_xlabel("試すたびに越えにくくなる幅（cm）"); ax.set_ylabel("記録がいちばん高くなる刻み（cm）")
    ax.set_title("いちばん高くなる刻みは、疲れの幅で2cm から5cm まで動く")
    save(fig, f"a{NO}_best_step_by_fatigue.png", SRC + "。刻みは1〜10cm の整数で探した")

    # ---- 図3：確かめ（始まり・毎回の振れ） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for c, col, mk in ((main_c[0.3], INK, "o"), (other[0], ORANGE, "s"), (other[1], GREEN, "^"), (other[2], LIGHT, "v"), (other[3], BLUE, "D")):
        y = [r["rec_minus_b"] for r in c["rows"]]
        lab = "共通の場（始まり180cm・振れ3cm）" if c is main_c[0.3] else c["variant"]
        ax.plot(STEPS, y, marker=mk, color=col, ms=4.5, label=f"{lab}：{c['best_step']}cm")
        ax.plot(c["best_step"], c["best_rec_minus_b"], "o", ms=11, mfc="none", mec=col, mew=1.8)
    ax.set_xticks(STEPS)
    ax.set_xlabel("高さの刻み（cm）"); ax.set_ylabel("記録−本当の力 の平均（cm）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", title="疲れ0.3cm、いちばん高い刻み", title_fontsize=8.5)
    ax.set_title("始まりと毎回の振れを変えても、いちばん高い刻みは3〜4cm")
    save(fig, f"a{NO}_checks.png", SRC + "。毎回の振れ2・4cm は共通の場の振れに2/3・4/3 を掛けて作った")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
