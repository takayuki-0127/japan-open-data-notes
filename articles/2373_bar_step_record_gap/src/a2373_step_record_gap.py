"""2373 高さの刻みを2cmから5cmにすると、記録は本当に越えられる高さより平均何cm低く出るのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の乱数をそのまま使う。始まり180cm のまま、刻みを2cm と5cm にして、
記録−本当の力 b の平均（24人×1,000回、記録なしは除く）を、疲れ0.3cm（共通の場）と疲れ0 で数える。
疲れ0 の差を「刻みの丸めの分」、疲れ0.3cm と疲れ0 の差を「疲れの分」として分ける。
確かめ：刻み1〜6cm、始まり175・185cm、場の種を変える（make_field(seed=237301〜237305)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2373×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, heights, simulate, field_check, FIELD_EXPECTED, START, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2373
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の跳ぶ競技、共通の場（24人・1,000大会、乱数 seed 2373）"


def measure(b, d, e, step, fatigue, start=START):
    r = simulate(b, d, e, hs=heights(start, step), fatigue=fatigue)
    ok = ~np.isnan(r["rec"])
    gap = (r["rec"] - b)[ok]
    # 記録の高さを越えた試しが、その大会で何回目（0始まり）だったか：
    # 記録のあとの失敗＝fails−fail_to_rec なので、k_rec＝att−(fails−fail_to_rec)−1
    k_rec = (r["att"] - (r["fails"] - r["fail_to_rec"]) - 1)[ok]
    return {"step": step, "fatigue": fatigue, "start": start,
            "rec_minus_b": float(gap.mean()), "rec_minus_b_q10": float(q_inv(gap, 0.1)), "rec_minus_b_q90": float(q_inv(gap, 0.9)),
            "mean_rec": float(r["rec"][ok].mean()), "no_rec": int((~ok).sum()),
            "att_per_jumper": float(r["att"].mean()), "k_at_rec_try": float(k_rec.mean()),
            "fatigue_at_rec_try_cm": float(fatigue * k_rec.mean())}


def split(rows):
    """刻み2cm と5cm の差を、丸めの分（疲れ0）と疲れの分に分ける"""
    g = {(x["step"], x["fatigue"]): x["rec_minus_b"] for x in rows}
    f = [x for x in {k[1] for k in g} if x > 0][0]
    return {"fatigue": f,
            "step2_fat": g[(2, f)], "step5_fat": g[(5, f)], "step2_nofat": g[(2, 0.0)], "step5_nofat": g[(5, 0.0)],
            "diff_5_minus_2_fat": g[(5, f)] - g[(2, f)],
            "diff_5_minus_2_nofat_rounding": g[(5, 0.0)] - g[(2, 0.0)],
            "fatigue_cost_step2": g[(2, f)] - g[(2, 0.0)], "fatigue_cost_step5": g[(5, f)] - g[(5, 0.0)],
            "diff_5_minus_2_fatigue_part": (g[(5, f)] - g[(5, 0.0)]) - (g[(2, f)] - g[(2, 0.0)])}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    # ---- 主な比べ：刻み2cm・5cm × 疲れ0.3・0 ----
    main_rows = [measure(b, d, e, s, f) for f in (0.3, 0.0) for s in (2, 5)]
    out["main"] = {"rows": main_rows, "split": split(main_rows),
                   "half_step_guide": {"step2": 1.0, "step5": 2.5, "diff": 1.5}}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：刻み1〜6cm ----
    by_step = [measure(b, d, e, s, f) for f in (0.3, 0.0) for s in range(1, 7)]
    out["by_step"] = by_step
    # ---- 確かめ2：始まり175・185cm ----
    by_start = []
    for st in (175, 185):
        rows = [measure(b, d, e, s, f, start=st) for f in (0.3, 0.0) for s in (2, 5)]
        by_start.append({"start": st, "rows": rows, "split": split(rows)})
    out["by_start"] = by_start
    print("start", round(time.time() - t0, 1))
    # ---- 確かめ3：場の種を変える ----
    by_seed = []
    for k in range(1, 6):
        seed = NO * 100 + k
        bb, dd, ee = make_field(seed=seed)
        rows = [measure(bb, dd, ee, s, f) for f in (0.3, 0.0) for s in (2, 5)]
        by_seed.append({"seed": seed, "rows": rows, "split": split(rows)})
        del bb, dd, ee
    out["by_seed"] = by_seed
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "main_step2_step5.csv", main_rows)
    wcsv(RES / "robust_split.csv",
         [dict(variant="共通の場（始まり180cm、seed 2373）", **out["main"]["split"])]
         + [dict(variant=f"始まり{x['start']}cm", **x["split"]) for x in by_start]
         + [dict(variant=f"場の種{x['seed']}", **x["split"]) for x in by_seed])
    wcsv(DATA / "rec_minus_b_by_step.csv", by_step)

    # ---- 図1：2×2 の記録−b ----
    sp = out["main"]["split"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.array([0, 1]); w = 0.36
    v_f = [sp["step2_fat"], sp["step5_fat"]]; v_0 = [sp["step2_nofat"], sp["step5_nofat"]]
    ax.bar(x - w / 2, v_f, w, color=BLUE, label="疲れ0.3cm（共通の場）")
    ax.bar(x + w / 2, v_0, w, color=LIGHT, label="疲れ0（刻みの丸めだけ）")
    for xi, v in zip(x - w / 2, v_f):
        ax.text(xi, v - 0.12, f"{v:+.3f}", ha="center", va="top", fontsize=9)
    for xi, v in zip(x + w / 2, v_0):
        ax.text(xi, v + (0.08 if v >= 0 else -0.12), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["刻み2cm", "刻み5cm"])
    ax.set_ylim(-2.8, 1.6)
    ax.set_ylabel("記録−本当の力 の平均（cm）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("疲れがあると、刻み5cm のほうが本当の力との差が小さい")
    save(fig, f"a{NO}_step2_vs_step5.png", SRC + "。24人×1,000大会の平均（記録なしは除く）")

    # ---- 図2：刻み1〜6cm ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    st = np.arange(1, 7)
    for f, c, lab in ((0.3, BLUE, "疲れ0.3cm（共通の場）"), (0.0, ORANGE, "疲れ0")):
        y = [r["rec_minus_b"] for r in by_step if r["fatigue"] == f]
        ax.plot(st, y, "o-", color=c, label=lab)
        for xi, yi in zip(st, y):
            ax.text(xi, yi + (0.12 if f == 0 else -0.18), f"{yi:+.2f}", ha="center", va="bottom" if f == 0 else "top", fontsize=8, color=c)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(st); ax.set_xticklabels([f"{s}cm" for s in st])
    ax.set_xlabel("高さの刻み（始まり180cm）"); ax.set_ylabel("記録−本当の力 の平均（cm）")
    ax.set_ylim(-4.6, 2.6)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("疲れ0 では2cm より粗いほど低いが、疲れ0.3cm では4cm が最も高い")
    save(fig, f"a{NO}_by_step.png", SRC)

    # ---- 図3：差（5cm−2cm）を丸めの分と疲れの分に分ける（確かめを並べる） ----
    var = [("共通の場", sp)] + [(f"始まり{x['start']}cm", x["split"]) for x in by_start] + \
          [(f"種{x['seed']}", x["split"]) for x in by_seed]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    yy = np.arange(len(var))[::-1]
    for y, (nm, s) in zip(yy, var):
        ax.barh(y + 0.18, s["diff_5_minus_2_nofat_rounding"], 0.34, color=ORANGE, label="丸めの分（疲れ0での差）" if y == yy[0] else None)
        ax.barh(y - 0.18, s["diff_5_minus_2_fatigue_part"], 0.34, color=GREEN, label="疲れの分" if y == yy[0] else None)
        ax.plot(s["diff_5_minus_2_fat"], y, "D", color=INK, ms=6, label="合わせた差（疲れ0.3cm）" if y == yy[0] else None)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels([v[0] for v in var], fontsize=9)
    ax.set_xlabel("刻み5cm−刻み2cm の、記録−本当の力 の平均の差（cm）")
    ax.set_xlim(-1.6, 2.0)
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.set_title("どの置き方でも、疲れの分が丸めの分を上回った", pad=28)
    save(fig, f"a{NO}_split_checks.png", SRC + "。場の種を変えた5通りは make_field(seed=237301〜237305)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
