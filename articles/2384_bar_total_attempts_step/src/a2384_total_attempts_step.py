"""2384 24人が全員終わるまでの試す回数の合計は、刻み2cmと5cmで何回違うのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）で、刻みだけを2cm と5cm にする（始まり180cm のまま）。
1大会の24人の試した回数の合計の平均と10%点〜90%点を数え、越えた回数と失敗の回数に分ける。
比べる式：越えた回数＝（記録−始まり）÷刻み＋1（作りどおり。記録なしは0）。
確かめ：刻み1〜8cm、始まり170・190cm、疲れ0。場面の乱数は使わない（場面の種2384は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, field_check, q_inv, FIELD_EXPECTED, START,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2384）。企画132の共通の場（乱数 seed 2373）"


def count(b, d, e, step, start=START, fatigue=0.3):
    r = simulate(b, d, e, hs=heights(start, step), fatigue=fatigue)
    tot = r["att"].sum(axis=1)
    clears = (r["att"] - r["fails"])
    formula = np.where(np.isnan(r["rec"]), 0, (np.nan_to_num(r["rec"], nan=start) - start) / step + 1)
    return r, {"step": step, "start": start, "fatigue": fatigue,
               "att_per_meet": float(tot.mean()), "q10": float(q_inv(tot, 0.1)), "q50": float(q_inv(tot, 0.5)),
               "q90": float(q_inv(tot, 0.9)), "min": int(tot.min()), "max": int(tot.max()),
               "clears_per_meet": float(clears.sum(axis=1).mean()), "fails_per_meet": float(r["fails"].sum(axis=1).mean()),
               "fails_per_jumper": float(r["fails"].mean()),
               "fails_before_last_per_jumper": float((r["fail_to_rec"]).mean()),
               "formula_clears_match": bool(np.array_equal(clears, formula.astype(np.int64))),
               "att_per_jumper": float(r["att"].mean()), "max_att": int(r["att"].max()),
               "mean_rec": float(np.nanmean(r["rec"])), "no_rec": int(np.isnan(r["rec"]).sum())}, tot


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    r2, s2, t2 = count(b, d, e, 2)
    r5, s5, t5 = count(b, d, e, 5)
    diff = t2 - t5
    out["main"] = {"step2": s2, "step5": s5,
                   "diff_att_per_meet": s2["att_per_meet"] - s5["att_per_meet"],
                   "diff_clears_per_meet": s2["clears_per_meet"] - s5["clears_per_meet"],
                   "diff_fails_per_meet": s2["fails_per_meet"] - s5["fails_per_meet"],
                   "ratio_att": s2["att_per_meet"] / s5["att_per_meet"],
                   "diff_by_meet_q10": float(q_inv(diff, 0.1)), "diff_by_meet_q90": float(q_inv(diff, 0.9)),
                   "diff_by_meet_min": int(diff.min()), "diff_by_meet_max": int(diff.max()),
                   "range_overlap": bool(t2.min() <= t5.max())}

    by_step = []
    for s in range(1, 9):
        by_step.append(count(b, d, e, s)[1])
    rob = []
    for name, start, fat in (("共通の場（始まり180cm・疲れ0.3cm）", 180, 0.3), ("始まり170cm", 170, 0.3),
                             ("始まり190cm", 190, 0.3), ("疲れ0", 180, 0.0)):
        a = count(b, d, e, 2, start, fat)[1]; c = count(b, d, e, 5, start, fat)[1]
        rob.append({"variant": name, "start": start, "fatigue": fat,
                    "att_step2": a["att_per_meet"], "att_step5": c["att_per_meet"], "diff": a["att_per_meet"] - c["att_per_meet"],
                    "clears_step2": a["clears_per_meet"], "clears_step5": c["clears_per_meet"],
                    "fails_step2": a["fails_per_meet"], "fails_step5": c["fails_per_meet"],
                    "mean_rec_step2": a["mean_rec"], "mean_rec_step5": c["mean_rec"],
                    "formula_match": int(a["formula_clears_match"] and c["formula_clears_match"])})
    out["by_step"] = by_step
    out["robust"] = rob

    with open(RES / "a2384_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_step.csv", by_step)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "meets_att_total.csv", "w", encoding="utf-8") as f:
        f.write("meet,att_total_step2,att_total_step5,clears_step2,clears_step5,fails_step2,fails_step5\n")
        c2 = (r2["att"] - r2["fails"]).sum(axis=1); c5 = (r5["att"] - r5["fails"]).sum(axis=1)
        for m in range(len(t2)):
            f.write(f"{m + 1},{t2[m]},{t5[m]},{c2[m]},{c5[m]},{r2['fails'][m].sum()},{r5['fails'][m].sum()}\n")

    # ---- 図1：刻みと試す回数の合計（越えた回数と失敗の回数） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    xs = [x["step"] for x in by_step]
    cl = [x["clears_per_meet"] for x in by_step]; fl = [x["fails_per_meet"] for x in by_step]
    ax.bar(xs, cl, color=BLUE, width=0.6, label="越えた回数")
    ax.bar(xs, fl, bottom=cl, color=ORANGE, width=0.6, label="失敗の回数")
    for x, c, f in zip(xs, cl, fl):
        ax.text(x, c + f + 8, f"{c + f:.1f}", ha="center", fontsize=8.5)
    for x in (2, 5):
        ax.bar(x, cl[x - 1] + fl[x - 1], width=0.6, fill=False, edgecolor=INK, lw=1.2)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x}cm" for x in xs])
    ax.set_xlabel("刻み"); ax.set_ylabel("1大会の試した回数の合計（24人、平均）")
    ax.set_ylim(0, (cl[0] + fl[0]) * 1.12)
    ax.set_title("刻みが粗いほど越えた回数が大きく減り、失敗の回数の減りは小さい")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2384_attempts_by_step.png", SRC)

    # ---- 図2：1大会ごとの合計の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = np.arange(min(t5.min(), t2.min()) - 0.5, max(t5.max(), t2.max()) + 1.5, 2)
    ax.hist(t5, bins=bins, color=ORANGE, alpha=0.85, label=f"刻み5cm（平均{s5['att_per_meet']:.1f}回）")
    ax.hist(t2, bins=bins, color=BLUE, alpha=0.85, label=f"刻み2cm（平均{s2['att_per_meet']:.1f}回）")
    ax.set_xlabel("1大会の試した回数の合計（24人）"); ax.set_ylabel("大会の数（1,000回のうち）")
    ax.set_title("1,000回の大会ごとの合計")
    ax.legend(fontsize=9, frameon=False, loc="upper center")
    save(fig, "a2384_hist_totals.png", SRC)

    # ---- 図3：置き方を変えたときの差 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    lab = [x["variant"].replace("（", "\n（") for x in rob]
    v = [x["diff"] for x in rob]
    ax.bar(range(len(v)), v, color=[BLUE, LIGHT, LIGHT, GREEN], width=0.6)
    for k, vv in enumerate(v):
        ax.text(k, vv + 2, f"{vv:.3f}回", ha="center", fontsize=9)
    ax.set_xticks(range(len(v))); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylim(0, max(v) * 1.18)
    ax.set_ylabel("刻み2cm と5cm の差（1大会の合計、回）")
    ax.set_title("置き方を変えたときの、刻み2cm と5cm の差")
    save(fig, "a2384_diff_variants.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
