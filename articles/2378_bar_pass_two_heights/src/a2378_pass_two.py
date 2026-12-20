"""2378 力の強い人が低い高さを2つパスすると、記録は平均何cm上がるのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の大会1,000回×24人の乱数を使う。
本当の力 b の上位8人だけ、最初の2つの高さ（180・183cm）を試さず186cm から始める（first_idx＝2）。
ほかの16人はそのまま。8人の記録の、パスなしとの差を1,000回×8人で平均する。
比べる式：減った試す回数×0.3cm（疲れの作りから。目安）。
この場面は場面の乱数を使わない（場面の種2378は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, field_check, q_inv, round_half_up, FIELD_EXPECTED, FATIGUE, N_JUMPERS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2378。架空の跳ぶ競技、共通の場の乱数 seed 2373）"


def summ(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def jname(i):
    return f"J{int(i) + 1:02d}"


def compare(b, d, e, top, n_pass, step=3, fatigue=FATIGUE):
    hs = heights(180, step)
    fi = np.zeros(N_JUMPERS, int); fi[top] = n_pass
    r0 = simulate(b, d, e, hs=hs, fatigue=fatigue)
    r1 = simulate(b, d, e, hs=hs, fatigue=fatigue, first_idx=fi)
    rec0, rec1 = r0["rec"][:, top], r1["rec"][:, top]
    both = ~np.isnan(rec0) & ~np.isnan(rec1)
    diff = (rec1 - rec0)[both]
    a0, a1 = r0["att"][:, top].mean(), r1["att"][:, top].mean()
    others = np.setdiff1d(np.arange(N_JUMPERS), top)
    same_others = bool(np.array_equal(r0["rec"][:, others], r1["rec"][:, others], equal_nan=True)
                       and np.array_equal(r0["att"][:, others], r1["att"][:, others]))
    return {"n_top": len(top), "n_pass": n_pass, "first_height": float(hs[n_pass]), "step": step, "fatigue": fatigue,
            "rec_gain": summ(diff),
            "rec_gain_share": {"down": float((diff < 0).mean()), "same": float((diff == 0).mean()), "up": float((diff > 0).mean())},
            "rec_before": float(np.nanmean(rec0)), "rec_after": float(np.nanmean(rec1)),
            "att_before": float(a0), "att_after": float(a1), "d_att": float(a1 - a0),
            "formula_rec_gain": float(-(a1 - a0) * fatigue),
            "no_rec_before": int(np.isnan(rec0).sum()), "no_rec_after": int(np.isnan(rec1).sum()),
            "n_paired": int(both.sum()), "others_unchanged": same_others}, r0, r1, diff


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()
    order = np.argsort(-b)
    top8 = order[:8]

    # ---- 主な比べ：上位8人が2つパス ----
    m, r0, r1, diff = compare(b, d, e, top8, 2)
    m["top8"] = [jname(i) for i in top8]
    m["by_jumper"] = [{"jumper": jname(i), "b": float(b[i]),
                       "rec_before": float(np.nanmean(r0["rec"][:, i])), "rec_after": float(np.nanmean(r1["rec"][:, i])),
                       "rec_gain": float(np.nanmean(r1["rec"][:, i] - r0["rec"][:, i])),
                       "att_before": float(r0["att"][:, i].mean()), "att_after": float(r1["att"][:, i].mean()),
                       "share_down": float(((r1["rec"][:, i] - r0["rec"][:, i]) < 0).mean())}
                      for i in top8]
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：パスする高さ1〜4つ、上位4人・12人、刻み5cm、疲れ0 ----
    rob = []
    for name, top, k, kw in [("上位8人・1つパス", top8, 1, {}),
                             ("上位8人・2つパス（主な比べ）", top8, 2, {}),
                             ("上位8人・3つパス", top8, 3, {}),
                             ("上位8人・4つパス", top8, 4, {}),
                             ("上位4人・2つパス", order[:4], 2, {}),
                             ("上位12人・2つパス", order[:12], 2, {}),
                             ("刻み5cm・上位8人・2つパス", top8, 2, dict(step=5)),
                             ("疲れ0・上位8人・2つパス", top8, 2, dict(fatigue=0.0))]:
        c = m if name.endswith("（主な比べ）") else compare(b, d, e, top, k, **kw)[0]
        rob.append({"variant": name, "n_top": c["n_top"], "n_pass": c["n_pass"], "first_height": c["first_height"],
                    "step": c["step"], "fatigue": c["fatigue"],
                    "rec_gain": c["rec_gain"]["mean"], "formula_rec_gain": c["formula_rec_gain"],
                    "gain_minus_formula": c["rec_gain"]["mean"] - c["formula_rec_gain"],
                    "att_before": c["att_before"], "att_after": c["att_after"], "d_att": c["d_att"],
                    "share_down": c["rec_gain_share"]["down"], "share_same": c["rec_gain_share"]["same"],
                    "share_up": c["rec_gain_share"]["up"],
                    "no_rec_before": c["no_rec_before"], "no_rec_after": c["no_rec_after"],
                    "others_unchanged": c["others_unchanged"]})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2378_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_jumper.csv", m["by_jumper"])
    vals, cnts = np.unique(diff, return_counts=True)
    wcsv(DATA / "rec_gain_hist.csv", [{"rec_gain_cm": float(v), "cells": int(c)} for v, c in zip(vals, cnts)])

    # ---- 図1：パスする高さの数と、記録の上がり ----
    sel = [r for r in rob if r["variant"].startswith("上位8人")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    x = np.arange(len(sel))
    ax.bar(x - 0.2, [r["rec_gain"] for r in sel], width=0.4, color=BLUE, label="記録の上がり（数えた値）")
    ax.bar(x + 0.2, [r["formula_rec_gain"] for r in sel], width=0.4, color=LIGHT, label="式の目安：減った試す回数×0.3cm")
    for xi, r in zip(x, sel):
        ax.text(xi - 0.2, r["rec_gain"] + 0.02, f"+{r['rec_gain']:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['n_pass']}つ\n{r['first_height']:.0f}cm から" for r in sel], fontsize=9)
    ax.set_ylabel("上位8人の記録の上がり（cm）"); ax.set_ylim(0, max(r["formula_rec_gain"] for r in sel) * 1.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); ax.set_title("パスする高さの数と記録の上がり", fontsize=12)
    ax = axes[1]
    xs = [0] + [r["n_pass"] for r in sel]
    ys = [sel[0]["att_before"]] + [r["att_after"] for r in sel]
    ax.plot(xs, ys, "o-", color=BLUE)
    for xx, yy in zip(xs, ys):
        ax.text(xx, yy + 0.3, f"{yy:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xlim(-0.4, max(xs) + 0.4); ax.set_xticklabels([f"{v}つ" for v in xs])
    ax.set_xlabel("パスする高さの数"); ax.set_ylabel("上位8人の1大会の試した回数の平均")
    ax.set_ylim(0, max(ys) * 1.15); ax.set_title("パスした分だけ試す回数が減る", fontsize=12)
    save(fig, "a2378_pass_count.png", SRC + "。上位8人だけがパスし、ほかの16人はそのまま")

    # ---- 図2：1人1大会ごとの記録の差 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(vals, cnts, color=[ORANGE if v < 0 else (GRAY if v == 0 else BLUE) for v in vals], width=2.4)
    ax.axvline(diff.mean(), color=INK, lw=1.2, ls="--")
    ax.text(diff.mean() + 0.4, cnts.max() * 1.02, f"平均 +{diff.mean():.3f}cm", fontsize=9.5)
    ax.set_ylim(0, cnts.max() * 1.1)
    ax.set_xticks(vals)
    ax.set_xlabel("2つパスしたときの記録 − パスなしの記録（cm、上位8人×1,000回）")
    ax.set_ylabel("人・大会の数（8,000のうち）")
    sh = m["rec_gain_share"]
    pc = {k: round_half_up(sh[k] * 100, 1) for k in sh}
    ax.set_title(f"上がった{pc['up']:.1f}%・同じ{pc['same']:.1f}%・下がった{pc['down']:.1f}%", fontsize=12)
    save(fig, "a2378_rec_gain_hist.png", SRC)

    # ---- 図3：8人ごとの記録の上がり ----
    bj = m["by_jumper"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(bj))
    ax.bar(x, [r["rec_gain"] for r in bj], color=BLUE, width=0.6)
    for xi, r in zip(x, bj):
        ax.text(xi, r["rec_gain"] + 0.02, f"+{r['rec_gain']:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['jumper']}\n力{r['b']:.1f}" for r in bj], fontsize=9)
    ax.set_ylabel("記録の上がり（cm、1,000回の平均）"); ax.set_ylim(0, max(r["rec_gain"] for r in bj) * 1.2)
    ax.set_title("8人とも、2つパスすると記録の平均が上がる")
    save(fig, "a2378_by_jumper.png", SRC + "。力は本当の力 b（cm）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
