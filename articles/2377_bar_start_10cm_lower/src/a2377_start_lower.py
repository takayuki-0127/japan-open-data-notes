"""2377 始まりの高さを10cm下げると、1人の試す回数は何回増え、記録は何cm下がるのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の大会1,000回×24人の乱数を使う。
始まり180cm と170cm（刻み3cm のまま）を同じ乱数で比べ、1人1大会の試した回数の平均と記録の平均を数える。
比べる式：増えた試す回数×0.3cm（疲れの作りから。目安）。
この場面は場面の乱数を使わない（場面の種2377は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, heights, field_check, q_inv, FIELD_EXPECTED, FATIGUE,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2377。架空の跳ぶ競技、共通の場の乱数 seed 2373）"


def summ(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def stats(r, b):
    att = r["att"]; fails = r["fails"]
    return {"att_per_jumper": float(att.mean()), "att_total_per_meet": float(att.sum(axis=1).mean()),
            "clears_per_jumper": float((att - fails).mean()), "fails_per_jumper": float(fails.mean()),
            "mean_rec": float(np.nanmean(r["rec"])), "rec_minus_b": float(np.nanmean(r["rec"] - b)),
            "no_rec": int(np.isnan(r["rec"]).sum()), "max_att": int(att.max())}


def compare(b, d, e, start, step=3, fatigue=FATIGUE, base_start=180):
    r0 = simulate(b, d, e, hs=heights(base_start, step), fatigue=fatigue)
    r1 = simulate(b, d, e, hs=heights(start, step), fatigue=fatigue)
    s0, s1 = stats(r0, b), stats(r1, b)
    both = ~np.isnan(r0["rec"]) & ~np.isnan(r1["rec"])
    d_att = s1["att_per_jumper"] - s0["att_per_jumper"]
    return {"start_from": base_start, "start_to": start, "step": step, "fatigue": fatigue,
            "base": s0, "new": s1,
            "d_att_per_jumper": d_att,
            "d_att_total_per_meet": s1["att_total_per_meet"] - s0["att_total_per_meet"],
            "d_clears_per_jumper": s1["clears_per_jumper"] - s0["clears_per_jumper"],
            "d_fails_per_jumper": s1["fails_per_jumper"] - s0["fails_per_jumper"],
            "d_mean_rec": s1["mean_rec"] - s0["mean_rec"],
            "d_rec_paired": float((r1["rec"] - r0["rec"])[both].mean()),
            "n_paired": int(both.sum()),
            "formula_d_rec": -d_att * fatigue,
            "same_grid": (start - base_start) % step == 0}, r0, r1


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    # ---- 主な比べ：始まり180cm と170cm（刻み3cm） ----
    m, r0, r1 = compare(b, d, e, 170)
    d_att_cell = (r1["att"] - r0["att"]).ravel()
    both = ~np.isnan(r0["rec"]) & ~np.isnan(r1["rec"])
    d_rec_cell = (r1["rec"] - r0["rec"])[both]
    m["d_att_cell"] = summ(d_att_cell)
    m["d_rec_cell"] = summ(d_rec_cell)
    m["d_rec_cell_share"] = {"down": float((d_rec_cell < 0).mean()), "same": float((d_rec_cell == 0).mean()),
                             "up": float((d_rec_cell > 0).mean())}
    # 記録なしだった10人・大会の、始まり170cm での記録
    nr = np.isnan(r0["rec"])
    m["no_rec_cells_at180"] = [{"meet": int(mm + 1), "jumper": f"J{int(jj) + 1:02d}", "rec_at170": float(r1["rec"][mm, jj])}
                               for mm, jj in zip(*np.nonzero(nr))]
    m["by_jumper"] = [{"jumper": f"J{i + 1:02d}", "b": float(b[i]),
                       "att_180": float(r0["att"][:, i].mean()), "att_170": float(r1["att"][:, i].mean()),
                       "rec_180": float(np.nanmean(r0["rec"][:, i])), "rec_170": float(np.nanmean(r1["rec"][:, i]))}
                      for i in range(len(b))]
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：刻み2・5cm、始まり175・185・190cm、同じ並びに乗る171・168cm、疲れ0 ----
    rob = []
    for name, kw in [("刻み3cm・170cm（主な比べ）", dict(start=170)),
                     ("刻み2cm・170cm", dict(start=170, step=2)),
                     ("刻み5cm・170cm", dict(start=170, step=5)),
                     ("刻み3cm・175cm", dict(start=175)),
                     ("刻み3cm・185cm", dict(start=185)),
                     ("刻み3cm・190cm", dict(start=190)),
                     ("刻み3cm・171cm（180cm と同じ並び）", dict(start=171)),
                     ("刻み3cm・168cm（180cm と同じ並び）", dict(start=168)),
                     ("疲れ0・刻み3cm・170cm", dict(start=170, fatigue=0.0)),
                     ("疲れ0・刻み3cm・171cm（同じ並び）", dict(start=171, fatigue=0.0))]:
        c = m if name.endswith("（主な比べ）") else compare(b, d, e, **kw)[0]
        rob.append({"variant": name, "start_to": c["start_to"], "step": c["step"], "fatigue": c["fatigue"],
                    "same_grid": c["same_grid"],
                    "att_from": c["base"]["att_per_jumper"], "att_to": c["new"]["att_per_jumper"],
                    "d_att": c["d_att_per_jumper"], "d_clears": c["d_clears_per_jumper"], "d_fails": c["d_fails_per_jumper"],
                    "rec_from": c["base"]["mean_rec"], "rec_to": c["new"]["mean_rec"], "d_rec": c["d_mean_rec"],
                    "d_rec_paired": c["d_rec_paired"], "formula_d_rec": c["formula_d_rec"],
                    "d_rec_minus_formula": c["d_mean_rec"] - c["formula_d_rec"],
                    "no_rec_from": c["base"]["no_rec"], "no_rec_to": c["new"]["no_rec"]})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    # ---- 始まりを1cm ずつ動かす（刻み3cm、疲れ0.3cm と0） ----
    sweep = []
    for st in range(168, 193):
        row = {"start": st}
        for f, tag in [(FATIGUE, "f03"), (0.0, "f0")]:
            s = stats(simulate(b, d, e, hs=heights(st, 3), fatigue=f), b)
            row[f"att_{tag}"] = s["att_per_jumper"]; row[f"rec_{tag}"] = s["mean_rec"]
            row[f"recb_{tag}"] = s["rec_minus_b"]; row[f"norec_{tag}"] = s["no_rec"]
        sweep.append(row)
    out["sweep_start"] = sweep
    print("sweep", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2377_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_jumper.csv", m["by_jumper"])
    wcsv(DATA / "sweep_start.csv", sweep)
    vals, cnts = np.unique(d_att_cell, return_counts=True)
    wcsv(DATA / "att_increase_hist.csv", [{"d_att": int(v), "cells": int(c)} for v, c in zip(vals, cnts)])

    # ---- 図1：始まりの高さと、試す回数・記録 ----
    st = np.array([r["start"] for r in sweep])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.plot(st, [r["att_f03"] for r in sweep], "o-", color=BLUE, ms=4)
    for x in (170, 180):
        y = [r["att_f03"] for r in sweep if r["start"] == x][0]
        ax.annotate(f"{x}cm：{y:.3f}回", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("始まりの高さ（cm、刻み3cm）"); ax.set_ylabel("1人1大会の試した回数の平均")
    ax.set_ylim(0, None); ax.set_title("始まりを下げると試す回数が増える", fontsize=12)
    ax = axes[1]
    ax.plot(st, [r["rec_f03"] for r in sweep], "o-", color=BLUE, ms=4, label="疲れ0.3cm（共通の場）")
    ax.plot(st, [r["rec_f0"] for r in sweep], "s--", color=GRAY, ms=4, label="疲れ0")
    ax.set_xlabel("始まりの高さ（cm、刻み3cm）"); ax.set_ylabel("記録の平均（cm、記録なしを除く）")
    ax.axvspan(180.5, 192.5, color=LIGHT, alpha=0.25, lw=0)
    ax.text(185.0, 200.9, "記録なしが増える\n（平均から外れる）", fontsize=8.5, ha="center", va="top")
    ax.legend(frameon=False, fontsize=9, loc="center left"); ax.set_title("疲れがあると、下げた分だけ記録も下がる", fontsize=12)
    save(fig, "a2377_start_sweep.png", SRC + "。大会1,000回×24人")

    # ---- 図2：記録の下がりと、増えた試す回数×0.3cm ----
    sel = [r for r in rob if not r["variant"].startswith("疲れ0")]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    x = np.arange(len(sel))
    ax.bar(x - 0.2, [r["d_rec"] for r in sel], width=0.4, color=BLUE, label="記録の平均の差（数えた値）")
    ax.bar(x + 0.2, [r["formula_d_rec"] for r in sel], width=0.4, color=LIGHT, label="式の目安：−（増えた試す回数×0.3cm）")
    ax.axhline(0, color=INK, lw=0.8)
    lab = [r["variant"].replace("（主な比べ）", "\n（主）").replace("（180cm と同じ並び）", "\n同じ並び").replace("・", "\n", 1) for r in sel]
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylabel("180cm 始まりからの差（cm）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("記録の下がりは、増えた試す回数×0.3cm に近い")
    ax.text(len(sel) - 3.5, -1.3, "185・190cm は記録なしが増え、\n平均から外れる人が多い", fontsize=8.5, color=INK, ha="center")
    save(fig, "a2377_drop_vs_formula.png", SRC + "。始まり180cm との差（同じ刻みどうし）")

    # ---- 図3：1人1大会ごとの、増えた試す回数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(vals, cnts, color=BLUE, width=0.8)
    ax.axvline(d_att_cell.mean(), color=ORANGE, lw=1.5)
    ax.text(d_att_cell.mean() + 1.2, cnts.max() * 1.02, f"平均 +{d_att_cell.mean():.3f}回", color=ORANGE, fontsize=9.5)
    ax.set_ylim(0, cnts.max() * 1.1)
    ax.set_xlabel("始まり170cm と180cm の試した回数の差（1人1大会ごと）"); ax.set_ylabel("人・大会の数（24,000のうち）")
    ax.set_title("1人1大会ごとの試す回数の増え")
    save(fig, "a2377_att_increase_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
