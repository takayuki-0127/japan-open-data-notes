"""2523 自転車の前3枚・後ろ10枚の30通りの比のうち、差が3%以内で重なる組は何通りあり、違う比として使えるのは実は何段なのか？（歯車）

企画144の共通の場の自転車（前28・38・48、後ろ11・12・13・14・16・18・20・22・25・28。作成者が置いた値で乱数なし）。
比＝前の歯の数÷後ろの歯の数（ペダル1回転で後ろの輪が回る回数。歯車の手持ちの比とは向きが違う）。
重なる組の対＝30通りの中で 大÷小−1 ≤ 3% になる2つの組の対の数。使える段＝小さい順に並べ、
段の最初の比の1.03倍以内に入る比を同じ段にまとめた数。確かめに幅を1%・2%・5% に変え、
ぴったり同じ比の組（約した分数で同じ）を数える。乱数は使わない（場面の種2523は使わない）。
"""
import csv
import json
import time
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, bike_ratios, overlap_pairs, usable_steps, FIELD_EXPECTED, FRONT, REAR, OVERLAP_TOL,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2523）。企画144の共通の場の自転車（前28・38・48、後ろ10枚。乱数なし）"
TOLS = [0.01, 0.02, 0.03, 0.05]
FCOL = {28: GREEN, 38: BLUE, 48: ORANGE}


def overlap_list(r, f, b, tol):
    o = np.argsort(r, kind="stable")
    r, f, b = r[o], f[o], b[o]
    out = []
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            if r[j] / r[i] - 1 <= tol + 1e-12:
                out.append(dict(front_lo=int(f[i]), rear_lo=int(b[i]), r_lo=float(r[i]), front_hi=int(f[j]), rear_hi=int(b[j]),
                                r_hi=float(r[j]), gap_pct=float((r[j] / r[i] - 1) * 100), same_front=bool(f[i] == f[j])))
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    r, f, b = bike_ratios()
    n = len(r)
    fr = {Fraction(int(x), int(y)) for x, y in zip(f, b)}
    ol = overlap_list(r, f, b, OVERLAP_TOL)
    in_any = set()
    for p in ol:
        in_any.add((p["front_lo"], p["rear_lo"])); in_any.add((p["front_hi"], p["rear_hi"]))
    n_steps, reps = usable_steps(r, OVERLAP_TOL)
    # 段ごとの中身
    groups = []
    o = np.argsort(r, kind="stable")
    k, rep = 0, None
    for idx in o:
        if rep is None or r[idx] > rep * (1 + OVERLAP_TOL) + 1e-12:
            k += 1; rep = r[idx]
        groups.append(dict(step=k, front=int(f[idx]), rear=int(b[idx]), r=float(r[idx])))
    sizes = np.bincount([g["step"] for g in groups])[1:]
    out["main"] = {
        "n_combos": n, "n_distinct_exact": len(fr), "n_exact_same": n - len(fr),
        "tol_pct": OVERLAP_TOL * 100, "n_overlap_pairs": len(ol), "n_combos_in_overlap": len(in_any),
        "n_combos_alone": n - len(in_any),
        "n_overlap_pairs_same_front": int(sum(p["same_front"] for p in ol)),
        "n_usable_steps": n_steps, "lost_steps": n - n_steps,
        "step_sizes": [int(x) for x in sizes], "n_steps_with_2plus": int((sizes >= 2).sum()),
        "min_gap_pct": float(min(p["gap_pct"] for p in ol)),
        "r_min": float(r.min()), "r_max": float(r.max()), "range_x": float(r.max() / r.min()),
        "front_jumps_pct": [float((FRONT[i + 1] / FRONT[i] - 1) * 100) for i in range(len(FRONT) - 1)],
    }
    out["overlap_pairs_3pct"] = ol
    with open(RES / "overlap_pairs_3pct.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ol[0].keys())); w.writeheader(); w.writerows(ol)
    # 幅を変える
    rows = []
    for t in TOLS:
        lst = overlap_list(r, f, b, t)
        ia = set()
        for p in lst:
            ia.add((p["front_lo"], p["rear_lo"])); ia.add((p["front_hi"], p["rear_hi"]))
        st = usable_steps(r, t)[0]
        rows.append(dict(tol_pct=round_half_up(t * 100, 0), n_overlap_pairs=overlap_pairs(r, t), n_combos_in_overlap=len(ia),
                         n_usable_steps=st, lost_steps=n - st))
        assert rows[-1]["n_overlap_pairs"] == len(lst)
    out["by_tol"] = rows
    with open(RES / "by_tol.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # data：30通りと段
    with open(DATA / "bike_30_steps.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["front", "rear", "ratio", "step_3pct", "in_overlap_3pct"])
        for g in groups:
            w.writerow([g["front"], g["rear"], f"{g['r']:.6f}", g["step"], int((g["front"], g["rear"]) in in_any)])
    out["main"]["groups_check_steps"] = int(max(g["step"] for g in groups))

    # ---- 図1：30通りの比（前ごとの行） ----
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    yv = {28: 0, 38: 1, 48: 2}
    for p in ol:
        ax.plot([p["r_lo"], p["r_hi"]], [yv[p["front_lo"]], yv[p["front_hi"]]], color=GRAY, lw=1.2, zorder=1)
    for x, ff, bb in zip(r, f, b):
        hit = (int(ff), int(bb)) in in_any
        ax.scatter(x, yv[int(ff)], s=46, color=FCOL[int(ff)] if hit else "white", edgecolors=FCOL[int(ff)], lw=1.5, zorder=2)
    ax.set_xscale("log")
    ticks = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["前28", "前38", "前48"]); ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("比＝前の歯の数÷後ろの歯の数（横軸は対数の目盛）")
    ax.set_title(f"30通りのうち、3%以内で重なる対 {len(ol)}（灰の線）、重なる組 {len(in_any)}（塗った点）")
    save(fig, "a2523_ratios_overlap.png", SRC + "。白抜きの点はどの組とも3%より離れている組", y=-0.05)

    # ---- 図2：幅ごとの重なる対と使える段 ----
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9))
    labs = [f"{int(x['tol_pct'])}%" for x in rows]
    cols = [ORANGE if x["tol_pct"] == 3 else BLUE for x in rows]
    for ax, key, ttl, ymax in [(axs[0], "n_overlap_pairs", "重なる組の対の数", 22), (axs[1], "n_usable_steps", "使える段の数（30通りのうち）", 34)]:
        vals = [x[key] for x in rows]
        bars = ax.bar(labs, vals, color=cols)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.4, str(v), ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, ymax); ax.set_xlabel("重なるとみなす幅（大÷小−1）"); ax.set_title(ttl, fontsize=12)
    axs[1].axhline(30, color=GRAY, lw=1, ls="--"); axs[1].text(3.4, 30.6, "組の数30", color=GRAY, fontsize=9, ha="right")
    fig.suptitle("幅を広げるほど重なる対は増え、使える段は減る（橙が主の3%）", fontsize=13)
    fig.tight_layout()
    save(fig, "a2523_by_tol.png", SRC + "。使える段＝小さい順に並べ、段の最初の比の（1＋幅）倍以内を同じ段にまとめた数", y=-0.04)

    # ---- 図3：使える段の並び ----
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    for kk in range(1, n_steps + 1):
        gg = [g for g in groups if g["step"] == kk]
        m = len(gg)
        if m > 1:
            ax.axvspan(kk - 0.42, kk + 0.42, color=LIGHT, alpha=0.35, lw=0, zorder=0)
        for i, g in enumerate(gg):
            ax.scatter(kk + (i - (m - 1) / 2) * 0.26, g["r"], s=34, color=FCOL[g["front"]], zorder=2)
    for ff in FRONT:
        ax.scatter([], [], color=FCOL[ff], label=f"前{ff}")
    ax.set_xticks(range(1, n_steps + 1)); ax.set_xlim(0.3, n_steps + 0.7)
    ax.set_xlabel("使える段（3%以内をまとめた段、軽い側から）"); ax.set_ylabel("比（縦軸は0.8から）")
    ax.set_ylim(0.8, 4.6)
    ax.set_title(f"30通りは{n_steps}段にまとまる（2つ以上の組が入る段 {int((sizes >= 2).sum())}）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2523_usable_steps.png", SRC + "。薄い帯は2つ以上の組をまとめた段（同じ段の点は横にずらして描いた）", y=-0.04)

    print(json.dumps(out["main"], ensure_ascii=False))
    print(json.dumps(rows, ensure_ascii=False))
    for p in ol:
        print(p)
    with open(RES / "a2523_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
