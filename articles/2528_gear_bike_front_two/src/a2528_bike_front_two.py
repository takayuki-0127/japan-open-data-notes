"""2528 前3枚・後ろ10枚の組で前を2枚に減らすと、組は30通りから20通りに減るのに、軽い端から重い端までの幅と
使える段の数はいくつ減るのか？（歯車）

企画144の共通の場の自転車（前28・38・48、後ろ11・12・13・14・16・18・20・22・25・28。乱数なし）。
比＝前の歯の数÷後ろの歯の数。幅＝いちばん重い比÷いちばん軽い比（倍）。使える段＝比を小さい順に並べ、
段の最初の比の1.03倍以内に入る比は同じ段にまとめた数（usable_steps）。
主：真ん中の38 を外して前28・48。確かめ：28 を外す（前38・48）、48 を外す（前28・38）、重なりの幅を1%・2%・5%。
比べる式：両端の28 と48 を残せば、いちばん軽い比 28/28 といちばん重い比 48/11 は変わらない（作りどおり）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, bike_ratios, usable_steps, overlap_pairs, field_check, FIELD_EXPECTED, FRONT, REAR,
                    OVERLAP_TOL, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2528）。企画144の共通の場の自転車の歯の数（乱数なし）"
SETS = [("前3枚（28・38・48）", (28, 38, 48)), ("38 を外す（28・48）", (28, 48)),
        ("28 を外す（38・48）", (38, 48)), ("48 を外す（28・38）", (28, 38))]
TOLS = [0.01, 0.02, 0.03, 0.05]


def describe(front, tol=OVERLAP_TOL):
    r, f, b = bike_ratios(front=front)
    n, reps = usable_steps(r, tol)
    return {"front": list(front), "n_combos": int(len(r)), "min": float(r.min()), "max": float(r.max()),
            "width": float(r.max() / r.min()), "steps": int(n), "overlap_pairs": int(overlap_pairs(r, tol)),
            "n_distinct_exact": int(len(np.unique(np.round(r, 12)))), "reps": [float(x) for x in reps]}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    base = describe(FRONT)
    rows = []
    for name, fr in SETS:
        d = describe(fr)
        d["name"] = name
        d["width_loss_pct"] = 100 * (1 - d["width"] / base["width"])
        d["steps_lost"] = base["steps"] - d["steps"]
        d["combos_lost"] = base["n_combos"] - d["n_combos"]
        d["steps_kept_pct"] = 100 * d["steps"] / base["steps"]
        rows.append(d)
    out["main"] = {"base": rows[0], "drop38": rows[1], "drop28": rows[2], "drop48": rows[3]}
    # 前28・48 で使える段から消えた比の範囲：3枚の段の代表のうち、2枚の比のどれとも3%以内に入らないもの
    r3 = bike_ratios(front=FRONT)[0]; r2 = bike_ratios(front=(28, 48))[0]
    lost = sorted(float(x) for x in r3 if np.min(np.abs(r2 / x - 1)) > OVERLAP_TOL + 1e-12)
    out["main"]["drop38_ratios_without_partner_within_3pct"] = lost
    # 幅を変える
    tolrows = []
    for tol in TOLS:
        row = {"tol_pct": 100 * tol}
        for (name, fr), key in zip(SETS, ["base", "drop38", "drop28", "drop48"]):
            d = describe(fr, tol)
            row[f"steps_{key}"] = d["steps"]; row[f"overlap_{key}"] = d["overlap_pairs"]
        row["steps_lost_drop38"] = row["steps_base"] - row["steps_drop38"]
        row["steps_lost_drop28"] = row["steps_base"] - row["steps_drop28"]
        row["steps_lost_drop48"] = row["steps_base"] - row["steps_drop48"]
        tolrows.append(row)
    out["by_tol"] = tolrows
    print("main", [(r["name"], r["n_combos"], round(r["width"], 4), r["steps"]) for r in rows], round(time.time() - t0, 2))

    # ---- 書き出し ----
    with open(RES / "a2528_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_front.csv", "w", encoding="utf-8") as f:
        ks = ["name", "n_combos", "min", "max", "width", "width_loss_pct", "steps", "steps_lost", "overlap_pairs", "n_distinct_exact"]
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "by_tol.csv", "w", encoding="utf-8") as f:
        ks = list(tolrows[0].keys()); f.write(",".join(ks) + "\n")
        for x in tolrows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    r_all, fa, ba = bike_ratios()
    with open(DATA / "bike_ratios.csv", "w", encoding="utf-8") as f:
        f.write("front,rear,ratio\n")
        for i in np.argsort(r_all, kind="stable"):
            f.write(f"{fa[i]},{ba[i]},{r_all[i]:.6f}\n")
    with open(DATA / "steps_by_front.csv", "w", encoding="utf-8") as f:
        f.write("set,step,first_ratio\n")
        for x in rows:
            for j, v in enumerate(x["reps"]):
                f.write(f"{x['name']},{j + 1},{v:.6f}\n")

    # ---- 図1：前の組ごとの比の並び（使える段の最初の比に印） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fcol = {28: GREEN, 38: ORANGE, 48: BLUE}
    for yi, (name, fr) in enumerate(SETS):
        r, f_, b_ = bike_ratios(front=fr)
        for fv in fr:
            m = f_ == fv
            ax.scatter(r[m], np.full(m.sum(), yi), s=22, color=fcol[fv], zorder=3,
                       label=f"前{fv}" if yi == 0 else None)
        reps = rows[yi]["reps"]
        ax.scatter(reps, np.full(len(reps), yi - 0.28), marker="|", s=60, color=INK, lw=1,
                   label="使える段の最初の比" if yi == 0 else None)
        ax.text(4.62, yi, f"{rows[yi]['n_combos']}通り・段{rows[yi]['steps']}・幅{round_half_up(rows[yi]['width'], 3):.3f}倍",
                va="center", fontsize=8.5)
    ax.set_xscale("log")
    tk = [1, 1.5, 2, 2.5, 3, 4]
    ax.set_xticks(tk); ax.set_xticklabels([str(t) for t in tk]); ax.minorticks_off()
    ax.set_xlim(0.95, 7.2)
    ax.set_yticks(range(len(SETS))); ax.set_yticklabels([n for n, _ in SETS]); ax.invert_yaxis()
    ax.set_ylim(len(SETS) - 0.4, -1.1)
    ax.set_xlabel("比＝前の歯の数÷後ろの歯の数（対数の目盛り）")
    ax.set_title("前の組ごとの比の並びと、3%でまとめた使える段")
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper left")
    save(fig, "a2528_ratio_strips.png", SRC)

    # ---- 図2：組の数・使える段・幅 ----
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.0))
    lab = ["前3枚", "38 を外す", "28 を外す", "48 を外す"]
    cols = [GRAY, ORANGE, LIGHT, LIGHT]
    x = np.arange(4); w = 0.38
    ax = axs[0]
    b1 = ax.bar(x - w / 2, [r["n_combos"] for r in rows], w, color=LIGHT, label="組の数")
    b2 = ax.bar(x + w / 2, [r["steps"] for r in rows], w, color=BLUE, label="使える段（3%）")
    for bb in (b1, b2):
        for bar in bb:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{int(bar.get_height())}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 34)
    ax.set_title("組の数と使える段", fontsize=11); ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax = axs[1]
    bars = ax.bar(x, [r["width"] for r in rows], 0.6, color=[GRAY, ORANGE, BLUE, BLUE])
    for bar, r in zip(bars, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.06, f"{round_half_up(r['width'], 3):.3f}倍", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 5)
    ax.set_title("幅（重い端÷軽い端）", fontsize=11)
    fig.suptitle("前を2枚に減らしたときの組の数・使える段・幅", fontsize=13)
    fig.tight_layout()
    save(fig, "a2528_counts_width.png", SRC)

    # ---- 図3：重なりの幅を変えたときの使える段 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    tl = [r["tol_pct"] for r in tolrows]
    for key, name, c, mk, dy in [("base", "前3枚（28・38・48）", INK, "o", 0.35), ("drop38", "38 を外す（28・48）", ORANGE, "s", 0.35),
                                 ("drop28", "28 を外す（38・48）", BLUE, "^", -1.3), ("drop48", "48 を外す（28・38）", GREEN, "D", None)]:
        v = [r[f"steps_{key}"] for r in tolrows]
        ax.plot(tl, v, marker=mk, color=c, label=name)
        for xx, yy in zip(tl, v):
            if dy is None:
                ax.text(xx - 0.07, yy - 0.3, str(yy), fontsize=8, color=c, ha="right", va="top")
            else:
                ax.text(xx + 0.06, yy + dy, str(yy), fontsize=8, color=c)
    ax.set_xticks(tl); ax.set_xticklabels([f"{t:g}%" for t in tl]); ax.set_xlim(0.6, 5.4)
    ax.set_ylim(0, 31)
    ax.set_xlabel("同じ段にまとめる幅"); ax.set_ylabel("使える段の数")
    ax.set_title("まとめる幅を変えたときの使える段")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, "a2528_steps_by_tol.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
