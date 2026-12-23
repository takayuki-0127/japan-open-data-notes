"""3300 測りのぶれが1あると、落ち着いた後の値の揺れは、差の30%ずつ回すのと5%ずつ回すのとで何倍違うのか？（遅れて効くつまみ）

共通の場（場の種3297）。揺れは式で決まるので、式の値と、300刻み・10,000回で数えた値を並べる。
遅れ・装置の速さ・ぶれの形と大きさを変え、外からの急な動きもある場で向きが逆になることを数える。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, make_jumps, steer, sway, sway_band, sway_ratio, sway_by_rule, edge_share, inside, mean_band, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, FIELD_SEED, AIM, LONG, LONG_RUNS, RES, DATA, save, plt, BLUE, ORANGE, GREEN, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3300。{}）"
SEEDS = range(329701, 329706)
THREE = ((.05, GREEN), (.15, BLUE), (.3, ORANGE))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v):
    return f"{round_half_up(v, 4):g}"


def rule(g, d=3, speed=.5):
    return sway_by_rule(g, d, speed=speed) if g < edge_share(d, speed) else None


def jumpy(seed, shares=(.05, .15, .3)):
    j = make_jumps(seed); y = make_noise(seed, ticks=LONG, runs=LONG_RUNS)
    return {g: sway(steer(y, share=g, jumps=j, start=AIM)["value"]) for g in shares}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = make_noise(); A, rows, path = {}, [], {}
    for g, _ in THREE:
        v = steer(z, share=g)["value"]; A[g] = sway(v); path[g] = v[:, 0].copy(); b = sway_band(A[g]); i = mean_band(100 * inside(v))
        rows.append({"share": g, "sway": b[0], "sway_low": b[1], "sway_high": b[2], "rule": rule(g), "inside_pct": i[0], "inside_low": i[1], "inside_high": i[2]})
    del v
    out["by_share"] = rows; wcsv(RES / "by_share.csv", rows)
    out["times"] = {"rule_30_5": rule(.3) / rule(.05), "counted_30_5": list(sway_ratio(A[.3], A[.05])), "counted_15_5": list(sway_ratio(A[.15], A[.05])), "rule_15_5": rule(.15) / rule(.05)}
    a, b = (sway(steer(z, share=g, start=AIM)["value"]) for g in (.3, .05)); out["start_at_aim"] = {"sway30": list(sway_band(a)), "sway5": list(sway_band(b)), "times": list(sway_ratio(a, b))}
    # ---- 遅れ・速さ（式） ----
    rows = []
    for d in range(7):
        r = {g: rule(g, d) for g, _ in THREE}; rows.append({"delay": d, "sway5": r[.05], "sway15": r[.15], "sway30": r[.3], "times_30_5": r[.3] / r[.05] if r[.3] else None})
    out["by_delay"] = rows; wcsv(DATA / "by_delay.csv", rows)
    out["by_speed"] = [{"speed": s, "sway5": rule(.05, 3, s), "sway30": rule(.3, 3, s), "times_30_5": rule(.3, 3, s) / rule(.05, 3, s) if rule(.3, 3, s) else None} for s in (.1, .2, .5, .8)]
    # ---- ぶれの形・大きさ ----
    out["shapes"], out["sizes"] = [], []
    for sh in ("flat", "alike"):
        x = make_noise(shape=sh); a, b = (sway(steer(x, share=g)["value"]) for g in (.3, .05)); out["shapes"].append({"shape": sh, "sway30": list(sway_band(a)), "sway5": list(sway_band(b)), "times": list(sway_ratio(a, b))})
    for s in (.5, 2, 4):
        a, b = (sway(steer(s * z, share=g)["value"]) for g in (.3, .05)); out["sizes"].append({"noise": s, "sway30": list(sway_band(a)), "sway5": list(sway_band(b)), "times": list(sway_ratio(a, b))})
    # ---- 外からの急な動きもある場 ----
    J = jumpy(FIELD_SEED); out["jumps"] = {"sway": {str(round(100 * g)): list(sway_band(v)) for g, v in J.items()}, "times_30_5": list(sway_ratio(J[.3], J[.05])), "times_15_5": list(sway_ratio(J[.15], J[.05]))}
    out["remake"] = []
    for s in SEEDS:
        x = make_noise(s); a, b = (sway(steer(x, share=g)["value"]) for g in (.3, .05)); del x
        q = jumpy(s); out["remake"].append({"seed": s, "times": sway_ratio(a, b)[0], "jumps_times": sway_ratio(q[.3], q[.05])[0]})
    with open(RES / "a3300_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    wcsv(DATA / "run1_ticks_101_200.csv", [{"tick": t, **{f"share{round(100 * g)}": float(path[g][t]) for g in path}} for t in range(101, 201)])

    # ---- 図1：1回目の道 ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, sharey=True)
    for ax, g, c in ((axes[0], .05, GREEN), (axes[1], .3, ORANGE)):
        ax.axhspan(39, 41, color=LIGHT, alpha=.45, lw=0, label="狙いの±1の範囲"); ax.axhline(AIM, color=INK, lw=.9); ax.plot(range(101, 201), path[g][101:201], color=c, lw=2, label=f"差の{round(100 * g)}%ずつ回す"); ax.set_ylabel("装置の値"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    axes[0].set_xlim(101, 200); axes[0].set_ylim(37, 43.6); axes[1].set_xlabel("刻み"); axes[0].set_title("同じ測りのぶれを見て回した1回目の、落ち着いた後の値（遅れ3刻み）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3300_one_run.png", SRC.format("乱数の種 3297") + "。測りのぶれ1は見る値だけに足している")

    # ---- 図2：遅れごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5)); D = out["by_delay"]
    for (g, c), mk in zip(THREE, "so^"):
        k = f"sway{round(100 * g)}"; q = [(o["delay"], o[k]) for o in D if o[k] is not None]; axes[0].plot(*zip(*q), "-", marker=mk, color=c, lw=2, ms=6.5, label=f"差の{round(100 * g)}%ずつ")
    axes[0].set_ylim(0, 2.4); axes[0].set_ylabel("落ち着いた後の揺れ"); axes[0].legend(frameon=False, fontsize=10, loc="upper left"); axes[0].set_title("揺れ", fontsize=11.5); axes[0].set_xlim(-.2, 6.2)
    q = [o for o in D if o["times_30_5"]]; axes[1].bar([o["delay"] for o in q], [o["times_30_5"] for o in q], .62, color="white", edgecolor=INK, lw=1.3)
    for o in q: axes[1].text(o["delay"], o["times_30_5"] + .2, lab(o["times_30_5"]), ha="center", fontsize=10)
    axes[1].text(5.5, .3, "遅れ5・6は\n30%の揺れが育ち\n比べられない", ha="center", fontsize=9.5); axes[1].set_xlim(-.5, 6.5); axes[1].set_ylim(0, 14); axes[1].set_ylabel("30%の揺れは5%の何倍か"); axes[1].set_title("30%と5%の比", fontsize=11.5)
    for ax in axes: ax.set_xlabel("効くまでの遅れ（刻み）")
    fig.suptitle("5%の揺れは遅れであまり変わらず、30%の揺れは遅れとともに大きくなる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3300_by_delay.png", SRC.format("乱数は使わない") + "。測りのぶれ1、とても長く続けたときの式の値")

    # ---- 図3：急な動き ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4)); L = [[o["sway"], o["sway_low"], o["sway_high"]] for o in out["by_share"]]; M = list(out["jumps"]["sway"].values())
    for ax, vs, t in ((axes[0], L, "測りのぶれだけの場"), (axes[1], M, "外からの急な動きもある場")):
        for i, ((g, c), v) in enumerate(zip(THREE, vs)):
            ax.bar([i], [v[0]], .6, color=c, label=f"差の{round(100 * g)}%ずつ"); ax.plot([i, i], v[1:], color=INK, lw=1.4); ax.text(i, v[2] + .02 * max(x[0] for x in vs), lab(v[0]), ha="center", fontsize=10)
        ax.set_xticks(range(3), ["5%", "15%", "30%"]); ax.set_xlabel("1刻みに回す量（差の何%か）"); ax.set_ylim(0, 1.18 * max(x[0] for x in vs)); ax.set_title(t, fontsize=11.5)
    axes[0].set_ylabel("落ち着いた後の揺れ（左右で目盛りが違う）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("小さく回すほど揺れが小さいのは、ほかに動くものがないとき（遅れ3刻み）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3300_with_jumps.png", SRC.format("乱数の種 3297") + "。左は300刻み×10,000回、右は1,100刻み×4,000回")


if __name__ == "__main__":
    main()
