"""3425 全部の面の吸う割合を0.2から0.4に倍にすると、数えた響きの長さは半分になるのか、何%になるのか？（響きの長さ）

共通の場（場の種3417）を使う。0.2の部屋と0.4の部屋を、同じ番号の回で対にして比べる。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (trace, read_time, level, formula_add, formula_left, mean_absorb, mean_band, boot_band, ratio_of_means, field_check, rounded,
                    fast_lib, FIELD_EXPECTED, FIELD_SEED, ROOM, LONG, EVEN, SMOOTH, DIFFUSE, STEP, REPS, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
FEW = 40                                  # 確かめの表の回数
WAYS = {"diffuse": DIFFUSE, "smooth": SMOOTH}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def slow_check(**k):
    """numpy だけの版と C の版の答えの、いちばん大きい違い（400本・2回）"""
    a, b = (trace(seed=FIELD_SEED, lines=400, reps=2, slow=s, **k) for s in (False, True))
    return {"used_c": bool(fast_lib()), "largest_gap": float(np.abs(a - b).max())}


def same(v):
    return (v,) * 6


def floor(v):
    """床だけが v、ほかの面は0.05"""
    return (.05,) * 4 + (v, .05)


def times(room, absorb, way, seed=FIELD_SEED, reps=FEW, cut=(5, 35), **k):
    return read_time(trace(room, absorb, way, seed=seed, reps=reps, **k), *cut)


def percent(after, before):
    """あとの長さは、前の長さの何%か（回で対にする）"""
    return tuple(100 * v for v in boot_band(ratio_of_means, after, before))


def pair(before, after):
    return {"before_sec": mean_band(before), "after_sec": mean_band(after), "after_pct": percent(after, before)}


def formulas(room, a, b):
    return {"add_pct": 100 * formula_add(room, b) / formula_add(room, a), "left_pct": 100 * formula_left(room, b) / formula_left(room, a)}


def main():
    out = checked(); out["slow_check"] = slow_check(room=ROOM, absorb=EVEN, scatter=DIFFUSE)
    out["formula"] = {"add_sec": [formula_add(ROOM, same(v)) for v in (.2, .4)], "left_sec": [formula_left(ROOM, same(v)) for v in (.2, .4)], **formulas(ROOM, EVEN, same(.4))}
    out["main"], curve, runs = {}, {}, {}
    for nm, way in WAYS.items():
        E, H = trace(ROOM, EVEN, way, seed=FIELD_SEED), trace(ROOM, same(.4), way, seed=FIELD_SEED)
        a, b = read_time(E), read_time(H); out["main"][nm] = pair(a, b); runs[nm] = (a, b); curve[nm] = (level(E.mean(0))[0], level(H.mean(0))[0])
        out["main"][nm]["read_cut_pct"] = {"%d-%d" % c: percent(read_time(H[:FEW], *c), read_time(E[:FEW], *c)) for c in ((0, 10), (5, 25), (5, 65))}
    out["remake"] = [{"seed": s, **{nm: pair(times(ROOM, EVEN, w, s, REPS), times(ROOM, same(.4), w, s, REPS)) for nm, w in WAYS.items()}} for s in REMAKES]
    out["by_base"] = {}
    for x in (.02, .05, .1, .3, .45):
        out["by_base"][str(x)] = {**pair(times(ROOM, same(x), DIFFUSE, seconds=9.), times(ROOM, same(2 * x), DIFFUSE, seconds=9.)), **formulas(ROOM, same(x), same(2 * x))}
    out["long_room"] = {nm: {**pair(times(LONG, EVEN, w), times(LONG, same(.4), w)), **formulas(LONG, EVEN, same(.4))} for nm, w in WAYS.items()}
    out["floor_only"] = {nm: pair(times(ROOM, floor(.4), w), times(ROOM, floor(.8), w)) for nm, w in WAYS.items()}
    out["floor_only"].update(mean_absorb=[mean_absorb(ROOM, floor(v)) for v in (.4, .8)], **formulas(ROOM, floor(.4), floor(.8)))
    out["floor_remake"] = [{"seed": s, **{nm: percent(times(ROOM, floor(.8), w, s), times(ROOM, floor(.4), w, s)) for nm, w in WAYS.items()}} for s in REMAKES]
    dump(out, "a3425_main.json")
    base = [{"base": x, "doubled": 2 * x, "diffuse_after_pct": v["after_pct"][0], "low": v["after_pct"][1], "high": v["after_pct"][2], "add_pct": v["add_pct"], "left_pct": v["left_pct"], "runs": FEW} for x, v in ((float(k), v) for k, v in out["by_base"].items())]
    m = out["main"]["diffuse"]["after_pct"]; base.append({"base": .2, "doubled": .4, "diffuse_after_pct": m[0], "low": m[1], "high": m[2], "add_pct": out["formula"]["add_pct"], "left_pct": out["formula"]["left_pct"], "runs": REPS})
    base.sort(key=lambda r: r["base"]); write(RES / "by_base.csv", base)
    write(DATA / "runs.csv", [{"run": i + 1, "diffuse_02": float(runs["diffuse"][0][i]), "diffuse_04": float(runs["diffuse"][1][i]), "smooth_02": float(runs["smooth"][0][i]), "smooth_04": float(runs["smooth"][1][i])} for i in range(REPS)])
    write(DATA / "fall_curves.csv", [{"sec": i * STEP, **{f"{n}_{t}": float(curve[n][j][i]) for n in WAYS for j, t in enumerate(("02", "04"))}} for i in range(0, 601, 5)])

    # 図
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True); t = np.arange(601) * STEP
    for ax, nm, c, ti in zip(axs, WAYS, (ORANGE, BLUE), ("いつも散る壁", "なめらかな壁")):
        v = out["main"][nm]
        for j, (ls, q, key) in enumerate((("-", "0.2", "before_sec"), ("--", "0.4", "after_sec"))): ax.plot(t, curve[nm][j][:601], color=c, ls=ls, lw=1.8, label=f"全部の面が{q}（響きの長さ{v[key][0]:.3f}秒）")
        for y in (-5, -35): ax.axhline(y, color=INK, ls=":", lw=1)
        ax.set(xlabel="出した時からの秒数", xlim=(0, .5), ylim=(-50, 9)); ax.set_title(f"{ti}：倍にすると{v['after_pct'][0]:.1f}%"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axs[0].set_ylabel("音の強さ（デシベル。出した瞬間が0）"); axs[0].text(.005, -39.5, "点線の間（5〜35）で読む", fontsize=9, color=INK)
    fig.tight_layout(); save(fig, "a3425_fall.png", SOURCE + "。8×6×3mの部屋、4,000本を100回計算し直した平均の下がり方")

    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = [r["base"] for r in base]; g = np.linspace(.01, .47, 200)
    ax.axhline(50, color=GRAY, lw=1.8, label="式：足す形（いつも50%）"); ax.plot(g, [100 * math.log(1 - v) / math.log(1 - 2 * v) for v in g], color=GRAY, ls="--", lw=1.8, label="式：残る割合の形")
    ax.plot(x, [r["diffuse_after_pct"] for r in base], "o", color=ORANGE, ms=8, label="数えた値：いつも散る壁"); q = out["main"]["smooth"]["after_pct"][0]; ax.plot([.2], [q], "s", color=BLUE, ms=7, label="数えた値：なめらかな壁（0.2→0.4だけ）")
    for r in base: ax.text(r["base"], r["diffuse_after_pct"] + (1.6 if r["base"] > .15 else -5.4 if r["base"] == .1 else -3.6), f"{r['diffuse_after_pct']:.1f}%", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.5))
    ax.set(xlabel="倍にする前の吸う割合", ylabel="倍にしたあとの長さ（前の長さの何%か）", ylim=(0, 60), xlim=(0, .48)); ax.set_xticks(x, [f"{v:g}" for v in x]); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("もとの吸う割合が大きいほど、倍にしたとき半分より短くなる"); save(fig, "a3425_by_base.png", SOURCE + "。8×6×3mの部屋、全部の面を同じ割合にする。0.2→0.4は100回、ほかは40回")

    L, F = out["long_room"], out["floor_only"]; M = out["main"]
    rows = [("8×6×3 全部の面 0.2→0.4", M["diffuse"]["after_pct"], M["smooth"]["after_pct"]), ("20×4×3 全部の面 0.2→0.4", L["diffuse"]["after_pct"], L["smooth"]["after_pct"]), ("8×6×3 床だけ 0.4→0.8", F["diffuse"]["after_pct"], F["smooth"]["after_pct"])]
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); y = np.arange(3)[::-1]
    for d, c, lab, k in ((.19, ORANGE, "いつも散る壁", 1), (-.19, BLUE, "なめらかな壁", 2)):
        v = [r[k] for r in rows]; ax.barh(y + d, [p[0] for p in v], .34, color=c, label=lab); ax.hlines(y + d, [p[1] for p in v], [p[2] for p in v], color=INK, lw=1.4)
        for b, p in zip(y + d, v): ax.text(p[0] - 1.6, b, f"{p[0]:.1f}%", va="center", ha="right", color="white", fontweight="bold", fontsize=10)
    ax.axvline(50, color=INK, ls=":", lw=1.2, label="半分"); ax.set_yticks(y, [r[0] for r in rows]); ax.set(xlabel="倍にしたあとの長さ（前の長さの何%か）", xlim=(0, 112)); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, .98))
    ax.set_title("床だけを倍にすると、なめらかな壁では1割ほどしか縮まない"); save(fig, "a3425_cases.png", SOURCE + "。いちばん上は100回、ほかは40回。床だけの部屋は、ほかの面が0.05")


if __name__ == "__main__":
    main()
