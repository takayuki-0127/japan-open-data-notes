"""3375 見る相手の数を「点の数×円の広さ÷広場の広さ」で見込むと、ぶれ4割で群れができた後の本当の相手の数を何%少なく見るのか？（群れの動き）

共通の場（場の種3369）を使う。ぶれ4割・100個・7×7・範囲1で、後ろの300刻みの相手の数（自分は入れない）を数え、式の見込みと比べる。場面の乱数は使わない。
"""
import csv, json
from common import *
from matplotlib.patches import Patch

SRC = "出典：作成者が置いた架空の広場の点（乱数の種 3369）"
REMAKES = (336901, 336902, 336903, 336904, 336905)


def r4(v, nd=4):
    """四捨五入。並びなら1つずつ"""
    return [r4(z, nd) for z in v] if isinstance(v, (list, tuple, np.ndarray)) else round_half_up(v, nd)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["/".join(map(str, v)) if isinstance(v, list) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def differ(a, b):
    """同じ回どうしの差 a−b の平均と幅（回の数が違うときは、頭からそろう回だけ）"""
    n = min(len(a), len(b)); return r4(mean_band(a[:n] - b[:n]))


def span(v): return [min(v), max(v)]


def whisk(ax, x, bands):
    b = np.array(bands); ax.vlines(x, b[:, 1], b[:, 2], color=INK, lw=1.2, zorder=5)


def guess(points, sight=SIGHT, side=SIDE):
    """点の数×円の広さ÷広場の広さ"""
    return points * np.pi * sight ** 2 / side ** 2


def low(e, band):
    """見込み e は、本当の数（値・幅の下・幅の上）より何%少ないか"""
    return r4([100 * (1 - e / z) for z in band], 2)


def count(name, noise, **kw):
    n, s, d = kw.get("n", POINTS), kw.get("sight", SIGHT), kw.get("side", SIDE)
    m = mean_band(tail(flock(noise, mates=True, **kw)["mates"])); e, e1 = guess(n, s, d), guess(n - 1, s, d)
    return {"place": name, "mates": r4(m), "guess": r4(e), "low_pct": low(e, m), "guess_without_self": r4(e1), "low_without_self_pct": low(e1, m), "runs": kw.get("runs", RUNS)}


def main():
    out = {"field_check": checked()}
    f = flock(.4, mates=True, keep=True); still = flock(1., mates=True, runs=50)["mates"].mean(0); v = tail(f["mates"]); m = mean_band(v); e, e1 = guess(100), guess(99)
    out["main"] = {"mates": r4(m), "guess": r4(e), "low_pct": low(e, m), "guess_without_self": r4(e1), "low_without_self_pct": low(e1, m),
                   "times_guess": r4(m[0] / e), "first_step_mates": r4(float(f["mates"][:, 0].mean())), "runs_above_guess_pct": r4(100 * float((v > e).mean()))}

    noise = [dict(noise=q, **(count("ぶれ%d割" % round(10 * q), q, **({} if q in (.1, .3, .4, .5, .7) else dict(runs=50))))) for q in (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)]
    place = [count(nm, q, **kw) for nm, q, kw in (
        ("止まったまま", .4, dict(step=0.)), ("範囲0.5", .4, dict(sight=.5)), ("範囲2", .4, dict(sight=2.)), ("0.2より近い仲間からはなれる", .4, dict(apart=.2)),
        ("50個", .4, dict(n=50, runs=50)), ("200個", .4, dict(n=200, runs=40)), ("5×5の広場", .4, dict(side=5., runs=50)), ("14×14の広場", .4, dict(side=14., runs=50)),
        ("始めの向きをそろえる", .4, dict(same_start=True, runs=50)), ("1,200刻み", .4, dict(steps=1200, runs=50)), ("50個・ぶれ1割", .1, dict(n=50, runs=50)), ("200個・ぶれ1割", .1, dict(n=200, runs=40)))]
    out["by_noise"] = noise; out["by_place"] = place
    write(RES / "by_place.csv", [{k: z for k, z in r.items() if k != "noise"} for r in noise + place])

    redo = []
    for sd in REMAKES:
        a, b = (tail(flock(q, mates=True, seed=sd)["mates"]).mean() for q in (.4, .1))
        redo.append({"seed": sd, "mates": r4(a), "low_pct": r4(100 * (1 - e / a), 2), "low_noise1_pct": r4(100 * (1 - e / b), 2)})
    out["remake"] = {"rows": redo, "span": {k: span([r[k] for r in redo]) for k in ("mates", "low_pct", "low_noise1_pct")}}
    dump(out, "a3375_main.json")
    line = f["mates"].mean(0); write(DATA / "mates_by_step.csv", [{"step": t + 1, "noise4": r4(line[t]), "noise10": r4(still[t])} for t in range(STEPS)])

    # 図1：刻みごとの相手の数と見込み
    fig, ax = plt.subplots(figsize=(7.8, 4.3)); t = np.arange(1, STEPS + 1)
    ax.plot(t, line, color=BLUE, lw=1.6, label="ぶれ4割"); ax.plot(t, still, color=BLUE, lw=1.1, ls="-.", label="ぶれ10割（向きはでたらめ）")
    ax.axhline(e, color=GRAY, ls="--", lw=1.8, label=f"見込み（式）{e:.4f}個"); ax.axvspan(300, 600, color=GRAY, alpha=.13, lw=0)
    ax.text(450, 1.0, "後ろの300刻みで数える", ha="center", fontsize=9.5); ax.set_xlim(0, 600); ax.set_ylim(0, 11.5)
    ax.set_xlabel("刻み"); ax.set_ylabel("相手の数（自分は入れない）"); ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, .12))
    ax.set_title("ぶれ4割では、始めは見込みに近く、すぐに増える（100個・範囲1）", fontsize=12)
    save(fig, "a3375_by_step.png", SRC + "。4割は100回、10割は50回の平均")

    # 図2：ぶれの割合と相手の数
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(11)
    ax.bar(x, [r["mates"][0] for r in noise], color=BLUE, width=.62, label="数えた相手の数"); whisk(ax, x, [r["mates"] for r in noise])
    ax.axhline(e, color=GRAY, ls="--", lw=1.8, label=f"見込み（式）{e:.4f}個")
    for i, r in enumerate(noise): ax.text(i, r["mates"][2] + .25, f"{r['low_pct'][0]:.1f}%".replace("-", "−"), ha="center", fontsize=8.8)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}割" for i in x]); ax.set_ylim(0, 17.5); ax.set_xlabel("向きのぶれ"); ax.set_ylabel("相手の数（自分は入れない）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("ぶれが小さいほど見込みは外れ、10割ではほぼ当たる（100個・範囲1）", fontsize=12)
    save(fig, "a3375_by_noise.png", SRC + "。棒の上は、見込みが何%少ないか（負なら多い）。1・3・4・5・7割は100回、ほかは50回の平均")

    # 図3：置き方ごとの、少なく見る割合
    sel = [dict(place="基本（100個・範囲1）", low_pct=out["main"]["low_pct"])] + place[:6]; col = [BLUE] + [ORANGE] * 4 + [LIGHT, PURPLE]
    fig, ax = plt.subplots(figsize=(8, 4.3)); y = np.arange(7)[::-1]
    ax.barh(y, [r["low_pct"][0] for r in sel], color=col, edgecolor=[INK if c == LIGHT else c for c in col], height=.6, lw=.8)
    ax.hlines(y, [r["low_pct"][1] for r in sel], [r["low_pct"][2] for r in sel], color=INK, lw=1.2, zorder=5)
    for i, r in zip(y, sel): ax.text(max(r["low_pct"][2], 0) + .8, i, f"{r['low_pct'][0]:.2f}%".replace("-", "−"), va="center", fontsize=9.5)
    ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_yticks(y); ax.set_yticklabels([r["place"] for r in sel], fontsize=9.5); ax.set_xlim(-4, 84); ax.set_xticks(range(0, 61, 10))
    ax.set_xlabel("見込みが、本当の相手の数より何%少ないか（負なら多い）")
    ax.legend(handles=[Patch(color=BLUE, label="基本"), Patch(color=ORANGE, label="決まりを1つ変えたもの"), Patch(facecolor=LIGHT, edgecolor=INK, label="50個"), Patch(color=PURPLE, label="200個")], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("止まったままなら見込みはほぼ当たり、範囲0.5では大きく外れる（ぶれ4割）", fontsize=12)
    save(fig, "a3375_by_place.png", SRC + "。100回（50個は50回、200個は40回）の平均。横の細い線は95%の幅")


if __name__ == "__main__":
    main()
