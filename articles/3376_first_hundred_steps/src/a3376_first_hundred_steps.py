"""3376 ぶれ4割で、始めの100刻みの平均で読むと、後ろの300刻みの平均より、そろい具合を何%低く読むのか？（群れの動き）

共通の場（場の種3369）を使う。ぶれ4割・100個・7×7・範囲1で、同じ回の始めの100刻みと後ろの300刻みを比べる。場面の乱数は使わない。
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

HEAD = 100                               # 始めに読む刻みの数


def low(order, skip=0):
    """skip 刻み捨てた次の100刻みの平均は、後ろの300刻みの平均より何%低いか（値・幅の下・幅の上）"""
    r, lo, hi = boot_band(lambda x, y: x / y, order[:, skip:skip + HEAD].mean(1), tail(order))
    return r4([100 * (1 - z) for z in (r, hi, lo)], 2)


def show(name, order, **more):
    return dict(place=name, first100=r4(mean_band(order[:, :HEAD].mean(1))), last300=r4(mean_band(tail(order))), low_pct=low(order),
                runs_first_lower_pct=r4(100 * float((order[:, :HEAD].mean(1) < tail(order)).mean())),
                by50=r4([order[:, i:i + 50].mean() for i in range(0, order.shape[1], 50)]), runs=len(order), **more)


def main():
    out = {"field_check": checked()}
    base = flock(.4)["order"]; out["main"] = show("ぶれ4割", base)
    noise = [show("ぶれ%d割" % round(10 * q), base if q == .4 else flock(q, runs=50 if q == .2 else RUNS)["order"]) for q in (.1, .2, .3, .4, .5, .7)]
    same = flock(.4, same_start=True, runs=50)["order"]; wide = flock(.4, n=200, side=14., runs=40)["order"]; many = flock(.4, n=200, runs=40)["order"]
    place = [show("始めの向きをそろえる", same), show("始めの向きをそろえる・ぶれ1割", flock(.1, same_start=True, runs=50)["order"]), show("始めの向きをそろえる・ぶれ3割", flock(.3, same_start=True, runs=50)["order"]),
             show("範囲2", flock(.4, sight=2.)["order"]), show("範囲0.5", flock(.4, sight=.5)["order"]), show("50個", flock(.4, n=50, runs=50)["order"]), show("200個", many),
             show("200個・14×14", wide), show("1,200刻み", flock(.4, steps=1200, runs=50)["order"]), show("200個・14×14・1,200刻み", flock(.4, n=200, side=14., steps=1200, runs=40)["order"])]
    out["by_noise"] = noise; out["by_place"] = place
    write(RES / "by_place.csv", [{k: v for k, v in r.items() if k != "by50"} for r in noise + place])

    names = (("100個・7×7", base), ("200個・7×7", many), ("200個・14×14", wide)); skips = (0, 25, 50, 100, 150, 200)
    out["by_skip"] = [{"skip": s, **{nm: low(o, s) for nm, o in names}} for s in skips]; write(DATA / "by_skip.csv", out["by_skip"])

    redo = []
    for sd in REMAKES:
        r = {"seed": sd}
        for q, k in ((.4, "low_pct"), (.1, "low_noise1_pct"), (.3, "low_noise3_pct")):
            o = flock(q, seed=sd)["order"]; r[k] = r4(100 * (1 - o[:, :HEAD].mean() / tail(o).mean()), 2)
        redo.append(r)
    out["remake"] = {"rows": redo, "span": {k: span([r[k] for r in redo]) for k in ("low_pct", "low_noise1_pct", "low_noise3_pct")}}
    dump(out, "a3376_main.json")
    lb, ls = base.mean(0), same.mean(0); write(DATA / "order_by_step.csv", [{"step": t + 1, "random_start": r4(lb[t]), "same_start": r4(ls[t])} for t in range(STEPS)])

    # 図1：刻みごとのそろい具合
    m = out["main"]; t = np.arange(1, STEPS + 1); fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.axvspan(0, 100, color=GRAY, alpha=.22, lw=0); ax.axvspan(300, 600, color=GRAY, alpha=.1, lw=0)
    ax.plot(t, ls, color=ORANGE, lw=1.4, label="始めの向きをそろえる"); ax.plot(t, lb, color=BLUE, lw=1.6, label="始めの向きはでたらめ（基本）")
    ax.text(50, .1, f"始めの100刻み\n平均{m['first100'][0]:.4f}", ha="center", fontsize=9.5); ax.text(450, .1, f"後ろの300刻み\n平均{m['last300'][0]:.4f}", ha="center", fontsize=9.5)
    ax.set_xlim(0, 600); ax.set_ylim(0, 1); ax.set_xlabel("刻み"); ax.set_ylabel("そろい具合"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("低いのは、でたらめな向きから始めたときの始めの所だけ（ぶれ4割）", fontsize=12)
    save(fig, "a3376_by_step.png", SRC + "。100個・7×7・範囲1。基本は100回、始めをそろえた方は50回の平均。下の平均は基本のもの")

    # 図2：ぶれの割合ごとの2つの読み方
    fig, ax = plt.subplots(figsize=(8.2, 4.5)); x = np.arange(len(noise))
    for d, k, fc in ((-.19, "first100", "white"), (.19, "last300", BLUE)):
        ax.bar(x + d, [r[k][0] for r in noise], width=.35, color=fc, edgecolor=BLUE, lw=1.4); whisk(ax, x + d, [r[k] for r in noise])
    for i, r in enumerate(noise): ax.text(i, max(r["first100"][2], r["last300"][2]) + .025, f"{r['low_pct'][0]:.2f}%低い", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([r["place"] for r in noise]); ax.set_ylim(0, 1.12); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("そろい具合")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=BLUE, label="始めの100刻み"), Patch(color=BLUE, label="後ろの300刻み")], frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, .92))
    ax.set_title("始めの100刻みで読むと低い。7割では違うとは言えない（100個・7×7）", fontsize=12)
    save(fig, "a3376_by_noise.png", SRC + "。100回（2割は50回）の平均。縦の細い線は95%の幅")

    # 図3：捨てる刻みの数と、低く読む割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); by = out["by_skip"]
    for (nm, _), c, fc, st, d in zip(names, (BLUE, PURPLE, PURPLE), (BLUE, PURPLE, "white"), ("-", "-", "--"), (-2, 0, 2)):
        xs = np.array(skips) + d; ax.plot(xs, [r[nm][0] for r in by], st, marker="o", color=c, mfc=fc, ms=6.5, lw=1.5, label=nm, zorder=4)
        ax.vlines(xs, [r[nm][1] for r in by], [r[nm][2] for r in by], color=INK, lw=.9, zorder=3)
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(skips); ax.set_xlabel("始めに捨てる刻みの数（その次の100刻みを平均する）"); ax.set_ylabel("後ろの300刻みより何%低く読むか", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("広い広場では、100刻み捨ててもまだ低い（ぶれ4割・範囲1）", fontsize=12)
    save(fig, "a3376_by_skip.png", SRC + "。100個は100回、200個は40回。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
