"""3380 点を動かさずその場で向きだけ合わせるのと、1刻みに0.1ずつ進ませるのとで、ぶれ4割のそろい具合はどちらがいくつ高いのか？（群れの動き）

共通の場（場の種3369）を使う。場面の乱数は使わない。進む距離0なら、点は1歩も動かず、向きだけを合わせる。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Wedge, Circle
from common import *

SRC = "出典：作成者が置いた架空の広場と点（乱数の種 3369）"
REMAKES = (336901, 336902, 336903, 336904, 336905)
_done = {}


def R(noise, close=0.0, **kw):
    """1つの置き方の、回ごとの値（同じ置き方は1度だけ計算する）"""
    key = json.dumps([noise, close, sorted(kw.items())])
    if key not in _done:
        o = flock(noise, mates=True, close=close, **kw); f = o["order"]
        blocks = lambda v: np.stack([v[:, i:i + 50].mean(1) for i in range(0, v.shape[1], 50)], 1)
        _done[key] = {"order": tail(f), "lead": tail(o["lead"]), "mates": tail(o["mates"]), "close": tail(o["close"]),
                      "block": blocks(f), "block_lead": blocks(o["lead"])}
    return _done[key]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def M(a, k="order"): return list(mean_band(a[k]))


def D(a, b, k="order"):
    """同じ回どうしの差 a−b の平均と幅（回の数が違うときは、頭からそろう回だけ）"""
    n = min(len(a[k]), len(b[k])); return list(mean_band(a[k][:n] - b[k][:n]))


def Q(a, b, k="order"):
    """平均どうしの比 a÷b と幅"""
    n = min(len(a[k]), len(b[k])); return list(boot_band(lambda x, y: x / y, a[k][:n], b[k][:n]))


def drop(new, old, k="order"):
    """old から new へ何%下がるかと幅"""
    v, lo, hi = Q(new, old, k); return [100 * (1 - v), 100 * (1 - hi), 100 * (1 - lo)]


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".") if nd > 2 else f"{round_half_up(v, nd):.{nd}f}"


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


def arrows(ax, end, colors, side=SIDE, n=POINTS):
    """広場の見本：点の場所と向きの矢"""
    x, y, h = (np.asarray(v[:n], float) for v in end)
    ax.quiver(x, y, np.cos(h), np.sin(h), color=colors, angles="xy", scale_units="xy", scale=2.3, width=0.006, pivot="mid", zorder=3)
    ax.set_xlim(0, side); ax.set_ylim(0, side); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(INK); s.set_linewidth(0.8)


def one(name, noise, runs, **kw):
    a, b = R(noise, step=0., runs=runs, **kw), R(noise, step=.1, runs=runs, **kw)
    return {"setting": name, "runs": runs, "still": M(a), "moving": M(b), "difference": D(b, a), "still_higher_runs_pct": float(100 * (a["order"] > b["order"]).mean()),
            "run_sd": [float(z["order"].std(ddof=1)) for z in (a, b)], "mates": [M(z, "mates")[0] for z in (a, b)]}


def main():
    out = checked()
    out["main"] = m = one("主な場（ぶれ4割・100個・範囲1）", .4, 100); still, base = R(.4, step=0., runs=100), R(.4, step=.1, runs=100)
    out["ceiling"] = {"0.4": ceiling(.4)}
    out["by_step"] = [{"step": s, "runs": 50, "order": M(R(.4, step=s, runs=50)), "minus_still": D(R(.4, step=s, runs=50), still), "mates": M(R(.4, step=s, runs=50), "mates")[0]} for s in (.01, .03, .05, .2, .5, 1.)]
    out["step_005_minus_003"] = D(R(.4, step=.05, runs=50), R(.4, step=.03, runs=50))
    out["by_noise"] = [one(f"ぶれ{int(round(10 * q))}割", q, 50) for q in (.1, .2, .3, .5, .6)]
    out["others"] = [one("50個", .4, 50, n=50), one("200個", .4, 40, n=200), one("範囲2", .4, 50, sight=2.), one("広場5×5", .4, 50, side=5.), one("広場14×14", .4, 50, side=14.), one("1200刻み", .4, 50, steps=1200)]
    rows = []
    for sd in REMAKES:
        p, q = (float(R(.4, step=s, runs=100, seed=sd)["order"].mean()) for s in (0., .1)); rows.append({"seed": sd, "still": p, "moving": q, "difference": q - p})
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in ("still", "moving", "difference")}}
    dump(out, "a3380_main.json")
    allr = [m] + out["by_noise"] + out["others"]
    write(RES / "sweeps.csv", [{"setting": r["setting"], "runs": r["runs"], "still": r["still"][0], "moving": r["moving"][0], "difference": r["difference"][0], "low": r["difference"][1], "high": r["difference"][2], "still_higher_runs_pct": r["still_higher_runs_pct"],
                                "mates_still": r["mates"][0], "mates_moving": r["mates"][1]} for r in allr])
    write(DATA / "order_per_run.csv", [{"run": i + 1, "still": float(p), "moving": float(q)} for i, (p, q) in enumerate(zip(still["order"], base["order"]))])
    ls, lm = (R(.4, step=s, runs=50, steps=1200)["block"].mean(0) for s in (0., .1))
    write(DATA / "order_by_50_steps.csv", [{"from_step": 50 * i + 1, "to_step": 50 * i + 50, "still": float(p), "moving": float(q)} for i, (p, q) in enumerate(zip(ls, lm))])

    # 図1：回ごとのそろい具合
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.6), sharex=True, sharey=True); bins = np.arange(.2, .8001, .02)
    for ax, z, col, ti in ((axes[0], still, ORANGE, "止まったまま、向きだけ合わせる"), (axes[1], base, BLUE, "1刻みに0.1進む")):
        v = z["order"]; ax.hist(v, bins=bins, color=col, edgecolor="white", lw=.6, label=ti); ax.axvline(v.mean(), color=INK, lw=1.4, label=f"100回の平均 {t(v.mean())}"); ax.set_ylabel("回の数（100回のうち）"); ax.legend(frameon=False, loc="upper left")
    axes[1].set_xlabel("そろい具合（回ごとの、後ろの300刻みの平均）"); axes[1].set_xlim(0, 1); axes[0].set_title("止まったままは、低い方へ広く散らばる（ぶれ4割・100個）"); save(fig, "a3380_per_run.png", SRC)

    # 図2：進む距離と刻み
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True); ax = axes[0]
    pts = [(0., m["still"], ORANGE, "s")] + sorted([(r["step"], r["order"], ORANGE, "s") for r in out["by_step"]] + [(.1, m["moving"], BLUE, "o")], key=lambda z: z[0])
    ax.plot(range(8), [p[1][0] for p in pts], color=GRAY, lw=1, zorder=1)
    for x, p in enumerate(pts): whisk(ax, x, p[1]); ax.plot(x, p[1][0], p[3], color=p[2], ms=8, zorder=6); ax.text(x, p[1][2] + .02, t(p[1][0], 3), ha="center", fontsize=8.5)
    ax.set_xlim(-.6, 7.5); ax.set_xticks(range(8)); ax.set_xticklabels(["0"] + [f"{p[0]:g}" for p in pts[1:]]); ax.set_xlabel("1刻みに進む距離（目もりの間は等しくない）"); ax.set_ylabel("そろい具合"); ax.set_ylim(0, 1); ax.set_title("少しでも進ませると上がる")
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", lw=0, ms=8, label="主な場（0.1進む）"), Line2D([], [], color=ORANGE, marker="s", lw=0, ms=8, label="進む距離を変えたもの"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, loc="lower right")
    ax = axes[1]; x = 50 * np.arange(len(ls)) + 25
    ax.plot(x, lm, "-o", color=BLUE, ms=4, label="1刻みに0.1進む"); ax.plot(x, ls, "--s", color=ORANGE, ms=4, label="止まったまま"); ax.set_xlim(0, 1200); ax.set_xticks(range(0, 1201, 200)); ax.set_xlabel("刻み（50刻みごとの平均、50回）"); ax.set_title("1,200刻み待っても追いつかない"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a3380_step_and_time.png", SRC)

    # 図3：置き方ごとの差
    fig, ax = plt.subplots(figsize=(9.2, 4.8)); by = {r["setting"]: r for r in allr}
    order = [("ぶれ1割", "ぶれ1割"), ("ぶれ2割", "ぶれ2割"), ("ぶれ3割", "ぶれ3割"), ("主な場（ぶれ4割）", m["setting"]), ("ぶれ5割", "ぶれ5割"), ("ぶれ6割", "ぶれ6割"), ("4割・50個", "50個"), ("4割・200個", "200個"), ("4割・範囲2", "範囲2"), ("4割・広場5×5", "広場5×5"), ("4割・広場14×14", "広場14×14")]
    for y, (nm, k) in enumerate(order):
        d = by[k]["difference"]; ax.barh(y, d[0], facecolor="white", edgecolor=INK, lw=1.4, height=.6); ax.hlines(y, d[1], d[2], color=INK, lw=1.3); ax.text(max(d[2], 0) + .004, y, t(d[0]), va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(range(len(order))); ax.set_yticklabels([o[0] for o in order]); ax.invert_yaxis(); ax.set_xlim(-.005, .23); ax.set_xlabel("そろい具合の差（0.1進む − 止まったまま）")
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="2つの差"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, loc="lower right"); ax.set_title("範囲2では、差がほぼ消える"); save(fig, "a3380_by_setting.png", SRC)


if __name__ == "__main__":
    main()
