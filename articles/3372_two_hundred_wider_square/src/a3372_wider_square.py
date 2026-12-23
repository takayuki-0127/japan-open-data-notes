"""3372 広場も14×14に広げて込み具合を50個のときと同じにすると、200個のそろい具合は50個より上がるのか、下がるのか、いくつ違うのか？（群れの動き）

込み具合をそろえて50個と200個を比べ、ぶれ・見る範囲・刻みの数・始めの向きを変えて向きが変わらないかを確かめる。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3369）"
REMAKE = tuple(336901 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def order(noise, **kw):
    """回ごとの、後ろの300刻みのそろい具合"""
    return tail(flock(noise, **kw)["order"])


def diff(a, b):
    """同じ回どうしの差 a−b の平均と幅（頭からそろう回だけ）"""
    n = min(len(a), len(b)); return mean_band(a[:n] - b[:n])


def times(a, b):
    """平均どうしの比 a÷b と幅（頭からそろう回だけ）"""
    n = min(len(a), len(b)); return boot_band(lambda x, y: x / y, a[:n], b[:n])


def err(b):
    return [[b[0] - b[1]], [b[2] - b[0]]]


def two(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


WIDE = dict(n=200, side=14.)


def row(name, a, b, **more):
    """7×7の50個 a と14×14の200個 b の平均と差（200個−50個）"""
    x, y, e, t = mean_band(a), mean_band(b), diff(b, a), times(b, a)
    return {"setting": name, **more, "order_50": x[0], "low_50": x[1], "high_50": x[2], "order_wide": y[0], "low_wide": y[1], "high_wide": y[2],
            "diff": e[0], "diff_low": e[1], "diff_high": e[2], "times": t[0], "times_low": t[1], "times_high": t[2]}


def blocks(o):
    """50刻みごとの平均（回の平均）"""
    return [float(o[:, i:i + 50].mean()) for i in range(0, o.shape[1], 50)]


def main():
    out = {"field_check": checked()}
    a, b, c = flock(.5, n=50, mates=True, keep=True), flock(.5, mates=True, keep=True, **WIDE), flock(.5, n=200, mates=True, keep=True)
    va, vb, vc = (tail(z["order"]) for z in (a, b, c)); main_row = row("ぶれ5割・範囲1", va, vb, noise=.5, sight=1.)
    out["main"] = main_row; out["order_200_same_square"] = mean_band(vc); out["same_square_minus_wide"] = diff(vc, vb); out["same_square_minus_50"] = diff(vc, va)
    out["run_wide_lower_pct"] = float(100 * (vb < va).mean())
    out["mates"] = {k: mean_band(tail(z["mates"])) for k, z in (("50", a), ("wide", b), ("200_same_square", c))}
    out["chance"] = {"50": random_order(50), "200": random_order(200), "diff": random_order(200) - random_order(50)}
    # ---- ほかの置き方 ----
    rows = []
    for q in (.1, .3, .4, .5, .7):
        rows.append(main_row if q == .5 else row(f"ぶれ{round(q * 10)}割・範囲1", order(q, n=50, runs=50), order(q, runs=40, **WIDE), noise=q, sight=1.))
    rows.append(row("ぶれ5割・範囲2", order(.5, n=50, sight=2., runs=50), order(.5, sight=2., runs=40, **WIDE), noise=.5, sight=2.)); out["settings"] = rows
    # ---- 刻みを2倍にする・始めの向きをそろえる ----
    steps, line = [], {}
    for q in (.1, .3, .5):
        x, y = flock(q, n=50, steps=1200, runs=50)["order"], flock(q, steps=1200, runs=40, **WIDE)["order"]; line[q] = (blocks(x), blocks(y))
        steps.append(row(f"ぶれ{round(q * 10)}割・1,200刻み", tail(x), tail(y), noise=q))
    out["steps_1200"] = steps; out["same_start_wide"] = mean_band(order(.5, same_start=True, runs=40, **WIDE))
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        x, y = float(order(.5, n=50, seed=s).mean()), float(order(.5, seed=s, **WIDE).mean()); remake.append({"seed": s, "order_50": x, "order_wide": y, "diff": y - x, "times": y / x})
    out["remake"] = remake
    json.dump(out, open(RES / "a3372_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", rows); write_csv(RES / "steps_1200.csv", steps); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "order_50": float(va[i]), "order_wide": float(vb[i]), "order_200_same_square": float(vc[i])} for i in range(RUNS)])
    write_csv(DATA / "every_50_steps.csv", [{"from_step": 50 * i + 1, "to_step": 50 * i + 50} | {f"{k}_noise{q}": line[q][j][i] for q in line for j, k in enumerate(("order_50", "order_wide"))} for i in range(24)])

    # ---- 図1：3つの場 ----
    L50, LW, L200 = dict(color=LIGHT, ec=INK, lw=.7), dict(color="white", ec=PURPLE, hatch="///", lw=1.5), dict(color=PURPLE)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, (m, kw, nm) in enumerate(((mean_band(va), L50, "50個・7×7"), (mean_band(vb), LW, "200個・14×14（込み具合が同じ）"), (mean_band(vc), L200, "200個・7×7（込み具合が4倍）"))):
        ax.bar(i, m[0], .58, label=nm, **kw); ax.errorbar(i, m[0], yerr=err(m), fmt="none", ecolor=INK, lw=1.2, capsize=4); ax.text(i, m[2] + .02, two(m[0], 4), ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["50個\n7×7", "200個\n14×14", "200個\n7×7"]); ax.set_ylim(0, 1); ax.set_ylabel("そろい具合"); ax.legend(fontsize=9.5, frameon=False, loc="upper left"); ax.set_title("同じ200個でも、広場も広げると50個より下がり、広げなければ上がる", fontsize=12)
    save(fig, "a3372_three_squares.png", SRC + "。ぶれ5割、見る範囲1。細い線は95%の幅")

    # ---- 図2：6通りの差 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); d = [r["diff"] for r in rows]; ax.bar(range(6), d, .58, color="white", ec=INK, lw=1.2, label="200個・14×14 − 50個・7×7"); ax.axhline(0, color=INK, ls=":", lw=1.2, label="差0")
    for i, r in enumerate(rows): ax.errorbar(i, r["diff"], yerr=err((r["diff"], r["diff_low"], r["diff_high"])), fmt="none", ecolor=INK, lw=1, capsize=3); ax.text(i, r["diff_low"] - .006, ("−" if r["diff"] < 0 else "+") + two(abs(r["diff"]), 4), ha="center", va="top", fontsize=9.5)
    ax.set_xticks(range(6)); ax.set_xticklabels([r["setting"].replace("・", "\n") for r in rows]); ax.set_ylim(-.23, .03); ax.set_ylabel("そろい具合の差"); ax.legend(fontsize=9.5, frameon=False, loc="lower right", bbox_to_anchor=(1, .0)); ax.set_title("試した6通りでは、どれも下がった。大きさは大きく違う", fontsize=12)
    save(fig, "a3372_six_settings.png", SRC + "。込み具合は同じ。細い線は95%の幅")

    # ---- 図3：刻みを延ばす ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True); x = np.arange(24) * 50 + 25
    for ax, q in zip(axes, line):
        ax.plot(x, line[q][0], color=INK, lw=2.6); ax.plot(x, line[q][0], color=LIGHT, lw=1.6, marker="o", ms=4, mec=INK, mew=.5, label="50個・7×7"); ax.plot(x, line[q][1], color=PURPLE, lw=1.6, marker="o", ms=4.5, mfc="white", label="200個・14×14")
        ax.axvspan(300, 600, color=GRAY, alpha=.18, lw=0, label="主な値を測る300刻み"); ax.set_ylim(0, 1); ax.set_xticks((0, 300, 600, 900, 1200)); ax.set_xticklabels(["0", "300", "600", "900", "1,200"]); ax.set_title(f"ぶれ{round(q * 10)}割", fontsize=12); ax.set_xlabel("刻み")
    axes[0].set_ylabel("50刻みごとの平均のそろい具合"); axes[0].legend(fontsize=9, frameon=False, loc="lower right"); fig.suptitle("1,200刻みまで延ばしても、200個・14×14は50個に追いつかない", y=.98); fig.tight_layout()
    save(fig, "a3372_longer.png", SRC + "。50個は50回、200個は40回の平均", y=-.01)

    # ---- 図4：見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.6), gridspec_kw=dict(width_ratios=(1, 2)))
    for ax, z, s, c_, n in ((axes[0], a, 7, LIGHT, 50), (axes[1], b, 14, PURPLE, 200)):
        px, py, h = z["end"][0]; ax.quiver(px, py, .45 * np.cos(h), .45 * np.sin(h), color=c_ if n == 50 else "white", ec=INK if n == 50 else PURPLE, lw=.5 if n == 50 else .8, angles="xy", scale_units="xy", scale=1, units="xy", width=.075, pivot="mid", label=f"{n}個・{s}×{s}")
        ax.set_xlim(0, s); ax.set_ylim(0, s); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [q.set_visible(True) for q in ax.spines.values()]; ax.set_title(f"{n}個・{s}×{s}\nこの刻みのそろい具合 {two(z['order'][0, -1])}", fontsize=11.5); ax.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.01))
    fig.suptitle("1回目の、いちばん後ろの刻みの場所と向き（ぶれ5割）", y=1.03); fig.tight_layout()
    save(fig, "a3372_sample.png", SRC + "。見る範囲1、矢の長さは2つで同じ。1回の1刻みだけの姿で、平均の値ではない", y=-.04)


if __name__ == "__main__":
    main()
