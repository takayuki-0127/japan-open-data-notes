"""3370 向きのぶれを端から端の1割・3割・5割・7割と上げると、そろい具合はどの段でいちばん大きく落ち、いくつからいくつになるのか？（群れの動き）

4つのぶれのそろい具合と段ごとの落ちを数え、細かいぶれ・点の数・見る範囲・ぶれの形を変えて確かめる。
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


LEVELS = (.1, .3, .5, .7)
FINE_LEVELS = (0., .1, .2, .3, .35, .4, .45, .5, .55, .6, .7, .8, .9, 1.)
STAGES = ("1割→3割", "3割→5割", "5割→7割")


def main():
    out = {"field_check": checked()}
    # ---- 細かいぶれ（主な4つと4割は100回、ほかは50回） ----
    full = {q: flock(q, runs=RUNS if q in (.1, .3, .4, .5, .7) else 50)["order"] for q in FINE_LEVELS}
    v = {q: tail(full[q]) for q in full}; rows = []
    for q in FINE_LEVELS:
        m = mean_band(v[q]); rows.append({"noise": q, "runs": len(v[q]), "order": m[0], "low": m[1], "high": m[2], "ceiling": ceiling(q), "sd_between_runs": float(v[q].std(ddof=1)), "sd_between_steps": float(full[q][:, -TAIL:].std(1).mean())})
    out["fine"] = rows; out["main"] = {str(q): mean_band(v[q]) for q in LEVELS}
    d = [v[a] - v[b] for a, b in zip(LEVELS, LEVELS[1:])]
    out["drops"] = {s: mean_band(x) for s, x in zip(STAGES, d)}; out["drop_35_minus_57"] = mean_band(d[1] - d[2]); out["drop_35_minus_13"] = mean_band(d[1] - d[0])
    out["largest_stage_by_run_pct"] = {s: float(100 * (np.argmax(np.stack(d), 0) == i).mean()) for i, s in enumerate(STAGES)}
    out["drop_other_cuts"] = {"2割→4割": diff(v[.2], v[.4]), "4割→6割": diff(v[.4], v[.6]), "6割→8割": diff(v[.6], v[.8])}
    # ---- 点の数・見る範囲を変える ----
    sets = {"100個・範囲1": v}
    for nm, kw, few in (("50個・範囲1", dict(n=50), 50), ("200個・範囲1", dict(n=200), 40), ("100個・範囲0.5", dict(sight=.5), 50), ("100個・範囲2", dict(sight=2.), 50)):
        sets[nm] = {q: order(q, runs=RUNS if q == .5 and "n" in kw else few, **kw) for q in LEVELS}
    table = []
    for nm, s in sets.items():
        g = [float(s[q].mean()) for q in LEVELS]; f = [g[i] - g[i + 1] for i in range(3)]; k = min(len(s[q]) for q in LEVELS)
        o = sorted(range(3), key=lambda i: -f[i]); e = [s[a][:k] - s[b][:k] for a, b in zip(LEVELS, LEVELS[1:])]; m = mean_band(e[o[0]] - e[o[1]])
        table.append({"setting": nm} | {f"order_{q}": x for q, x in zip(LEVELS, g)} | {f"drop{i + 1}": f[i] for i in range(3)} | {"largest": STAGES[o[0]], "second": STAGES[o[1]], "lead": m[0], "lead_low": m[1], "lead_high": m[2]})
    c = [ceiling(q) for q in LEVELS]
    out["settings"] = table; out["ceiling_drops"] = [c[i] - c[i + 1] for i in range(3)]
    out["peak_shape"] = {str(q): mean_band(order(q, shape="peak", runs=50)) for q in (.4, .5)}
    # ---- 場を作り直す ----
    remake = []
    for s in REMAKE:
        g = [float(order(q, seed=s).mean()) for q in LEVELS]; remake.append({"seed": s} | {f"order_{q}": x for q, x in zip(LEVELS, g)} | {f"drop{i + 1}": g[i] - g[i + 1] for i in range(3)})
    out["remake"] = remake
    json.dump(out, open(RES / "a3370_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "fine_noise.csv", rows); write_csv(RES / "settings.csv", table); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "by_run.csv", [{"run": i + 1} | {f"order_{q}": float(v[q][i]) for q in LEVELS} for i in range(RUNS)])

    # ---- 図1：ぶれとそろい具合 ----
    fig, ax = plt.subplots(figsize=(8, 4.7)); q = [r["noise"] * 10 for r in rows]; o = [r["order"] for r in rows]; z = np.linspace(0, 1, 101)
    ax.plot(z * 10, [ceiling(t) for t in z], color=GRAY, ls="--", lw=2, label="式の天井（全員が同じ向きへ合わせたとき）")
    ax.plot(q, o, color=BLUE, lw=1.6, marker="o", ms=4, label="100個・範囲1"); ax.errorbar(q, o, yerr=[[r["order"] - r["low"] for r in rows], [r["high"] - r["order"] for r in rows]], fmt="none", ecolor=INK, lw=1, capsize=2)
    for t in LEVELS:
        m = out["main"][str(t)][0]; ax.plot(t * 10, m, "o", color=BLUE, ms=10); ax.text(t * 10 - .2, m - .035, two(m, 4), ha="right", va="top", fontsize=10)
    ax.annotate("", (5, out["main"]["0.5"][0]), (5, out["main"]["0.3"][0]), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3)); ax.plot([3, 5], [out["main"]["0.3"][0]] * 2, color=INK, lw=.8, ls=":")
    ax.text(5.12, .73, f"3割→5割で {two(out['drops'][STAGES[1]][0], 4)} 落ちる", fontsize=10)
    ax.set_xticks(range(11)); ax.set_xticklabels([f"{i}割" for i in range(11)]); ax.set_ylim(0, 1.05); ax.set_xlabel("向きのぶれ（端から端が1回りの何割か）"); ax.set_ylabel("そろい具合"); ax.legend(fontsize=9.5, frameon=False, loc="upper right")
    ax.set_title("4つのぶれで比べると、落ちがいちばん大きいのは3割から5割（100個・範囲1）", fontsize=12)
    save(fig, "a3370_by_noise.png", SRC + "。7×7の広場。後ろの300刻みの平均、縦の細い線は95%の幅")

    # ---- 図2：段ごとの落ち、5つの置き方 ----
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 4), sharey=True)
    look = {"100個・範囲1": dict(color=BLUE), "50個・範囲1": dict(color=LIGHT, ec=INK, lw=.7), "200個・範囲1": dict(color=PURPLE), "100個・範囲0.5": dict(color=ORANGE), "100個・範囲2": dict(color=ORANGE)}
    for ax, r in zip(axes, table):
        f = [r[f"drop{i}"] for i in (1, 2, 3)]; ax.bar(range(3), f, .68, **look[r["setting"]], label=r["setting"])
        for i in range(3):
            ax.plot([i - .4, i + .4], [out["ceiling_drops"][i]] * 2, color=GRAY, ls="--", lw=2, label="式の天井の落ち" if i == 0 else None)
            ax.text(i, f[i] + .012 if f[i] + .05 < out["ceiling_drops"][i] else max(f[i], out["ceiling_drops"][i]) + .012, two(f[i], 3), ha="center", fontsize=9.5, fontweight="bold" if f[i] == max(f) else None)
        ax.set_xticks(range(3)); ax.set_xticklabels(["1→3割", "3→5割", "5→7割"], fontsize=9.5); ax.set_ylim(0, .68); ax.legend(fontsize=9, frameon=False, loc="upper right")
    axes[0].set_ylabel("そろい具合の落ち"); fig.suptitle("いちばん大きく落ちる段は、点の数と見る範囲で動く（太字がいちばん大きい段）", y=.98, fontsize=12.5); fig.tight_layout()
    save(fig, "a3370_drop_by_setting.png", SRC + "。7×7の広場。縦の軸は0.68まで", y=-.01)

    # ---- 図3：刻みごとの振れ ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); y = [r["sd_between_steps"] for r in rows]; ax.plot(q, y, color=BLUE, marker="o", ms=6, lw=1.8, label="100個・範囲1")
    for r in rows:
        if r["noise"] in LEVELS: ax.text(r["noise"] * 10 + (0 if r["noise"] == .5 else .2 if r["noise"] > .5 else -.2), r["sd_between_steps"] + (.006 if r["noise"] == .5 else .003), two(r["sd_between_steps"], 4), ha="center" if r["noise"] == .5 else "left" if r["noise"] > .5 else "right", fontsize=9.5)
    ax.set_xticks(range(11)); ax.set_xticklabels([f"{i}割" for i in range(11)]); ax.set_ylim(0, .15); ax.set_xlabel("向きのぶれ"); ax.set_ylabel("刻みごとの振れ（標準偏差）"); ax.legend(fontsize=9.5, frameon=False); ax.set_title("同じ回の中の振れは、落ちる途中のぶれで大きい", fontsize=12)
    save(fig, "a3370_step_swing.png", SRC + "。後ろの300刻みの中の、刻みごとのそろい具合の標準偏差")


if __name__ == "__main__":
    main()
