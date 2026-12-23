"""3415 同じ強さ1で展示を作り直すたびに、そろい具合がどれだけ振れるかを比べると、10個の展示の振れは100個の展示の何倍なのか？（点滅のそろい）

共通の場（場の種3405）を使う。場面の乱数は使わない。振れは、1,000回のそろい具合の標準偏差。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の灯り（乱数の種 3405）"
REMAKES = (340501, 340502, 340503, 340504, 340505)
SHAPES = {"flat": "均しい", "tails": "散らばりの大きい灯りがまざる", "camps": "速い組と遅い組が半分ずつ"}
_fields = {}


def field(seed=FIELD_SEED, shape="hill", lights=LIGHTS):
    """場の乱数（同じ場は1度だけ作る）"""
    key = seed, shape, lights
    if key not in _fields:
        _fields[key] = make_field(seed, lights, shape=shape)
    return _fields[key]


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


def M(v): return list(mean_band(v))


def sd(v): return float(np.std(v, ddof=1))


def span(v): return [float(min(v)), float(max(v))]


def t(v, nd=4): return f"{round_half_up(v, nd):.{nd}f}"


def flat3(name, b): return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def whisk(ax, x, b): ax.vlines(x, b[1], b[2], color=INK, lw=1.3, zorder=5)


SMALL, BIG = 10, 100
_levels = {}


def level(strength, n, seed=FIELD_SEED, shape="hill", spread=SPREAD, seconds=SECONDS):
    """n 個の展示を1,000回作り直したときの、回ごとのそろい具合（少ない場は多い場の頭から使う）"""
    key = strength, n, seed, shape, spread, seconds
    if key not in _levels:
        z, a = field(seed, shape, 400 if n > LIGHTS else LIGHTS); _levels[key] = settled(shine(spread * z[:n], a[:n], strength, seconds=seconds)["level"])
    return _levels[key]


def times(x, y): return list(boot_band(lambda p, q: p.std(ddof=1) / q.std(ddof=1), x, y))


def swing(v): return {"mean": M(v), "sd": list(boot_band(lambda x: x.std(ddof=1), v)), "p5": float(q_inv(v, .05)), "p95": float(q_inv(v, .95))}


def pair(name, strength, v=None, w=None, **kw):
    v = level(strength, SMALL, **kw) if v is None else v; w = level(strength, BIG, **kw) if w is None else w
    return {"setting": name, "strength": float(strength), "small": swing(v), "big": swing(w), "times": times(v, w)}


def row(r):
    x = {"setting": r["setting"], "strength": r["strength"]}
    for k in ("small", "big"): x.update({**flat3(k + "_mean", r[k]["mean"]), **flat3(k + "_sd", r[k]["sd"]), k + "_p5": r[k]["p5"], k + "_p95": r[k]["p95"]})
    return {**x, **flat3("times", r["times"])}


def main():
    out = checked(); out["root_rule"] = float(np.sqrt(BIG / SMALL)); out["main"] = pair("主な場", 1.)
    out["by_strength"] = [out["main"] if k == 1 else pair("主な場", k) for k in (0., .2, .6, .8, .9, 1., 1.2, 1.5, 2., 4.)]
    out["by_count"] = []
    for k in (1., 2.):
        for n in (10, 25, 50, 100, 200, 400): v = level(k, n); out["by_count"].append({"strength": k, "lights": n, **swing(v), "over_ten": times(v, level(k, SMALL)), "root_rule": float(np.sqrt(SMALL / n))})
    out["others"] = [pair("形：" + n, 1., shape=s) for s, n in SHAPES.items()] + [pair("ばらつき0.3", 1., spread=.3), pair("120秒", 1., seconds=120)]
    out["flat_by_strength"] = [out["others"][0] if k == 1 else pair("形：均しい", k, shape="flat") for k in (.8, 1., 1.2, 1.5, 2.)]
    z, a = field(); last = [shine(SPREAD * z[:n], a[:n], 1.)["level"][-1] for n in (SMALL, BIG)]; out["others"].append(pair("60秒目の1点だけ", 1., *last))
    # 振れを、速さの組の違いと、始めの角度の違いに分ける：50組の速さ×20通りの始めの角度
    out["parts"] = []
    for n in (SMALL, BIG):
        v = settled(shine(SPREAD * np.repeat(z[:n, :50], 20, 1), a[:n], 1.)["level"]).reshape(50, 20); within = float(np.sqrt(v.var(1, ddof=1).mean()))
        out["parts"].append({"lights": n, "angle_only_sd": within, "speed_set_mean_sd": sd(v.mean(1)), "all_sd": sd(v), "angle_share_of_variance_pct": float(100 * within ** 2 / (within ** 2 + max(v.mean(1).var(ddof=1) - within ** 2 / 20, 0))), "angle_only_sd_by_set": [float(q) for q in np.quantile(v.std(1, ddof=1), [0, .5, 1], method="inverted_cdf")]})
    rows = []
    for s in REMAKES:
        v, w = level(1., SMALL, seed=s), level(1., BIG, seed=s); f, g = level(1., SMALL, seed=s, shape="flat"), level(1., BIG, seed=s, shape="flat")
        rows.append({"seed": s, "sd_small": sd(v), "sd_big": sd(w), "times": sd(v) / sd(w), "flat_times": sd(f) / sd(g)}); _fields.pop((s, "hill", LIGHTS)); _fields.pop((s, "flat", LIGHTS))
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in rows[0] if k != "seed"}}
    dump(out, "a3415_main.json")
    write(RES / "by_strength.csv", [row(r) for r in out["by_strength"]]); write(RES / "others.csv", [row(r) for r in out["others"]]); write(RES / "flat_by_strength.csv", [row(r) for r in out["flat_by_strength"]]); write(RES / "remake.csv", rows)
    write(RES / "by_count.csv", [{"strength": r["strength"], "lights": r["lights"], **flat3("mean", r["mean"]), **flat3("sd", r["sd"]), "p5": r["p5"], "p95": r["p95"], **flat3("over_ten", r["over_ten"]), "root_rule": r["root_rule"]} for r in out["by_count"]])
    write(DATA / "level_per_run.csv", [{"run": i + 1, "ten": float(p), "hundred": float(q)} for i, (p, q) in enumerate(zip(level(1., SMALL), level(1., BIG)))])

    # 図1：作り直すたびのそろい具合
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.8), sharex=True, sharey=True); bins = np.arange(0, 1.0001, .025)
    for ax, n, k in ((axes[0], SMALL, "small"), (axes[1], BIG, "big")):
        r = out["main"][k]; ax.hist(level(1., n), bins=bins, color=BLUE, edgecolor="white", lw=.6); ax.axvline(r["mean"][0], color=INK, lw=1.5); top = 168
        ax.hlines(top, r["p5"], r["p95"], color=INK, lw=1.3); ax.vlines([r["p5"], r["p95"]], top - 5, top + 5, color=INK, lw=1.3)
        ax.set_ylabel("回の数（1,000回のうち）"); ax.set_title(f"{n}個の展示：標準偏差 {t(r['sd'][0])}、5〜95%は {t(r['p5'], 3)}〜{t(r['p95'], 3)}", loc="left", fontsize=11.5)
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 185); axes[1].set_xlabel("そろい具合（作り直した1回ごと、強さ1）")
    axes[0].legend(handles=[Patch(color=BLUE, label="回の数"), Line2D([], [], color=INK, lw=1.5, label="平均（縦の線）"), Line2D([], [], color=INK, lw=1.3, marker="|", ms=9, label="5〜95%の範囲（横の線）")], frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0, .9)); fig.tight_layout(); save(fig, "a3415_per_show.png", SRC)

    # 図2：強さと速さの形で、倍が動く
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.8, 1]})
    for ax, rs, ti in ((axes[0], out["by_strength"], "速さが左右対称の山の形（主）"), (axes[1], out["flat_by_strength"], "速さが均しい形")):
        for x, r in enumerate(rs): ax.bar(x, r["times"][0], color="white", edgecolor=INK, lw=1.2, width=.65); whisk(ax, x, r["times"]); ax.text(x, r["times"][2] + .08, t(r["times"][0], 2), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6), zorder=6)
        ax.axhline(out["root_rule"], color=GRAY, ls="--", lw=1.3); ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(range(len(rs))); ax.set_xticklabels([f"{r['strength']:g}" for r in rs]); ax.set_xlabel("合わせる強さ（目もりの間は等しくない）"); ax.set_title(ti, fontsize=12)
    top = max(r["times"][2] for r in out["by_strength"] + out["flat_by_strength"]); axes[0].set_ylim(0, top * 1.28); axes[0].set_ylabel("10個の振れは100個の振れの何倍か")
    axes[0].legend(handles=[Line2D([], [], color=GRAY, ls="--", lw=1.3, label=f"√10＝{t(out['root_rule'], 2)}倍（式の値）"), Line2D([], [], color=INK, ls=":", lw=1, label="1倍（同じ振れ）"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, fontsize=9, ncol=3, loc="upper left"); fig.tight_layout(); save(fig, "a3415_times_by_strength.png", SRC)

    # 図3：個数
    fig, ax = plt.subplots(figsize=(8, 4.6)); ns = (10, 25, 50, 100, 200, 400)
    for k, ls, mk in ((1., "--", "s"), (2., "-", "o")):
        b = [r["over_ten"] for r in out["by_count"] if r["strength"] == k]; ax.plot(range(6), [v[0] for v in b], ls, marker=mk, color=BLUE, ms=7, label=f"強さ{k:g}")
        for x, v in enumerate(b): whisk(ax, x, v); (ax.text(x + .08, v[0] + .03, t(v[0], 2), fontsize=9) if k == 1 or x == 0 else ax.text(x - .08, v[0] - .06, t(v[0], 2), fontsize=9, ha="right")) if not (k == 2 and x == 0) else None
    ax.plot(range(6), [np.sqrt(10 / n) for n in ns], "--", color=GRAY, lw=1.6, label="√（10÷個数）（式の値）"); ax.plot([], [], color=INK, lw=1.3, label="95%の幅")
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{n}個" for n in ns]); ax.set_ylim(0, 1.2); ax.set_xlabel("灯りの個数（目もりの間は等しくない）"); ax.set_ylabel("振れ（10個の振れを1とする）"); ax.set_title("強さ1の振れは、個数を増やしてもゆっくりしか減らない"); ax.legend(frameon=False, loc="lower left"); save(fig, "a3415_by_count.png", SRC)


if __name__ == "__main__":
    main()
