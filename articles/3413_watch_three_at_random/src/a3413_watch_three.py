"""3413 100個から見る相手をでたらめに3個ずつ選ぶと、強さ2と強さ1とで、全部の灯りを見るときのそろい具合のそれぞれ何%に届くのか？（点滅のそろい）

共通の場（場の種3405）を使う。見る相手は、灯りごとに自分を除く99個からでたらめに3個（場面の種3413）。
一方向に見る。1回の間は変えない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の灯り（乱数の種 3405。見る相手は 3413）"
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


def pct(v, w): return [100 * x for x in ratio_band(v, w)]


def pick_level(strength, count=3, seed=FIELD_SEED, shape="hill", spread=SPREAD, seconds=SECONDS):
    """でたらめに選んだ count 個を見る場の、回ごとのそろい具合"""
    z, a = field(seed, shape); key = seed, count
    if key not in _picks:
        _picks.clear(); _picks[key] = make_picks(3413 + seed - FIELD_SEED, count)
    return settled(shine(spread * z, a, strength, "pick", picks=_picks[key], seconds=seconds)["level"])


_picks, _full = {}, {}


def fixed_level(strength, see="all", seed=FIELD_SEED, shape="hill", spread=SPREAD, seconds=SECONDS):
    """全部・格子・輪の、回ごとのそろい具合"""
    key = strength, see, seed, shape, spread, seconds
    if key not in _full:
        z, a = field(seed, shape); _full[key] = settled(shine(spread * z, a, strength, see, seconds=seconds)["level"])
    return _full[key]


def compare(name, strength, count=3, **kw):
    v, w = pick_level(strength, count, **kw), fixed_level(strength, **kw)
    r = {"setting": name, "strength": float(strength), "watch": count, "picked": M(v), "all": M(w), "pct": pct(v, w), "sd_picked": sd(v), "sd_all": sd(w)}
    return r, v, w


def row(r): return {"setting": r["setting"], "strength": r["strength"], "watch": r["watch"], **flat3("picked", r["picked"]), **flat3("all", r["all"]), **flat3("pct", r["pct"]), "sd_picked": r["sd_picked"], "sd_all": r["sd_all"]}


def main():
    out = checked(); per_run = {}; out["main"], out["by_strength"], out["by_count"], out["others"] = {}, [], [], []
    p = make_picks(3413, 3); same = np.arange(LIGHTS)[None, :, None]
    out["picks_check"] = {"run1_light1": p[:, 0, 0].tolist(), "run1_light2": p[:, 1, 0].tolist(), "never_self": bool((p != same).all()), "never_twice": bool((np.diff(np.sort(p, 0), axis=0) > 0).all())}
    for k in (.8, 1., 1.2, 1.5, 2., 4.):
        r, v, w = compare("主な場", k); out["by_strength"].append(r)
        if k in (1., 2.):
            out["main"][f"{k:g}"] = r; per_run[k] = v, w
            r["runs_picked_over_all_pct"] = float(100 * (v > w).mean()); r["spread_5_95_picked"] = [float(q_inv(v, q)) for q in (.05, .95)]; r["spread_5_95_all"] = [float(q_inv(w, q)) for q in (.05, .95)]
    out["fixed_neighbors"] = []
    for k in (1., 2.):
        for see, name in (("grid", "縦横の4つ"), ("ring", "両隣の2つ")):
            v = fixed_level(k, see); out["fixed_neighbors"].append({"setting": name, "see": see, "strength": k, "level": M(v), "pct": pct(v, fixed_level(k)), "sd": sd(v)})
    for sec, spread, tag in ((120, SPREAD, "120秒"), (60, .3, "ばらつき0.3")):
        for k in (1., 2.): out["others"].append(compare(tag, k, seconds=sec, spread=spread)[0])
    for s, name in SHAPES.items():
        for k in (1., 2.): out["others"].append(compare("形：" + name, k, shape=s)[0])
    for c in (1, 2, 3, 5, 10, 30):
        for k in (1., 2.): out["by_count"].append(out["main"][f"{k:g}"] if c == 3 else compare("主な場", k, c)[0])
    rows = []
    for s in REMAKES:
        r = {"seed": s}
        for k in (1., 2.):
            q = compare("作り直し", k, seed=s)[0]; r.update({f"picked_{k:g}": q["picked"][0], f"all_{k:g}": q["all"][0], f"pct_{k:g}": q["pct"][0]})
        rows.append(r); _fields.pop((s, "hill", LIGHTS))
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in rows[0] if k != "seed"}}
    dump(out, "a3413_main.json")
    write(RES / "by_strength.csv", [row(r) for r in out["by_strength"]]); write(RES / "by_count.csv", [row(r) for r in out["by_count"]])
    write(RES / "others.csv", [row(r) for r in out["others"]]); write(RES / "remake.csv", rows)
    write(DATA / "level_per_run.csv", [{"run": i + 1, "three_strength2": float(a), "all_strength2": float(b), "three_strength1": float(c), "all_strength1": float(d)} for i, (a, b, c, d) in enumerate(zip(*per_run[2.], *per_run[1.]))])

    # 図1：見える相手ごとのそろい具合
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    for ax, k in zip(axes, (2., 1.)):
        m = out["main"][f"{k:g}"]; near = {r["see"]: r for r in out["fixed_neighbors"] if r["strength"] == k}
        bars = [("全部", m["all"], None, BLUE), ("でたらめな3つ", m["picked"], m["pct"][0], BROWN), ("縦横の4つ（格子）", near["grid"]["level"], near["grid"]["pct"][0], GREEN), ("両隣の2つ（輪）", near["ring"]["level"], near["ring"]["pct"][0], ORANGE)]
        for x, (n, b, q, c) in enumerate(bars):
            ax.bar(x, b[0], color=c, width=.6); whisk(ax, x, b); ax.text(x, b[2] + .02, t(b[0]) + (f"\n全部の{t(q, 1)}%" if q else ""), ha="center", va="bottom", fontsize=9.5)
        ax.set_ylim(0, 1.2); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("そろい具合"); ax.set_title(f"強さ{k:g}", loc="left", fontsize=12); ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in bars]); ax.tick_params(labelbottom=True)
    axes[1].set_xlabel("見える相手"); fig.legend(handles=[Patch(color=c, label=n) for n, _, _, c in bars] + [Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(.5, .985)); fig.suptitle("少ない相手でも、選び方と強さで届く所が違う（100個）", y=1.01); fig.tight_layout(rect=(0, 0, 1, .98)); save(fig, "a3413_who_is_seen.png", SRC)

    # 図2：見る数
    fig, ax = plt.subplots(figsize=(8, 4.6)); cs = (1, 2, 3, 5, 10, 30)
    for k, ls, mk in ((2., "-", "o"), (1., "--", "s")):
        b = [r["pct"] for r in out["by_count"] if r["strength"] == k]; ax.plot(range(6), [v[0] for v in b], ls, marker=mk, color=BROWN, ms=7, label=f"強さ{k:g}")
        for x, v in enumerate(b): whisk(ax, x, v); ax.text(x, max(v[0], 100) + 2.5 if k == 2 and x else v[0] + (4 if k == 2 else -8), t(v[0], 1), ha="center", fontsize=9)
    ax.axhline(100, color=INK, ls=":", lw=1); ax.text(-.45, 102, "全部を見る＝100%", fontsize=9, va="bottom"); ax.set_xlim(-.5, 5.4); ax.set_ylim(0, 115); ax.set_xticks(range(6)); ax.set_xticklabels([f"{c}個" for c in cs]); ax.set_xlabel("でたらめに選んで見る相手の数（目もりの間は等しくない）"); ax.set_ylabel("全部を見るときのそろい具合の何%か"); ax.set_title("強さ2は2個で96%を超え、強さ1は数を増やすほど近づく")
    ax.legend(handles=[Line2D([], [], color=BROWN, ls="-", marker="o", ms=7, label="強さ2"), Line2D([], [], color=BROWN, ls="--", marker="s", ms=7, label="強さ1"), Line2D([], [], color=INK, lw=1.3, label="95%の幅")], frameon=False, loc="lower right"); save(fig, "a3413_by_count.png", SRC)

    # 図3：強さ
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4)); bs = out["by_strength"]; x = range(len(bs)); lab = [f"{r['strength']:g}" for r in bs]
    ax = axes[0]; ax.plot(x, [r["all"][0] for r in bs], "-o", color=BLUE, label="全部を見る"); ax.plot(x, [r["picked"][0] for r in bs], "-s", color=BROWN, label="でたらめな3つを見る")
    for i, r in enumerate(bs): whisk(ax, i, r["all"]); whisk(ax, i, r["picked"])
    ax.set_ylim(0, 1); ax.set_ylabel("そろい具合"); ax.set_title("どちらも強いほど上がる"); ax.plot([], [], color=INK, lw=1.3, label="95%の幅"); ax.legend(frameon=False, loc="lower right")
    ax = axes[1]
    for i, r in enumerate(bs): ax.bar(i, r["pct"][0], color="white", edgecolor=INK, lw=1.2, width=.6); whisk(ax, i, r["pct"]); ax.text(i, r["pct"][2] + 1.5, t(r["pct"][0], 1), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6), zorder=6)
    ax.axhline(100, color=INK, ls=":", lw=1); ax.set_ylim(0, 112); ax.set_ylabel("3つ÷全部（%）"); ax.set_title("試した強さでは、割合は1でいちばん低い")
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("合わせる強さ（目もりの間は等しくない）")
    fig.tight_layout(); save(fig, "a3413_by_strength.png", SRC)


if __name__ == "__main__":
    main()
