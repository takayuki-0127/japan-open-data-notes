"""3414 相手に合わせない灯りが1割まざると、強さ1と強さ2とで、そろい具合はそれぞれ何%下がるのか？（点滅のそろい）

共通の場（場の種3405）を使う。場面の乱数は使わない。頭の10個は自分の速さのまま光り、光はほかの灯りから見える。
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


_base = {}


def follow(strength, z, a, key, skip=0):
    """全員が合わせる場の、回ごとのそろい具合。skip＝頭から何個を並べないか"""
    k = strength, skip, key
    if k not in _base:
        _base[k] = settled(shine(SPREAD * z[skip:], a[skip:], strength)["level"])
    return _base[k]


def rest_in_all(speed, start, strength, count):
    """全員が合わせる場で、頭の count 個を除いた残りだけのそろい具合［回］。common.shine の「全部が見える・遅れなし」と同じ計算"""
    x, w, g, h = np.array(start, np.float32), np.asarray(speed, np.float32), np.float32(strength / len(start)), np.float32(STEP); T = int(round(SECONDS / STEP)); level = np.empty((T + 1, x.shape[1]))
    go = lambda S, C: w + g * (S.sum(0) * C - C.sum(0) * S)
    for k in range(T + 1):
        S, C = np.sin(x), np.cos(x); level[k] = np.hypot(S[count:].mean(0), C[count:].mean(0)); v = go(S, C); y = x + h * v
        x = x + h / 2 * (v + go(np.sin(y), np.cos(y)))
    return settled(level)


def drop(v, w):
    """w から v へ何%下がるかと幅"""
    r, lo, hi = ratio_band(v, w); return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def mix(name, strength, count=10, seed=FIELD_SEED, shape="hill", rest=True, setup=None):
    """頭の count 個が合わせない場と、同じ速さ・同じ始めの角度で全員が合わせる場。setup＝合わせない灯りの速さと角度の置き方"""
    z, a = field(seed, shape); key = seed, shape
    if setup:
        z, a = setup(z, a); key = seed, shape, name
    o = shine(SPREAD * z, a, strength, deaf=count); v, r = settled(o["level"]), settled(o["rest"]); w = follow(strength, z, a, key)
    out = {"setting": name, "strength": float(strength), "count": count, "mixed": M(v), "all_follow": M(w), "drop_pct": drop(v, w)}
    if rest:
        u = follow(strength, z, a, key, count); out.update({"rest": M(r), "rest_alone": M(u), "rest_drop_pct": drop(r, u)})
        q = rest_in_all(SPREAD * z, a, strength, count); out.update({"rest_all_follow": M(q), "rest_drop_vs_all_pct": drop(r, q)})
    return out, v, w


def row(r):
    x = {"setting": r["setting"], "strength": r["strength"], "count": r["count"], **flat3("mixed", r["mixed"]), **flat3("all_follow", r["all_follow"]), **flat3("drop_pct", r["drop_pct"])}
    if "rest" in r: x.update({**flat3("rest", r["rest"]), **flat3("rest_alone", r["rest_alone"]), **flat3("rest_drop_pct", r["rest_drop_pct"]), **flat3("rest_all_follow", r["rest_all_follow"]), **flat3("rest_drop_vs_all_pct", r["rest_drop_vs_all_pct"])})
    return x


def even(z, a): z = z.copy(); z[:10] = 0; return z, a                       # 10個とも平均の速さ。始めの角度はでたらめ
def one_voice(z, a): z, a = z.copy(), a.copy(); z[:10] = 0; a[:10] = 0; return z, a   # 10個とも平均の速さ・同じ始めの角度
def fast(z, a): z = z.copy(); z[:10] = 2; return z, a                       # 10個とも、平均より標準偏差の2倍速い


def main():
    out = checked(); out["main"], out["by_strength"], per = {}, [], {}
    for k in (.6, .9, 1., 1.2, 1.5, 2., 3., 4.):
        r, v, w = mix("主な場", k); out["by_strength"].append(r); per[k] = v, w
        if k in (1., 2.):
            out["main"][f"{k:g}"] = r; r["runs_lower_pct"] = float(100 * (v < w).mean()); r["sd_mixed"], r["sd_all_follow"] = sd(v), sd(w)
    out["by_count"] = [out["main"][f"{k:g}"] if n == 10 else mix("主な場", k, n)[0] for n in (5, 10, 20) for k in (1., 2.)]
    z, a = field(); out["placed"] = []
    for k in (.6, 1., 2.):
        plain = follow(k, z, a, (FIELD_SEED, "hill")); r, v, w = mix("平均の速さ・同じ始めの角度", k, setup=one_voice)
        r["original"] = M(plain); r["minus_original"] = M(v - plain); r["usual_mixed"] = M(per[k][0]); out["placed"].append(r)
    out["placed_other"] = [mix(n, k, setup=f)[0] for n, f in (("平均の速さ・始めの角度はでたらめ", even), ("平均より標準偏差の2倍速い", fast)) for k in (1., 2.)]
    out["shapes"] = [mix("形：" + n, k, shape=s, rest=False)[0] for s, n in SHAPES.items() for k in (1., 2.)]
    rows = []
    for s in REMAKES:
        r = {"seed": s}
        for k in (1., 2.):
            q = mix("作り直し", k, seed=s, rest=False)[0]; r.update({f"mixed_{k:g}": q["mixed"][0], f"all_follow_{k:g}": q["all_follow"][0], f"drop_pct_{k:g}": q["drop_pct"][0]})
        z2, a2 = field(s); v = settled(shine(SPREAD * one_voice(z2, a2)[0], one_voice(z2, a2)[1], 1., deaf=10)["level"]); r["one_voice_minus_original_1"] = float((v - follow(1., z2, a2, (s, "hill"))).mean())
        rows.append(r); _fields.pop((s, "hill", LIGHTS))
    out["remake"] = {"rows": rows, "range": {k: span([r[k] for r in rows]) for k in rows[0] if k != "seed"}}
    dump(out, "a3414_main.json")
    write(RES / "by_strength.csv", [row(r) for r in out["by_strength"]]); write(RES / "by_count.csv", [row(r) for r in out["by_count"]])
    write(RES / "placed.csv", [row(r) for r in out["placed"] + out["placed_other"]]); write(RES / "shapes.csv", [row(r) for r in out["shapes"]]); write(RES / "remake.csv", rows)
    write(DATA / "level_per_run.csv", [{"run": i + 1, "mixed_strength1": float(p), "all_follow_strength1": float(q), "mixed_strength2": float(r), "all_follow_strength2": float(s)} for i, (p, q, r, s) in enumerate(zip(*per[1.], *per[2.]))])
    band = Line2D([], [], color=INK, lw=1.3, label="95%の幅")

    # 図1：100個で測る、残る90個で測る
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    for ax, k in zip(axes, ("1", "2")):
        m = out["main"][k]; bars = [(0, m["all_follow"], BLUE, BLUE), (1, m["mixed"], PINK, PINK), (2.5, m["rest_alone"], "white", BLUE), (3.5, m["rest"], "white", PINK)]
        for x, b, fc, ec in bars: ax.bar(x, b[0], color=fc, edgecolor=ec, lw=2, width=.75); whisk(ax, x, b); ax.text(x, b[2] + .015, t(b[0]), ha="center", fontsize=9.5)
        ax.text(.5, 1.07, f"{t(m['drop_pct'][0], 2)}%下がる", ha="center", fontsize=10.5); ax.text(3, 1.07, f"{t(m['rest_drop_pct'][0], 2)}%下がる", ha="center", fontsize=10.5)
        ax.set_xticks([.5, 3]); ax.set_xticklabels(["100個全体で測る", "残る90個だけで測る"]); ax.set_ylim(0, 1.15); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_title(f"強さ{k}")
    axes[0].set_ylabel("そろい具合")
    fig.legend(handles=[Patch(fc=BLUE, ec=BLUE, label="100個とも合わせる"), Patch(fc=PINK, ec=PINK, label="10個が合わせない"), Patch(fc="white", ec=BLUE, lw=2, label="その90個だけを並べる"), Patch(fc="white", ec=PINK, lw=2, label="10個が合わせない場の、残る90個"), band], frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.12))
    fig.tight_layout(); save(fig, "a3414_whole_and_rest.png", SRC, y=-.13)

    # 図2：強さごとの下がり方
    fig, ax = plt.subplots(figsize=(8, 4.6)); bs = out["by_strength"]
    for i, (key, ls, mk, fc) in enumerate((("drop_pct", "-", "o", INK), ("rest_drop_pct", "--", "s", "white"))):
        ax.plot(range(len(bs)), [r[key][0] for r in bs], ls, marker=mk, mfc=fc, color=INK, ms=7, lw=1.4)
        for x, r in enumerate(bs): whisk(ax, x, r[key]); ax.text(x + (.1 if x else -.1), r[key][0] + (1 if x else (.6, -1.4)[i]), t(r[key][0], 1), fontsize=9, ha="left" if x else "right")
    ax.set_xticks(range(len(bs))); ax.set_xticklabels([f"{r['strength']:g}" for r in bs]); ax.set_ylim(0, 35); ax.set_xlim(-.6, len(bs) - .5); ax.set_xlabel("合わせる強さ（目もりの間は等しくない）"); ax.set_ylabel("そろい具合の下がり（%）"); ax.set_title("強さ1のあたりで大きく下がり、強いと残る90個はほぼそのまま")
    ax.legend(handles=[Line2D([], [], color=INK, ls="-", marker="o", ms=7, label="100個全体で測る"), Line2D([], [], color=INK, ls="--", marker="s", mfc="white", ms=7, label="残る90個だけで測る"), band], frameon=False); save(fig, "a3414_drop_by_strength.png", SRC)

    # 図3：合わせない10個の置き方
    fig, ax = plt.subplots(figsize=(10, 4.9))
    for i, r in enumerate(out["placed"]):
        for d, key, st in ((-.33, "original", dict(color=BLUE)), (-.11, "usual_mixed", dict(color=PINK)), (.11, "all_follow", dict(color="white", edgecolor=BLUE, hatch="///")), (.33, "mixed", dict(color="white", edgecolor=PINK, hatch="///"))):
            ax.bar(i + d, r[key][0], width=.2, **st); whisk(ax, i + d, r[key]); ax.text(i + d, r[key][2] + .015, t(r[key][0], 3), ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"強さ{r['strength']:g}" for r in out["placed"]]); ax.set_ylim(0, 1.42); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("そろい具合（100個全体）"); ax.set_title("合わせない10個がそろって光るかどうかで、下がり方が変わる")
    ax.legend(handles=[Patch(color=BLUE, label="主な場：100個とも合わせる"), Patch(color=PINK, label="主な場：10個が合わせない"), Patch(fc="white", ec=BLUE, hatch="///", label="10個を平均の速さ・同じ角度に置く：100個とも合わせる"), Patch(fc="white", ec=PINK, hatch="///", label="10個を平均の速さ・同じ角度に置く：その10個が合わせない"), band], frameon=False, fontsize=9, ncol=2, loc="upper left"); save(fig, "a3414_ten_as_one.png", SRC)


if __name__ == "__main__":
    main()
