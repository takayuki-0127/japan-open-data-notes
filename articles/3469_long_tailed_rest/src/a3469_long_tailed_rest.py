"""3469 割合25%と1回平均10秒が同じでも、していない間の長さが右に長く散らばる行動では、30秒の刻みの「少しでもしたか」の割合は何ポイント違って出るのか？（行動の記録の刻み）

していない間の長さの形だけを変えた行動を2,000日ずつ作り、出る割合を比べる。長さの形から決まる式の値と、数えた値を並べる。
刻み、散らばりの形、1回の長さ、作り直し5通りも比べる。
"""
import json, time
from statistics import NormalDist
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, marks, shown, truth, mean_band, gap_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SEC, TAIL, RES, DATA, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の行動の記録（記事3469。乱数の種 3465 と 3469）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
STEPS = (5, 15, 30, 60, 120)
SHAPES = [("long06", "右に長い 0.6", ("long", .6)), ("long12", "右に長い 1.2", ("long", 1.2)), ("long18", "右に長い 1.8", ("long", 1.8)),
          ("even50", "±50%の間で均しい", ("even", .5)), ("same", "どれも同じ長さ", ("even", 0))]


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def flat(name, b):
    """値・幅の下・幅の上を3つの列にする"""
    return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(b):
    return [100 * v for v in b]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def span(rows, key):
    """作り直し5通りの最小と最大"""
    v = [x[key] for x in rows]
    return [min(v), max(v)]


def slow_line(F, r):
    """別の作り：r 日目を0.01秒ごとの列にする（していれば True）"""
    x = np.zeros(F["day"] + TAIL, bool)
    for b, s in zip(F["begin"][r], F["stop"][r]):
        x[max(b, 0):max(s, 0)] = True
    return x


def strip(ax, y, F, r=0, face=LIGHT, minutes=5):
    """見本図の1行：していた時間の帯"""
    for b, s in zip(F["begin"][r], F["stop"][r]):
        if s > max(b, 0) and b < minutes * 6000:
            ax.broken_barh([(max(b, 0) / 100, (min(s, minutes * 6000) - max(b, 0)) / 100)], (y - .32, .64), facecolor=face, edgecolor=INK, lw=.6)


def ticks_row(ax, y, m, step, color, minutes=5, hatch=None):
    """見本図の1行：「していた」と付いた刻み"""
    for j in range(minutes * 60 // step):
        ax.broken_barh([(j * step, step)], (y - .32, .64), facecolor=color if m[j] else "white", edgecolor=INK, lw=.6, hatch=hatch if m[j] else None)


def rest_up_to(shape, mean, step):
    """していない間の長さと刻みの、短い方の平均（＝していない間が u 秒より長い割合を u＝0〜刻みで足したもの）"""
    if shape == "plain":
        return mean * (1 - np.exp(-step / mean))
    if shape[0] == "long":
        s = shape[1]; mu = np.log(mean) - s * s / 2; N = NormalDist().cdf
        return mean * N((np.log(step) - mu - s * s) / s) + step * (1 - N((np.log(step) - mu) / s))
    lo, hi = mean * (1 - shape[1]), mean * (1 + shape[1])
    if step <= lo:
        return float(step)
    if step >= hi:
        return float(mean)
    return ((step * step - lo * lo) / 2 + step * (hi - step)) / (hi - lo)


def formula(shape, bout, step, share=.25):
    """少しでもした刻みの割合：割合＋（1秒あたりの回数）×（していない間と刻みの短い方の平均）"""
    return 100 * (share + share / bout * rest_up_to(shape, bout * (1 - share) / share, step))


def rests(F):
    """していない間の長さの内訳（秒。日ごとに始めの800回分）"""
    r = (F["begin"][:, 1:] - F["stop"][:, :-1])[:, :800] / SEC
    return {"mean": r.mean(), "middle": np.median(r), "p90": q_inv(r, .9), "sd": r.std(), "over60_pct": 100 * (r > 60).mean(), "under5_pct": 100 * (r < 5).mean()}


def slow_check(F, days=4):
    bad = n = 0
    for r in range(days):
        x = slow_line(F, r)[:F["day"]]
        for st in (15, 30, 60):
            bad += int((x.reshape(-1, st * SEC).any(1) != marks({**F, "begin": F["begin"][r:r + 1], "stop": F["stop"][r:r + 1]}, st, "any")[0]).sum()); n += 36000 // st
    return n, bad


def main():
    t0 = time.time(); out = {"field_check": check_field()}; rows = []; keep = {}
    for bout in (10, 60):
        F = make_field(bout=bout); base = {st: shown(F, st, "any") for st in STEPS}; tF = truth(F)
        if bout == 10:
            keep["plain"] = {"begin": F["begin"][:1].copy(), "stop": F["stop"][:1].copy()}; keep["m_plain"] = marks({**F, **keep["plain"]}, 30, "any")[0]
            out["rest_lengths"] = {"plain": rests(F)}; n1, b1 = slow_check(F)
        for st in STEPS:
            rows.append({"bout": bout, "shape": "plain", "step": st, **flat("shown_pct", pct(mean_band(base[st]))), "formula_pct": formula("plain", bout, st),
                         **flat("gap_point", [0., 0., 0.]), "formula_gap_point": 0., "true_pct": 100 * tF.mean()})
        del F
        for key, name, sh in SHAPES + [("bout_long12", "1回の長さが右に長い 1.2", None), ("bout_same", "1回の長さがどれも同じ", None)]:
            kw = {"rest_shape": sh} if sh else {"bout_shape": ("long", 1.2) if key == "bout_long12" else ("even", 0)}
            G = make_field(seed=3469, bout=bout, **kw); tG = truth(G); f = sh or "plain"
            for st in STEPS:
                x = shown(G, st, "any")
                rows.append({"bout": bout, "shape": key, "step": st, **flat("shown_pct", pct(mean_band(x))), "formula_pct": formula(f, bout, st),
                             **flat("gap_point", pct(gap_band(x, base[st], False))), "formula_gap_point": formula(f, bout, st) - formula("plain", bout, st), "true_pct": 100 * tG.mean()})
                if (bout, key, st) == (10, "long12", 30):
                    days = (base[30].copy(), x); out["true_long12_pct"] = pct(mean_band(tG)); out["true_plain_pct"] = pct(mean_band(tF)); out["true_gap_point"] = pct(gap_band(tG, tF, False))
            if (bout, key) == (10, "long12"):
                keep["long"] = {"begin": G["begin"][:1].copy(), "stop": G["stop"][:1].copy()}; keep["m_long"] = marks({**G, **keep["long"]}, 30, "any")[0]
                out["rest_lengths"]["long12"] = rests(G); n2, b2 = slow_check(G)
            if bout == 10 and key == "long06":
                out["rest_lengths"]["long06"] = rests(G)
            del G
        print("bout", bout, round(time.time() - t0, 1))
    get = lambda b, k, st: next(x for x in rows if (x["bout"], x["shape"], x["step"]) == (b, k, st))
    a, p = get(10, "long12", 30), get(10, "plain", 30)
    out["main"] = {"plain_shown_pct": [p["shown_pct"], p["shown_pct_low"], p["shown_pct_high"]], "long12_shown_pct": [a["shown_pct"], a["shown_pct_low"], a["shown_pct_high"]],
                   "gap_point": [a["gap_point"], a["gap_point_low"], a["gap_point_high"]], "formula_plain_pct": p["formula_pct"], "formula_long12_pct": a["formula_pct"], "formula_gap_point": a["formula_gap_point"],
                   "biggest_miss_from_formula_point": max(abs(x["shown_pct"] - x["formula_pct"]) for x in rows)}
    out["slow_check"] = {"values": n1 + n2, "mismatch": b1 + b2}
    # 散らばりの大きさを少しずつ変えたときの、式の差（30秒の刻み）
    curve = [{"log_sd": s / 10, **{"gap_%d" % st: formula(("long", s / 10), 10, st) - formula("plain", 10, st) for st in STEPS}} for s in range(2, 21)]
    lo, hi = .6, 1.2
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if formula(("long", m), 10, 30) > formula("plain", 10, 30) else (lo, m)
    out["formula_zero_gap_log_sd_step30"] = lo
    redo = []
    for s in REMAKE:
        F = make_field(seed=s, bout=10); x = {st: 100 * shown(F, st, "any").mean() for st in (5, 30, 60)}; del F
        G = make_field(seed=s + 50, bout=10, rest_shape=("long", 1.2)); redo.append({"seed": s, **{"gap_%d" % st: 100 * shown(G, st, "any").mean() - x[st] for st in x}}); del G
    out["remake"] = {k: span(redo, k) for k in ("gap_5", "gap_30", "gap_60")}
    (RES / "a3469_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_shape.csv", rows); write_csv(RES / "formula_by_spread.csv", curve); write_csv(RES / "remake.csv", redo)
    write_csv(DATA / "per_day_30s.csv", [{"day": i + 1, "plain_shown_pct": 100 * u, "long12_shown_pct": 100 * v} for i, (u, v) in enumerate(zip(*days))])
    print("count", round(time.time() - t0, 1))

    # ---- 図1：1日目の始めの5分 ----
    fig, ax = plt.subplots(figsize=(9, 3.6))
    strip(ax, 3, keep["plain"]); ticks_row(ax, 2.2, keep["m_plain"], 30, ORANGE); strip(ax, 1, keep["long"]); ticks_row(ax, .2, keep["m_long"], 30, ORANGE, hatch="///")
    ax.set_yticks([3, 2.2, 1, .2], ["もとの形：していた時間", "30秒の記録", "右に長い形：していた時間", "30秒の記録"]); ax.set_xlim(0, 300); ax.set_ylim(-.3, 3.5); ax.set_xticks(range(0, 301, 30))
    ax.set_xlabel("1日目の始まりからの秒"); ax.set_title("していない間の形だけが違う2つの行動（1日目の始めの5分）")
    ax.legend(handles=[Patch(fc=LIGHT, ec=INK, label="していた時間"), Patch(fc=ORANGE, ec=INK, label="「少しでもした」と付いた刻み"), Patch(fc="white", ec=INK, label="付かない刻み")], ncol=3, frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.2))
    save(fig, "a3469_first_five_minutes.png", SRC, y=-.18)

    # ---- 図2：刻みごとの差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); xs = np.arange(len(STEPS)); st5 = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ((0, (6, 2, 1, 2, 1, 2)), "v")]
    for (key, name, sh), (ls, mk) in zip(SHAPES, st5):
        y = [get(10, key, st)["gap_point"] for st in STEPS]; ax.plot(xs, y, ls=ls, marker=mk, color=ORANGE, lw=2.4 if key == "long12" else 1.4, mfc=ORANGE if key == "long12" else "white", label=name + "（主）" * (key == "long12"))
        ax.plot(xs, [get(10, key, st)["formula_gap_point"] for st in STEPS], "x", color=GRAY, ms=7, mew=1.6, zorder=4)
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(xs, ["%d秒" % s for s in STEPS]); ax.set_xlabel("刻み"); ax.set_ylabel("もとの形との差（ポイント）")
    h, _ = ax.get_legend_handles_labels(); ax.legend(handles=h + [Line2D([], [], ls="", marker="x", color=GRAY, mew=1.6, label="式の値"), Line2D([], [], ls=":", color=INK, lw=1, label="差0")], frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, .5))
    ax.set_title("出る割合の差は、形と刻みで向きも大きさも変わる（1回平均10秒）")
    save(fig, "a3469_gap_by_step.png", SRC)

    # ---- 図3：30秒の刻みで出る割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); order = [("plain", "もとの形")] + [(k, n) for k, n, _ in SHAPES] + [("bout_long12", "1回の長さの方が\n右に長い 1.2")]
    for ax, b in zip(axes, (10, 60)):
        for i, (key, name) in enumerate(order):
            z = get(b, key, 30); y = len(order) - 1 - i; ax.barh(y, z["shown_pct"], .62, color=ORANGE, hatch="///" if "long" in key[:4] else None, edgecolor="white" if "long" in key[:4] else ORANGE)
            ax.plot(z["formula_pct"], y, "x", color=GRAY, ms=8, mew=2, zorder=4); ax.text(max(z["shown_pct"], z["formula_pct"]) + 2, y, show(z["shown_pct"]) + "%", va="center", fontsize=9.5)
        ax.axvline(25, color=INK, ls=":", lw=1); ax.set_xlim(0, 118); ax.set_xticks(range(0, 101, 25)); ax.set_title("1回平均%d秒" % b); ax.set_xlabel("「少しでもした」と出る割合（%）")
    axes[0].set_yticks(range(len(order) - 1, -1, -1), [n for _, n in order])
    fig.legend(handles=[Patch(fc=ORANGE, label="数えた値"), Patch(fc=ORANGE, ec="white", hatch="///", label="数えた値（していない間が右に長い）"), Line2D([], [], ls="", marker="x", color=GRAY, mew=2, label="式の値"), Line2D([], [], ls=":", color=INK, lw=1, label="置いた割合25%")], ncol=4, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.07))
    fig.suptitle("していない間の形だけを変えたときの、30秒の刻みの記録"); fig.tight_layout()
    save(fig, "a3469_shapes_at_30s.png", SRC, y=-.08)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
