"""3517 弱い・中くらい・強い直しの3段で、線8個で拾える割合は何%ずつで、中くらいの写真だけで線を決めると強い直しを何%見逃すのか？（同じ写真探し）

共通の場（場の種3513）の直した写真を強さで分け、もとの写真との違いが線以内に入る割合を数える。
線の決め方：中くらいの直しの9割以上を拾う、いちばん狭い線（1回ごとに決める）。場面の種は使わない。
"""
import json
from common import *

REMAKE = [351301, 351302, 351303, 351304, 351305]      # 写真の集まりを作り直す種
SRC = "出典：作成者が置いた架空の写真の印（乱数の種 3513）"


def pct(t):
    return tuple(100 * i for i in t)


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ並んだ値は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def remake_range(main, rows):
    """作り直し5通りの最小・最大と、主の値がその中にあるか"""
    out = {}
    for k in main:
        lo, hi = min(r[k] for r in rows), max(r[k] for r in rows)
        out[k] = {"main": main[k], "min": lo, "max": hi, "main_inside": bool(lo <= main[k] <= hi)}
    return out


def lab(v, nd):
    """図の数字：計算の端数を落としてから四捨五入し、桁をそろえる"""
    return f"{round_half_up(round(float(v), 10), nd):,.{nd}f}"


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]
TOPS = 33                                              # 線は0〜32個まで数える
NAMES = ("全部", "弱い", "中くらい", "強い")
VARIANTS = [("強い直しを0.4に", dict(powers=(.2, .3, .4))), ("強い直しを0.7に", dict(powers=(.2, .3, .7))),
            ("効き方の散らばりなし", dict(power_sd=0.)), ("効き方の散らばりを0.8に", dict(power_sd=.8))]


def found(seed=FIELD_SEED, **kw):
    """直した写真のうち違いが線以内の割合［回×（全部・弱い・中くらい・強い）×線］"""
    out = []
    for r in range(RUNS):
        X, _ = make_photos(r, seed); Y, src, lv, _ = make_edits(X, r, seed, **kw); d = differ(pack(Y), pack(X)[src])
        out.append([np.bincount(d[m], minlength=65).cumsum()[:TOPS] / m.sum() for m in (lv >= 0, lv == 0, lv == 1, lv == 2)])
    return np.array(out)


def decide(F, goal=.9, by=2):
    """by（0＝全部、2＝中くらい）の goal 以上を拾う、いちばん狭い線（1回ごと）"""
    return (F[:, by] >= goal).argmax(1)


def missed(F, line, k):
    """1回ごとに決めた線での、強さ k の見逃し"""
    return 1 - F[np.arange(len(F)), k, line]


def formula(line, power, sd=0.):
    """（式）置いた強さで決まる、違いが線以内の割合。元の数にずれ s を足すと印の1個ずつが atan(s)/π の割合で変わる。
    sd：効き方の散らばり（対数の標準偏差）。山の形の重みを付けて足し合わせる"""
    if sd == 0: return chance(line, BITS, float(np.arctan(power) / np.pi))
    z = np.linspace(-7, 7, 1401); w = np.exp(-z * z / 2); w /= w.sum()
    return float(sum(a * chance(line, BITS, float(np.arctan(power * np.exp(sd * b)) / np.pi)) for a, b in zip(w, z)))


def counts(line):
    return {int(k): int(v) for k, v in zip(*np.unique(line, return_counts=True))}


def one(F):
    """作り直しと比べる主な値"""
    L = decide(F); return {"found8_weak": float(100 * F[:, 1, 8].mean()), "found8_middle": float(100 * F[:, 2, 8].mean()), "found8_strong": float(100 * F[:, 3, 8].mean()),
                           "missed_strong": float(100 * missed(F, L, 3).mean()), "line_mean": float(L.mean())}


def setting(name, F):
    L = decide(F); return {"setting": name, "found8_weak": pct(mean_band(F[:, 1, 8])), "found8_middle": pct(mean_band(F[:, 2, 8])), "found8_strong": pct(mean_band(F[:, 3, 8])),
                           "line_min": int(L.min()), "line_max": int(L.max()), "missed_strong": pct(mean_band(missed(F, L, 3)))}


def main():
    out = start(); F = found(); L = decide(F); en = ("weak", "middle", "strong")
    out["found8"] = {e: pct(mean_band(F[:, k + 1, 8])) for k, e in enumerate(en)}
    out["found8_weak_minus_strong_pt"] = pct(gap_band(F[:, 1, 8], F[:, 3, 8]))
    out["line_by_middle90"] = {"lines": counts(L), "found_middle": pct(mean_band(F[np.arange(RUNS), 2, L])), "missed": {e: pct(mean_band(missed(F, L, k + 1))) for k, e in enumerate(en)}}
    out["formula"] = {n: {str(q): {e: 100 * formula(q, p, sd) for e, p in zip(en, POWERS)} for q in (8, 11, 12)} for n, sd in (("no_scatter", 0.), ("with_scatter", POWER_SD))}
    out["formula_missed_strong_at_11"] = {n: 100 * (1 - formula(11, POWERS[2], sd)) for n, sd in (("no_scatter", 0.), ("with_scatter", POWER_SD))}
    out["mean_differ"] = {"formula_no_scatter": {e: float(BITS * np.arctan(p) / np.pi) for e, p in zip(en, POWERS)}}
    goals = []
    for by, bn in ((2, "中くらいの直し"), (0, "3段をまぜた全部")):
        for g in (.8, .9, .95):
            q = decide(F, g, by); goals.append({"decided_by": bn, "goal_pct": int(100 * g + .5), "line_min": int(q.min()), "line_max": int(q.max()), "runs_at_min": int((q == q.min()).sum()),
                                                "found_all": pct(mean_band(1 - missed(F, q, 0))), **{"missed_" + e: pct(mean_band(missed(F, q, k + 1))) for k, e in enumerate(en)}})
    out["goals"] = goals; wcsv(RES / "goals.csv", goals)
    lines = [{"line": q, **{"found_" + e: pct(mean_band(F[:, k, q])) for k, e in enumerate(("all",) + en)}} for q in range(TOPS)]
    wcsv(RES / "found_by_line.csv", lines[:21])
    var = [setting("主な場", F)] + [setting(n, found(**kw)) for n, kw in VARIANTS]; out["variants"] = var; wcsv(RES / "variants.csv", var)
    G = [found(s) for s in REMAKE]; rem = [{"seed": s, **one(g)} for s, g in zip(REMAKE, G)]; wcsv(RES / "remake.csv", rem)
    out["remake"] = remake_range(one(F), [{k: v for k, v in r.items() if k != "seed"} for r in rem])
    wcsv(DATA / "found_by_run.csv", [{"run": r + 1, "line": int(L[r]), **{"found8_" + e: float(100 * F[r, k + 1, 8]) for k, e in enumerate(en)}, "missed_strong": float(100 * missed(F, L, 3)[r])} for r in range(RUNS)])
    finish(out, "a3517_main.json")

    # 図1：線を動かしたときの、強さごとの拾える割合
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = np.arange(21)
    for k, ls, m in ((1, "-", "o"), (2, "--", "s"), (3, ":", "^")):
        y = 100 * F[:, k, :21].mean(0); ax.plot(x, y, ls, color=BLUE, marker=m, ms=5, label=f"{NAMES[k]}直し" if k != 2 else "中くらいの直し")
        ax.annotate(f"{lab(y[8], 1)}%", (8, y[8]), xytext=(7.7, y[8] + 1.5), ha="right", va="bottom", fontsize=9)
    s = 100 * F[:, 3, 11].mean(); ax.plot([11, 11], [s, 100], color=ORANGE, lw=5, alpha=.75, solid_capstyle="butt", zorder=1, label="線11個での強い直しの見逃し")
    ax.text(10.75, 76, f"見逃し\n{lab(100 - s, 1)}%", fontsize=9, va="center", ha="right")
    for q, t in ((8, "線8個"), (11, "中くらいの9割を\n拾う線11個")): ax.axvline(q, color=INK, lw=.8, zorder=0); ax.text(q + (-.2 if q == 8 else .2), 3, t, fontsize=9, ha="right" if q == 8 else "left")
    ax.set_xlim(0, 20.3); ax.set_ylim(0, 103); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("同じとみなす線（違いがこの個数以内）"); ax.set_ylabel("拾える割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .12)); ax.set_title("同じ線でも、強い直しほど拾えない（20回の平均）")
    save(fig, "a3517_found_by_line.png", SRC)

    # 図2：線の決め方と、強い直しの見逃し
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); y = np.arange(6)[::-1]
    for yi, g in zip(y, goals):
        v = g["missed_strong"]; a = g["decided_by"] == "中くらいの直し"; ax.barh(yi, v[0], height=.6, color=ORANGE if a else "white", edgecolor=ORANGE, hatch=None if a else "///")
        ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=3); ax.text(v[2] + 1, yi, f"{lab(v[0], 1)}%", va="center", fontsize=9)
    rng = lambda g: f"{g['line_min']}" if g["line_min"] == g["line_max"] else f"{g['line_min']}か{g['line_max']}"
    ax.set_yticks(y, [f"{'中くらい' if g['decided_by'] == '中くらいの直し' else '全部'}の{str(g['goal_pct']) + '%'}を拾う（線{rng(g)}）" for g in goals], fontsize=9.5)
    ax.set_xlim(0, 60); ax.set_xlabel("強い直しの見逃し（%）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec=ORANGE), plt.Rectangle((0, 0), 1, 1, fc="white", ec=ORANGE, hatch="///")], ["中くらいの直しだけで線を決める", "3段をまぜた全部で線を決める"], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("全体の9割を拾う線でも、強い直しは2割を見逃す")
    save(fig, "a3517_missed_by_goal.png", SRC + "。黒い細い線は、回ごとの振れから出した95%の幅")

    # 図3：置き方を変えたときの見逃し
    rows = [(v["setting"], v, i == 0) for i, v in enumerate(var)] + [(f"作り直し{i + 1}", setting("", g), False) for i, g in enumerate(G)]
    fig, ax = plt.subplots(figsize=(8.8, 5)); y = np.arange(len(rows))[::-1]
    for yi, (n, r, a) in zip(y, rows):
        v = r["missed_strong"]; ax.barh(yi, v[0], height=.6, color=ORANGE if a else "white", edgecolor=ORANGE, hatch=None if a else "///"); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=3)
        ax.text(v[2] + 1, yi, f"{lab(v[0], 1)}%", va="center", fontsize=9)
    ax.set_yticks(y, [f"{n}（線{rng(r)}）" for n, r, _ in rows], fontsize=9.5); ax.set_xlim(0, 68); ax.set_xlabel("中くらいの9割を拾う線での、強い直しの見逃し（%）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec=ORANGE), plt.Rectangle((0, 0), 1, 1, fc="white", ec=ORANGE, hatch="///")], ["主な場", "置き方を変えた場・作り直し"], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("見逃しの大きさは、置いた強さと散らばりで動く")
    save(fig, "a3517_by_setting.png", SRC + "。作り直しは種 351301〜351305。黒い細い線は95%の幅")


if __name__ == "__main__":
    main()
