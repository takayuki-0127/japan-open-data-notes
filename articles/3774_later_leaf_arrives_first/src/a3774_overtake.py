"""3774 1分あとから放した葉が、先に放した葉を追いこして着く割合は、25m・100m・400m先で何%ずつなのか？（流れる葉）

でたらめな所から放した40,000枚を2枚ずつ組にし、「先の葉の時間＞あとの葉の時間＋間」の組を長さごとに数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, drift, starts, band, field_check, rounded, FIELD_EXPECTED, DT, MARKS, RES, DATA, save, BLUE, GREEN, GRAY, INK, LIGHT)

SCENE = 3774
SRC = "出典：作成者が置いた架空のデータ（記事3774）。架空の小川の葉2万組、乱数の種 3774"
PAIRS, GAPS, GOALS = 20000, (10, 60, 180, 300), (25, 100, 400)
RULES = {"主な場": {}, "①ゆれ半分": dict(sway=.045), "②ゆれ2倍": dict(sway=.18), "③真ん中が平らな流れ": dict(shape=4),
         "④止まる割合2倍": dict(catch=.04), "⑤止まる時間2倍": dict(rest=120.), "⑥止まらない": dict(catch=0.)}


def note(b):
    """値・幅の下・幅の上をまとめて持つ"""
    return [float(v) for v in b]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


def f1(x):
    """図の文字：四捨五入で小数1桁"""
    return f"{round_half_up(round(float(x), 9), 1):.1f}"


def remake(k):
    """作り直し k（1〜5）の種。0 は主な値の種"""
    return SCENE * 100 + k if k else SCENE


def lead(kind="random", k=0, dt=DT, stream=1, **kw):
    """組ごとの、先の葉の時間−あとの葉の時間（秒）［長さ×組］。どちらも放してから着くまでの時間"""
    s = remake(k); t = drift(starts(kind, 2 * PAIRS, s), [s, stream], MARKS, dt=dt, **kw)["time"]
    return t[:, 0::2] - t[:, 1::2]


def passed(d, gap=60):
    """間（秒）をあけて放したあとの葉が先に着いた組の割合（%）"""
    return {str(m): note(band(lambda s: 100 * (d[i, s] > gap).mean(), PAIRS)) for i, m in enumerate(MARKS)}


def main():
    out = {"field_check": checked()}; d = lead(); at = {m: i for i, m in enumerate(MARKS)}
    out["main"] = {str(g): passed(d, g) for g in GAPS}
    out["gap0"] = passed(d, 0)
    out["apart"] = {str(m): {"over60_pct": float(100 * (np.abs(d[i]) > 60).mean()), "median_abs_s": float(np.median(np.abs(d[i]))),
                             "mean_abs_s": float(np.abs(d[i]).mean())} for i, m in enumerate(MARKS)}
    # ---- 2枚とも真ん中から ----
    c = lead("center", stream=2)
    out["center"] = {str(g): passed(c, g) for g in GAPS}
    out["center_apart"] = {str(m): {"over60_pct": float(100 * (np.abs(c[i]) > 60).mean()), "median_abs_s": float(np.median(np.abs(c[i])))} for i, m in enumerate(MARKS)}
    out["center_pairs_60s"] = {str(m): int((c[i] > 60).sum()) for i, m in enumerate(MARKS)}
    # ---- 作り直し・刻み・決まり ----
    val = lambda x: {str(m): float(100 * (x[at[m]] > 60).mean()) for m in GOALS}
    out["remake"] = {str(k): val(lead(k=k)) for k in range(1, 6)}
    out["remake_center"] = {str(k): val(lead("center", k=k, stream=2)) for k in range(1, 6)}
    out["step"] = {str(h): val(d if h == DT else lead(dt=h)) for h in (.5, .25, .125)}
    out["rules"] = {name: val(d if not kw else lead(**kw)) for name, kw in RULES.items()}
    dump(out, "a3774_main.json")
    wcsv(RES / "by_length_gap.csv", [{"release": n, "gap_s": g, "length_m": m, "passed_pct": q[str(g)][str(m)][0], "band_low": q[str(g)][str(m)][1], "band_high": q[str(g)][str(m)][2]}
                                     for n, q in (("でたらめ", out["main"]), ("真ん中", out["center"])) for g in GAPS for m in MARKS])
    wcsv(RES / "places.csv", [{"rule": k, **{f"at{m}m_pct": v[str(m)] for m in GOALS}} for k, v in list(out["rules"].items())
                              + [("作り直し" + k, v) for k, v in out["remake"].items()] + [(f"刻み{k}秒", v) for k, v in out["step"].items()]
                              + [("2枚とも真ん中・作り直し" + k, v) for k, v in out["remake_center"].items()]])
    wcsv(DATA / "pair_leads.csv", [{"pair": i + 1, **{f"lead_{m}m_s": f"{d[at[m], i]:.2f}" for m in GOALS}} for i in range(PAIRS)])
    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); x = np.arange(len(MARKS)); st = {10: ":", 60: "-", 180: "--", 300: "-."}
    for ax, q, col, t in ((axes[0], out["main"], GREEN, "2枚ともでたらめな所から"), (axes[1], out["center"], BLUE, "2枚とも真ん中から")):
        for g in GAPS:
            y = [q[str(g)][str(m)][0] for m in MARKS]; ax.plot(x, y, st[g], color=col, lw=2.6 if g == 60 else 1.4, marker="o", ms=6 if g == 60 else 3.5, label=f"{g}秒あと" if g < 60 else f"{g // 60}分あと")
            if g == 60:
                for i, v in enumerate(y):
                    up = col == BLUE and i < 2; ax.text(i + (-.05 if up else .06), v + (1.6 if up else -3.1), f1(v), ha="right" if up else "left", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.4), zorder=5)
        ax.axhline(50, color=INK, ls=":", lw=1); ax.text(0, 50.8, "半々（50%）", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{m}m" for m in MARKS]); ax.set_ylim(-4, 56); ax.set_xlim(-.35, 4.3); ax.set_title(t); ax.set_xlabel("流す長さ（間は等間隔ではない）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right" if col == GREEN else "upper left", bbox_to_anchor=None if col == GREEN else (0, .9))
    axes[0].set_ylabel("あとの葉が先に着いた組（%）"); fig.suptitle("同じ1分の間でも、長く流すほど順番は入れかわりやすい（この場）", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3774_by_length.png", SRC + "。数字は1分あとの値")
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True); bins = np.arange(-600, 601, 30)
    for ax, m in zip(axes, GOALS):
        z = d[at[m]]; h, _ = np.histogram(z, bins); h = 100 * h / PAIRS; mid = bins[:-1] + 15
        ax.bar(mid[mid < 60], h[mid < 60], width=30, color="white", edgecolor=GREEN, lw=.8, label="あとの葉は追いこさない"); ax.bar(mid[mid > 60], h[mid > 60], width=30, color=GREEN, edgecolor=GREEN, lw=.8, label="1分あとでも先に着く")
        ax.axvline(60, color=INK, ls=":", lw=1.2); ax.set_title(f"{m}m先：追いこした組 {f1(out['main']['60'][str(m)][0])}%"); ax.set_xlabel("先の葉の時間−あとの葉の時間（秒）"); ax.set_xlim(-600, 600); ax.set_xticks((-400, -200, 0, 200, 400))
        o = 100 * (np.abs(z) > 600).mean(); ax.text(.02, .97, f"枠の外 {f1(o)}%", transform=ax.transAxes, va="top", fontsize=9)
    axes[0].set_ylabel("組の割合（%、30秒ごと）"); hd, lb = axes[0].get_legend_handles_labels(); fig.legend(hd, lb, frameon=False, fontsize=10, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.06)); fig.tight_layout()
    save(fig, "a3774_time_differences.png", SRC + "。点線は1分。時間は、それぞれ放してから着くまで")
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True); names = list(RULES)
    for ax, m in zip(axes, GOALS):
        for i, k in enumerate(names):
            v = out["rules"][k][str(m)]; ax.plot(v, i, "o", color=GREEN, ms=9 if i == 0 else 6); ax.text(v, i - .28, f"{f1(v)}", ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4))
        for v in out["remake"].values():
            ax.plot(v[str(m)], len(names), "o", color=GREEN, ms=4)
        v = out["center"]["60"][str(m)][0]; ax.plot(v, len(names) + 1, "o", color=BLUE, ms=6); ax.text(v, len(names) + .72, f1(v), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.4))
        ax.axvline(out["rules"]["主な場"][str(m)], color=INK, lw=.8, ls=":"); ax.set_xlim(-4, 52); ax.set_title(f"{m}m先"); ax.set_xlabel("追いこした組（%）")
    axes[0].set_yticks(range(len(names) + 2)); axes[0].set_yticklabels(names + ["作り直し5通り", "2枚とも真ん中から"]); axes[0].set_ylim(len(names) + 1.5, -.7)
    fig.tight_layout(); save(fig, "a3774_places.png", SRC + "。1分あとから放したとき。決まりを1つだけ変えた値、点線は主な値")


if __name__ == "__main__":
    main()
