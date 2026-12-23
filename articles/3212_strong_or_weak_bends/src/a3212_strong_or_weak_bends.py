"""3212 曲がりの強い線と弱い線とで、物差しを100から10に縮めたときに伸びる割合は何倍違うか（曲がった線の長さ）

強い線（曲がりの強さ0.22）と弱い線（0.12）を同じ乱数で作り、物差し100から10への伸びを数える。1段ごとの伸びから出す近い式とも並べる。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, ruler, growth_formula, ratio_band, gap_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, STRENGTH, WEAK, FADE, DATA, RES, BLUE, LIGHT, GRAY, INK)

NO = 3212
SRC = f"出典：作成者が置いた架空の曲がった線（乱数の種 3201。記事{NO}）。"
REMAKE = (320101, 320102, 320103, 320104, 320105)      # 線を作り直すときの種
CASES = [("主な線（強さ0.22）", {}), ("弱い線（強さ0.12）", dict(strength=WEAK)), ("強さ0.17", dict(strength=.17)), ("強さ0.27", dict(strength=.27)),
         ("細かいほど弱い線", dict(fade=FADE)), ("段10（1,025点）", dict(levels=10)), ("段12（4,097点・1,000本）", dict(levels=12, lines=1000))]


def show(v, nd=2, sign=False):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    s = f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")
    return "＋" + s if sign and v > 0 else s


def more(a, b):
    """長さ a は b の何%長いか（合計どうし）［値, 下, 上］"""
    return [100 * (v - 1) for v in ratio_band(a, b)]


def points3(v):
    """線ごとの値の10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def flat3(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3201）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def crossings(X, lines=30):
    """最初の lines 本が、となり合わない線分どうしで自分と交わる所の数（線ごと）。囲む四角が重なる組だけを調べる"""
    out = []
    for P in X[:lines]:
        a, b = P[:-1], P[1:]; lo, hi = np.minimum(a, b), np.maximum(a, b)
        near = (lo[:, None, 0] <= hi[None, :, 0]) & (lo[None, :, 0] <= hi[:, None, 0])
        near &= (lo[:, None, 1] <= hi[None, :, 1]) & (lo[None, :, 1] <= hi[:, None, 1])
        i, j = np.nonzero(np.triu(near, 2)); d, e, w = b[i] - a[i], b[j] - a[j], a[j] - a[i]
        z = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
        n = z(d, e); n = np.where(n == 0, np.nan, n); t, u = z(w, e) / n, z(w, d) / n
        out.append(int(((t > 0) & (t < 1) & (u > 0) & (u < 1)).sum()))
    return out


def self_cross():
    """自分と交わる線の本数と、1本あたりの所の数（最初の30本）"""
    r = {}
    for name, k in (CASES[0], CASES[1], CASES[4]):
        c = crossings(make_lines(**{**k, "lines": 30})); r[name] = {"lines": len(c), "crossed": sum(v > 0 for v in c), "places_mean": sum(c) / len(c)}
    return r


def span(rows, keys):
    """作り直した通りの最小と最大"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in keys}


def bars_h(ax, names, vals, nd=2, unit="", dy=0, height=.62, sign=False, **bar):
    """横の棒（または白抜きの棒）と、幅の線、数字"""
    y = np.arange(len(names))[::-1] + dy; top = max(abs(q) for v in vals for q in v)
    for yy, v in zip(y, vals):
        ax.barh(yy, v[0], height=height, **bar); bar.pop("label", None); ax.plot(v[1:], [yy, yy], color=INK, lw=1.2)
        neg = v[0] < 0
        ax.text((v[1] if neg else v[2]) + (-1 if neg else 1) * top * .025, yy, show(v[0], nd, sign) + unit, va="center", ha="right" if neg else "left", fontsize=9)
    ax.set_yticks(np.arange(len(names))[::-1]); ax.set_yticklabels(names, fontsize=9)


def times(a, b, c, d):
    """線 a→b の伸びの割合が、c→d の伸びの割合の何倍か［値, 下, 上］（線を選び直した幅）"""
    return list(boot_band(lambda p, q, r, s: (q / p - 1) / (s / r - 1), a, b, c, d))


def pair(seed=3201, **k):
    """同じ乱数で作った強い線と弱い線の、物差し100と10での長さ"""
    X = make_lines(seed, **k); a, b = ruler(X, 100), ruler(X, 10); X = make_lines(seed, **{**k, "strength": WEAK}); return a, b, ruler(X, 100), ruler(X, 10)


def grow(s, long=100, short=10):
    return 100 * (growth_formula(s, long, short)[1] - 1)


def look(a, b, c, d):
    return {"strong": more(b, a), "weak": more(d, c), "times": times(a, b, c, d), "gap_points": [100 * v for v in gap_band(b, a, d, c)]}


def main():
    out = {"field_check": check_field(), "self_cross": self_cross()}; a, b, c, d = pair(); p, q = 100 * (b / a - 1), 100 * (d / c - 1)
    out["main"] = {**look(a, b, c, d), "strong_points": points3(p), "weak_points": points3(q), "weak_grew_more_lines": int((q > p).sum()), "times_by_line_points": points3(p / q),
                   "mean_length": {"strong_100": float(a.mean()), "strong_10": float(b.mean()), "weak_100": float(c.mean()), "weak_10": float(d.mean())}}
    f, h = grow(STRENGTH), grow(WEAK); out["formula"] = {"strong": f, "weak": h, "times": f / h, "strength_ratio": STRENGTH / WEAK, "strength_ratio_squared": (STRENGTH / WEAK) ** 2}
    out["by_strength"] = []
    for s in (.06, WEAK, .17, STRENGTH, .27, .32):
        x, y = (c, d) if s == WEAK else (a, b) if s == STRENGTH else (lambda X: (ruler(X, 100), ruler(X, 10)))(make_lines(strength=s))
        out["by_strength"].append({"strength": s, "growth": more(y, x), "formula": grow(s), "times_of_weak": times(x, y, c, d), "strength_ratio_squared": (s / WEAK) ** 2})
    X, Y = make_lines(), make_lines(strength=WEAK); a5, c5 = ruler(X, 5), ruler(Y, 5)
    out["by_ruler_pair"] = [{"pair": "100→10", **{k: out["main"][k] for k in ("strong", "weak", "times")}, "formula_times": f / h},
                            {"pair": "100→5", "strong": more(a5, a), "weak": more(c5, c), "times": times(a, a5, c, c5), "formula_times": grow(STRENGTH, 100, 5) / grow(WEAK, 100, 5)},
                            {"pair": "10→5", "strong": more(a5, b), "weak": more(c5, d), "times": times(b, a5, d, c5), "formula_times": grow(STRENGTH, 10, 5) / grow(WEAK, 10, 5)}]
    out["cases"] = [{"case": "主な置き方（段11）", **{k: out["main"][k] for k in ("strong", "weak", "times", "gap_points")}}] + [{"case": n, **look(*pair(**k))} for n, k in CASES[4:]]
    out["remake"] = [{"seed": s, "strong": r["strong"][0], "weak": r["weak"][0], "times": r["times"][0]} for s in REMAKE for r in [look(*pair(s))]]
    out["remake_range"] = span(out["remake"], ("strong", "weak", "times"))
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("strong_pct", r["strong"]), **flat3("weak_pct", r["weak"]), **flat3("times", r["times"])} for r in out["cases"]])
    write_csv(RES / "by_strength.csv", [{"strength": r["strength"], **flat3("growth_pct", r["growth"]), "formula_pct": r["formula"], **flat3("times_of_weak", r["times_of_weak"]), "strength_ratio_squared": r["strength_ratio_squared"]} for r in out["by_strength"]])
    write_csv(DATA / "growth_by_line.csv", [{"line": i + 1, "strong_pct": float(p[i]), "weak_pct": float(q[i])} for i in range(len(p))])

    weak = dict(color=LIGHT, edgecolor=INK, lw=.8, hatch="//")
    # 図1：同じ乱数で作った強い線と弱い線
    fig, axs = plt.subplots(2, 1, figsize=(8.8, 5.4), sharex=True, sharey=True)
    for ax, Z, s, v in ((axs[0], X, STRENGTH, (a, b)), (axs[1], Y, WEAK, (c, d))):
        P = Z[0]; ax.plot(P[:, 0], P[:, 1], color=INK, lw=.7, label="曲がった線"); ax.set_aspect("equal")
        ax.set_title(f"曲がりの強さ{s}：物差し100で{show(v[0][0], 0)}、10で{show(v[1][0], 0)}（{show(100 * (v[1][0] / v[0][0] - 1), 1)}%伸びる）", fontsize=11)
    axs[0].legend(frameon=False, fontsize=9, loc="upper right"); axs[1].set_xlabel("両端のまっすぐの距離は1,000"); fig.suptitle("同じ乱数で作った強い線と弱い線（1本目）", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_two_lines.png", SRC)

    # 図2：線ごとの伸び
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); bins = np.arange(0, max(p.max(), q.max()) + 2, 2)
    ax.hist(q, bins=bins, label=f"弱い線（0.12）合計で{show(out['main']['weak'][0])}%", zorder=3, **weak); ax.hist(p, bins=bins, color=BLUE, edgecolor="white", label=f"強い線（0.22）合計で{show(out['main']['strong'][0])}%")
    ax.set_xlabel("物差しを100から10に縮めたときの伸び（%）"); ax.set_ylabel("線の本数（それぞれ2,000本）"); ax.legend(frameon=False, fontsize=9); ax.set_title("強い線の伸びは大きく、線ごとの散らばりも広い", fontsize=12)
    save(fig, f"a{NO}_growth_by_line.png", SRC + "2%刻み")

    # 図3：曲がりの強さと伸び
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); g = np.arange(.02, .345, .01); ax.plot(g, [grow(s) for s in g], color=GRAY, lw=2, label="1段ごとの伸びから出した近い式")
    for i, r in enumerate(out["by_strength"]):
        s, v = r["strength"], r["growth"]; w = s == WEAK
        ax.plot(s, v[0], marker="s" if w else "o", ms=9 if w else 7, color=LIGHT if w else BLUE, mec=INK if w else BLUE, lw=0, label="弱い線（0.12）を数えた値" if w else "数えた値" if i == 0 else None)
        ax.plot([s, s], v[1:], color=INK, lw=1.2); ax.text(s + (.006 if s > .1 else -.004), v[0] + (-1.5 if s > .1 else 2), show(v[0]) + "%", va="top" if s > .1 else "bottom", ha="left" if s > .1 else "right", fontsize=9)
    ax.set_xlim(0, .36); ax.set_ylim(0, 105); ax.set_xlabel("曲がりの強さ"); ax.set_ylabel("物差しを100から10に縮めたときの伸び（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("曲がりが強いほど、伸びは強さの比より大きく増える", fontsize=12); save(fig, f"a{NO}_by_strength.png", SRC + "細い縦の線は幅")

    # 図4：線の置き方
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.35, 1]}); n = [r["case"] for r in out["cases"]]
    bars_h(axs[0], n, [r["strong"] for r in out["cases"]], unit="%", dy=.2, height=.38, color=BLUE, label="強い線（0.22）"); bars_h(axs[0], n, [r["weak"] for r in out["cases"]], unit="%", dy=-.2, height=.38, label="弱い線（0.12）", **weak)
    axs[0].set_xlim(0, 44); axs[0].set_ylim(-.6, 4.3); axs[0].set_xlabel("物差し100から10への伸び（%）"); axs[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    for i, r in enumerate(out["cases"]):
        y = len(n) - 1 - i; v = r["times"]; axs[1].plot(v[1:], [y, y], color=INK, lw=1.4); axs[1].plot(v[0], y, "o", color=BLUE, ms=8, label="何倍か（強い線÷弱い線）" if i == 0 else None); axs[1].text(v[0], y + .14, show(v[0]) + "倍", ha="center", fontsize=9)
    axs[1].axvline(out["formula"]["strength_ratio_squared"], color=GRAY, lw=1.4, ls="--", label="強さの比の2乗"); axs[1].set_yticks([]); axs[1].set_ylim(-.6, 4.3); axs[1].set_xlim(3, 4); axs[1].set_xlabel("伸びの倍（軸は3倍から）"); axs[1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("細かいほど弱い線では、伸びも倍も小さくなる", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_settings.png", SRC + "細い線は幅")


if __name__ == "__main__":
    main()
