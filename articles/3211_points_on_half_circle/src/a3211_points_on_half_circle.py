"""3211 円弧の曲がりを、点を結んだ折れ線で長さの1%以内の誤差で描くには、半円1つに何点要るか（曲がった線の長さ）

点を等しく置くときの点の数は式で決まる。点を等しく置けないとき（ずれる・でたらめ）に、1%以内に収まる半円の割合を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, length, growth_formula, ratio_band, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, WEAK, FADE, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3211
SRC = f"出典：作成者が置いた架空の半円の点（乱数の種 3211。記事{NO}）。"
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
HALVES = 20000                                         # 置き方ごとの半円の数
WAYS = (("でたらめ", None), ("±2割", .2), ("±4割", .4))
FIRST = (7, 8, 9, 10, 14, 20, 21, 22)                   # 先に引く線の数（この順で乱数を引く）
LATER = {"でたらめ": (11, 12, 13, 15, 16, 17, 18, 19, 23, 24), "±2割": (), "±4割": ()}


def short(n, turn=np.pi):
    """角度 turn の円弧を n 本に等しく分けて結んだときの短さ（割合）。式"""
    return 1 - np.sin(turn / 2 / n) / (turn / 2 / n)


def need(turn, tol):
    return next(n for n in range(1, 999) if short(n, turn) <= tol)


def place(g, n, way, m=HALVES):
    """半円の上の点の角度［m×(n＋1)］。両端は動かず、途中の点だけを、でたらめに置くか、等しい場所から間隔の±way 倍までずらす"""
    u = g.random((m, n - 1)); a = np.sort(np.pi * u, 1) if way is None else np.pi * (np.arange(1, n) + way * (u - .5) * 2) / n
    return np.concatenate([np.zeros((m, 1)), a, np.full((m, 1), np.pi)], 1)


def lost(a):
    """折れ線の短さ（割合）"""
    return 1 - 2 * np.sin(np.diff(a, axis=1) / 2).sum(1) / np.pi


def mean_formula(n, way):
    """短さの平均を、乱数を使わず、となりの点の間の角度の出方から細かく足し合わせて出す"""
    m = (np.arange(200000) + .5) / 200000
    if way is None:                                    # 間の角度が t より大きい割合は (1−t÷π)の(n−1)乗
        return float(1 - 2 * n * np.sin(np.pi * (1 - (1 - m) ** (1 / (n - 1))) / 2).mean() / np.pi)
    one = np.sin(np.pi / 2 / n * (1 + way * (2 * m - 1))).mean()                  # 端の線：片方の点だけがずれる
    x = np.where(m < .5, np.sqrt(2 * m) - 1, 1 - np.sqrt(2 * (1 - m)))            # 途中の線：2つのずれの差（三角の形）
    return float(1 - 2 * (2 * one + (n - 2) * np.sin(np.pi / 2 / n * (1 + 2 * way * x)).mean()) / np.pi)


def count(seed, later=False):
    """置き方と線の数ごとの、短さの平均と1%以内の割合"""
    g = np.random.default_rng(seed); r = {n: {} for n, _ in WAYS}
    for turn in (0, 1) if later else (0,):
        for name, way in WAYS:
            for n in (LATER[name] if turn else FIRST):
                v = lost(place(g, n, way))
                r[name][n] = {"within": [100 * q for q in mean_band(v <= .01)], "short": [100 * q for q in mean_band(v)], "short_points": points3(100 * v), "short_formula": 100 * mean_formula(n, way)}
    return {k: dict(sorted(v.items())) for k, v in r.items()}


def main():
    out = {"field_check": check_field(), "self_cross": self_cross()}
    out["even"] = {str(n): 100 * short(n) for n in range(2, 25)}
    out["even_need_lines"] = {nm: {f"{100 * t:g}%": need(a, t) for t in (.05, .01, .005, .001)} for nm, a in (("4分の1の円", np.pi / 2), ("半円", np.pi), ("1周", 2 * np.pi))}
    r = count(NO, True); out["uneven"] = {k: {str(n): q for n, q in v.items()} for k, v in r.items()}
    out["lines_for_95"] = {k: min(n for n, q in v.items() if q["within"][0] >= 95) for k, v in r.items()}
    pick = {"±2割_7": ("±2割", 7), "±4割_7": ("±4割", 7), "±4割_8": ("±4割", 8), "でたらめ_7": ("でたらめ", 7), "でたらめ_20": ("でたらめ", 20), "でたらめ_21": ("でたらめ", 21)}
    out["remake"] = [{"seed": s, **{k: q[a][n]["within"][0] for k, (a, n) in pick.items()}} for s in (32111, 32112, 32113, 32114, 32115) for q in [count(s)]]
    out["remake_range"] = span(out["remake"], pick)
    out["thinned"] = []
    for name, k in (CASES[0], CASES[1], CASES[4]):
        X = make_lines(**k); T = length(X)
        out["thinned"].append({"case": name, **{f"every{s}": [100 * v for v in ratio_band(length(X[:, ::s]), T)] for s in (2, 4, 8, 16)}})
    out["thinned_half_circle"] = {f"every{s}": 100 * (1 - short(2048 // s)) / (1 - short(2048)) for s in (2, 4, 8, 16)}
    out["one_step_formula"] = {"強さ0.22": 100 / growth_formula(.22, 2, 1)[0], "強さ0.12": 100 / growth_formula(WEAK, 2, 1)[0]}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "uneven.csv", [{"way": k, "lines": n, "points": n + 1, **flat3("within_1pct", q["within"]), **flat3("short_pct", q["short"]), "short_formula_pct": q["short_formula"]} for k, v in r.items() for n, q in v.items()])
    write_csv(RES / "thinned.csv", [{"case": q["case"], **{a: b for s in (2, 4, 8, 16) for a, b in flat3(f"every{s}_pct", q[f"every{s}"]).items()}} for q in out["thinned"]])
    write_csv(DATA / "even_half_circle.csv", [{"lines": n, "points": n + 1, "short_pct": 100 * short(n)} for n in range(2, 25)])

    # 図1：7本で結んだ半円の例
    g = np.random.default_rng(NO); r7 = place(g, 7, None, 1); r2 = place(np.random.default_rng(NO), 7, .4, 1)
    fig, axs = plt.subplots(1, 3, figsize=(11, 2.5)); t = np.linspace(0, np.pi, 400)
    for ax, a, col, nm in zip(axs, (np.pi * np.arange(8) / 7, r2[0], r7[0]), (GRAY, BLUE, BLUE), ("等しく置く", "間隔の±4割までずらす", "でたらめに置く")):
        ax.plot(-np.cos(t), np.sin(t), color=INK, lw=.9, label="半円"); ax.plot(-np.cos(a), np.sin(a), "o-", color=col, lw=1.8, ms=5, label="点を結んだ線")
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(nm, fontsize=11.5); ax.text(0, .12, f"{show(100 * lost(a[None])[0], 2)}%短い", ha="center", fontsize=11)
    h, l = axs[0].get_legend_handles_labels(); h2, _ = axs[1].get_legend_handles_labels()
    fig.legend([h[0], h[1], h2[1]], ["半円", "点を結んだ線（等しく置く）", "点を結んだ線（等しくない）"], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, .0))
    fig.suptitle("同じ線7本・点8個でも、点の置き方で長さの足りない分が違う（1つの例）", fontsize=12.5, y=1.08); save(fig, f"a{NO}_examples.png", SRC, y=-.04)

    # 図2：1%以内に収まる半円の割合
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); e = np.arange(3, 25)
    ax.step(e, [100 * (short(n) <= .01) for n in e], where="mid", color=GRAY, lw=2, label="等しく置く（式どおり）")
    for (name, _), ls, mk in zip((WAYS[1], WAYS[2], WAYS[0]), ("-", "--", ":"), ("o", "s", "^")):
        v = r[name]; x = [6] + list(v); y = [0] + [q["within"][0] for q in v.values()]
        ax.plot(x, y, color=BLUE, ls=ls, marker=mk, ms=6, lw=1.7, label="途中の点を間隔の" + name + "までずらす" if name != "でたらめ" else "途中の点をでたらめに置く")
    ax.axhline(95, color=INK, lw=1, ls=":", label="95%"); ax.set_ylim(0, 112); ax.set_xlim(2.5, 24.5); ax.set_xticks(range(3, 25)); ax.set_xlabel("結ぶ線の数（点の数は、これより1つ多い）")
    ax.set_ylabel("短さが1%以内の半円の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, .42)); ax.set_title("点の置き方が乱れるほど、1%以内に要る点は増える", fontsize=12)
    save(fig, f"a{NO}_within_one_percent.png", SRC + "数えた点は、置き方ごとに半円20,000個。6本は等しく置いても1%を超えるので0%")

    # 図3：等しく置いたときの式
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); e = np.arange(3, 15); ax.bar(e, [100 * short(n) for n in e], color=GRAY, label="等しく置く（式どおり）")
    for n in e: ax.text(n, 100 * short(n) + .06, show(100 * short(n), 2), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axhline(1, color=INK, lw=1.2, ls=":", label="1%"); ax.set_xticks(e); ax.set_xticklabels([f"{n}本\n{n + 1}点" for n in e], fontsize=9); ax.set_ylabel("半円より短い分（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("等しく置くなら、線7本・点8個で1%以内に入る", fontsize=12); save(fig, f"a{NO}_even_formula.png", f"出典：式から出した値（記事{NO}）。")

    # 図4：細かい曲がりを重ねた線の点を減らす
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = np.arange(5); lab = ["全部", "2個に1個", "4個に1個", "8個に1個", "16個に1個"]
    ax.plot(x, [100] + [out["thinned_half_circle"][f"every{s}"] for s in (2, 4, 8, 16)], color=GRAY, marker="D", ms=6, lw=1.8, label="半円（2,049個の点、式どおり）")
    for q, ls, mk in zip(out["thinned"], ("-", "--", ":"), ("o", "s", "^")):
        y = [100] + [q[f"every{s}"][0] for s in (2, 4, 8, 16)]; ax.plot(x, y, color=ORANGE, ls=ls, marker=mk, ms=6, lw=1.8, label=q["case"])
    ax.axhline(99, color=INK, lw=1, ls=":", label="99%（1%短い所）"); ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel("残した点"); ax.set_ylabel("元の長さに対する%"); ax.set_ylim(70, 104)
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("曲がりを重ねた線は、半円と違い、点を減らすと短くなる（縮み方は線による）", fontsize=12)
    save(fig, f"a{NO}_thinned_lines.png", f"出典：作成者が置いた架空の曲がった線（乱数の種 3201。記事{NO}）。2,049個の点から等しい間隔で残す。縦の軸は70から")


if __name__ == "__main__":
    main()
