"""3210 線を10の区間に分けて長さ50の物差しで測って足すと、通しで測るより長く出るのか短く出るのか、余りを捨てると何%短くなるか（曲がった線の長さ）

点の番号で10等分し、区間ごとに測る。区間の終わりの余りを足した合計と、捨てた合計を、通しで測った長さ（余りは足す）と比べる。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, walk, ratio_band, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, RULERS, WEAK, FADE, DATA, RES, BLUE, INK)

NO = 3210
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


def edges(n, k):
    """n 個の点を k 区間に等しく分ける境の点の番号"""
    return np.floor((n - 1) * np.arange(k + 1) / k + .5).astype(int)


def parts(X, r, k=10):
    """k 区間に分けて測った長さの合計（余りを足す、捨てる）と、物差しが1回も当たらなかった区間の割合"""
    s = np.zeros(len(X)); d = s.copy(); z = s.copy(); e = edges(X.shape[1], k)
    for a, b in zip(e[:-1], e[1:]):
        c, q = walk(X[:, a:b + 1], r); s += c * float(r) + q; d += c * float(r); z += c == 0
    return s, d, z / k


def look(X, r=50, k=10):
    """通しで測った長さとの比べ"""
    c, q = walk(X, r); w = c * float(r) + q; s, d, z = parts(X, r, k); g = 100 * (s / w - 1)
    return {"added": more(s, w), "dropped": more(d, w), "longer_lines_pct": [100 * v for v in mean_band(s > w)], "added_points": points3(g), "dropped_points": points3(100 * (d / w - 1)),
            "rest_over_ruler_pct": [100 * v for v in ratio_band((s - d) / k, np.full(len(w), float(r)))], "no_hit_sections_pct": [100 * v for v in mean_band(z)], "whole_dropped": more(c * float(r), w), "both_dropped": more(d, c * float(r)),
            "mean_length": {"whole": float(w.mean()), "added": float(s.mean()), "dropped": float(d.mean())}}, w, s, d


def main():
    out = {"field_check": check_field(), "self_cross": self_cross()}; X = make_lines(); out["edges"] = edges(X.shape[1], 10).tolist()
    out["main"], w, s, d = look(X)
    out["by_ruler"] = [{"ruler": r, **(out["main"] if r == 50 else look(X, r)[0])} for r in RULERS]
    out["by_sections"] = [{"sections": k, **(out["main"] if k == 10 else look(X, 50, k)[0])} for k in (2, 5, 10, 20, 40)]
    out["cases"] = [{"case": n, **(out["main"] if not k else look(make_lines(**k))[0])} for n, k in CASES]
    out["remake"] = [{"seed": z, "added": q["added"][0], "dropped": q["dropped"][0], "longer_lines_pct": q["longer_lines_pct"][0]} for z in REMAKE for q in [look(make_lines(z))[0]]]
    out["remake_range"] = span(out["remake"], ("added", "dropped", "longer_lines_pct"))
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, key in (("cases", "case"), ("by_ruler", "ruler"), ("by_sections", "sections")):
        write_csv(RES / f"{f}.csv", [{key: r[key], **flat3("added_pct", r["added"]), **flat3("dropped_pct", r["dropped"]), **flat3("longer_lines_pct", r["longer_lines_pct"])} for r in out[f]])
    write_csv(DATA / "by_line.csv", [{"line": i + 1, "whole": float(w[i]), "added": float(s[i]), "dropped": float(d[i])} for i in range(len(w))])

    full = dict(color=BLUE); empty = dict(color="white", edgecolor=BLUE, lw=1.4)
    # 図1：線ごとの差の分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); b = np.arange(-30, 14, 1)
    ax.hist(100 * (s / w - 1), bins=b, color=BLUE, edgecolor="white", label="余りを足す"); ax.hist(100 * (d / w - 1), bins=b, histtype="step", color=BLUE, lw=1.6, label="余りを捨てる")
    ax.axvline(0, color=INK, lw=1.2, ls=":", label="通しで測った長さ"); ax.set_xlabel("通しで測った長さとの差（%）"); ax.set_ylabel("線の本数（全部で2,000本）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("余りを足すと少し長い線が多く、捨てるとどの線も短い" if (d < w).all() else "余りを足すと少し長い線が多く、捨てると短い", fontsize=12)
    save(fig, f"a{NO}_by_line.png", SRC + "物差し50、10区間。1%刻み")

    # 図2：物差しの長さと区間の数
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.8))
    for ax, rows, lab in ((axs[0], [(str(r["ruler"]), r) for r in out["by_ruler"]], "物差しの長さ（10区間）"), (axs[1], [(str(r["sections"]), r) for r in out["by_sections"]], "区間の数（物差し50）")):
        low = min(r["dropped"][0] for _, r in rows)
        for i, (n, r) in enumerate(rows):
            for dx, v, st in ((-.2, r["added"], full), (.2, r["dropped"], empty)):
                ax.bar(i + dx, v[0], .38, label=("余りを足す" if dx < 0 else "余りを捨てる") if i == 0 else None, **st); ax.plot([i + dx] * 2, v[1:], color=INK, lw=1.2)
                ax.text(i + dx, v[2] - low * .015 if v[0] > 0 else v[1] + low * .015, show(v[0], 2, True), ha="center", va="bottom" if v[0] > 0 else "top", fontsize=8)
        ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, _ in rows]); ax.set_xlabel(lab); ax.set_ylim(low * 1.12, -low * .17)
    axs[0].set_ylabel("通しで測った長さとの差（%）"); axs[0].legend(frameon=False, fontsize=9, loc="lower right"); fig.suptitle("余りを足すか捨てるかで、差の向きが逆になる（左右で縦の目盛りが違う）", fontsize=12.5); fig.tight_layout()
    save(fig, f"a{NO}_ruler_and_sections.png", SRC + "細い線は幅")

    # 図3：線の置き方
    fig, ax = plt.subplots(figsize=(8.8, 5)); n = [r["case"] for r in out["cases"]]
    bars_h(ax, n, [r["added"] for r in out["cases"]], unit="%", dy=.2, height=.38, sign=True, label="余りを足す", **full)
    bars_h(ax, n, [r["dropped"] for r in out["cases"]], unit="%", dy=-.2, height=.38, sign=True, label="余りを捨てる", **empty)
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_xlim(-21, 7); ax.set_ylim(-.7, 7.1); ax.set_xlabel("通しで測った長さとの差（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("線の置き方を変えても、2つの向きは同じ", fontsize=12); save(fig, f"a{NO}_settings.png", SRC + "物差し50、10区間。細い線は幅")


if __name__ == "__main__":
    main()
