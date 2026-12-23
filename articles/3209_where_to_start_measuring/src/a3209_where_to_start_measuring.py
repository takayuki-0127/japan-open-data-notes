"""3209 同じ線を長さ100の物差しで測っても、測り始める場所を変えるだけで、長さは何%振れるか（曲がった線の長さ）

線の途中の20か所から測り始め、終わりの向きと始まりの向きへ測って足す。いちばん長い値と短い値の開きを、20か所の平均で割る。
場面の乱数は使わない（共通の場の乱数だけ）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_lines, ruler, ratio_band, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, RULERS, WEAK, FADE, DATA, RES, BLUE, INK)

NO = 3209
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


def starts(X, r, k=20):
    """k か所から測り始めた長さ［k×線］。始めた所から終わりまでと、始めた所から始まりまでを足す（余りはどちらも足す）"""
    n = X.shape[1]; at = np.floor((n - 1) * np.arange(1, k + 1) / (k + 1) + .5).astype(int)
    return np.array([ruler(X[:, a:], r) + ruler(X[:, a::-1], r) for a in at])


def look(S, end=None):
    """始める場所による振れ。S は［場所×線］、end は線の端から測った長さ"""
    m = S.mean(0); w = 100 * (S.max(0) - S.min(0)) / m; sd = 100 * S.std(0, ddof=1) / m
    r = {"swing": list(mean_band(w)), "swing_points": points3(w), "swing_min": float(w.min()), "swing_max": float(w.max()), "sd": list(mean_band(sd))}
    if end is not None:
        off = 100 * np.abs(S / m - 1)
        r |= {"start_mean_over_end": more(m, end), "end_inside_pct": [100 * v for v in mean_band((end >= S.min(0)) & (end <= S.max(0)))],
              "off_over_pct": {str(t): [100 * v for v in mean_band((off > t).mean(0))] for t in (1, 2, 5)}}
    return r


def main():
    out = {"field_check": check_field(), "self_cross": self_cross()}; X = make_lines(); S = starts(X, 100); end = ruler(X, 100)
    out["main"] = look(S, end)
    out["line1"] = {"values": S[:, 0].tolist(), "mean": float(S[:, 0].mean()), "end": float(end[0]), "swing": float(100 * np.ptp(S[:, 0]) / S[:, 0].mean())}
    out["by_ruler"] = [{"ruler": r, **{k: v for k, v in (out["main"] if r == 100 else look(starts(X, r), ruler(X, r))).items() if k != "off_over_pct"}} for r in RULERS]
    out["by_starts"] = [{"starts": k, **(out["main"] if k == 20 else look(starts(X, 100, k)))} for k in (5, 20, 50)]
    out["cases"] = [{"case": n, "swing": q["swing"], "sd": q["sd"]} for n, k in CASES for q in [out["main"] if not k else look(starts(make_lines(**k), 100))]]
    out["remake"] = [{"seed": s, "swing": q["swing"][0], "sd": q["sd"][0]} for s in REMAKE for q in [look(starts(make_lines(s), 100))]]
    out["remake_range"] = span(out["remake"], ("swing", "sd"))
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "cases.csv", [{"case": r["case"], **flat3("swing_pct", r["swing"]), **flat3("sd_pct", r["sd"])} for r in out["cases"]])
    write_csv(RES / "by_ruler.csv", [{"ruler": r["ruler"], **flat3("swing_pct", r["swing"]), **flat3("sd_pct", r["sd"]), **flat3("start_mean_over_end_pct", r["start_mean_over_end"])} for r in out["by_ruler"]])
    w = 100 * (S.max(0) - S.min(0)) / S.mean(0)
    write_csv(DATA / "swing_by_line.csv", [{"line": i + 1, "longest": float(S[:, i].max()), "shortest": float(S[:, i].min()), "mean": float(S[:, i].mean()), "swing_pct": float(w[i])} for i in range(len(w))])
    write_csv(DATA / "line1_by_start.csv", [{"start": i + 1, "length": float(v)} for i, v in enumerate(S[:, 0])])

    # 図1：1本目の線の、始める場所ごとの長さ
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); y = S[:, 0]; x = np.arange(1, 21); hi, lo = y.argmax(), y.argmin(); o = np.ones(20, bool); o[[hi, lo]] = False
    ax.plot(x[o], y[o], "o", color=BLUE, ms=7, label="始めた場所ごとの長さ"); ax.plot(x[hi], y[hi], "^", color=BLUE, ms=11, label="いちばん長い所"); ax.plot(x[lo], y[lo], "v", color=BLUE, ms=11, label="いちばん短い所")
    ax.axhline(y.mean(), color=INK, lw=1, ls=":", label="20か所の平均")
    for k, d, va in ((hi, 6, "bottom"), (lo, -6, "top")):
        ax.text(x[k], y[k] + d, show(y[k], 1), ha="center", va=va, fontsize=9)
    g = np.ptp(y); ax.set_ylim(y.min() - .3 * g, y.max() + .5 * g); ax.set_xticks(x); ax.set_xlabel("測り始めた場所（線の始まりから順に1〜20）"); ax.set_ylabel("物差し100で測った長さ")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center"); ax.set_title(f"同じ1本の線でも、始める場所で長さが動く（1本目の線、開きは平均の{show(out['line1']['swing'], 2)}%）", fontsize=12)
    save(fig, f"a{NO}_one_line.png", SRC + "縦の軸は0からではない")

    # 図2：線ごとの振れの分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); ax.hist(w, bins=np.arange(0, 24, 1), color=BLUE, edgecolor="white", label="線の本数（全部で2,000本）")
    a, b, c = out["main"]["swing_points"]
    for v, ls in ((a, ":"), (out["main"]["swing"][0], "-"), (c, "--")):
        ax.axvline(v, color=INK, lw=1.3, ls=ls, label={":": f"10%点 {show(a)}%", "-": f"平均 {show(out['main']['swing'][0])}%", "--": f"90%点 {show(c)}%"}[ls])
    ax.set_xlabel("20か所の、いちばん長い値と短い値の開き（平均に対する%）"); ax.set_ylabel("線の本数"); ax.set_xlim(0, 23.5); ax.legend(frameon=False, fontsize=9)
    ax.set_title("開きは線によって大きく違う（物差し100）", fontsize=12); save(fig, f"a{NO}_by_line.png", SRC + "1%刻み")

    # 図3：物差しの長さと、場所の数
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.6), gridspec_kw={"width_ratios": [5, 3.4]}, sharey=True)
    for ax, rows, lab in ((axs[0], [(str(r["ruler"]), r) for r in out["by_ruler"]], "物差しの長さ（20か所から）"), (axs[1], [(f"{r['starts']}か所", r) for r in out["by_starts"]], "測り始める場所の数（物差し100）")):
        for i, (n, r) in enumerate(rows):
            ax.bar(i - .2, r["swing"][0], .38, color=BLUE, label="長い値と短い値の開き" if i == 0 else None); ax.bar(i + .2, r["sd"][0], .38, color="white", edgecolor=BLUE, hatch="//", label="標準偏差" if i == 0 else None)
            for dx, v in ((-.2, r["swing"]), (.2, r["sd"])):
                ax.plot([i + dx] * 2, v[1:], color=INK, lw=1.2); ax.text(i + dx, v[2] + .12, show(v[0]), ha="center", fontsize=8.5)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([n for n, _ in rows]); ax.set_xlabel(lab)
    axs[0].set_ylabel("20か所などの平均に対する%"); axs[0].set_ylim(0, 9.6); axs[0].legend(frameon=False, fontsize=9)
    fig.suptitle("物差しが短いほど振れは小さく、場所を増やすと開きだけが広がる", fontsize=12.5); fig.tight_layout(); save(fig, f"a{NO}_ruler_and_starts.png", SRC + "細い線は平均の確かさの幅")

    # 図4：線の置き方
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); bars_h(ax, [r["case"] for r in out["cases"]], [r["swing"] for r in out["cases"]], unit="%", color=BLUE, label="20か所の開き（物差し100）")
    ax.set_xlim(0, 13.5); ax.set_xlabel("いちばん長い値と短い値の開き（平均に対する%）"); ax.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1, .36)); ax.set_title("開きの大きさは、線の曲がりの置き方で変わる", fontsize=12)
    save(fig, f"a{NO}_settings.png", SRC + "棒の先の細い線は平均の確かさの幅")


if __name__ == "__main__":
    main()
