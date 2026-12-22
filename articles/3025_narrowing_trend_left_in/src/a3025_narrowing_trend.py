"""3025 太るにつれて幅が狭くなる分を除かずに照らすと、正しい位置を選べる割合は何ポイント下がるか（年輪の照合）

共通の場（場の種3021）の50年分の木を mm の幅に直し、狭くなる分を除かない・除くで400年の基準と照らす。
確かめに、始めの幅、除き方、年数、共有の強さを変える。この場面で足す乱数はない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 3025
SRC = "出典：作成者が置いた架空のデータ（記事3025）。"
REMAKE = [302101, 302102, 302103]        # 場を作り直す確かめの種


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100))


def dif(x, y):
    """同じ回の中で引いた差（ポイント）の平均・幅の下・幅の上"""
    return pct(np.asarray(x, float) - np.asarray(y, float))


def avg(x):
    return list(mean_band(x))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def whisker(ax, x, m):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1, zorder=5)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def hits(x, s, ref):
    """いちばん高い位置が本当の位置とちょうど同じか"""
    return corr_all(x, ref).argmax(1) == s


def dump(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


LAST, SCALE, WOB = 0.5, 20.0, 0.25       # 落ち着く幅（mm）、狭くなる速さ（年）、増え減りの効き方
FIRSTS = (0.5, 1.0, 2.0, 3.0)            # 始めの幅（mm）。主な場は1.0
WAYS = ("除かない", "まっすぐな線で除く", "11年の平均で割る", "前の年との比")


def center(n, first):
    """輪の中心の幅（mm）：始めの幅から0.5mmへ近づく"""
    return LAST + (first - LAST) * np.exp(-np.arange(n) / SCALE)


def width(x, first):
    return center(x.shape[1], first) * np.exp(WOB * x)


def line_out(w):
    """幅の対数に、まっすぐな線を1本当てて引く"""
    y = np.log(w); a = np.arange(w.shape[1]) - (w.shape[1] - 1) / 2
    b = (y * a).sum(1) / (a ** 2).sum()
    return y - y.mean(1, keepdims=True) - b[:, None] * a


def mean11(w, h=5):
    """前後5年ずつの11年の平均で割る（端では、ある分だけで平均する）"""
    n = w.shape[1]; c = np.pad(np.cumsum(w, 1), ((0, 0), (1, 0))); i = np.arange(n)
    lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, n)
    return w / ((c[:, hi] - c[:, lo]) / (hi - lo))


def slope(f, pos, n):
    """基準の pos から n 年分に当てた線が、n 年でどれだけ動くか"""
    a = np.arange(n) - (n - 1) / 2
    return (cut_out(f["g"], pos, n) * a).sum(1) / (a ** 2).sum() * n


def one(f, n, share, first, ways=WAYS):
    """1つの置き方で、除き方ごとの当たりと選んだ位置"""
    ref = f["g"][:, :BASE]; x, s = tree(f, n, share); w = width(x, first); pos = {}
    for k in ways:
        if k == "前の年との比":
            pos[k] = corr_all(np.diff(np.log(w), axis=1), np.diff(ref, axis=1)).argmax(1)
        else:
            z = {"除かない": lambda: w, "まっすぐな線で除く": lambda: line_out(w), "11年の平均で割る": lambda: mean11(w)}[k]()
            pos[k] = corr_all(z, ref).argmax(1)
    return {k: p == s for k, p in pos.items()}, pos, s


def main():
    t0 = time.time(); f = make_field(); out = {"field_check": check_field(f)}
    rows, keep = [], {}
    for n, share in ((50, .4), (80, .4), (50, .6)):
        x, s = tree(f, n, share); plain = hits(x, s, f["g"][:, :BASE])
        for first in FIRSTS:
            h, pos, s = one(f, n, share, first); tr = center(n, first)
            r = {"years": n, "share": share, "first_mm": first, "last_center_mm": float(tr[-1]),
                 "trend_sd_over_wobble": float(np.log(tr).std() / WOB), "plain": pct(plain)}
            r.update({k: pct(v) for k, v in h.items()})
            r["drop_line_minus_raw"] = dif(h[WAYS[1]], h[WAYS[0]]); r["line_minus_mean11"] = dif(h[WAYS[1]], h[WAYS[2]])
            rows.append(r)
            if n == 50 and share == .4:
                keep[first] = (h, pos, s)
            print(n, share, first, round(time.time() - t0, 1), flush=True)
    out["settings"] = rows
    out["main"] = next(r for r in rows if (r["years"], r["share"], r["first_mm"]) == (50, .4, 1.0))

    # 外れた回に選んだ所の、基準の傾き
    h, pos, s = keep[1.0]; sl = {}
    for k in WAYS[:2]:
        m = ~h[k]; v = slope(f, pos[k], 50)[m]; d = np.abs(pos[k] - s)[m]
        sl[k] = {"missed": int(m.sum()), "slope": avg(v), "slope_p5_p95": [float(q_inv(v, .05)), float(q_inv(v, .95))],
                 "downhill_pct": pct(v < 0), "distance_median": int(q_inv(d, .5)), "values": v}
    every = slope(f, np.zeros(RUNS, int), 50)
    out["missed_slope"] = {k: {a: b for a, b in v.items() if a != "values"} for k, v in sl.items()}
    out["missed_slope"]["基準の1番目の年からの50年（選ばずに見た所）"] = {"slope": avg(every), "slope_p5_p95": [float(q_inv(every, .05)), float(q_inv(every, .95))]}

    # 場の作り直し
    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd); r = {"seed": sd}
        for first in (1.0, 2.0):
            a = one(g, 50, .4, first, WAYS[:2])[0]; r[f"raw_{first}"] = pct(a[WAYS[0]])[0]; r[f"line_{first}"] = pct(a[WAYS[1]])[0]
            r[f"diff_{first}"] = dif(a[WAYS[1]], a[WAYS[0]])[0]
        a = one(g, 80, .4, 2.0, WAYS[1:3])[0]; r["line_minus_mean11_80_2.0"] = dif(a[WAYS[1]], a[WAYS[2]])[0]
        out["remake"].append(r); print(r, round(time.time() - t0, 1), flush=True)
    dump(out)
    flat = []
    for r in rows:
        q = {k: r[k] for k in ("years", "share", "first_mm", "last_center_mm", "trend_sd_over_wobble")}
        for k, e in (("plain", "plain"), (WAYS[0], "raw"), (WAYS[1], "line"), (WAYS[2], "mean11"), (WAYS[3], "ratio"), ("drop_line_minus_raw", "line_minus_raw"), ("line_minus_mean11", "line_minus_mean11")):
            q.update({e: r[k][0], e + "_lo": r[k][1], e + "_hi": r[k][2]})
        flat.append(q)
    write_csv(RES / "settings.csv", flat)
    bins = np.arange(-3, 3.01, .2)
    cnt = {k: np.histogram(np.clip(sl[k]["values"], -2.999, 2.999), bins)[0] / sl[k]["missed"] * 100 for k in WAYS[:2]}
    write_csv(DATA / "missed_slope_hist.csv", [{"from": float(a), "to": float(b), "raw_pct": float(p), "line_pct": float(q)}
                                               for a, b, p, q in zip(bins, bins[1:], cnt[WAYS[0]], cnt[WAYS[1]])])
    draw(rows, bins, cnt, out)
    print("秒", round(time.time() - t0, 1))


def pick(rows, n, share):
    return [r for r in rows if r["years"] == n and r["share"] == share]


def draw(rows, bins, cnt, out):
    # 図1：始めの幅ごとの、除かない・除く
    rs = pick(rows, 50, .4); p = rs[0]["plain"][0]; fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, r in enumerate(rs):
        for d, k, ha in ((-.2, WAYS[0], None), (.2, WAYS[1], "///")):
            ax.bar(i + d, r[k][0], .38, color=BLUE if ha is None else "white", edgecolor=BLUE, hatch=ha, label=k if i == 0 else None)
            whisker(ax, i + d, r[k]); y = r[k][2] + .8 if r[k][2] < 40 else p + 1.2      # 点線に重ならない高さに数字を置く
            ax.text(i + d, y, num(r[k][0]) + "%", ha="center", fontsize=9)
    ax.axhline(p, color=INK, ls=":", lw=1, label=f"増え減りそのもので照らす（{num(p)}%）")
    ax.set_xticks(range(4)); ax.set_xticklabels(["0.5mm\n（狭くならない）", "1.0mm\n（主な場）", "2.0mm", "3.0mm"])
    ax.set_xlabel("始めの幅（どれも0.5mmへ近づく）"); ax.set_ylabel("正しい位置を選べた割合（%）"); ax.set_ylim(0, 72)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
    ax.set_title("狭くなる分が大きいほど、除かないときの当たりは下がる")
    save(fig, f"a{ART}_by_first_width.png", SRC + "50年分、共有の強さ0.4、10,000回。縦の細い線は平均の幅", y=-.04)
    # 図2：外れて選んだ所の傾き
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.stairs(cnt[WAYS[0]], bins, color=ORANGE, fill=True, alpha=.45, label="除かずに外れた回")
    ax.stairs(cnt[WAYS[1]], bins, color=ORANGE, lw=1.8, ls="--", label="線で除いて外れた回")
    ax.axvline(0, color=INK, ls=":", lw=1)
    ax.set_xlabel("選んだ50年の中で、基準が上がる・下がる分（標準偏差を1とする）"); ax.set_ylabel("外れた回の中の割合（%）")
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9)
    a = out["missed_slope"]
    ax.set_title("除かずに外れると、基準の下り坂を選んでいる\n平均 " + num(a[WAYS[0]]["slope"][0], 4).replace("-", "−") + "（除かない）と " + num(a[WAYS[1]]["slope"][0], 4) + "（線で除く）", fontsize=12)
    save(fig, f"a{ART}_missed_slope.png", SRC + "50年分、始めの幅1.0mm。0より左が下り坂", y=-.04)
    # 図3：除き方の比べ
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    st = {WAYS[1]: ("o", "-"), WAYS[2]: ("s", "--"), WAYS[3]: ("^", ":"), WAYS[0]: ("x", "-.")}
    for ax, n in zip(axes, (50, 80)):
        rs = pick(rows, n, .4)
        for k, (mk, ls) in st.items():
            ax.plot(FIRSTS, [r[k][0] for r in rs], color=BLUE, marker=mk, ls=ls, label=k, ms=6)
        ax.set_xticks(FIRSTS); ax.set_xticklabels(["0.5", "1.0", "2.0", "3.0"]); ax.set_xlabel("始めの幅（mm）"); ax.set_title(f"{n}年分"); ax.set_ylim(0, 100)
    axes[0].set_ylabel("正しい位置を選べた割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("線で除くか11年の平均で割るかの順は、年数と始めの幅で入れかわる", y=1.0)
    save(fig, f"a{ART}_ways.png", SRC + "共有の強さ0.4、10,000回", y=-.03)


if __name__ == "__main__":
    main()
