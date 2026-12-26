"""3756 雲の厚みを0.3km・1km・2kmと変えると、真上から見て3割の雲は見上げて何%に見え、重ならない雲では何ポイント変わるか

37km四方に、重なってよい置き方と重ならない置き方で、2,000ずつの空を作る（場面の種3756）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

G = np.random.default_rng
WHITE = "#ffffff"


def r4(v):
    return round_half_up(v, 4)


def b4(v):
    """値と、散らばりの幅（下・上）。小数4桁に四捨五入"""
    return [r4(x) for x in v]


def pct(v):
    """あてはまる空の割合（%）と幅"""
    return mean_band(np.asarray(v, float) * 100)


def d1(v, nd=1):
    """図の数字：四捨五入して書く"""
    return f"{round_half_up(v, nd):.{nd}f}"


def seed(article, q):
    """場面の種。q＝0 が主、1〜5 が作り直し"""
    return article if q == 0 else article * 100 + q


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as fh:
        assert {len(r) for r in csv.reader(fh)} == {len(head)}, path


def check():
    g = rounded(field_check())
    out = {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}
    assert out["all_equal"]
    return out


def err(ax, x, v):
    """幅の細い線（INK）"""
    ax.errorbar(x, v[0], yerr=[[max(v[0] - v[1], 0)], [max(v[2] - v[0], 0)]], color=INK, lw=0.9, capsize=2.5, fmt="none", zorder=5)


def pick(c, k):
    """k 番目の空の雲だけを取り出す"""
    m = c["day"] == k
    return {"x": c["x"][m], "y": c["y"][m], "r": c["r"][m]}


def section(ax, one, base, thick, half, top, color=LIGHT, edge=BLUE):
    """見る人を通る縦の切り口に、雲の切り口を描く"""
    for x, y, r in zip(one["x"], one["y"], one["r"]):
        if abs(y) < r:
            w = np.sqrt(r * r - y * y)
            ax.add_patch(plt.Rectangle((x - w, base), 2 * w, thick, fc=color, ec=edge, lw=0.6))
    ax.plot([-half, half], [0, 0], color=INK, lw=1); ax.plot(0, 0, "o", color=BROWN, ms=6, zorder=6, clip_on=False)
    ax.set_xlim(-half, half); ax.set_ylim(0, top); ax.set_aspect("equal")


def dome(ax, hit, tan, turn, color=BLUE):
    """見上げた空を円に描く（真ん中が真上、ふちが地平線から10度。同じ広さの空は同じ広さに描く）"""
    s = tan / np.sqrt(1 + tan ** 2); rad = np.sqrt((1 - s) / (1 - np.sin(np.radians(LOW))))
    R, T = np.meshgrid(rad, turn, indexing="ij")
    for m, col, z in ((hit, color, 3), (~hit, "#e4e3dd", 2)):
        ax.scatter((R * np.cos(T))[m], (R * np.sin(T))[m], s=7, color=col, lw=0, zorder=z)
    ax.add_patch(plt.Circle((0, 0), 1.02, fill=False, ec=GRAY, lw=0.8))
    ax.set_xlim(-1.06, 1.06); ax.set_ylim(-1.06, 1.06); ax.set_aspect("equal"); ax.axis("off")


def separate(rng, runs, cover, half, rmin=RMIN, rmax=RMAX):
    """雲どうしが重ならない置き方。順に置き、重なれば置き直す。端は反対の端とつなぐ"""
    n = rng.poisson(cover * (2 * half) ** 2 / (np.pi * mean_r(rmin, rmax)[1]), runs); top = n.max()
    X = np.zeros((runs, top)); Y = np.zeros((runs, top)); R = rng.uniform(rmin, rmax, (runs, top))
    for k in range(top):
        todo = np.nonzero(n > k)[0]; tries = 0
        while len(todo):
            tries += 1
            assert tries <= 3000, "雲が多すぎて、重ならずには置けない"
            x, y = rng.uniform(-half, half, (2, len(todo)))
            dx, dy = np.abs(X[todo, :k] - x[:, None]), np.abs(Y[todo, :k] - y[:, None])
            bad = (np.minimum(dx, 2 * half - dx) ** 2 + np.minimum(dy, 2 * half - dy) ** 2 < (R[todo, :k] + R[todo, k][:, None]) ** 2).any(1)
            X[todo[~bad], k], Y[todo[~bad], k] = x[~bad], y[~bad]; todo = todo[bad]
    ok = np.arange(top) < n[:, None]
    return {"day": np.nonzero(ok)[0], "x": X[ok], "y": Y[ok], "r": R[ok]}


SRC = "出典：作成者が置いた架空の空と円柱の雲（記事3756、乱数の種 3756）"
THICKS = (0.05, 0.3, 1, 2)
KM = {0.05: "0.05km", 0.3: "0.3km", 1: "1km", 2: "2km"}
N, HALF = 2000, 18.5                            # 空の数、雲を置く広さの半分（37km四方）


def two_ways(q=0):
    return draw_clouds(G([seed(3756, q), 1]), N, half_x=HALF), separate(G([seed(3756, q), 2]), N, COVER, HALF)


def gap(a, b):
    """別々に引いた2つの空の組の、平均の差（b−a）と幅"""
    d = b.mean() - a.mean(); h = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return b4((d, d - h, d + h))


def map_parts(c, runs, part=25):
    """真上から見た割合。メモリを抑えるため、25の空ずつ数える"""
    v = []; edge = np.searchsorted(c["day"], np.arange(0, runs + part, part))
    for i in range(runs // part):
        e = slice(edge[i], edge[i + 1]); one = {k: x[e] for k, x in c.items()}; one["day"] = one["day"] - i * part
        v.append(map_pct(one, part))
    return np.concatenate(v)


def main():
    out = {"field_check": check()}; c, d = two_ways(); rows = []; other = []; keep = {}
    out["map_pct"] = {"重なってよい": r4(map_parts(c, N).mean()), "重ならない": r4(map_parts(d, N).mean())}
    for t in THICKS:
        a, b = seen_pct(look_up(c, N, thick=t)), seen_pct(look_up(d, N, thick=t)); keep[t] = a
        rows.append([KM[t], *b4(mean_band(a)), r4(formula_sky(thick=t)), *b4(mean_band(b)), *gap(a, b), *b4(sd_band(a)), *b4(sd_band(b))])
        e, f = seen_pct(look_up(c, N, thick=t, shape="egg")), seen_pct(look_up(d, N, thick=t, shape="egg"))
        g = seen_pct(look_up(c, N, thick=c["r"] / 0.75 * t)); h = seen_pct(look_up(d, N, thick=d["r"] / 0.75 * t))
        other += [["上下左右のまるい雲", KM[t], r4(e.mean()), r4(f.mean()), *gap(e, f)], ["厚みを雲の大きさに合わせる", KM[t], r4(g.mean()), r4(h.mean()), *gap(g, h)]]
    out["by_thickness"] = {r[0]: {"overlap_pct": r[1:4], "formula_pct": r[4], "apart_pct": r[5:8], "difference": r[8:11], "sd_overlap": r[11:14], "sd_apart": r[14:17]} for r in rows}

    c1, d1_ = draw_clouds(G([3756, 3]), N, 0.1, half_x=HALF), separate(G([3756, 4]), N, 0.1, HALF)
    for t in THICKS:
        a, b = seen_pct(look_up(c1, N, thick=t)), seen_pct(look_up(d1_, N, thick=t)); other.append(["雲の割合を1割に", KM[t], r4(a.mean()), r4(b.mean()), *gap(a, b)])
    out["map_pct_10"] = {"重なってよい": r4(map_parts(c1, N).mean()), "重ならない": r4(map_parts(d1_, N).mean())}
    # 重なってよい雲の平均は、厚み÷大きさの比だけで決まる（式）。大きさ半分・厚み1km と、もとの大きさ・厚み2km は同じ値になる
    out["formula_same_ratio"] = {"大きさ半分・厚み1km": r4(formula_sky(thick=1, rmin=0.15, rmax=0.6)), "もとの大きさ・厚み2km": r4(formula_sky(thick=2)),
                                 "大きさ2倍・厚み1km": r4(formula_sky(thick=1, rmin=0.6, rmax=2.4)), "もとの大きさ・厚み0.5km": r4(formula_sky(thick=0.5))}
    out["other_rules"] = [dict(zip(("rule", "thickness", "overlap_pct", "apart_pct", "difference"), r[:4] + [r[4:7]])) for r in other]

    again = []
    for q in range(1, 6):
        x, z = two_ways(q)
        for t in THICKS:
            a, b = seen_pct(look_up(x, N, thick=t)), seen_pct(look_up(z, N, thick=t)); again.append([375600 + q, KM[t], r4(a.mean()), r4(b.mean()), r4(b.mean() - a.mean())])
    span = lambda t, i: [min(r[i] for r in again if r[1] == KM[t]), max(r[i] for r in again if r[1] == KM[t])]
    out["remake_low_high"] = {KM[t]: {"overlap_pct": span(t, 2), "apart_pct": span(t, 3), "difference": span(t, 4)} for t in THICKS}

    steps = []
    for n, m in ((10, 30), (20, 60), (40, 120), (80, 240)):
        for t in THICKS:
            p = sky_points(bands=n, turns=m); a, b = seen_pct(look_up(c, N, p, thick=t)).mean(), seen_pct(look_up(d, N, p, thick=t)).mean(); steps.append([n * m, KM[t], r4(a), r4(b), r4(b - a)])
    out["steps"] = steps
    k = int(np.nonzero(np.abs(keep[1] - keep[1].mean()) <= 3)[0][0]); out["shown_sky"] = {"number": k + 1, "seen_pct": {KM[t]: r4(keep[t][k]) for t in THICKS}}
    (RES / "a3756_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    band = lambda s: [s, s + "_band_low", s + "_band_high"]
    write_csv(RES / "by_thickness.csv", ["thickness", *band("overlap_pct"), "formula_pct", *band("apart_pct"), *band("difference"), *band("sd_overlap"), *band("sd_apart")], rows)
    write_csv(RES / "other_rules.csv", ["rule", "thickness", "overlap_pct", "apart_pct", *band("difference")], other)
    write_csv(RES / "remake.csv", ["seed", "thickness", "overlap_pct", "apart_pct", "difference"], again)
    write_csv(RES / "steps.csv", ["points", "thickness", "overlap_pct", "apart_pct", "difference"], steps)
    fine = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2]
    line = [[t, r4(formula_sky(thick=t))] for t in fine]; write_csv(DATA / "formula_by_thickness.csv", ["thickness_km", "formula_pct"], line)

    # ---- 図1：同じ雲を、厚みだけ変えて ----
    one = pick(c, k); fig = plt.figure(figsize=(10.5, 6.6)); g = fig.add_gridspec(3, 2, width_ratios=[3.6, 1], hspace=0.42, wspace=0.04); three = (0.3, 1, 2)
    for i, t in enumerate(three):
        ax = fig.add_subplot(g[i, 0]); section(ax, one, BASE, t, 9, 3.3)
        for h in (15, 30, 60, 90, 120, 150, 165):
            w = np.radians(h); L = min((BASE + t) / np.sin(w), 8.8 / max(abs(np.cos(w)), 1e-9)); ax.plot([0, L * np.cos(w)], [0, L * np.sin(w)], color=BROWN, lw=0.9, ls="--")
        ax.set_ylabel("高さ（km）", fontsize=9); ax.set_title(f"厚み {KM[t]}（点線は人の視線）", fontsize=11, loc="left")
        if i == 2: ax.set_xlabel("真ん中の人からの距離（km）", fontsize=10)
        ax = fig.add_subplot(g[i, 1]); dome(ax, look_up(c, N, thick=t)[k], *sky_points()); ax.set_title(f"見上げると {d1(keep[t][k])}%", fontsize=11)
        for col in ax.collections: col.set_sizes([2.4])
    save(fig, "a3756_section.png", SRC + f"。厚み1kmの値が平均から3ポイント以内にある、いちばん若い番号の空（{k + 1}番）。右の円は真ん中が真上、ふちが高さ10度、青は雲に当たる点", y=0.03)

    # ---- 図2：厚みごとの値 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1]}); x = np.arange(4); ax = axes[0]
    ax.bar(x - 0.2, [r[1] for r in rows], 0.38, color=BLUE, label="重なってよい雲"); ax.bar(x + 0.2, [r[5] for r in rows], 0.38, color=ORANGE, label="重ならない雲")
    for i, r in enumerate(rows):
        ax.plot([i - 0.4, i], [r[4]] * 2, color=INK, ls=":", lw=1.6, label="式の値（重なってよい雲）" if i == 0 else None)
        for w, j in ((-0.2, 1), (0.2, 5)): err(ax, i + w, r[j:j + 3]); ax.text(i + w, r[j + 2] + 1.2, d1(r[j]), ha="center", fontsize=9.5)
    ax.axhline(30, color=GREEN, lw=1.3, ls="--", label="真上から見た割合の見込み（3割）", zorder=0); ax.set_ylim(0, 100); ax.set_ylabel("見上げた割合の平均（%）"); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax = axes[1]; ax.bar(x, [r[8] for r in rows], 0.5, color=ORANGE, label="差の平均"); ax.axhline(0, color=INK, lw=0.8)
    for i, r in enumerate(rows): err(ax, i, r[8:11]); ax.text(i, r[10] + 0.15, ("+" if r[8] > 0 else "−") + d1(abs(r[8])), ha="center", fontsize=9.5)
    for t, z in zip(x, THICKS): ax.plot([t + 0.33] * 5, [r[4] for r in again if r[1] == KM[z]], "o", color=GRAY, ms=3.5, label="作り直し5通り" if t == 0 else None)
    ax.set_ylabel("重ならない−重なってよい（ポイント）"); ax.set_ylim(-1.4, 6.6); ax.legend(fontsize=9, frameon=False, loc="upper left")
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows]); ax.set_xlabel("雲の厚み")
    fig.tight_layout(); save(fig, "a3756_by_thickness.png", SRC + "。どちらの置き方も2,000の空。細い線は95%の幅")

    # ---- 図3：決まりを変える ----
    names = ["主な場", "上下左右のまるい雲", "厚みを雲の大きさに合わせる", "雲の割合を1割に"]
    allr = [["主な場", r[0], r[1], r[5]] for r in rows] + other
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.4), sharex=True, sharey=True)
    for ax, nm in zip(axes.flat, names):
        z = [r for r in allr if r[0] == nm]
        for i, r in enumerate(z):
            for w, j, col, lb in ((-0.2, 2, BLUE, "重なってよい雲"), (0.2, 3, ORANGE, "重ならない雲")):
                ax.bar(i + w, r[j], 0.38, color=col, label=lb if i == 0 else None); ax.text(i + w, r[j] + 1.5, d1(r[j], 0), ha="center", fontsize=8.5)
        ax.set_title(nm, fontsize=11.5); ax.set_xticks(x); ax.set_xticklabels([KM[t] for t in THICKS], fontsize=9.5); ax.axhline(10 if "1割" in nm else 30, color=GREEN, lw=1.2, ls="--", zorder=0)
    axes[0, 0].set_ylim(0, 100); axes[0, 0].legend(fontsize=9, frameon=False, loc="upper left")
    for ax in axes[:, 0]: ax.set_ylabel("見上げた割合（%）")
    for ax in axes[1]: ax.set_xlabel("雲の厚み")
    fig.tight_layout(); save(fig, "a3756_rules.png", SRC + "。どれも2,000の空。緑の線は真上から見た割合の見込み")


if __name__ == "__main__":
    main()
