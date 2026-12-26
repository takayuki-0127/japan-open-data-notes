"""3754 3割の雲の日に、10〜30度の空と60度より上の空で、雲に見える割合は何ポイント違い、低い空のほうが少ない日は何%か

共通の場（場の種3753）の雲をそのまま使い、2つの空をそれぞれ1,200点で見る。場面だけの乱数は、主な値では引かない。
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


def rule_clouds(n=2000, half=MAP_HALF + RMAX):
    """決まりを1つずつ変えた雲。（名前、雲、見上げ方の決まり）を1つずつ返す"""
    rng = lambda k: G([3753, 90 + k])

    def clump(g, factor):
        """平均5個ずつ、半径2kmの中に集まる雲"""
        m = g.poisson(density() * factor / 5 * (2 * half + 4) ** 2, n); d = np.repeat(np.arange(n), m)
        px, py = g.uniform(-half - 2, half + 2, (2, len(d))); k = g.poisson(5, len(d)); i = np.repeat(np.arange(len(d)), k)
        a, r = g.uniform(0, 2 * np.pi, len(i)), 2 * np.sqrt(g.random(len(i)))
        return {"day": d[i], "x": px[i] + r * np.cos(a), "y": py[i] + r * np.sin(a), "r": g.uniform(RMIN, RMAX, len(i))}

    base = draw_clouds(rng(0), n)
    yield "共通の場（別の種）", base, {}
    yield "上下左右のまるい雲", base, dict(shape="egg")
    yield "雲どうしが重ならない", separate(rng(1), n, COVER, half), {}
    yield "厚みを雲の大きさに合わせる", base, dict(thick=base["r"] / 0.75)
    same = np.sqrt(0.63)
    yield "雲の大きさを全部同じに", draw_clouds(rng(2), n, rmin=same, rmax=same), {}
    k = int(round(density() * (2 * half) ** 2)); g = rng(4)
    yield "雲の数をどの空でも同じに", {"day": np.repeat(np.arange(n), k), "x": g.uniform(-half, half, n * k), "y": g.uniform(-half, half, n * k),
                              "r": g.uniform(RMIN, RMAX, n * k)}, {}
    a, b = 1.0, 4.0
    for _ in range(9):                              # 真上から見た割合が3割になる数を探す
        f = (a + b) / 2; a, b = (f, b) if map_pct(clump(rng(9), f), n, step=0.5).mean() < 30 else (a, f)
    yield "雲が5個ほどずつ集まる", clump(rng(10), f), {}
    yield "雲の大きさ半分（厚みは1km）", draw_clouds(rng(5), n, rmin=0.15, rmax=0.6), {}
    yield "雲の大きさ2倍（厚みは1km）", draw_clouds(rng(6), n, half_x=17.4, rmin=0.6, rmax=2.4), {}


SRC = "出典：作成者が置いた架空の空と円柱の雲（記事3754、乱数の種 3753）"
PARTS = {"10〜30度": (10, 30), "30〜60度": (30, 60), "60度より上": (60, 90)}


def low_high(c, runs=RUNS, bands=BANDS, turns=TURNS, **kw):
    return tuple(seen_pct(look_up(c, runs, sky_points(*b, bands, turns), **kw)) for b in ((10, 30), (60, 90)))


def summary(a, b):
    return {"low_sky_pct": b4(mean_band(a)), "overhead_pct": b4(mean_band(b)), "difference": b4(mean_band(a - b)), "low_less_day_pct": b4(pct(a < b))}


def main():
    out = {"field_check": check()}; c = field_clouds()
    a, b = low_high(c); m = seen_pct(look_up(c, points=sky_points(30, 60))); out["main"] = summary(a, b)
    out["main"].update({"same_day_pct": r4((a == b).mean() * 100), "overhead_all_clear_day_pct": b4(pct(b == 0)), "overhead_all_cloud_day_pct": b4(pct(b == 100)),
                        "low_all_clear_days": int((a == 0).sum()), "low_all_cloud_days": int((a == 100).sum()), "low_min_max": [r4(a.min()), r4(a.max())],
                        "sd_ratio_overhead_to_low": b4(sd_ratio_band(b, a)), "difference_10_50_90": [r4(q_inv(a - b, q)) for q in (0.1, 0.5, 0.9)]})
    parts = [[k, *b4(mean_band(v)), r4(formula_sky(*PARTS[k])), *b4(sd_band(v)), r4(q_inv(v, 0.1)), r4(q_inv(v, 0.9))] for k, v in zip(PARTS, (a, m, b))]
    out["parts"] = {r[0]: {"seen_pct": r[1:4], "formula_pct": r[4], "sd": r[5:8], "q10": r[8], "q90": r[9]} for r in parts}
    out["formula_difference"] = r4(formula_sky(10, 30) - formula_sky(60, 90))
    # 低い空のほうが少ない日は、真上に近い空が何%の日か
    less = a < b; out["overhead_on_low_less_days_pct"] = r4(b[less].mean()); out["low_on_low_less_days_pct"] = r4(a[less].mean())
    group = []
    for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 80), (80, 100.0001)):
        g = (b >= lo) & (b < hi); group.append([f"{lo}〜{int(hi)}%", int(g.sum()), r4(a[g].mean()), r4(less[g].mean() * 100)])
    out["by_overhead"] = {r[0]: {"days": r[1], "low_sky_pct": r[2], "low_less_day_pct": r[3]} for r in group}

    again = []
    for q in range(1, 6):
        u = summary(*low_high(field_clouds(375300 + q))); again.append([375300 + q] + [u[k][0] for k in ("low_sky_pct", "overhead_pct", "difference", "low_less_day_pct")])
    out["remake_low_high"] = {k: [min(r[i] for r in again), max(r[i] for r in again)] for i, k in enumerate(("low_sky_pct", "overhead_pct", "difference", "low_less_day_pct"), 1)}

    steps = []
    for n, t in ((10, 30), (20, 60), (40, 120), (80, 240)):
        u, v = low_high(c, RUNS, n, t); steps.append([n * t, r4(u.mean()), r4(v.mean()), r4((u - v).mean()), r4((u < v).mean() * 100), r4((v == 0).mean() * 100), r4((v == 100).mean() * 100)])
    out["steps"] = steps
    rules = []
    for name, z, kw in rule_clouds():
        u = summary(*low_high(z, 2000, **kw)); rules.append([name] + u["low_sky_pct"][:1] + u["overhead_pct"][:1] + u["difference"] + u["low_less_day_pct"])
    out["rules"] = {r[0]: {"low_sky_pct": r[1], "overhead_pct": r[2], "difference": r[3:6], "low_less_day_pct": r[6:9]} for r in rules}
    k = int(np.nonzero(np.abs((a - b) - (a - b).mean()) <= 3)[0][0]); out["shown_sky"] = {"number": k + 1, "low_sky_pct": r4(a[k]), "overhead_pct": r4(b[k])}
    (RES / "a3754_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_part.csv", ["part", "seen_pct", "seen_band_low", "seen_band_high", "formula_pct", "sd", "sd_band_low", "sd_band_high", "q10", "q90"], parts)
    write_csv(RES / "by_overhead.csv", ["overhead_pct", "days", "low_sky_pct", "low_less_day_pct"], group)
    write_csv(RES / "remake.csv", ["seed", "low_sky_pct", "overhead_pct", "difference", "low_less_day_pct"], again)
    write_csv(RES / "steps.csv", ["points", "low_sky_pct", "overhead_pct", "difference", "low_less_day_pct", "overhead_all_clear_day_pct", "overhead_all_cloud_day_pct"], steps)
    write_csv(RES / "rules.csv", ["rule", "low_sky_pct", "overhead_pct", "difference", "difference_band_low", "difference_band_high", "low_less_day_pct", "low_less_band_low", "low_less_band_high"], rules)
    write_csv(DATA / "skies_two_parts.csv", ["sky", "low_sky_pct", "overhead_pct"], [[i + 1, r4(u), r4(v)] for i, (u, v) in enumerate(zip(a, b))])

    # ---- 図1：横から見た切り口 ----
    one = pick(c, k); fig, ax = plt.subplots(figsize=(10, 2.5)); section(ax, one, BASE, THICK, 12, 2.7)
    for s in (1, -1):
        for h in (10, 15, 20, 25, 30, 60, 75, 90):
            t = np.radians(h); L = 2 / np.sin(t); low = h <= 30
            ax.plot([0, s * L * np.cos(t)], [0, L * np.sin(t)], color=BROWN, lw=0.9, ls="-" if low else "--", label=("10〜30度の視線" if low else "60度より上の視線") if s == 1 and h in (10, 60) else None)
    ax.set_xlabel("真ん中の人からの距離（km）"); ax.set_ylabel("高さ（km）")
    ax.set_title("低い空への視線は、雲の層を斜めに長く通る", fontsize=12.5, pad=26); ax.legend(fontsize=9.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "a3754_section.png", SRC + f"。2つの空の差が平均から3ポイント以内にある、いちばん若い番号の空（{k + 1}番）。視線は雲の上の端（2km）まで")

    # ---- 図2：2つの空の、日ごとの値 ----
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True); bins = np.arange(0, 101, 5)
    for ax, v, t in ((axes[0], a, "10〜30度の空"), (axes[1], b, "60度より上の空")):
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), color=LIGHT, ec=WHITE, label="日の割合"); ax.axvline(v.mean(), color=BLUE, lw=2, label=f"平均 {d1(v.mean())}%")
        ax.set_ylabel("日の割合（%）"); ax.set_title(t, fontsize=12, loc="left"); ax.legend(fontsize=9.5, frameon=False, loc="upper left" if v is a else "upper right")
    top = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes: ax.set_ylim(0, top)
    axes[1].set_xlabel("雲に見える割合（%。5ポイントずつの区切り）"); fig.tight_layout()
    save(fig, "a3754_daily.png", SRC + "。4,000の空")

    # ---- 図3：決まりを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True); y = np.arange(len(rules))[::-1]; col = [BLUE, GRAY, ORANGE] + [GRAY] * 6
    for ax, j, t in ((axes[0], 3, "低い空−真上に近い空（ポイント）"), (axes[1], 6, "低い空のほうが少なく見える日（%）")):
        v = [r[j] for r in rules]; ax.barh(y, v, color=col, height=0.62)
        for q, r in zip(y, rules):
            ax.plot([r[j + 1], r[j + 2]], [q, q], color=INK, lw=0.9); ax.text(r[j + 2] + max(v) * 0.02, q, d1(r[j]), va="center", fontsize=9.5)
        ax.set_xlim(0, max(r[j + 2] for r in rules) * 1.14); ax.set_xlabel(t)
    axes[0].set_yticks(y); axes[0].set_yticklabels([r[0] for r in rules], fontsize=10)
    fig.suptitle("真上から見て3割の雲で、決まりを1つ変える", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3754_rules.png", SRC + "。どの行も2,000の空。細い線は95%の幅")


if __name__ == "__main__":
    main()
