"""3753 真上から見て1割・3割・5割・7割の雲は、見上げると空の何%に見え、真上から見た割合より少なく見える日は何%か

3割は共通の場（場の種3753）の雲、1・5・7割は場面の乱数で置く。同じ空の、見上げた割合と真上から見た割合を比べる。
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


SRC = "出典：作成者が置いた架空の空と円柱の雲（記事3753、乱数の種 3753）"
COVERS = (0.1, 0.3, 0.5, 0.7)
NAME = {0.1: "1割", 0.3: "3割", 0.5: "5割", 0.7: "7割"}


def clouds_for(p, q=0):
    """3割は共通の場、ほかの割合は場面の乱数"""
    return field_clouds(seed(FIELD_SEED, q)) if p == 0.3 else draw_clouds(G([seed(3753, q), COVERS.index(p) + 1]), cover=p)


def one_cover(c, p):
    s, m = seen_pct(look_up(c)), map_pct(c)
    return s, m, {"seen_pct": b4(mean_band(s)), "formula_pct": r4(formula_sky(cover=p)), "map_pct": r4(m.mean()), "seen_over_map": r4(s.mean() / m.mean()),
                  "less_than_map_day_pct": b4(pct(s < m)), "sd": b4(sd_band(s)), "sd_map": r4(m.std(ddof=1)),
                  "q10": r4(q_inv(s, 0.1)), "q50": r4(q_inv(s, 0.5)), "q90": r4(q_inv(s, 0.9))}


def map_fine(c, runs=RUNS, part=50):
    """0.125km おきに数えた地図の割合。メモリを抑えるため、50の空ずつ数える"""
    v = []; edge = np.searchsorted(c["day"], np.arange(0, runs + part, part))
    for i in range(runs // part):
        e = slice(edge[i], edge[i + 1]); one = {k: x[e] for k, x in c.items()}; one["day"] = one["day"] - i * part
        v.append(map_pct(one, part, step=0.125))
    return np.concatenate(v)


def more_days(times=4, n=2000):
    """2,000の空で少なく見える日が0だった2つの置き方を、別の種の8,000の空で数え直す"""
    o = {}
    for name, k, make in (("雲どうしが重ならない", 6, lambda g: separate(g, n, COVER, 16.2)), ("雲の大きさ半分（厚みは1km）", 7, lambda g: draw_clouds(g, n, rmin=0.15, rmax=0.6))):
        g = G([3753, k]); days = 0; least = 999.0
        for _ in range(times):
            c = make(g); d = seen_pct(look_up(c, n)) - map_pct(c, n); days += int((d < 0).sum()); least = min(least, float(d.min()))
        o[name] = {"skies": times * n, "less_than_map_days": days, "smallest_seen_minus_map": r4(least)}
    return o


def main():
    out = {"field_check": check()}; keep = {}; cover = {}; steps = []; egg = {}
    fine = sky_points(bands=40, turns=120)
    for p in COVERS:
        c = clouds_for(p); s, m, cover[NAME[p]] = one_cover(c, p); keep[p] = (s, m)
        e = seen_pct(look_up(c, shape="egg"))
        egg[NAME[p]] = {"seen_pct": b4(mean_band(e)), "less_than_map_day_pct": b4(pct(e < m)), "sd": r4(e.std(ddof=1))}
        f, h = seen_pct(look_up(c, points=fine)), map_fine(c)
        steps += [[NAME[p], 1200, 0.25, r4(s.mean()), r4(s.std(ddof=1)), r4((s < m).mean() * 100)],
                  [NAME[p], 4800, 0.125, r4(f.mean()), r4(f.std(ddof=1)), r4((f < h).mean() * 100)]]
        if p == 0.3:
            k = int(np.nonzero(np.abs(s - s.mean()) <= 3)[0][0])     # 平均から3ポイント以内の、いちばん若い番号の空
            show = (k, pick(c, k), look_up(c)[k], float(s[k]), float(m[k]))
    out["cover"] = cover; out["egg"] = egg
    out["shown_sky"] = {"number": show[0] + 1, "seen_pct": r4(show[3]), "map_pct": r4(show[4])}

    again = []
    for q in range(1, 6):
        for p in COVERS:
            u = one_cover(clouds_for(p, q), p)[2]
            again.append([375300 + q, NAME[p], u["seen_pct"][0], u["less_than_map_day_pct"][0], u["sd"][0]])
    out["remake"] = {NAME[p]: {"seen_low_high": [min(r[2] for r in again if r[1] == NAME[p]), max(r[2] for r in again if r[1] == NAME[p])],
                               "less_day_low_high": [min(r[3] for r in again if r[1] == NAME[p]), max(r[3] for r in again if r[1] == NAME[p])]} for p in COVERS}

    d = separate(G([3753, 5]), 2000, 0.1, 16.2); s, m = seen_pct(look_up(d, 2000)), map_pct(d, 2000)
    out["apart_10"] = {"seen_pct": b4(mean_band(s)), "map_pct": r4(m.mean()), "less_than_map_day_pct": b4(pct(s < m))}

    rules = []
    for name, c, kw in rule_clouds():
        s, m = seen_pct(look_up(c, 2000, **kw)), map_pct(c, 2000); a, b = mean_band(s), pct(s < m)
        rules.append([name, r4(m.mean()), *b4(a), r4(s.std(ddof=1)), *b4(b)])
    out["rules"] = {r[0]: {"map_pct": r[1], "seen_pct": r[2:5], "sd": r[5], "less_than_map_day_pct": r[6:9]} for r in rules}
    out["steps"] = steps; out["more_days"] = more_days()
    (RES / "a3753_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_cover.csv", ["cover", "seen_pct", "seen_band_low", "seen_band_high", "formula_pct", "map_pct", "less_day_pct", "less_day_band_low", "less_day_band_high", "sd", "q10", "q90"],
              [[k, *v["seen_pct"], v["formula_pct"], v["map_pct"], *v["less_than_map_day_pct"], v["sd"][0], v["q10"], v["q90"]] for k, v in cover.items()])
    write_csv(RES / "remake.csv", ["seed", "cover", "seen_pct", "less_day_pct", "sd"], again)
    write_csv(RES / "rules.csv", ["rule", "map_pct", "seen_pct", "seen_band_low", "seen_band_high", "sd", "less_day_pct", "less_day_band_low", "less_day_band_high"], rules)
    write_csv(RES / "steps.csv", ["cover", "points", "map_step_km", "seen_pct", "sd", "less_day_pct"], steps)
    write_csv(DATA / "skies_30pct.csv", ["sky", "seen_pct", "map_pct"], [[i + 1, r4(a), r4(b)] for i, (a, b) in enumerate(zip(*keep[0.3]))])

    # ---- 図1：1つの空を、横から・真上から・見上げて ----
    k, one, hit, sv, mv = show
    fig = plt.figure(figsize=(10, 7.2)); g = fig.add_gridspec(2, 2, height_ratios=[1, 2.6], hspace=0.36, wspace=0.08)
    ax = fig.add_subplot(g[0, :]); section(ax, one, BASE, THICK, 8, 2.6)
    for a in (15, 30, 60, 90, 120, 150, 165):
        t = np.radians(a); L = 2.4 / np.sin(t); L = min(L, 7.8 / max(abs(np.cos(t)), 1e-9))
        ax.plot([0, L * np.cos(t)], [0, L * np.sin(t)], color=BROWN, lw=1, ls="--")
    ax.set_title("横から見た切り口（点線は、下の人の視線）", fontsize=11.5); ax.set_xlabel("真ん中の人からの距離（km）", fontsize=9.5); ax.set_ylabel("高さ（km）", fontsize=9.5)
    ax = fig.add_subplot(g[1, 0])
    for x, y, r in zip(one["x"], one["y"], one["r"]):
        ax.add_patch(plt.Circle((x, y), r, fc=GREEN, ec="none"))
    ax.plot(0, 0, "o", color=BROWN, ms=6); ax.set_xlim(-15, 15); ax.set_ylim(-15, 15); ax.set_aspect("equal")
    ax.set_xlabel("30km四方の地図（km）", fontsize=9.5); ax.set_title(f"真上から見ると {d1(mv)}%", fontsize=11.5)
    ax = fig.add_subplot(g[1, 1]); dome(ax, hit, *sky_points())
    ax.set_title(f"見上げると {d1(sv)}%", fontsize=11.5)
    ax.text(0, -1.13, "真ん中が真上、ふちが高さ10度。青は雲に当たる点", ha="center", fontsize=9)
    save(fig, "a3753_one_sky.png", SRC + f"。平均の{d1(keep[0.3][0].mean())}%から3ポイント以内にある、いちばん若い番号の空（{k + 1}番）")

    # ---- 図2：割合ごとの値 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); x = np.arange(4); V = list(cover.values())
    ax = axes[0]
    ax.bar(x - 0.2, [v["map_pct"] for v in V], 0.38, color=GREEN, label="真上から見た割合")
    ax.bar(x + 0.2, [v["seen_pct"][0] for v in V], 0.38, color=BLUE, label="見上げた割合の平均")
    for i, v in enumerate(V):
        ax.plot([i + 0.0, i + 0.4], [v["formula_pct"]] * 2, color=INK, ls=":", lw=1.6, label="式の値" if i == 0 else None)
        ax.text(i + 0.2, v["seen_pct"][0] + 2, d1(v["seen_pct"][0]), ha="center", fontsize=9.5); ax.text(i - 0.2, v["map_pct"] + 2, d1(v["map_pct"]), ha="center", fontsize=9.5)
    ax.set_ylim(0, 112); ax.set_ylabel("雲に見える割合（%）"); ax.set_title("平均（ほぼ式どおり）", fontsize=12); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax = axes[1]
    ax.bar(x - 0.2, [v["less_than_map_day_pct"][0] for v in V], 0.38, color=BLUE, label="円柱の雲")
    ax.bar(x + 0.2, [v["less_than_map_day_pct"][0] for v in egg.values()], 0.38, color=GRAY, label="同じ所に置いた、まるい雲")
    for i, (v, e) in enumerate(zip(V, egg.values())):
        for w, z in ((-0.2, v), (0.2, e)):
            err(ax, i + w, z["less_than_map_day_pct"]); ax.text(i + w, z["less_than_map_day_pct"][2] + 0.5, d1(z["less_than_map_day_pct"][0]), ha="center", fontsize=9.5)
    ax.set_ylim(0, max(e["less_than_map_day_pct"][2] for e in egg.values()) * 1.2); ax.set_ylabel("少なく見える日（%）")
    ax.set_title("真上から見た割合より少なく見える日", fontsize=12); ax.legend(fontsize=9, frameon=False)
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels(list(cover)); ax.set_xlabel("真上から見た割合の見込み")
    fig.tight_layout(); save(fig, "a3753_by_cover.png", SRC + "。4,000の空。細い線は95%の幅")

    # ---- 図3：決まりを変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True); y = np.arange(len(rules))[::-1]
    col = [BLUE, GRAY, ORANGE] + [GRAY] * 6
    for ax, j, t in ((axes[0], 2, "見上げた割合の平均（%）"), (axes[1], 6, "少なく見える日（%）")):
        v = [r[j] for r in rules]; ax.barh(y, v, color=col, height=0.62)
        for a, r in zip(y, rules):
            ax.plot([r[j + 1], r[j + 2]], [a, a], color=INK, lw=0.9); ax.text(r[j + 2] + max(v) * 0.02, a, d1(r[j]), va="center", fontsize=9.5)
        ax.set_xlim(0, max(r[j + 2] for r in rules) * 1.14); ax.set_xlabel(t)
    axes[0].axvline(30, color=GREEN, lw=1.4, ls="--"); axes[0].text(30.6, y[0] + 0.55, "真上から見て3割", color=GREEN, fontsize=9, va="center")
    axes[0].set_ylim(-0.6, y[0] + 0.85); axes[0].set_yticks(y); axes[0].set_yticklabels([r[0] for r in rules], fontsize=10)
    fig.suptitle("真上から見て3割の雲で、決まりを1つ変える", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3753_rules.png", SRC + "。どの行も2,000の空")


if __name__ == "__main__":
    main()
