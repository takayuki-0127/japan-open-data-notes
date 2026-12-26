"""3755 雲の底の高さが0.5km・1km・3kmのとき、見上げた割合の日ごとの振れは何ポイントか

高い雲は遠くまで見えるので、72km四方に雲を置き直す（場面の種3755）。同じ雲を、底の高さだけ変えて見る。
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


SRC = "出典：作成者が置いた架空の空と円柱の雲（記事3755、乱数の種 3755）"
BASES = (0.5, 1, 2, 3, 5)
MAIN = (0.5, 1, 3)
HALF = 36.0                                     # 雲を置く広さの半分（72km四方）
KM = {0.5: "0.5km", 1: "1km", 2: "2km", 3: "3km", 5: "5km"}


def swing(c, bases=BASES, runs=RUNS, **kw):
    return {h: seen_pct(look_up(c, runs, base=h, **kw)) for h in bases}


def map_parts(c, runs, part=25):
    """真上から見た割合。メモリを抑えるため、25の空ずつ数える"""
    v = []; edge = np.searchsorted(c["day"], np.arange(0, runs + part, part))
    for i in range(runs // part):
        e = slice(edge[i], edge[i + 1]); one = {k: x[e] for k, x in c.items()}; one["day"] = one["day"] - i * part
        v.append(map_pct(one, part))
    return np.concatenate(v)


def main():
    out = {"field_check": check()}; c = draw_clouds(G([3755, 1]), half_x=HALF); v = swing(c); m = map_parts(c, RUNS)
    rows = [[KM[h], *b4(sd_band(v[h])), *b4(mean_band(v[h])), r4(formula_sky()), r4(q_inv(v[h], 0.1)), r4(q_inv(v[h], 0.9)), r4((v[h] < m).mean() * 100),
             r4((h + THICK) / np.tan(np.radians(LOW)))] for h in BASES]
    out["by_base"] = {r[0]: {"sd": r[1:4], "seen_pct": r[4:7], "formula_pct": r[7], "q10": r[8], "q90": r[9], "less_than_map_day_pct": r[10], "reach_km": r[11]} for r in rows}
    out["map_pct"] = r4(m.mean())
    out["sd_ratio"] = {"0.5km÷1km": b4(sd_ratio_band(v[0.5], v[1])), "3km÷1km": b4(sd_ratio_band(v[3], v[1])), "0.5km÷3km": b4(sd_ratio_band(v[0.5], v[3]))}
    out["corr_05_and_3"] = r4(np.corrcoef(v[0.5], v[3])[0, 1])

    again = []
    for q in range(1, 6):
        u = swing(draw_clouds(G([375500 + q, 1]), half_x=HALF), MAIN); again.append([375500 + q] + [r4(u[h].std(ddof=1)) for h in MAIN] + [r4(u[h].mean()) for h in MAIN])
    out["remake_low_high"] = {KM[h]: [min(r[i] for r in again), max(r[i] for r in again)] for i, h in enumerate(MAIN, 1)}

    steps = []
    for n, t in ((10, 30), (20, 60), (40, 120)):
        u = v if n == 20 else swing(c, MAIN, points=sky_points(bands=n, turns=t)); steps.append([n * t] + [r4(u[h].std(ddof=1)) for h in MAIN])
    out["steps"] = steps

    n = 2000; cut = c["day"] < n; first = {k: x[cut] for k, x in c.items()}
    todo = [("共通の決まり（始めの2,000）", lambda: first, {}), ("上下左右のまるい雲", lambda: first, dict(shape="egg")),
            ("雲どうしが重ならない", lambda: separate(G([3755, 2]), n, COVER, 30.0), {}),
            ("雲の大きさ半分（厚みは1km）", lambda: draw_clouds(G([3755, 3]), n, half_x=24.0, rmin=0.15, rmax=0.6), {}),
            ("雲の大きさ2倍（厚みは1km）", lambda: draw_clouds(G([3755, 4]), n, half_x=HALF, rmin=0.6, rmax=2.4), {}),
            ("雲の割合を5割に", lambda: draw_clouds(G([3755, 5]), n, 0.5, half_x=HALF), {})]
    rules = []
    for name, make, kw in todo:
        z = make(); u = swing(z, MAIN, n, **kw); s = [sd_band(u[h]) for h in MAIN]
        rules.append([name, r4(map_parts(z, n).mean())] + [x for t in s for x in b4(t)] + [r4(u[h].mean()) for h in MAIN] + b4(sd_ratio_band(u[0.5], u[3])))
    out["rules"] = {r[0]: {"map_pct": r[1], "sd_05km": r[2:5], "sd_1km": r[5:8], "sd_3km": r[8:11], "seen_pct": r[11:14], "ratio_05_to_3": r[14:17]} for r in rules}
    k = int(np.nonzero((np.abs(v[1] - v[1].mean()) <= 3) & (np.abs(v[0.5] - v[0.5].mean()) > np.abs(v[3] - v[3].mean())))[0][0])
    out["shown_sky"] = {"number": k + 1, "seen_pct": {KM[h]: r4(v[h][k]) for h in MAIN}}
    (RES / "a3755_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_base.csv", ["base", "sd", "sd_band_low", "sd_band_high", "seen_pct", "seen_band_low", "seen_band_high", "formula_pct", "q10", "q90", "less_than_map_day_pct", "reach_km"], rows)
    write_csv(RES / "remake.csv", ["seed", "sd_05km", "sd_1km", "sd_3km", "seen_05km", "seen_1km", "seen_3km"], again)
    write_csv(RES / "steps.csv", ["points", "sd_05km", "sd_1km", "sd_3km"], steps)
    write_csv(RES / "rules.csv", ["rule", "map_pct"] + [f"sd_{h}{e}" for h in ("05km", "1km", "3km") for e in ("", "_band_low", "_band_high")] + ["seen_05km", "seen_1km", "seen_3km", "ratio_05_to_3", "ratio_band_low", "ratio_band_high"], rules)
    write_csv(DATA / "skies_by_base.csv", ["sky", "seen_05km", "seen_1km", "seen_3km"], [[i + 1] + [r4(v[h][i]) for h in MAIN] for i in range(RUNS)])

    # ---- 図1：同じ雲を、底の高さだけ変えて ----
    one = pick(c, k); fig, axes = plt.subplots(3, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.4, 2.9, 4.9]})
    for ax, h, top in zip(axes, MAIN, (2.4, 2.9, 4.9)):
        section(ax, one, h, THICK, 24, top); far = (h + THICK) / np.tan(np.radians(LOW))
        for s in (1, -1): ax.plot([0, s * far], [0, h + THICK], color=BROWN, lw=1.2, label="高さ10度の視線" if s == 1 and h == 0.5 else None)
        ax.set_ylabel("高さ（km）", fontsize=9); ax.set_yticks([0, 2, 4] if h == 3 else [0, 2]); ax.set_title(f"底 {KM[h]}：10度の視線は {d1(far)}km 先で雲の上の端に届く", fontsize=11, loc="left")
    axes[0].legend(fontsize=9, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.98)); axes[-1].set_xlabel("真ん中の人からの距離（km）"); fig.tight_layout()
    save(fig, "a3755_section.png", SRC + f"。底1kmの値が平均から3ポイント以内で、底0.5kmの平均との離れが底3kmより大きい、いちばん若い番号の空（{k + 1}番）")

    # ---- 図2：日ごとの値 ----
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, sharey=True); bins = np.arange(0, 101, 4)
    for ax, h in zip(axes, MAIN):
        ax.hist(v[h], bins=bins, weights=np.full(RUNS, 100 / RUNS), color=LIGHT, ec=WHITE, label="日の割合"); ax.axvline(v[h].mean(), color=BLUE, lw=2, label=f"平均 {d1(v[h].mean())}%")
        ax.axvspan(q_inv(v[h], 0.1), q_inv(v[h], 0.9), color=GRAY, alpha=0.18, lw=0, label="真ん中の8割の日"); ax.set_ylabel("日の割合（%）")
        ax.set_title(f"底 {KM[h]}：日ごとの振れ {d1(v[h].std(ddof=1))}ポイント", fontsize=11.5, loc="left")
    axes[0].legend(fontsize=9, frameon=False, loc="upper left"); axes[-1].set_xlabel("見上げた割合（%。4ポイントずつの区切り）"); fig.tight_layout()
    save(fig, "a3755_daily.png", SRC + "。同じ4,000の空を、底の高さだけ変えて見た")

    # ---- 図3：決まりを変える ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True, sharex=True); y = np.arange(len(rules))[::-1]; col = [BLUE, GRAY, ORANGE, GRAY, GRAY, GRAY]
    for ax, j, h in zip(axes, (2, 5, 8), MAIN):
        ax.barh(y, [r[j] for r in rules], color=col, height=0.62)
        for q, r in zip(y, rules):
            ax.plot([r[j + 1], r[j + 2]], [q, q], color=INK, lw=0.9); ax.text(r[j + 2] + 0.6, q, d1(r[j]), va="center", fontsize=9.5)
        ax.set_title(f"底 {KM[h]}", fontsize=12); ax.set_xlabel("日ごとの振れ（ポイント）", fontsize=10)
    axes[0].set_xlim(0, max(r[4] for r in rules) * 1.17); axes[0].set_yticks(y); axes[0].set_yticklabels([r[0] for r in rules], fontsize=10); fig.tight_layout()
    save(fig, "a3755_rules.png", SRC + "。どの行も2,000の空。細い線は95%の幅")


if __name__ == "__main__":
    main()
