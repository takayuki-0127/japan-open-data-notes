"""3786 南の塀を、同じ高さのまま半分をすき間にするのと、高さを半分にするのとで、冬の日の当たる時間はどちらが何時間長いのか？（植木の日当たり）

塀だけの架空の庭を、塀から1mまで・1〜3m・3〜6mに分けて数える。乱数はない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from common import *

MODES = {   # 場の決まりを1つだけ変える
    "北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0), "塀なし": dict(wall=0.0), "家の高さ5〜9m": dict(height=(5.0, 9.0)),
    "家を2m遠くに（3〜6m）": dict(gap=(3.0, 6.0)), "4つの側の全部に家": dict(four=True), "地面で調べる": dict(pot=0.0),
    "高さ60cmで調べる": dict(pot=0.6), "太陽が10度より上だけ": dict(low=10.0),
}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
FINE = {"10分刻み": dict(step=10.0), "2.5分刻み": dict(step=2.5), "1.25分刻み": dict(step=1.25), "場所を25cmおき": dict(grid=0.25)}
SUNKEYS = ("step", "grid", "pot", "lat", "low")
SUN_MAP = LinearSegmentedColormap.from_list("sun", ["#ffffff", GOLD])


def hours(days, seed=FIELD_SEED, runs=RUNS, each=False, **m):
    """場の決まり m を変えた庭の、日の当たる時間"""
    s = {k: m.pop(k) for k in list(m) if k in SUNKEYS}
    return sun_hours(field_yards(seed, runs, **m), days, each=each, **s)


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for r in rows:
            w.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})


def draw_yard(ax, boxes, value, vmax, title, ring=None):
    """庭を上から見た図。北が上。value は置き場所ごとの時間"""
    im = ax.imshow(value, origin="lower", extent=(0, WIDE, 0, DEEP), cmap=SUN_MAP, vmin=0, vmax=vmax, zorder=1)
    for k, (w, e, s, n, h) in enumerate(boxes):
        if k == 0:
            ax.plot([w, e], [s, n], color=BROWN, lw=4, zorder=3)
        else:
            ax.add_patch(Rectangle((w, s), e - w, n - s, facecolor=BROWN, alpha=0.45, edgecolor=BROWN, zorder=2))
    if ring is not None:
        xs, ys = places(DEEP / value.shape[0])
        y, x = np.nonzero(ring)
        ax.scatter(xs[x], ys[y], s=26, facecolor="none", edgecolor=INK, lw=1.1, zorder=4)
    ax.text(1.0, 1.02, "↑北", transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    ax.set_xlim(-4, 12); ax.set_ylim(-4, 10); ax.set_aspect("equal"); ax.set_title(title, fontsize=11)
    ax.set_xlabel("東西（m）", fontsize=9); ax.set_ylabel("南北（m）", fontsize=9); ax.tick_params(labelsize=8)
    return im


SRC = "出典：作成者が置いた架空の庭（乱数の種 3777）"


STEP1, FINE_GRID = 1.0, 0.125     # 塀だけの庭は乱数がなく軽いので、1分刻み・12.5cmおきで数える
BOARD, PERIOD = 0.10, 0.20        # 板の幅、板から次の板まで（m）
SRC = "出典：作成者が置いた、塀だけの架空の庭（北緯35度、12月21日。乱数なし）"
ZONES = (("1mまで", 0, 1), ("1〜3m", 1, 3), ("3〜6m", 3, 6), ("庭全体", 0, 6))


def alone(height, day, step=STEP1, grid=FINE_GRID, **m):
    """高さ height の塀だけの庭の、日の当たる時間 [y, x]"""
    return sun_hours(np.asarray(wall_box(height), float).reshape(1, 1, 5), day, step=step, grid=grid, **m)[0, 0]


def slats(day, board=BOARD, period=PERIOD, thick=0.0, height=WALL, step=STEP1, grid=FINE_GRID, lat=LAT, low=LOW, pot=POT):
    """縦の板をすき間をあけて並べた塀だけの庭の、日の当たる時間 [y, x]。塀の西の端から板で始める。厚み thick は北へ付ける（m）"""
    e, n, up = sun_day(day, step, lat, low)[1]; xs, ys = places(grid)
    south = n < -1e-9; r = ys[:, None] / np.where(south, -n, 1.0)
    xc = xs[None, :, None] + r[:, None] * e; z = pot + r * up              # 太陽への線が塀の面を通る所
    a = xc % period; b = a + thick * e / np.where(south, -n, 1.0)
    clear = (np.minimum(a, b) >= board) & (np.maximum(a, b) <= period)     # すき間を通る
    hit = south & (z[:, None] < height) & (xc >= 0) & (xc <= WIDE)
    return (~hit | clear).sum(-1) * step / 60


def zones(day=WINTER, height=WALL, **m):
    """塀からの距離ごとの平均（すき間の塀、半分の高さの塀、その差）"""
    q = {k: v for k, v in m.items() if k in SUNKEYS}; g = q.get("grid", FINE_GRID)
    a, b = slats(day, height=height, **m), alone(height / 2, day, **q)
    o = {}
    for n, u, v in ZONES:
        u, v = int(round(u / g)), int(round(v / g)); o[n] = [float(a[u:v].mean()), float(b[u:v].mean()), float(b[u:v].mean() - a[u:v].mean())]
    t = np.nonzero(b.mean(1) > a.mean(1) + 1e-9)[0]
    o["cross_m"] = float((t[0] + 0.5) * g) if len(t) else None
    return o


def main():
    out = {"field_check": check()}
    gap, half, full, none = slats(WINTER), alone(WALL / 2, WINTER), alone(WALL, WINTER), alone(0.0, WINTER)
    rows = []
    for n, u, v in ZONES:
        s = slice(int(u / FINE_GRID), int(v / FINE_GRID)); a, b, c, d = (float(t[s].mean()) for t in (gap, half, full, none))
        rows.append({"zone": n, "full_wall": c, "gaps": a, "half_height": b, "no_wall": d, "half_minus_gaps": b - a})
    out["zones"] = rows; out["cross_m"] = zones()["cross_m"]
    out["half_equals_full_within_1m"] = bool(np.array_equal(half[:8], full[:8]))
    out["noon_reach_m"] = {f"{w}m": float((w - POT) * -sun_at(WINTER, 12)[1] / sun_at(WINTER, 12)[2]) for w in (0.9, 1.8)}
    out["direct_slats_check"] = check_slats()
    dist = [{"from_m": k * 0.25, "to_m": (k + 1) * 0.25, "full_wall": float(full[2 * k:2 * k + 2].mean()), "gaps": float(gap[2 * k:2 * k + 2].mean()), "half_height": float(half[2 * k:2 * k + 2].mean())} for k in range(24)]
    out["by_distance"] = dist
    out["seasons"] = [{"name": n, "day": d, **zones(d)} for n, d in (("12月21日", WINTER), ("1月15日", JAN), ("2月15日", 46), ("3月15日", MAR), ("4月15日", APR), ("6月21日", SUMMER), ("10月15日", OCT))]
    out["fine"] = [{"name": n, **zones(**m)} for n, m in {"1分刻み・12.5cmおき（主）": {}, "5分刻み": dict(step=5.0), "0.5分刻み": dict(step=0.5), "0.25分刻み": dict(step=0.25),
                   "場所を25cmおき": dict(grid=0.25), "場所を6.25cmおき": dict(grid=0.0625)}.items()]
    out["places"] = [{"name": n, **zones(**m)} for n, m in {
        "主な置き方": {}, "板の幅5cm・すき間5cm": dict(board=0.05, period=0.10), "板の幅20cm・すき間20cm": dict(board=0.20, period=0.40),
        "板の厚み1cm": dict(thick=0.01), "板の厚み2cm": dict(thick=0.02), "板の厚み3cm": dict(thick=0.03),
        "すき間を3分の1に": dict(period=0.15), "すき間を3分の2に": dict(period=0.30), "北緯30度": dict(lat=30.0), "北緯40度": dict(lat=40.0),
        "地面で調べる": dict(pot=0.0), "高さ60cmで調べる": dict(pot=0.6), "もとの塀1.2m（半分は0.6m）": dict(height=1.2), "もとの塀2.4m（半分は1.2m）": dict(height=2.4),
        "太陽が10度より上だけ": dict(low=10.0)}.items()]
    # 差が小さい所・0の所を、もっと細かい刻みで確かめる
    out["fine_small"] = [{"name": f"{n}、{t}", **zones(d, **m, **q)} for n, d, m in (("地面で調べる", WINTER, dict(pot=0.0)), ("もとの塀2.4m", WINTER, dict(height=2.4)), ("4月15日", APR, {}), ("6月21日", SUMMER, {}))
                         for t, q in (("0.25分刻み", dict(step=0.25)), ("場所を6.25cmおき", dict(grid=0.0625)))]

    json.dump(out, open(RES / "a3786_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flat = lambda t, g: [{"group": g, "name": r["name"], **{f"{k}_{w}": r[n][i] for n, k in (("1mまで", "upto1m"), ("1〜3m", "1to3m"), ("3〜6m", "3to6m"), ("庭全体", "all")) for i, w in enumerate(("gaps", "half", "half_minus_gaps"))},
                           "cross_m": r["cross_m"]} for r in t]
    write_csv(RES / "places.csv", flat(out["places"], "置き方を変える") + flat(out["fine"], "刻みを変える") + flat(out["seasons"], "日を変える") + flat(out["fine_small"], "差が小さい所の刻みを変える"))
    write_csv(DATA / "by_distance.csv", dist)

    # ---- 図1：塀からの距離 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); x = [(r["from_m"] + r["to_m"]) / 2 for r in dist]
    ax.plot(x, [r["gaps"] for r in dist], color=BLUE, lw=2.4, marker="o", ms=4, label="半分をすき間に（高さ1.8m）")
    ax.plot(x, [r["half_height"] for r in dist], color=BLUE, lw=2.4, ls="--", marker="s", ms=4, label="高さを半分に（0.9m、すき間なし）")
    ax.plot(x, [r["full_wall"] for r in dist], color=GRAY, lw=1.6, label="もとの塀（高さ1.8m、すき間なし）")
    for v in (1, 3):
        ax.axvline(v, color=INK, lw=0.8, ls=":")
    ax.set_xlim(0, 6); ax.set_ylim(0, 10); ax.set_xlabel("塀からの距離（m、25cmごとの平均）"); ax.set_ylabel("冬の日の当たる時間（時間）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("冬は、塀のそばはすき間、1.2mほどから先は半分の高さが長い")
    save(fig, "a3786_by_distance.png", SRC)

    # ---- 図2：距離で分けた平均 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = np.arange(4)
    for i, (k, kw, lab) in enumerate((("full_wall", dict(color=GRAY), "もとの塀"), ("gaps", dict(color=BLUE), "半分をすき間に"), ("half_height", dict(color="white", edgecolor=BLUE, hatch="///"), "高さを半分に"))):
        v = [r[k] for r in rows]; ax.bar(x + (i - 1) * 0.27, v, width=0.25, label=lab, **kw)
        for a, b in zip(x, v):
            ax.text(a + (i - 1) * 0.27, b + 0.12, f"{round_half_up(b, 2):.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["塀から1mまで", "1〜3m", "3〜6m", "庭全体"]); ax.set_ylim(0, 10.8); ax.set_ylabel("冬の日の当たる時間（時間）")
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper left"); ax.set_title("庭全体の平均ではほぼ同じ、距離で分けると向きが逆")
    save(fig, "a3786_zones.png", SRC)

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(8.8, 5.8)); t = out["places"]; y = np.arange(len(t))[::-1]
    ax.axhspan(len(t) - 1.5, len(t) - 0.5, color="#f1f0ec", zorder=0); ax.axvline(0, color=INK, lw=1)
    ax.scatter([r["1mまで"][2] for r in t], y, color=BLUE, marker="o", s=48, label="塀から1mまで", zorder=3)
    ax.scatter([r["1〜3m"][2] for r in t], y, facecolor="white", edgecolor=BLUE, marker="s", s=48, lw=1.6, label="1〜3m", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in t], fontsize=9.5); ax.set_xlim(-6.6, 4.4); ax.grid(axis="x", color="#e4e3de", zorder=0)
    ax.set_xlabel("← すき間の方が長い　　半分の高さ−すき間（時間）　　半分の高さの方が長い →", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.4, -0.23), ncol=2); ax.set_title("冬は、置き方を変えても2つの向きは変わらない")
    save(fig, "a3786_places.png", SRC, y=-0.09)

    # ---- 図4：日を変える ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); t = [out["seasons"][i] for i in (6, 0, 1, 2, 3, 4, 5)]; x = np.arange(len(t))
    col = {"12月21日": BLUE, "1月15日": BLUE, "2月15日": BLUE, "6月21日": ORANGE}
    c = [col.get(r["name"], GREEN) for r in t]
    ax.bar(x - 0.2, [r["1mまで"][2] for r in t], width=0.38, color=c); ax.bar(x + 0.2, [r["1〜3m"][2] for r in t], width=0.38, color="white", edgecolor=c, hatch="///")
    for i, r in enumerate(t):
        for dx, n in ((-0.2, "1mまで"), (0.2, "1〜3m")):
            v = r[n][2]; ax.text(i + dx, v + (0.12 if v >= 0 else -0.42), f"{round_half_up(v, 2):.2f}".replace("-", "−"), ha="center", fontsize=8.5)
    ax.bar(0, 0, color=GRAY, label="塀から1mまで"); ax.bar(0, 0, color="white", edgecolor=GRAY, hatch="///", label="1〜3m")
    ax.axhline(0, color=INK, lw=1); ax.set_ylim(-5.2, 3); ax.set_xticks(x); ax.set_xticklabels([r["name"] for r in t]); ax.set_ylabel("半分の高さ−すき間（時間）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("4月と夏は、塀のそばですき間の方が長い差が消える")
    save(fig, "a3786_seasons.png", "出典：作成者が置いた、塀だけの架空の庭（北緯35度。乱数なし）。青＝冬、緑＝春と秋、だいだい＝夏")


def check_slats():
    """すき間の塀を、幅10cmの板40枚の箱として置いて数えた値との照らし合わせ（5分刻み・50cmおき）"""
    b = np.array([[k * PERIOD, k * PERIOD + BOARD, 0, 0, WALL] for k in range(int(round(WIDE / PERIOD)))])
    xs, ys = places(0.5); s = sun_day(WINTER, 5.0)[1]
    lit = ~shaded(b, xs, ys, s).any(0); h = lit.sum(-1) * 5.0 / 60
    g = slats(WINTER, step=5.0, grid=0.5)
    return {"places": int(h.size), "places_equal": int((np.abs(h - g) < 1e-9).sum()), "largest_gap_hours": float(np.abs(h - g).max())}


if __name__ == "__main__":
    main()
