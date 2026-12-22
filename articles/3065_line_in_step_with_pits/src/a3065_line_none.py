"""3065 場所が穴の列と同じ向きに、20mおきに一直線に並ぶ土地と17mおきに並ぶ土地とで、20mおきの穴が1つも当たらない割合は何ポイント違うのか？（試し掘りの間隔）

穴は20mおきに四角く並べる。径16mの場所10か所を一直線に置き、10か所のどれにも穴が当たらない並びの割合を、並びの間隔と傾きを変えて数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3065
SRC = "出典：作成者が置いた架空の土地（乱数の種 3057・3065）"
REDO = [NO * 100 + k for k in range(1, 6)]      # 場を作り直す種（5通り）
EB = dict(ecolor=INK, elinewidth=1, capsize=3)
NEWSTYLE = dict(edgecolor=INK, linewidth=.8)


def rng(*k): return np.random.default_rng(list(k))
def pct(f): return 100.0 * f.mean(-1)             # 1回ごとの割合（%）
def band(v): return dict(zip(("mean", "lo", "hi"), mean_band(v)))
def ratio(x, y, k=1.0): return dict(zip(("mean", "lo", "hi"), boot_band(lambda a, b: k * a / b, x, y)))
def flat(name, r): return {f"{name}_{k}": v for k, v in r.items()}
def err(rs): v = np.array([r["mean"] for r in rs]); return v, np.array([[r["mean"] - r["lo"] for r in rs], [r["hi"] - r["mean"] for r in rs]])
def r_(x, nd=1): return f"{round_half_up(x, nd):.{nd}f}"
def span(rows, k): return {"min": min(r[k] for r in rows), "max": max(r[k] for r in rows)}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows: f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


D, K = 16.0, 10                                  # 場所の径（m）、1つの並びの場所の数
TILTS = (0, 1, 2, 5, 10, 20, 30, 45)


def line_hits(o, step, ang, d=D, k=K):
    """step おきに一直線に並ぶ k か所のうち、穴が当たった場所の数［回×並び］。o は1か所目の真ん中、ang は穴の横の列からの傾き"""
    n = np.zeros(o.shape[:-1], int)
    for a in range(k):
        n += hit_count(o + a * step * np.stack([np.cos(ang), np.sin(ang)], -1), d, 20.) > 0
    return n


def cell(step, deg, nx=1000):
    """式の代わり：並びの1ます（20m四方）を縦横に細かく区切り、1か所目の真ん中がそこに来たときの、1つも当たらない割合（%）"""
    g = (np.arange(nx) + .5) / nx * 20; q = np.stack(np.meshgrid(g, g[::2]), -1)
    return float(100 * (line_hits(q, step, np.full(q.shape[:-1], np.radians(deg))) == 0).mean())


def pair(o, ang, d=D, k=K):
    a, b = (line_hits(o, s, ang, d, k) for s in (20., 17.)); x, y = pct(a == 0), pct(b == 0)
    return {"s20": band(x), "s17": band(y), "diff": band(x - y), "count20": int((a == 0).sum()), "count17": int((b == 0).sum())}, a, b


def draw_land(ax, o, step, deg, title, color, hatch):
    g = np.arange(10, 240, 20); X, Y = np.meshgrid(g, g[:7]); ang = np.radians(deg); c = o + np.arange(K)[:, None] * step * np.array([np.cos(ang), np.sin(ang)])
    hit = (np.hypot(X.ravel() - c[:, :1], Y.ravel() - c[:, 1:]) < D / 2).any(1)
    for p, h in zip(c, hit):
        ax.add_patch(plt.Circle(p, D / 2, facecolor=color if h else "white", edgecolor=INK, lw=.9, hatch=hatch if h else None, alpha=.75 if h else 1))
    ax.plot(X.ravel(), Y.ravel(), ".", color=INK, ms=4, zorder=5); ax.set_aspect("equal"); ax.set_xlim(0, 240); ax.set_ylim(0, 140)
    ax.set_title(f"{title}：10か所のうち{int(hit.sum())}か所に当たる", fontsize=11, loc="left"); ax.set_ylabel("縦（m）", fontsize=9); ax.tick_params(labelsize=8.5)


def main():
    out = {"field_check": check()}; o = make_field()["xy"]; Z = np.zeros(o.shape[:2])
    M, a, b = pair(o, Z); off = np.abs((o[..., 1] - 10 + 10) % 20 - 10)       # 並びから、いちばん近い穴の横の列までの縦の距離
    M["formula"] = {"s20": 100 - 100 * np.pi * 64 / 400, "s17": cell(17., 0), "row_never_reached": 100 * (1 - D / 20)}
    M["formula"]["diff"] = M["formula"]["s20"] - M["formula"]["s17"]
    M["hit_share"] = {"s20": band(pct(a / K)), "s17": band(pct(b / K))}
    M["s17_none_far_from_row_pct"] = float(100 * (off[b == 0] >= D / 2).mean()); M["s17_near_row_none_pct"] = float(100 * (b[off < D / 2] == 0).mean())
    out["main"] = M; tilt = []; dist = [{"hit_sites": i, "s20_tilt0": int((a == i).sum()), "s17_tilt0": int((b == i).sum())} for i in range(K + 1)]
    for deg in TILTS:
        m, x, y = pair(o, Z + np.radians(deg))
        tilt.append({"tilt": f"{deg}度", **flat("s20", m["s20"]), "s20_rows": m["count20"], "s20_cell": cell(20., deg), **flat("s17", m["s17"]), "s17_rows": m["count17"], "s17_cell": cell(17., deg), **flat("diff", m["diff"]), "s20_hit_share": float(10 * x.mean()), "s17_hit_share": float(10 * y.mean())})
        if deg == 20:
            for r in dist: r["s20_tilt20"] = int((x == r["hit_sites"]).sum()); r["s17_tilt20"] = int((y == r["hit_sites"]).sum())
    m, x, y = pair(o, rng(NO, 4).random(Z.shape) * np.pi)
    tilt.append({"tilt": "でたらめ", **flat("s20", m["s20"]), "s20_rows": m["count20"], "s20_cell": "", **flat("s17", m["s17"]), "s17_rows": m["count17"], "s17_cell": "", **flat("diff", m["diff"]), "s20_hit_share": float(10 * x.mean()), "s17_hit_share": float(10 * y.mean())})
    out["by_tilt"] = tilt; scan = [{"tilt_deg": t, **{f"none_s{s:g}_pct": cell(s, t, 200) for s in (17., 20., 21.)}} for t in range(46)]      # 1度きざみ（1ますを200×100に区切る）
    out["tilt_scan"] = {"rows": scan, "last_tilt_not_zero": {k: max(r["tilt_deg"] for r in scan if r[k] > 0) for k in list(scan[0])[1:]}}; oth = []
    for nm, d, k in (("場所5か所", D, 5), ("場所10か所（主）", D, 10), ("場所20か所", D, 20), ("径10m", 10., K), ("径12m", 12., K), ("径18m", 18., K)):
        m = pair(o, Z, d, k)[0]; oth.append({"variant": nm, "diameter_m": d, "sites": k, **flat("s20", m["s20"]), **flat("s17", m["s17"]), **flat("diff", m["diff"])})
    out["by_sites_and_diameter"] = oth; sp = []
    for s in (17., 18., 19., 19.5, 20., 21., 25., 30., 40.):
        v = pct(line_hits(o, s, Z) == 0); w = pct(line_hits(o, s, Z + np.radians(20)) == 0)
        sp.append({"spacing_m": s, **flat("tilt0", band(v)), **flat("tilt20", band(w))})
    out["by_spacing"] = sp; redo = []
    for s in REDO:
        p = make_field(s)["xy"]; m = pair(p, Z)[0]; t = pair(p, Z + np.radians(20))[0]
        redo.append({"seed": s, "s20": m["s20"]["mean"], "s17": m["s17"]["mean"], "diff": m["diff"]["mean"], "s20_tilt20": t["s20"]["mean"], "s17_tilt20": t["s17"]["mean"]})
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in list(redo[0])[1:]}}
    json.dump(out, open(RES / "a3065_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_tilt.csv", tilt); wcsv(RES / "tilt_scan.csv", scan); wcsv(RES / "by_sites_and_diameter.csv", oth); wcsv(RES / "by_spacing.csv", sp); wcsv(RES / "redo.csv", redo); wcsv(DATA / "hit_sites_distribution.csv", dist)

    # 図1 土地の例
    fig, ax = plt.subplots(3, 1, figsize=(7.4, 11.4))
    draw_land(ax[0], np.array([20., 60.]), 20., 0, "20mおき・傾き0度", BLUE, None)
    draw_land(ax[1], np.array([20., 60 - 5.]), 17., 0, "17mおき・傾き0度", LIGHT, "///")
    draw_land(ax[2], np.array([20., 40.]), 20., 20, "20mおき・傾き20度", BLUE, None); ax[2].set_xlabel("横（m）")
    fig.suptitle("並びの間隔と向きで、当たる場所の数が変わる例\n（点＝穴、塗った円＝当たった場所、白い円＝当たらなかった場所）", fontsize=12, y=.94)
    save(fig, "a3065_land_examples.png", SRC + "。土地の一部に、並びを1本ずつ置いた例", y=.05)
    # 図2 傾き
    fig, ax = plt.subplots(figsize=(9.6, 4.9)); i = np.arange(len(tilt))
    for k, c, h, nm, dx in (("s20", BLUE, None, "場所が20mおき", -.2), ("s17", LIGHT, "///", "場所が17mおき", .2)):
        v, e = err([{q: r[f"{k}_{q}"] for q in ("mean", "lo", "hi")} for r in tilt])
        ax.bar(i + dx, v, .38, color=c, hatch=h, yerr=e, error_kw=EB, label=nm, **NEWSTYLE)
        for t, z in zip(i + dx, v): ax.text(t, z + 1.1, r_(z), ha="center", fontsize=8.5)
    ax.set_xticks(i); ax.set_xticklabels([r["tilt"] for r in tilt]); ax.set_ylim(0, 60); ax.set_xlabel("並びの傾き（穴の横の列から）"); ax.set_ylabel("1つも当たらない並びの割合（%）")
    ax.set_title("20mおき・17mおきの並びは、20度傾くと「1つも当たらない」が10万本で0本だった"); ax.legend(frameon=False)
    save(fig, "a3065_by_tilt.png", SRC + "。径16mの場所10か所の並び。値の上の線は回ごとの平均の幅")
    # 図3 並びの間隔
    fig, ax = plt.subplots(figsize=(9, 4.7)); i = np.arange(len(sp)); v, e = err([{q: r[f"tilt0_{q}"] for q in ("mean", "lo", "hi")} for r in sp])
    for t, z, r in zip(i, v, sp):
        s = r["spacing_m"]; ax.bar(t, z, .6, color=BLUE if s == 20 else LIGHT if s == 17 else "white", hatch="///" if s == 17 else None, yerr=e[:, t:t + 1], error_kw=EB, label={20.: "場所が20mおき", 17.: "場所が17mおき", 18.: "ほかの間隔"}.get(s), **NEWSTYLE)
        ax.text(t, z + 1.1, r_(z), ha="center", fontsize=9.5)
    ax.axhline(20, color=GRAY, ls="--", lw=1.2, label="並びが穴の列から8m以上離れる割合（式で20%）")
    ax.set_xticks(i); ax.set_xticklabels([f"{r['spacing_m']:g}m" for r in sp]); ax.set_ylim(0, 72); ax.set_xlabel("場所の並びの間隔（傾き0度）"); ax.set_ylabel("1つも当たらない並びの割合（%）")
    ax.set_title("向きがそろったままでは、9通りのどの間隔でも約20%より下がらない"); ax.legend(frameon=False, ncol=2, fontsize=9.5)
    save(fig, "a3065_by_spacing.png", SRC + "。径16mの場所10か所の並び、穴は20mおき")


if __name__ == "__main__":
    main()
