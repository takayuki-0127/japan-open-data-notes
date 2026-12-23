"""3124 100個の点の右上に全部の名前を置くと、ほかの名前と重なる名前は何%か（地図の文字）

式で出した割合と、500枚で数えた割合を並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (make_even, make_cluster, make_rank, place, share_in, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SIZE, W, H, GAP, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3124
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
CHUNK = 100                                 # 点の組を一度に並べる図の枚数（メモリを抑える）
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1枚ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3117）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順。kind は even（でたらめに散らばる）か cluster（かたまる）。n 個の図は用意した300個の初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def draw_boxes(ax, bx, by, w, color, **kw):
    """名前の四角を、薄い塗りと濃い縁で描く"""
    for a, b, c in zip(bx, by, np.broadcast_to(w, bx.shape)):
        if not np.isnan(a):
            ax.add_patch(Rectangle((a, b), c, H, facecolor=color + "55", edgecolor=color, lw=.9, **kw))


def partners(x, y, w=W, h=H):
    """全部の名前を右上に置いたとき、名前ごとの重なる相手の数。
    名前の大きさが同じなので、点どうしの横の差が幅より小さく、縦の差が高さより小さければ重なる"""
    r = []
    for s in range(0, len(x), CHUNK):
        a, b = x[s:s + CHUNK], y[s:s + CHUNK]; r.append(((np.abs(a[:, :, None] - a[:, None]) < w) & (np.abs(b[:, :, None] - b[:, None]) < h)).sum(2) - 1)
    return np.concatenate(r)


def formula(n, w=W, h=H, size=SIZE):
    """でたらめに散らばる n 個の、重なる名前の割合（%）。［端を入れない式, 端の近くで相手が減る分まで入れた式］"""
    m = (np.arange(2000) + .5) * size / 2000; f = lambda d: (np.minimum(m + d, size) - np.maximum(m - d, 0)) / size
    p = np.outer(f(w), f(h)); return [100 * (1 - (1 - 4 * w * h / size ** 2) ** (n - 1)), float(100 * (1 - ((1 - p) ** (n - 1)).mean()))]


def overlap(x, y, k, w=W, h=H):
    """重なる名前の割合・組の数と、右上だけで順に入れて重なるものを外したときに抜ける割合（図の外へ出てよい）"""
    c = partners(x, y, w, h); v = 100. * (c > 0).mean(1); g = {"overlap_pct": band(v), "swing": swing(v), "pairs": band(c.sum(1) / 2), "maps_no_overlap": int((v == 0).sum())}
    if h == H:
        d = 100 - share_in(place(x, y, k, w=w, dirs=1, keep_in=False)); g["dropped_pct"] = band(d); g["dropped_per_overlap"] = list(boot_band(lambda p, q: p / q, d, v))
    return g, v


def main():
    out = {"field_check": check_field()}
    x, y, k = field("even", 100); u, v, r = field("cluster", 100)
    out["main"], ve = overlap(x, y, k); out["main"]["formula"] = formula(100); out["cluster"], vc = overlap(u, v, r)
    out["points"] = {str(n): {**overlap(*field("even", n))[0], "formula": formula(n)} for n in (50, 200, 300)}
    out["width"] = {str(int(w)): {**overlap(x, y, k, w)[0], "formula": formula(100, w)} for w in (4., 14.)}
    out["map_twice"] = {**overlap(x, y, k, W / 2, H / 2)[0], "formula": formula(100, size=2 * SIZE)}      # 図を2倍に広げることは、名前を縦横とも半分にすることと同じ
    out["remake"] = []
    for s in REMAKE:
        g, h = overlap(*field("even", 100, s))[0], overlap(*field("cluster", 100, s))[0]; out["remake"].append({"seed": s, "even": g["overlap_pct"][0], "cluster": h["overlap_pct"][0], "dropped": g["dropped_pct"][0]})
    out["remake_range"] = {t: span([e[t] for e in out["remake"]]) for t in ("even", "cluster", "dropped")}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("even100", out["main"])] + [(f"even{n}", g) for n, g in out["points"].items()] + [(f"even100_width{w}", g) for w, g in out["width"].items()] + [("even100_map_twice", out["map_twice"]), ("cluster100", out["cluster"])]
    write_csv(RES / "cases.csv", [{"case": nm, **flat("overlap_pct", g["overlap_pct"]), "formula_no_edge": g["formula"][0] if "formula" in g else "", "formula_with_edge": g["formula"][1] if "formula" in g else "", "pairs": g["pairs"][0], "dropped_pct": g["dropped_pct"][0] if "dropped_pct" in g else ""} for nm, g in cases])
    write_csv(DATA / "maps.csv", [{"map": i + 1, "even_overlap_pct": float(ve[i]), "cluster_overlap_pct": float(vc[i])} for i in range(RUNS)])
    ns = list(range(2, 301)); fm = [formula(n)[1] for n in ns]; write_csv(DATA / "formula_by_points.csv", [{"points": n, "formula_with_edge_pct": z} for n, z in zip(ns, fm)])

    # ---- 図1：点の数と、重なる割合・外す割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 5)); pts = {50: out["points"]["50"], 100: out["main"], 200: out["points"]["200"], 300: out["points"]["300"]}
    ax.plot(ns, fm, color=GRAY, lw=2.4, label="重なる名前の割合（式）"); ax.plot(list(pts), [g["overlap_pct"][0] for g in pts.values()], "o", ms=8, color=BLUE, label="重なる名前の割合（数えた値）")
    ax.plot(list(pts), [g["dropped_pct"][0] for g in pts.values()], ls="--", marker="s", ms=7, mfc="white", color=BLUE, label="順に入れて、重なるものを外した割合")
    ax.plot([100], [out["cluster"]["overlap_pct"][0]], "D", ms=8, color=ORANGE, label="重なる名前の割合（かたまる100個、数えた値）"); ax.text(106, out["cluster"]["overlap_pct"][0], show(out["cluster"]["overlap_pct"][0]) + "%", va="center", fontsize=11)
    for n, g in pts.items():
        ax.text(n + 5, g["overlap_pct"][0] - 4.5, show(g["overlap_pct"][0]) + "%", fontsize=11); ax.text(n + 5, g["dropped_pct"][0] - 4.5, show(g["dropped_pct"][0]) + "%", fontsize=11)
    ax.set_xlim(0, 325); ax.set_ylim(0, 120); ax.set_yticks(range(0, 101, 20)); ax.set_xticks((50, 100, 200, 300)); ax.set_xlabel("点の数"); ax.set_ylabel("名前の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("重なる名前の割合と、順に入れて外した割合は別の数"); save(fig, f"a{NO}_overlap_and_drop.png", SRC + "全部を右上に置く。500枚の平均", y=-.03)

    # ---- 図2：1枚ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); b = np.arange(20.5, 101, 3)
    ax.hist(ve, b, color=BLUE, alpha=.85, label="でたらめに散らばる100個"); ax.hist(vc, b, color=ORANGE, alpha=.7, label="かたまって散らばる100個"); f = out["main"]["formula"][1]
    ax.axvline(f, ymax=.74, color=GRAY, lw=2.4, ls="--", label=f"式の値（でたらめに散らばる点）{show(f)}%"); ax.set_xlabel("1枚の中で、ほかの名前と重なる名前の割合（%）"); ax.set_ylabel("図の枚数"); ax.set_xlim(20, 102); ax.set_ylim(0, 150); ax.set_yticks(range(0, 121, 20)); ax.legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    ax.set_title("点がかたまると、でたらめに散らばるときの式からは大きく外れる"); save(fig, f"a{NO}_by_map.png", SRC + "500枚。3ポイントごとに数えた", y=-.03)

    # ---- 図3：1枚目の図 ----
    fig, ax = plt.subplots(figsize=(7.4, 7.4)); t = partners(x, y)[0] > 0; bx, by = x[0] + GAP, y[0] + GAP
    draw_boxes(ax, bx[t], by[t], W, BLUE)
    for a, c in zip(bx[~t], by[~t]):
        ax.add_patch(Rectangle((a, c), W, H, facecolor="white", edgecolor=BLUE, lw=.9))
    ax.plot(x[0], y[0], "o", ms=2.8, color=INK); ax.add_patch(Rectangle((0, 0), SIZE, SIZE, fill=False, edgecolor=INK, lw=1)); ax.set_xlim(-1, 110); ax.set_ylim(-1, 104); ax.set_aspect("equal"); ax.axis("off")
    ax.legend(handles=[Patch(facecolor=BLUE + "55", edgecolor=BLUE, label="ほかの名前と重なる名前"), Patch(facecolor="white", edgecolor=BLUE, label="重ならない名前"), Line2D([], [], marker="o", ls="", ms=4, color=INK, label="点")], frameon=False, fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(.47, .0))
    ax.set_title(f"100個の名前を全部右上に置いた図の例：{int(t.sum())}本が重なる", fontsize=12.5); save(fig, f"a{NO}_map1.png", SRC + "500枚のうちの1枚目。黒い枠が図の端", y=.02)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
