"""3166 隣の少ない区画を後回しにする順で塗ると、4色で済む図は、20・50・200区画でそれぞれ何%か（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, colors_of, paint, order_last, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, ORANGE,
                    GREEN, INK)

NO = 3166
KINDS = (("空き地2割", "blank", dict(kind="blank")), ("形のそろった区画", "even", dict(kind="even")), ("短い境は隣としない", "short", dict(shortest=0.02)))
JP = {"random": "でたらめな順", "many": "隣の多い順", "last": "後回しの順"}
COL = {"random": ORANGE, "many": GREEN, "last": BLUE}
REMAKE = tuple(FIELD_SEED * 100 + k for k in range(1, 6))          # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空の図（乱数の種 {FIELD_SEED}）。"
PALE = {1: "#f6d9a8", 2: "#cfe3c4", 3: "#d9d2ea", 4: "#f3c9cf", 5: "#c5e4ea", 6: "#e3dccb", 7: "#ffffff"}      # 図の例の中の色番号の淡い色


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """あてはまる図の割合（%）と幅。幅の端は0と100で止める"""
    m, a, b = mean_band(100.0 * np.asarray(v)); return [m, max(a, 0.0), min(b, 100.0)]


def shares(u):
    """使った色の数ごとの図の割合（%）と幅"""
    return {str(k): pct(u == k) for k in range(int(u.min()), int(u.max()) + 1)}


def used(F, o="random"):
    """1枚ごとの使った色の数"""
    return colors_of(F, o).max(1)


def neighbors_mean(F):
    return float(np.mean([2 * len(e) / F["n"] for e in F["E"]]))


def span(v):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def same_color_pairs(F, C):
    """塗った区画のうち、隣どうしが同じ色になった組の数（0になるはず）"""
    return int(sum(((c[e[:, 0]] == c[e[:, 1]]) & (c[e[:, 0]] > 0)).sum() for e, c in zip(F["E"], C)))


def cell(P, i):
    """区画 i の形：正方形を、ほかの点との真ん中の線で切っていった残り"""
    poly = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    for j in np.argsort(((P - P[i]) ** 2).sum(1))[1:]:
        v = P[j] - P[i]; t = v @ (P[i] + P[j]) / 2; out = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            da, db = t - v @ np.array(a), t - v @ np.array(b)
            if da >= 0: out.append(a)
            if (da > 0 > db) or (da < 0 < db):
                s = da / (da - db); out.append((a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])))
        poly = out
    return np.array(poly)


def draw_map(ax, P, c, size=8.5):
    """区画を淡い色で塗り、色の番号を書く。塗れずに残った区画（0）は白にハッチ"""
    for i, k in enumerate(c):
        q = cell(P, i); ax.add_patch(plt.Polygon(q, facecolor=PALE.get(int(k), "#ffffff"), edgecolor=INK, lw=.8, hatch=None if k else "////"))
        x, y = q[:, 0], q[:, 1]; x2, y2 = np.roll(x, -1), np.roll(y, -1); w = x * y2 - x2 * y; s = w.sum() * 3      # 重心
        if k: ax.text(((x + x2) * w).sum() / s, ((y + y2) * w).sum() / s, str(int(k)), ha="center", va="center", fontsize=size, color=INK)
    ax.set_xlim(-.003, 1.003); ax.set_ylim(-.003, 1.003); ax.set_aspect("equal"); ax.axis("off")


def color_legend(fig, top, left=False, y=.0):
    h = [Patch(facecolor=PALE[k], edgecolor=INK, label=f"{k}番の色") for k in range(1, top + 1)]
    if left: h.append(Patch(facecolor="#ffffff", edgecolor=INK, hatch="////", label="塗れずに残った区画"))
    fig.legend(handles=h, frameon=False, fontsize=10, loc="lower center", ncol=len(h), bbox_to_anchor=(.5, y))


def order_legend(ax, names, **kw):
    ax.legend(handles=[Patch(color=COL[o], label=JP[o]) for o in names], frameon=False, fontsize=10, **kw)


SHOWN = (20, 50, 100, 150, 200)


def within4(F, o="last"):
    u = used(F, o); return {"neighbors_mean": neighbors_mean(F), "maps": len(u), "within4": pct(u <= 4), "mean": band(u), "share": shares(u)}, u


def main():
    out = {"field_check": check_field(), "main": {}, "start_many": {}, "ties_redrawn": {}}; rows, ex = [], {}
    for n in SHOWN:
        F = make_field(n, 1000 if n in (100, 150) else None); C = colors_of(F, "last"); e, u = within4(F); out["main"][str(n)] = e; e["same_color_pairs"] = same_color_pairs(F, C)
        out["start_many"][str(n)], w = within4(F, "many")
        if n in (20, 50, 200):
            q = np.random.default_rng([NO, n]).permuted(F["rank"], axis=1); v = np.array([max(paint(nb, order_last(nb, r))) for nb, r in zip(F["nb"], q)])
            out["ties_redrawn"][str(n)] = {"within4": pct(v <= 4), "maps_switched": pct((u <= 4) != (v <= 4))}
            i = int(np.nonzero(u == (5 if n == 200 else 4))[0][0]); ex[n] = (F["P"][i], C[i], i)
        rows += [{"areas": n, "map": i + 1, "pairs": len(F["E"][i]), "fewest_neighbors_last": int(u[i]), "many_neighbors_first": int(w[i])} for i in range(len(u))]
    out["kinds"] = {k: {str(n): within4(make_field(n, **kw))[0] for n in (20, 50, 200)} for _, k, kw in KINDS}
    out["remake"] = [{"seed": s, **{f"within4_{n}": within4(make_field(n, seed=s))[0]["within4"][0] for n in (20, 50, 200)}} for s in REMAKE]
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cs = [("主な置き方・後回しの順", n, out["main"][str(n)]) for n in SHOWN] + [("主な置き方・隣の多い順", n, out["start_many"][str(n)]) for n in SHOWN]
    cs += [(a + "・後回しの順", n, out["kinds"][k][str(n)]) for a, k, _ in KINDS for n in (20, 50, 200)]
    write_csv(RES / "cases.csv", [{"case": a, "areas": n, "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **flat("within4", v["within4"]), **flat("mean", v["mean"])} for a, n, v in cs])
    write_csv(DATA / "colors_by_map.csv", rows)

    # ---- 図1：後回しの順で塗った図の例 ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2))
    for ax, n, z in zip(axes, (20, 50, 200), (11, 9, 6)):
        P, c, i = ex[n]; draw_map(ax, P, c, z); ax.set_title(f"{n}区画：{int(max(c))}色")
    fig.suptitle("後回しの順で塗った例（20・50区画は4色で済んだ図、200区画は5色になった図）", y=.99, fontsize=14); fig.subplots_adjust(left=.01, right=.99, wspace=.03, bottom=.07, top=.88); color_legend(fig, 5)
    save(fig, f"a{NO}_map_example.png", SRC + "数字は色の番号。" + "、".join(f"{n}区画は{ex[n][2] + 1}枚目" for n in ex))

    # ---- 図2：区画の数と、4色以下で済む図 ----
    fig, ax = plt.subplots(figsize=(9, 4.9))
    for x, n in enumerate(SHOWN):
        for d, o, q in ((-.2, "last", "main"), (.2, "many", "start_many")):
            b = out[q][str(n)]["within4"]; ax.bar(x + d, b[0], width=.38, color=COL[o]); ax.plot([x + d] * 2, b[1:], color=INK, lw=1.4); ax.text(x + d, b[2] + 1.5, show(b[0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{n}区画" for n in SHOWN]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("4色以下で済んだ図の割合（%）"); order_legend(ax, ["last", "many"], loc="upper right", ncol=2)
    ax.set_title("区画が増えると、後回しの順でも4色に収まる図が減る（主な場）"); save(fig, f"a{NO}_within4_by_areas.png", SRC + "隣の多い順は、始めの隣の数だけで並べた順。20・50区画は4,000枚、ほかは1,000枚。細い縦線は95%の幅", y=-.02)

    # ---- 図3：置き方を変えたとき ----
    K = [("でたらめな点（主）", out["main"])] + [(a, out["kinds"][k]) for a, k, _ in KINDS]; yy = np.arange(4)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    for ax, n in zip(axes, (20, 50, 200)):
        for y, (a, v) in zip(yy, K):
            b = v[str(n)]["within4"]; ax.barh(y, b[0], height=.6, color=BLUE); ax.plot(b[1:], [y, y], color=INK, lw=1.4); ax.text(b[2] + 2, y, show(b[0]), va="center", fontsize=10)
        ax.set_xlim(0, 128); ax.set_xticks((0, 50, 100)); ax.set_title(f"{n}区画"); ax.set_xlabel("4色以下で済んだ図（%）")
    axes[0].set_yticks(yy); axes[0].set_yticklabels([a for a, _ in K]); fig.legend(handles=[Patch(color=BLUE, label="後回しの順")], frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(.99, 1.0))
    fig.suptitle("200区画の割合は、図の置き方で大きく動く", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_by_layout.png", SRC + "200区画は1,000枚、ほかは4,000枚。細い横線は95%の幅")


if __name__ == "__main__":
    main()
