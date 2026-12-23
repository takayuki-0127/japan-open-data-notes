"""3168 4色に決めてでたらめな順に塗ると、50区画のうち塗れずに残る区画は平均何個か（塗り分けの色の数）"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, colors_of, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, DATA, RES, BLUE, ORANGE, GREEN, INK)

NO = 3168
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


def left(F, o="random", k=4):
    """k 色に決めて塗ったとき、1枚ごとに塗れずに残る区画の数と、その色"""
    C = colors_of(F, o, limit=k); return (C == 0).sum(1), C


def summary(F, o="random", k=4):
    z, _ = left(F, o, k); return {"neighbors_mean": neighbors_mean(F), "maps": len(z), "left": band(z), "left_pct_of_areas": band(100 * z / F["n"]), "maps_none_left": pct(z == 0)}


def main():
    out = {"field_check": check_field()}; F = make_field(); z, C = left(F); full = colors_of(F)
    out["main"] = summary(F); out["same_color_pairs"] = same_color_pairs(F, C)
    out["share_by_left"] = {str(k): pct(z == k) for k in range(int(z.max()) + 1)}
    out["maps_same_as_5th_or_later"] = int((z == (full > 4).sum(1)).sum())
    d = np.array([[len(x) for x in nb] for nb in F["nb"]]); m = C == 0
    out["left_areas"] = {"count": int(m.sum()), "neighbors_mean": float(d[m].mean()), "neighbors_min": int(d[m].min()), "all_areas_neighbors_mean": float(d.mean()), "later_half_pct": float(100 * (F["rank"][m] >= 25).mean()), "last_10_pct": float(100 * (F["rank"][m] >= 40).mean())}
    t = np.bincount(F["rank"][m], minlength=50); write_csv(DATA / "left_by_turn.csv", [{"turn": i + 1, "left_areas": int(q), "pct_of_maps": float(100 * q / len(z))} for i, q in enumerate(t)])
    out["orders"] = {o: summary(F, o) for o in ("many", "last")}; out["limits"] = {str(k): summary(F, k=k) for k in (3, 5)}
    out["sizes"] = {str(n): summary(make_field(n)) for n in (20, 200)}; out["kinds"] = {k: summary(make_field(**kw)) for _, k, kw in KINDS}
    out["remake"] = [{"seed": s, "left": summary(make_field(seed=s))["left"][0]} for s in REMAKE]; out["remake_range"] = {"left": span([e["left"] for e in out["remake"]])}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("50区画・でたらめな順（主）", out["main"], ORANGE), ("隣の多い順", out["orders"]["many"], GREEN), ("後回しの順", out["orders"]["last"], BLUE), ("20区画", out["sizes"]["20"], ORANGE), ("200区画", out["sizes"]["200"], ORANGE)] + [(a, out["kinds"][k], ORANGE) for a, k, _ in KINDS]
    write_csv(RES / "cases.csv", [{"case": a, "colors": 4, "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **flat("left", v["left"]), **flat("left_pct_of_areas", v["left_pct_of_areas"])} for a, v, _ in cases]
              + [{"case": f"{k}色に決める", "colors": int(k), "maps": v["maps"], "neighbors_mean": v["neighbors_mean"], **flat("left", v["left"]), **flat("left_pct_of_areas", v["left_pct_of_areas"])} for k, v in out["limits"].items()])
    write_csv(DATA / "left_by_map.csv", [{"map": i + 1, "pairs": len(F["E"][i]), "left": int(q)} for i, q in enumerate(z)])

    # ---- 図1：塗れずに残った区画の例 ----
    i = int(np.nonzero(z == 4)[0][0]); fig, axes = plt.subplots(1, 2, figsize=(11, 6.1))
    draw_map(axes[0], F["P"][i], C[i]); axes[0].set_title("4色に決めて塗る：4区画が残る"); draw_map(axes[1], F["P"][i], full[i]); axes[1].set_title(f"色を足して塗る：{int(full[i].max())}色を使う")
    fig.suptitle("同じ図・同じでたらめな順での例。残る区画は、色を足すと5番目以上の色になる区画と同じ", y=.99, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.07, top=.88); color_legend(fig, int(full[i].max()), left=True)
    save(fig, f"a{NO}_map_example.png", SRC + f"数字は色の番号。{i + 1}枚目の図")

    # ---- 図2：残る区画の数の分かれ方 ----
    fig, ax = plt.subplots(figsize=(9, 4.8)); S = out["share_by_left"]
    for x, (k, b) in enumerate(S.items()):
        ax.bar(x, b[0], width=.62, color=ORANGE); ax.plot([x, x], b[1:], color=INK, lw=1.5); ax.text(x, b[2] + .6, show(b[0]) + "%", ha="center", fontsize=10)
    a = out["main"]["left"][0]; ax.plot([a, a], [0, 28.6], color=INK, ls="--", lw=1.2, label=f"平均{show(a)}個")
    ax.set_xticks(range(len(S))); ax.set_xticklabels([k + "個" for k in S]); ax.set_ylim(0, 35); ax.set_xlabel("塗れずに残った区画の数（50区画のうち）"); ax.set_ylabel("図の割合（%）")
    h = [Patch(color=ORANGE, label="でたらめな順")] + ax.get_legend_handles_labels()[0]; ax.legend(handles=h, frameon=False, fontsize=10, loc="upper right")
    ax.set_title("4色に決めてでたらめな順に塗ると、何個残るか"); save(fig, f"a{NO}_left_share.png", SRC + "4,000枚。細い縦線は95%の幅", y=-.03)

    # ---- 図3：条件を変えたとき（区画の数が違うので、割合で並べる） ----
    fig, ax = plt.subplots(figsize=(9.5, 5.2)); yy = np.arange(len(cases))[::-1]
    for y, (n, v, c) in zip(yy, cases):
        b = v["left_pct_of_areas"]; ax.barh(y, b[0], height=.62, color=c); ax.plot(b[1:], [y, y], color=INK, lw=1.4); ax.text(b[2] + .15, y, f"{show(b[0])}%（{show(v['left'][0])}個）", va="center", fontsize=10)
    ax.set_yticks(yy); ax.set_yticklabels([n for n, _, _ in cases]); ax.set_xlim(0, 13.5); ax.set_xlabel("塗れずに残った区画の割合（区画の数を100%とした%）"); order_legend(ax, ["random", "many", "last"], loc="lower right")
    ax.set_title("残る区画は、塗る順・区画の数・図の置き方で大きく動く"); save(fig, f"a{NO}_cases.png", SRC + "順の名前がない行は、でたらめな順。200区画は1,000枚、ほかは4,000枚。細い横線は95%の幅", y=-.02)


if __name__ == "__main__":
    main()
