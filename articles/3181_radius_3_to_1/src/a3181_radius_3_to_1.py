"""3181 点の半径を3画素から1画素に小さくすると、1つの山の20,000個で、少しでも見える点は何ポイント増えるのか（点の重なり）

同じ点の場所のまま半径だけを変えて打ち、1画素以上残っている点の割合を200枚で数える。点の数・広がり・画素の細かさ・見えるの決め方でも並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hill, one_hill, paint, hill_area, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED,
                    HILL, SIZE, RES, DATA, BLUE, GREEN, LIGHT, INK)

N = 20000                                # 主な点の数
RADII = (1, 2, 3, 5)
REDO = [FIELD_SEED * 100 + i for i in range(1, 6)]
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚の平均"


def f4(x, nd=4):
    """図の数字（四捨五入で小数 nd 桁）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def tidy(o):
    """json や csv に書く前に、小数を四捨五入で6桁にそろえる"""
    if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tidy(v) for v in o]
    return round_half_up(float(o), 6) if isinstance(o, (float, np.floating)) else int(o) if isinstance(o, np.integer) else o


def write_csv(path, rows):
    """行の並びを csv に書く。［平均, 幅の下, 幅の上］は3列に広げる"""
    flat = []
    for r in rows:
        q = {}
        for k, v in tidy(r).items(): q.update({k: v[0], k + "_lo": v[1], k + "_hi": v[2]} if isinstance(v, list) else {k: v})
        flat.append(q)
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(flat[0]) + "\n")
        for q in flat: h.write(",".join(str(v) for v in q.values()) + "\n")


def write_json(name, out):
    """共通の場の確かめの値を頭に付けて json に書く"""
    raw = field_check(); got = rounded(raw)
    fc = {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ：", "全部一致" if fc["all_equal"] else "違いあり")
    with open(RES / name, "w", encoding="utf-8") as h: json.dump({"field_check": fc, **tidy(out)}, h, ensure_ascii=False, indent=1)


def spread_of(rows):
    """作り直しの行の並びから、項目ごとの［最小, 最大］（幅のある項目は平均だけを見る）"""
    return {k: [f(r[k][0] if isinstance(r[k], list) else r[k] for r in rows) for f in (min, max)] for k in rows[0] if k != "seed"}


def count(z, n, r, s=HILL, fine=1):
    """図ごとの、少しでも見える点の%・半分以上見える点の%・塗られた面積（細かくする前の画素）。1枚ごとに要る数だけ残す"""
    out = []
    for q in z:
        t = paint(one_hill(q, n, s), r, fine); out.append((100 * (t["seen"] > 0).mean(), 100 * (2 * t["seen"] >= t["own"]).mean(), t["area"] / fine ** 2))
    return np.array(out).T


def pair(z, n, s=HILL, fine=1, col=0):
    """半径3画素と1画素の%と、同じ図どうしの差"""
    a, b = (count(z, n, r, s, fine)[col] for r in (3, 1)); return {"r3": list(mean_band(a)), "r1": list(mean_band(b)), "diff": list(mean_band(b - a))}


def main():
    z = make_hill(); C = {r: count(z, N, r) for r in RADII}
    share = lambda a, r, n=N: 100 * a / (n * np.pi * r * r)
    by_r = [{"radius": r, "seen_pct": list(mean_band(C[r][0])), "seen_count": list(mean_band(C[r][0] * N / 100)), "half_pct": list(mean_band(C[r][1])),
             "area_px": list(mean_band(C[r][2])), "area_formula_px": hill_area(N, r), "area_over_dots_pct": list(mean_band(share(C[r][2], r))), "area_over_dots_formula_pct": share(hill_area(N, r), r)} for r in RADII]
    P = lambda col: {"r3": list(mean_band(C[3][col])), "r1": list(mean_band(C[1][col])), "diff": list(mean_band(C[1][col] - C[3][col]))}
    base = P(0); hidden = N * (100 - C[1][0]) / 100
    cond = [{"case": "main", "n": N, "spread": HILL, "fine": 1, "figs": 200, **base}]
    cond += [{"case": "count", "n": n, "spread": HILL, "fine": 1, "figs": 200, **pair(z, n)} for n in (1000, 5000)]
    cond += [{"case": "spread", "n": N, "spread": s, "fine": 1, "figs": 200, **pair(z, N, s)} for s in (40, 90)]
    cond += [{"case": "fine", "n": N, "spread": HILL, "fine": f, "figs": 20, **pair(z[:20], N, HILL, f)} for f in (1, 2, 4)]
    m = round(N / 9); T = count(z, m, 3)
    same = {"r3_n": m, "r3_seen_pct": list(mean_band(T[0])), "r1_n": N, "r1_seen_pct": base["r1"], "r3_area_over_dots_pct": list(mean_band(share(T[2], 3, m))), "r3_area_over_dots_formula_pct": share(hill_area(m, 3), 3, m),
            "r1_area_over_dots_pct": by_r[0]["area_over_dots_pct"], "r1_area_over_dots_formula_pct": by_r[0]["area_over_dots_formula_pct"]}
    with open(DATA / "seen_by_figure.csv", "w", encoding="utf-8") as h:
        h.write("figure," + ",".join(f"seen_pct_r{r}" for r in RADII) + "\n")
        for i in range(len(z)): h.write(f"{i + 1}," + ",".join(f4(C[r][0][i]) for r in RADII) + "\n")
    z0 = z[0].copy(); del z
    redo = []
    for k in REDO: redo.append({"seed": k, **pair(make_hill(k), N)})
    write_json("a3181_main.json", {"main": {**base, "hidden_count_r1": list(mean_band(hidden)), "hidden_pct_r1": list(mean_band(100 - C[1][0]))}, "half_or_more": P(1), "by_radius": by_r, "conditions": cond, "same_shape": same, "redo": redo, "redo_range": spread_of(redo)})
    write_csv(RES / "by_radius.csv", by_r); write_csv(RES / "conditions.csv", cond); write_csv(RES / "redo.csv", redo)

    # ---- 図1：半径ごとの見える点 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); x = np.arange(4); y = [r["seen_pct"][0] for r in by_r]
    b = ax.bar(x, y, .58, color=[GREEN, BLUE, BLUE, BLUE]); h = ax.bar(x, [100 - v for v in y], .58, bottom=y, color=LIGHT, edgecolor=INK, lw=.8, hatch="///")
    for i, r in enumerate(by_r):
        ax.errorbar(i, y[i], yerr=[[y[i] - r["seen_pct"][1]], [r["seen_pct"][2] - y[i]]], color=INK, lw=1.2, capsize=4)
        ax.text(i, y[i] - 2.5, f4(y[i], 2) + "%", ha="center", va="top", color="white", fontweight="bold", fontsize=12 if RADII[i] in (1, 3) else 10.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}画素" for r in RADII]); ax.set_xlabel("点の半径"); ax.set_ylabel("20,000個のうちの割合（%）"); ax.set_ylim(0, 100)
    ax.set_title("この場では、半径を1画素に小さくしても、20,000個の2割あまりは隠れたまま")
    ax.legend([b[0], b[1], h[0]], ["少しでも見える点（半径1画素）", "少しでも見える点（ほかの半径）", "隠れて見えない点"], frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    save(fig, "a3181_seen_by_radius.png", SRC + "。広がり60画素", y=-.07)

    # ---- 図2：条件ごとの増え方 ----
    name = ["主な場（20,000個・広がり60画素）", "点を1,000個に", "点を5,000個に", "広がりを40画素に", "広がりを90画素に", None, "画素を縦横2倍に細かく（20枚）", "画素を縦横4倍に細かく（20枚）"]
    keep = [(n, c) for n, c in zip(name, cond) if n]; fig, ax = plt.subplots(figsize=(9.2, 4.9))
    for i, (n, c) in enumerate(keep):
        a, b = c["r3"][0], c["r1"][0]; ax.plot([a, b], [i, i], color=INK, lw=1, zorder=1); ax.plot(a, i, "o", color=BLUE, ms=10, label="半径3画素" if i == 0 else None); ax.plot(b, i, "s", color=GREEN, ms=9, label="半径1画素" if i == 0 else None)
        ax.text(103, i, "+" + f4(c["diff"][0], 2), va="center", fontsize=10.5, fontweight="bold" if i == 0 else "normal")
    ax.text(103, -.75, "増え（ポイント）", fontsize=9, va="center"); ax.set_yticks(range(len(keep))); ax.set_yticklabels([n for n, _ in keep]); ax.set_ylim(len(keep) - .5, -1.05); ax.set_xlim(0, 101); ax.grid(axis="x", color="#e5e4de"); ax.set_axisbelow(True)
    ax.set_xlabel("少しでも見える点（%）"); ax.set_title("小さくした効き目は、点の数・広がり・画素の細かさで変わる"); ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    save(fig, "a3181_gain_by_condition.png", "出典：作成者が置いた架空の場（乱数の種 3177）。画素を細かくした2行は初めの20枚、ほかは200枚の平均", y=-.06)

    # ---- 図3：打った図の見本 ----
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.8))
    for ax, r, c in zip(axes, (3, 1), (BLUE, GREEN)):
        t = paint(one_hill(z0, N), r); im = np.ones((SIZE, SIZE, 3)); im[t["owner"].reshape(SIZE, SIZE) >= 0] = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        ax.imshow(im, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"半径{r}画素：{f4(100 * (t['seen'] > 0).mean(), 2)}%が見える", fontsize=12)
        for s in ax.spines.values(): s.set_visible(True); s.set_color("#a3a29c")
    fig.subplots_adjust(left=.01, right=.99, top=.92, bottom=.03, wspace=.05); save(fig, "a3181_sample.png", "出典：作成者が置いた架空の場（乱数の種 3177）。1枚目の図、20,000個、広がり60画素。塗られた画素をそのまま見せた図", y=0)


if __name__ == "__main__":
    main()
