"""2612 四角い会場の真ん中に1つ置かれたあと、角・辺の中ほど・真ん中のすぐ横のどこに置くと、取り分はそれぞれ何%になるのか？（置く場所の取り合い）

企画151の共通の場（場の種2601）の四角い会場（100m×100m、客10,000人が一様）。まっすぐの距離、距離が同じなら半々。
先に (50, 50) に1つ。あとから (0, 0)（角）・(50, 0)（辺の中ほど）・(51, 50)（真ん中のすぐ横）に置いた取り分と、
比べに (50, 50) に重ねた取り分を数え、一様な会場の式の値（12.5%・25%・49.5%・50%）と比べる。
確かめ：通路に沿った距離（縦＋横）、101×101 の全部の格子点に置いた取り分（response_square）、
場の作り直し make_field(seed=2612×100＋k)（k＝1〜5）。場面のくり返しの乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shares_square, response_square, field_check, FIELD_EXPECTED, SQ_SPOTS, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2612
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画151の共通の場（架空の四角い会場100m×100m・客10,000人、乱数 seed 2601）"
CENTER = (50.0, 50.0)
PLACES = [("corner", "角", (0.0, 0.0), 12.5), ("edge", "辺の中ほど", (50.0, 0.0), 25.0),
          ("beside", "真ん中のすぐ横", (51.0, 50.0), 49.5), ("same", "真ん中に重ねる", (50.0, 50.0), 50.0)]


def three(X, Y, metric):
    rows = []
    for key, lab, p, f in PLACES:
        r = shares_square(X, Y, [CENTER, p], metric=metric)
        rows.append({"key": key, "label": lab, "x": p[0], "y": p[1], "share_pct": float(r["share"][1] * 100),
                     "center_share_pct": float(r["share"][0] * 100), "formula_pct": f if metric == "straight" else None,
                     "tie_share_pct": float(r["tie_share"] * 100)})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    X, Y = F["X"], F["Y"]

    main_rows = three(X, Y, "straight")
    for r in main_rows:
        r["diff_from_formula_pt"] = r["share_pct"] - r["formula_pct"]
    out["main"] = main_rows
    out["aisle"] = three(X, Y, "aisle")
    print("three", round(time.time() - t0, 1))

    resp = response_square(X, Y, [CENTER]) * 100
    print("response", round(time.time() - t0, 1))
    i_best = np.unravel_index(np.argmax(resp), resp.shape)
    i_min = np.unravel_index(np.argmin(resp), resp.shape)
    best_pts = [[float(SQ_SPOTS[a]), float(SQ_SPOTS[b])] for a, b in zip(*np.where(resp >= resp.max() - 1e-10))]
    out["response"] = {"max_pct": float(resp.max()), "max_points": best_pts, "min_pct": float(resp.min()),
                       "min_point": [float(SQ_SPOTS[i_min[0]]), float(SQ_SPOTS[i_min[1]])],
                       "at_corner": float(resp[0, 0]), "at_edge": float(resp[50, 0]), "at_beside": float(resp[51, 50]),
                       "at_center": float(resp[50, 50]),
                       "points_ge_45_pct": float((resp >= 45).mean() * 100), "points_lt_25_pct": float((resp < 25).mean() * 100)}

    remake = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        rr = three(Fk["X"], Fk["Y"], "straight")
        remake.append({"seed": NO * 100 + k, **{f"{r['key']}_pct": r["share_pct"] for r in rr}})
    out["remake"] = remake
    print("remake", round(time.time() - t0, 1))

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for r in rows:
                f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else ("" if r[k] is None else str(r[k])) for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "three_places.csv", [{"metric": "まっすぐ", **r} for r in main_rows] +
         [{"metric": "通路に沿った距離", **r, "diff_from_formula_pt": None} for r in out["aisle"]])
    wcsv(RES / "remake.csv", remake)
    with open(DATA / "response_grid_straight.csv", "w", encoding="utf-8") as f:
        f.write("x_m,y_m,share_pct\n")
        for a in range(len(SQ_SPOTS)):
            for b in range(len(SQ_SPOTS)):
                f.write(f"{SQ_SPOTS[a]:.0f},{SQ_SPOTS[b]:.0f},{resp[a, b]:.2f}\n")

    # ---- 図1：3か所（と重ねる）の取り分と式の値 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xx = np.arange(len(main_rows))
    ax.bar(xx - 0.2, [r["share_pct"] for r in main_rows], 0.38, color=BLUE, label="置いた客10,000人")
    ax.bar(xx + 0.2, [r["formula_pct"] for r in main_rows], 0.38, color=LIGHT, label="一様な会場の式の値")
    for i, r in enumerate(main_rows):
        ax.text(i - 0.2, r["share_pct"] + 0.8, f"{round_half_up(r['share_pct'], 2):.2f}%", ha="center", fontsize=9)
        ax.text(i + 0.2, r["formula_pct"] + 0.8, f"{r['formula_pct']:g}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(xx); ax.set_xticklabels([f"{r['label']}\n({r['x']:.0f}, {r['y']:.0f})" for r in main_rows])
    ax.set_ylim(0, 60); ax.set_ylabel("あとから置く側の取り分（%）")
    ax.set_title("真ん中 (50, 50) に1つ置かれたあとの取り分（まっすぐの距離）")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_three_places.png", SRC)

    # ---- 図2：101×101 の全部の点に置いた取り分 ----
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(resp.T, origin="lower", extent=(-0.5, 100.5, -0.5, 100.5), cmap="Blues", vmin=0, vmax=50)
    cs = ax.contour(SQ_SPOTS, SQ_SPOTS, resp.T, levels=[12.5, 25, 37.5, 45], colors=INK, linewidths=0.6)
    ax.clabel(cs, fmt="%g%%", fontsize=7.5)
    ax.plot([50], [50], "o", color=ORANGE, ms=7)
    ax.annotate("先に置いた売り場 (50, 50)", (50, 50), xytext=(55, 62), fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    for key, lab, p, f in PLACES[:3]:
        ax.plot([p[0]], [p[1]], "s", color=GREEN, ms=6, clip_on=False)
    ax.set_xlim(-0.5, 100.5); ax.set_ylim(-0.5, 100.5)
    ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）"); ax.set_aspect("equal")
    ax.set_title("あとから各点に置いたときの取り分", fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("取り分（%）")
    save(fig, f"a{NO}_response_map.png", SRC + "。緑の四角は角・辺の中ほど・すぐ横", y=0.0)

    # ---- 図3：場を作り直したときの3か所の取り分 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    keys = [r["key"] for r in main_rows[:3]]
    for i, r in enumerate(main_rows[:3]):
        vals = [rm[f"{r['key']}_pct"] for rm in remake]
        ax.plot([i - 0.12] * len(vals), vals, "o", color=GRAY, ms=5, label="場を作り直した5通り" if i == 0 else None)
        ax.plot([i + 0.12], [r["share_pct"]], "o", color=BLUE, ms=7, label="共通の場（seed 2601）" if i == 0 else None)
        ax.hlines(r["formula_pct"], i - 0.3, i + 0.3, color=ORANGE, lw=1.5, label="一様な会場の式の値" if i == 0 else None)
        ax.text(i + 0.33, r["formula_pct"], f"{r['formula_pct']:g}%", va="center", fontsize=9, color=ORANGE)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{r['label']}\n({r['x']:.0f}, {r['y']:.0f})" for r in main_rows[:3]])
    ax.set_xlim(-0.6, 2.7); ax.set_ylim(0, 60); ax.set_ylabel("あとから置く側の取り分（%）")
    ax.set_title("客を引き直しても、取り分は式の値の近くに出る")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, f"a{NO}_remake.png", SRC + "。作り直しは seed 261201〜261205")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
