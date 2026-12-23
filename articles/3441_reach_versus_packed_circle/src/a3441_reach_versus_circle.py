"""3441 すき間なく円く詰まるなら粒500個の半径は約12.6マスなのに、枝の形ではいちばん遠い粒までの半径は何倍になるのか？（枝模様の育て方）

共通の場（場の種3441）の200枚を使い、いちばん遠い粒までの半径を、すき間なく円く詰まる形の半径（式）で割る。
確かめの模様も同じ種3441で育てる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 {}）"
REMAKES = (344101, 344102, 344103, 344104, 344105)
HATCH30, HATCH3 = dict(fc="white", ec=ORANGE, hatch="//"), dict(fc="white", ec=ORANGE, hatch="xx")


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def share_band(hit):
    """当てはまる模様の割合（%）と95%の幅（枚数が少ないので、割合の両端に寄せない式を使う）"""
    n = len(hit); p = float(np.mean(hit)); z = 1.96; c = (p + z * z / 2 / n) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [100 * p, 100 * (c - h), 100 * (c + h)]


def spread(v):
    return {"q10": float(q_inv(v, .1)), "q50": float(q_inv(v, .5)), "q90": float(q_inv(v, .9)), "min": float(np.min(v)), "max": float(np.max(v))}


def tx(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def cells(ax, x, y, **k):
    """粒のあるマスを四角で塗る"""
    ax.add_collection(PatchCollection([Rectangle((a - .5, b - .5), 1, 1) for a, b in zip(x, y)], **k))


def frame(ax, lim, title):
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="横（マス）", ylabel="縦（マス）"); ax.set_title(title, fontsize=11.5)


def bars(ax, rows, line=None, room=.02, nd=2, unit="倍"):
    """横の棒。rows＝(名前, [値, 幅の下, 幅の上], 塗り方)。上から順に描く"""
    y = np.arange(len(rows))[::-1]; top = max(r[1][2] for r in rows)
    for i, (_, b, st) in zip(y, rows):
        ax.barh(i, b[0], height=.62, lw=1.2, **({"fc": st, "ec": st} if isinstance(st, str) else st))
        ax.hlines(i, b[1], b[2], color=INK, lw=1.4)
        ax.text(max(b[2], line or 0) + top * room, i, tx(b[0], nd) + unit, ha="left", va="center", fontsize=9)
    if line is not None:
        ax.axvline(line, color=INK, ls=":", lw=1.3, zorder=3)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_ylim(-.6, len(rows) - .4)


def row_at(d, q):
    """模様ごとに、近い順に並べて粒の q の割合が入る距離"""
    return np.sort(d, 1)[:, int(np.ceil(q * d.shape[1])) - 1]


def main():
    f = grow(); N = GRAINS; full = full_radius(N); R = far(f, N); t = R / full; d = np.hypot(f["x"], f["y"])
    out = {"field_check": checked(f)}
    q = np.arange(-40, 41); near = np.sort(np.hypot(q[:, None], q[None]).ravel())[N - 1]
    out["formula"] = {"full_radius": full, "nearest_500_cells_farthest": float(near)}
    out["main"] = {"radius": mean_band(R), "times": mean_band(t), "sheets": spread(t)}
    out["by_grains"] = {str(n): {"full_radius": full_radius(n), "radius": mean_band(far(f, n)), "times": mean_band(far(f, n) / full_radius(n))} for n in (60, 125, 250, 500)}
    out["other_measures"] = {"radius_90pct_grains_times": mean_band(row_at(d, .9) / (full * np.sqrt(.9))), "mean_distance_times": mean_band(mean_away(f, N) / (full * 2 / 3)),
                             "grains_inside_full_circle_pct": mean_band(100 * (d <= full).mean(1))}
    rules = {"くっつく割合30%": dict(stick=.3), "くっつく割合10%": dict(stick=.1), "くっつく割合3%": dict(stick=.03), "斜めの隣も入れる": dict(slant=True), "やり直す円 ×3＋20": dict(back=(3, 20)), "やり直す円 ×1.2＋10": dict(back=(1.2, 10))}
    out["rules"] = {}
    for k, v in rules.items():
        r = far(grow(**v), N); out["rules"][k] = {"radius": mean_band(r), "times": mean_band(r / full)}
    out["remake"] = []
    for s in REMAKES:
        r = far(grow(s), N); out["remake"].append({"seed": s, "radius": mean_band(r), "times": mean_band(r / full)})
    dump(out, "a3441_main.json")
    rows = [{"setting": k, "grains": n, "full_radius": full_radius(n), "radius": v["radius"][0], "times": v["times"][0], "low": v["times"][1], "high": v["times"][2]}
            for k, n, v in [(f"もとの決まり・{n}個", int(n), v) for n, v in out["by_grains"].items()] + [(k, N, v) for k, v in out["rules"].items()]]
    write(RES / "sweeps.csv", rows)
    write(DATA / "sheets.csv", [{"sheet": i + 1, "radius": R[i], "times": t[i]} for i in range(SHEETS)])

    # 図1：1枚目の模様と、詰まる円
    lim = 42; fig, ax = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    ax[0].add_patch(Circle((0, 0), full, fc=GRAY, ec=GRAY)); frame(ax[0], lim, f"すき間なく円く詰まる形（式）：半径{tx(full)}マス")
    cells(ax[1], f["x"][0], f["y"][0], fc=BLUE, ec="none"); ax[1].add_patch(Circle((0, 0), full, fill=False, ec=GRAY, lw=2)); ax[1].add_patch(Circle((0, 0), R[0], fill=False, ec=INK, lw=1, ls=":"))
    cells(ax[1], [0], [0], fc=INK, ec="none"); frame(ax[1], lim, f"枝の形（1枚目）：半径{tx(R[0])}マス"); ax[1].set_ylabel("")
    fig.legend(handles=[Patch(fc=GRAY, label="すき間なく円く詰まる形（右の図では円の線だけ）"), Patch(fc=BLUE, label="粒"), Patch(fc=INK, label="始めの粒"), Line2D([], [], color=INK, ls=":", label="いちばん遠い粒までの円")], frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.03))
    fig.suptitle("同じ500個でも、枝の形は遠くまで届く", y=.99, fontsize=13); save(fig, "a3441_sample.png", SRC.format(3441) + f"。1枚目の模様（200枚の平均は{tx(np.mean(R))}マス）。2つは同じ縮尺", y=-.04)

    # 図2：枚ごとの倍率
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); m = out["main"]["times"][0]
    ax.hist(t, bins=np.arange(0, 3.71, .1), color=BLUE, ec="white", lw=.6, label="枝の形（200枚）"); ax.axvline(1, color=GRAY, lw=2.5, label="すき間なく円く詰まる形（式で1倍）"); ax.axvline(m, color=INK, ls=":", lw=1.5, label=f"200枚の平均 {tx(m)}倍")
    ax.set(xlabel="いちばん遠い粒までの半径÷詰まる円の半径（倍）", ylabel="模様の枚数（枚）", xlim=(0, 3.8)); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.27, 1))
    ax.set_title("この場の500個の枝の形は、枚ごとに2.2倍から3.5倍まで振れる"); save(fig, "a3441_by_sheet.png", SRC.format(3441))

    # 図3：粒の数と決まり
    G, K = out["by_grains"], out["rules"]
    rows = [(f"{n}個", G[str(n)]["times"], BLUE) for n in (60, 125, 250, 500)] + [("500個・斜めの隣も入れる", K["斜めの隣も入れる"]["times"], GREEN), ("500個・くっつく割合30%", K["くっつく割合30%"]["times"], HATCH30), ("500個・くっつく割合10%", K["くっつく割合10%"]["times"], ORANGE), ("500個・くっつく割合3%", K["くっつく割合3%"]["times"], HATCH3)]
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); bars(ax, rows); ax.axvline(1, color=GRAY, lw=2.5, zorder=3); ax.set(xlabel="いちばん遠い粒までの半径÷同じ数がすき間なく円く詰まる半径（倍）", xlim=(0, 4.4))
    ax.legend(handles=[Patch(fc=BLUE, label="もとの決まり（100%・上下左右の隣）"), Patch(fc=GREEN, label="斜めの隣も入れる"), Patch(fc=ORANGE, label="くっつく割合を下げる（斜線30%・格子3%）"), Line2D([], [], color=GRAY, lw=2.5, label="詰まる形（式で1倍）")], frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(.4, -.14))
    ax.set_title("何倍かは、粒の数とくっつく決まりで変わる"); save(fig, "a3441_rules.png", SRC.format(3441) + "。200枚の平均。黒い細い線は95%の幅", y=-.13)


if __name__ == "__main__":
    main()
