"""3442 粒を250個から1,000個に4倍にすると、いちばん遠い粒までの半径は、すき間なく詰まる形の2倍に対して何倍になるのか？（枝模様の育て方）

共通の場（場の種3441）を1,000個まで延ばして育て、250個のときの半径と1,000個のときの半径を同じ模様で比べる。
決まりを変えた確かめは、種3442で育てる。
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


def grown(f, a, b, measure=far):
    """粒を a 個から b 個にしたときの半径と倍率、詰まる形の倍率（√(b÷a)）に対する倍率"""
    u, v = measure(f, a), measure(f, b); s = np.sqrt(b / a); r = ratio_band(v, u)
    return {"before": mean_band(u), "after": mean_band(v), "times": r, "full_times": float(s), "against_full": [z / s for z in r]}


def main():
    f = grow(grains=1000); head = grow()
    out = {"field_check": checked(head), "same_first_500": bool((f["x"][:, :500] == head["x"]).all() and (f["y"][:, :500] == head["y"]).all())}
    a, b = far(f, 250), far(f, 1000); v = b / a
    out["main"] = grown(f, 250, 1000); out["formula"] = {str(n): full_radius(n) for n in (250, 500, 1000)}
    out["sheets"] = {"times": spread(v), "against_full": spread(v / 2), "two_or_less_pct": share_band(v <= 2)}
    out["steps"] = {"250→500": grown(f, 250, 500), "500→1000": grown(f, 500, 1000), "125→500": grown(f, 125, 500)}
    out["mean_distance"] = grown(f, 250, 1000, mean_away)
    out["rules"] = {k: grown(grow(3442, grains=1000, **p), 250, 1000) for k, p in {"くっつく割合10%": dict(stick=.1), "くっつく割合3%": dict(stick=.03), "斜めの隣も入れる": dict(slant=True)}.items()}
    out["remake"] = [{"seed": s, **grown(grow(s, grains=1000), 250, 1000)} for s in REMAKES]
    dump(out, "a3442_main.json")
    rows = [("もとの決まり・250→1000個", out["main"])] + [(f"もとの決まり・{k}個", z) for k, z in out["steps"].items()] + [("真ん中からの距離の平均・250→1000個", out["mean_distance"])] + [(f"{k}・250→1000個", z) for k, z in out["rules"].items()] + [(f"作り直し {z['seed']}・250→1000個", z) for z in out["remake"]]
    write(RES / "sweeps.csv", [{"setting": k, "before": z["before"][0], "after": z["after"][0], "times": z["times"][0], "full_times": z["full_times"], "against_full": z["against_full"][0], "low": z["against_full"][1], "high": z["against_full"][2]} for k, z in rows])
    write(DATA / "sheets.csv", [{"sheet": i + 1, "radius_250": a[i], "radius_1000": b[i], "times": v[i]} for i in range(SHEETS)])

    # 図1：1枚目の250個と1,000個
    lim = 66; fig, ax = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for p, n, r in ((ax[0], 250, a[0]), (ax[1], 1000, b[0])):
        cells(p, f["x"][0, :n], f["y"][0, :n], fc=BLUE, ec="none"); cells(p, [0], [0], fc=INK, ec="none"); p.add_patch(Circle((0, 0), full_radius(n), fill=False, ec=GRAY, lw=2)); p.add_patch(Circle((0, 0), r, fill=False, ec=INK, lw=1, ls=":"))
        frame(p, lim, f"{n:,}個：枝の形{tx(r)}マス、詰まる形{tx(full_radius(n))}マス")
    ax[1].set_ylabel("")
    fig.legend(handles=[Patch(fc=BLUE, label="粒"), Patch(fc=INK, label="始めの粒"), Line2D([], [], color=GRAY, lw=2, label="すき間なく円く詰まる形（式）"), Line2D([], [], color=INK, ls=":", label="いちばん遠い粒までの円")], frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.03))
    fig.suptitle(f"同じ模様を250個から1,000個まで育てる（この1枚の半径は{tx(v[0])}倍、200枚の平均では{tx(out['main']['times'][0])}倍）", y=.99, fontsize=13); save(fig, "a3442_sample.png", SRC.format(3441) + "。1枚目の模様。2つは同じ縮尺", y=-.04)

    # 図2：枚ごとの倍率
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); e = np.arange(0, 3.61, .1); m = out["main"]["times"][0]
    ax.hist(v, bins=e, color=BLUE, ec="white", lw=.6, label="枝の形（200枚）"); ax.axvline(2, color=GRAY, lw=2.5, label="すき間なく詰まる形（式で2倍）"); ax.axvline(m, color=INK, ls=":", lw=1.5, label=f"平均どうしの割り算 {tx(m)}倍")
    ax.set(xlabel="1,000個の半径÷250個の半径（倍）", ylabel="模様の枚数（枚）", xlim=(0, 3.5)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"この場の平均は2倍を超えるが、2倍以下の模様も{tx(out['sheets']['two_or_less_pct'][0], 0)}%ある"); save(fig, "a3442_by_sheet.png", SRC.format(3441))

    # 図3：決まりを変える
    K = out["rules"]; rows = [("もとの決まり", out["main"]["times"], BLUE), ("斜めの隣も入れる", K["斜めの隣も入れる"]["times"], GREEN), ("くっつく割合10%", K["くっつく割合10%"]["times"], ORANGE), ("くっつく割合3%", K["くっつく割合3%"]["times"], HATCH3)]
    fig, ax = plt.subplots(figsize=(8.6, 3.6)); bars(ax, rows); ax.axvline(2, color=GRAY, lw=2.5, zorder=1.5); ax.set(xlabel="1,000個の半径÷250個の半径（倍）", xlim=(0, 2.7))
    ax.legend(handles=[Patch(fc=BLUE, label="もとの決まり（100%・上下左右の隣）"), Patch(fc=GREEN, label="斜めの隣も入れる"), Patch(fc=ORANGE, label="くっつく割合を下げる（格子3%）"), Line2D([], [], color=GRAY, lw=2.5, label="詰まる形（式で2倍）")], frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(.42, -.18))
    ax.set_title("この場では、くっつく割合を3%まで下げると詰まる形の2倍とほぼ同じになる"); save(fig, "a3442_rules.png", SRC.format("3441。もとの決まりのほかは 3442") + "。200枚の平均どうしの割り算。黒い細い線は95%の幅", y=-.2)


if __name__ == "__main__":
    main()
