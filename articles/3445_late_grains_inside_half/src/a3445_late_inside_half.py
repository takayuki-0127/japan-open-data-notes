"""3445 500個の模様で、後から来た100個のうち、いまの半径の半分より内側に着く粒は何%なのか？（枝模様の育て方）

共通の場（場の種3441）を使う。「いまの半径」は、最後の100個が着く前の400個の半径。
決まりを変えた確かめは場面の種3445、作り直しは 344101〜344105。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3441）"
REMAKES = (344101, 344102, 344103, 344104, 344105)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked(f):
    got = rounded(field_check(f))
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def cells(ax, x, y, **k):
    """粒をマス1つ分の四角で塗る"""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    ax.add_collection(PatchCollection([Rectangle((a - .5, b - .5), 1, 1) for a, b in zip(x, y)], **k)); ax.set_aspect("equal")


def places(f, n0, n1):
    """n0 個の時点の半径に対する、n0+1〜n1 個目の着いた所までの距離の割合［枚×粒］"""
    return np.hypot(f["x"][:, n0:n1], f["y"][:, n0:n1]) / far(f, n0)[:, None]


def inside(f, n0=400, n1=500, part=.5):
    """その時点の半径の part 倍より内側に着いた粒の割合（%）を枚ごとに出し、平均と幅にする"""
    return mean_band(100 * (places(f, n0, n1) < part).mean(1))


def main():
    f = grow(); out = checked(f); p = places(f, 400, 500); v = (p < .5).sum(1)
    e = np.hypot(f["x"][:, :400], f["y"][:, :400]) / far(f, 400)[:, None]
    out["radius_400"] = mean_band(far(f, 400)); out["main_pct"] = inside(f); out["first400_pct"] = mean_band(100 * (e < .5).mean(1))
    out["count_total"], out["grains_total"] = int(v.sum()), int(p.size)
    out["within_pct"] = {str(a): inside(f, part=a) for a in (.25, .5, .75, .9)}; out["beyond_pct"] = mean_band(100 * (p > 1).mean(1))
    out["sheets_with_0_pct"] = float(100 * (v == 0).mean()); out["per_sheet_p10_50_90"] = [int(q_inv(v, q)) for q in (.1, .5, .9)]; out["per_sheet_max"] = int(v.max())
    now = f["top"][:, 399:499]                                  # 1個ずつ、その粒が着く直前の半径
    out["radius_each_time_pct"] = mean_band(100 * (np.hypot(f["x"][:, 400:], f["y"][:, 400:]) < .5 * now).mean(1))
    out["by_stage"] = {f"{n + 1}_{n + 100}": inside(f, n, n + 100) for n in (100, 200, 300, 400)}
    way = {"stick_30": {"stick": .3}, "stick_10": {"stick": .1}, "stick_3": {"stick": .03}, "slant": {"slant": True}, "back_3_20": {"back": (3, 20)}}
    out["by_way"] = {k: inside(grow(3445, **w)) for k, w in way.items()}
    out["remake"] = {str(s): inside(grow(s)) for s in REMAKES}
    r = [b[0] for b in out["remake"].values()]; out["remake_range"] = [min(r), max(r)]
    edge = (0, .25, .5, .75, 1.0000001, 99); zone = ("4分の1より内側", "4分の1〜半分", "半分〜4分の3", "4分の3〜半径まで", "いまの半径より外")
    Z = [{"zone": z, "first400_pct": float(100 * ((e >= a) & (e < b)).sum() / e.size), "later100_pct": float(100 * ((p >= a) & (p < b)).sum() / p.size)} for z, a, b in zip(zone, edge, edge[1:])]
    out["by_zone"] = Z; dump(out, "a3445_main.json"); write(DATA / "by_zone.csv", Z)
    write(DATA / "per_sheet.csv", [{"sheet": i + 1, "radius_400": float(far(f, 400)[i]), "later100_inside_half": int(v[i])} for i in range(SHEETS)])
    rows = [("main", out["main_pct"])] + [("grains_" + k, b) for k, b in out["by_stage"].items()] + list(out["by_way"].items()) + [("remake_" + k, b) for k, b in out["remake"].items()]
    write(RES / "by_way.csv", [{"way": k, "inside_half_pct": b[0], "low": b[1], "high": b[2]} for k, b in rows])

    # 図1：1枚目の模様
    fig, ax = plt.subplots(figsize=(6.6, 6.6)); x, y = f["x"][0], f["y"][0]; R = far(f, 400)[0]
    cells(ax, x[:400], y[:400], facecolor=BLUE, edgecolor="none"); cells(ax, x[400:], y[400:], facecolor=LIGHT, edgecolor=INK, lw=.6)
    a = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R / 2 * np.cos(a), R / 2 * np.sin(a), color=INK, lw=1.3, ls=":", label="いまの半径の半分"); ax.plot(R * np.cos(a), R * np.sin(a), color=INK, lw=.9, label="いまの半径（400個の時点）")
    m = max(R, far(f, 500)[0]) + 2; ax.set(xlim=(-m, m), ylim=(-m, m), xticks=[], yticks=[]); ax.spines[:].set_visible(False)
    h, l = ax.get_legend_handles_labels()
    ax.legend([Patch(facecolor=BLUE), Patch(facecolor=LIGHT, edgecolor=INK), Patch(facecolor=INK)] + h, ["前からある400個", "後から来た100個", "始めの粒"] + l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, 0), fontsize=10)
    cells(ax, [0], [0], facecolor=INK, edgecolor="none"); ax.set_title(f"1枚目の模様では{v[0]}個が半分より内側（200枚の平均は{t(v.mean(), 2)}個）"); save(fig, "a3445_first_sheet.png", SRC + "。くっつく割合100%、上下左右の隣、1点から", y=-.06)

    # 図2：着いた所の内わけ
    fig, ax = plt.subplots(figsize=(9.5, 4.9)); g = np.arange(5)
    for d, k, c, w in ((-.2, "first400_pct", BLUE, "前からある400個"), (.2, "later100_pct", LIGHT, "後から来た100個")):
        ax.bar(g + d, [z[k] for z in Z], width=.38, color=c, edgecolor=INK if c == LIGHT else c, lw=.7, label=w)
        for i, z in enumerate(Z): ax.text(i + d, z[k] + .8, t(z[k], 2) + "%", ha="center", fontsize=9.5)
    ax.axvline(1.5, color=INK, ls=":", lw=1.3); ax.text(1.46, 53, "ここまでが半分より内側", ha="right", fontsize=10)
    ax.set_xticks(g, zone, fontsize=10); ax.set(ylim=(0, 58), ylabel="粒の割合（%）", xlabel="いまの半径（400個の時点）に対する位置"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("半分より内側に、前の粒は半分以上、後から来た粒は1割に届かない"); save(fig, "a3445_by_zone.png", SRC + "。200枚の合計")

    # 図3：決まりと粒の数を変える
    fig, ax = plt.subplots(figsize=(9.5, 5.1)); L = dict(color=LIGHT, edgecolor=INK, lw=.8); hollow = dict(color="white", edgecolor=ORANGE, lw=1.2)
    S, W = out["by_stage"], out["by_way"]
    bars = [("101〜200\n個目", S["101_200"], L), ("201〜300\n個目", S["201_300"], L), ("301〜400\n個目", S["301_400"], L), ("401〜500\n個目（主）", S["401_500"], L),
            ("割合\n30%", W["stick_30"], dict(hollow, hatch="//")), ("割合\n10%", W["stick_10"], dict(color=ORANGE)), ("割合\n3%", W["stick_3"], dict(hollow, hatch="xx")), ("斜めの隣\nも入れる", W["slant"], dict(color=GREEN))]
    for i, (n, b, k) in enumerate(bars):
        ax.bar(i, b[0], width=.62, **k); ax.vlines(i, b[1], b[2], color=INK, lw=1.4); ax.text(i, b[2] + .15, t(b[0], 2) + "%", ha="center", fontsize=10)
    ax.axvline(3.5, color=GRAY, lw=.8); ax.text(1.5, 11.1, "もとの決まりで、粒の数を変える", ha="center", fontsize=10); ax.text(5.5, 11.1, "決まりを変える（401〜500個目）", ha="center", fontsize=10)
    ax.set_xticks(range(8), [b[0] for b in bars], fontsize=10); ax.set(ylim=(0, 11.8), ylabel="その時点の半径の半分より内側に着いた割合（%）")
    ax.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="後から来た100個（もとの決まり）"), Patch(facecolor=ORANGE, label="くっつく割合を下げた"), Patch(facecolor=GREEN, label="斜めの隣も入れた")], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=10)
    ax.set_title("数えた範囲では、どの決まりでも1割に届かない"); save(fig, "a3445_by_way.png", "出典：作成者が置いた架空の場（乱数の種 3441。右の4本は 3445）。棒の先の細い線は95%の幅", y=-.08)


if __name__ == "__main__":
    main()
