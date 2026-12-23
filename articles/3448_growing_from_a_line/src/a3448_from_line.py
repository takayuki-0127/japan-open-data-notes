"""3448 長さ100マスの線から育てると、粒が250個から500個に倍になったとき、いちばん高い枝の高さも2倍になるのか、何倍なのか？（枝模様の育て方）

線は長さ100マスで、左右の端がつながる（右の端から出ると左の端に入る）。線のマスは粒の数に入れない。
高さ＝線から何マス目か（線のすぐ上が1）。場面の種3448。作り直しは 344101〜344105。1点から育てた比べは共通の場（場の種3441）。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3448）"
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


def high(f, n):
    """始めの n 個の、いちばん高い枝の高さ（端のある線では、線の上と下の高い方）"""
    return np.abs(f["y"][:, :n]).max(1)


def step(f, a=250, b=500, fn=high):
    """粒が a 個のときと b 個のときの高さと、何倍か"""
    u, v = fn(f, a), fn(f, b); return {"at": [mean_band(u), mean_band(v)], "times": ratio_band(v, u)}


def main():
    z = grow(); out = checked(z); out["dot_radius"] = step(z, fn=far)
    f = grow(3448, start="line", grains=1000); out["main"] = step(f); v = high(f, 500) / high(f, 250)
    out["per_sheet_p10_50_90"] = [float(q_inv(v, q)) for q in (.1, .5, .9)]; out["sheets_under_2_pct"] = float(100 * (v < 2).mean())
    out["by_step"] = {f"{a}_{b}": step(f, a, b) for a, b in ((60, 125), (125, 250), (250, 500), (500, 1000))}
    out["mean_height"] = step(f, fn=lambda f, n: f["y"][:, :n].mean(1))
    way = {"size_50": {"size": 50}, "size_200": {"size": 200}, "stick_10": {"stick": .1}, "slant": {"slant": True}, "back_3_20": {"back": (3, 20)}}
    out["by_way"] = {k: step(grow(3448, start="line", **w)) for k, w in way.items()}; g = grow(3448, start="open"); out["by_way"]["open"] = step(g)
    out["open_outside_line_pct"] = mean_band(100 * ((g["x"] < -50) | (g["x"] >= 50)).mean(1)); out["open_below_pct"] = mean_band(100 * (g["y"] < 0).mean(1))
    out["remake"] = {str(s): step(grow(s, start="line")) for s in REMAKES}; r = [b["times"][0] for b in out["remake"].values()]; out["remake_range"] = [min(r), max(r)]
    dump(out, "a3448_main.json")
    rows = [("grains_" + k, b) for k, b in out["by_step"].items()] + list(out["by_way"].items()) + [("dot_radius", out["dot_radius"])] + [("remake_" + k, b) for k, b in out["remake"].items()]
    write(RES / "by_way.csv", [{"way": k, "before": b["at"][0][0], "after": b["at"][1][0], "times": b["times"][0], "times_low": b["times"][1], "times_high": b["times"][2]} for k, b in rows])
    write(DATA / "height_by_grains.csv", [{"grains": n, "height_mean": mean_band(high(f, n))[0], "low": mean_band(high(f, n))[1], "high": mean_band(high(f, n))[2]} for n in range(50, 1001, 50)])

    # 図1：1枚目どうし
    fig, ax = plt.subplots(2, 1, figsize=(9.5, 6.2), gridspec_kw={"height_ratios": (1, 1.15)}); x = f["x"][0, :500] - 50; h = high(f, 500)[0]; o = high(g, 500)[0]
    for p, u, w, tl, lim in ((ax[0], x, f["y"][0, :500], f"左右の端がつながる線：250個で高さ{high(f, 250)[0]}マス、500個で{h}マス", (-3, h + 3)), (ax[1], g["x"][0], g["y"][0], f"端のある線：250個で高さ{high(g, 250)[0]}マス、500個で{o}マス", (g["y"][0].min() - 3, g["y"][0].max() + 3))):
        cells(p, u[:250], w[:250], facecolor=BROWN, edgecolor="none"); cells(p, u[250:], w[250:], facecolor=LIGHT, edgecolor=INK, lw=.5); cells(p, np.arange(-50, 50), np.zeros(100), facecolor=INK, edgecolor="none")
        p.set(xlim=(-78, 78), ylim=lim, xticks=[], yticks=[]); p.spines[:].set_visible(False); p.set_title(tl, fontsize=11.5)
    fig.legend(handles=[Patch(facecolor=INK, label="始めの線（100マス）"), Patch(facecolor=BROWN, label="始めの250個"), Patch(facecolor=LIGHT, edgecolor=INK, label="後の250個")], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.03))
    fig.suptitle(f"1枚目の模様（同じ縮尺。200枚の平均では、上が{t(out['main']['times'][0], 2)}倍、下が{t(out['by_way']['open']['times'][0], 2)}倍）", y=1.0, fontsize=12.5); fig.tight_layout(); save(fig, "a3448_first_sheets.png", SRC + "。くっつく割合100%、上下左右の隣", y=-.04)

    # 図2：粒が倍になるごとの高さ
    fig, ax = plt.subplots(figsize=(9.5, 4.9)); G = (125, 250, 500, 1000); H = [mean_band(high(f, n)) for n in G]
    for i, b in enumerate(H):
        ax.bar(i, b[0], width=.5, color=BROWN, label="いちばん高い枝の高さ" if i == 0 else None); ax.vlines(i, b[1], b[2], color=INK, lw=1.4); ax.text(i, b[2] + 1.5, t(b[0], 2) + "マス", ha="center", fontsize=10.5)
        if i:
            ax.hlines(2 * H[i - 1][0], i - .33, i + .33, color=GRAY, lw=2.4, label="1つ前の高さの2倍" if i == 1 else None); ax.text(i - .5, b[0] * .5 + 9, t(b[0] / H[i - 1][0], 2) + "倍→", ha="center", fontsize=10.5)
    ax.set_xticks(range(4), [f"{n:,}個" for n in G]); ax.set(ylim=(0, 100), ylabel="高さ（マス）", xlabel="粒の数（線のマスは入れない）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("粒が少ないうちは2倍に届かず、250個からは2倍を少し超える")
    save(fig, "a3448_height_by_grains.png", SRC + "。長さ100マスの、端がつながる線。棒の先の細い線は95%の幅")

    # 図3：置き方を変える
    fig, ax = plt.subplots(figsize=(10, 5)); W = out["by_way"]
    bars = [("長さ100\n（主）", out["main"], dict(color=BROWN)), ("長さ50", W["size_50"], dict(color=BROWN)), ("長さ200", W["size_200"], dict(color=BROWN)), ("割合10%", W["stick_10"], dict(color=ORANGE)), ("斜めの隣\nも入れる", W["slant"], dict(color=GREEN)),
            ("端のある線", W["open"], dict(color="white", edgecolor=BROWN, lw=1.4)), ("1点から\n（半径）", out["dot_radius"], dict(color=BLUE))]
    for i, (w, r, k) in enumerate(bars):
        b = r["times"]; ax.bar(i, b[0], width=.6, **k); ax.vlines(i, b[1], b[2], color=INK, lw=1.4); ax.text(i, max(b[2], 2 if 1.75 < b[2] < 2 else 0) + .04, t(b[0], 2) + "倍", ha="center", fontsize=10.5)
    ax.axhline(2, color=INK, ls=":", lw=1.3, label="2倍"); ax.set_xticks(range(7), [b[0] for b in bars], fontsize=10); ax.set(ylim=(0, 2.6), ylabel="250個→500個で何倍になるか（倍）")
    ax.legend(handles=ax.get_legend_handles_labels()[0] + [Patch(facecolor=BROWN, label="端がつながる線"), Patch(facecolor="white", edgecolor=BROWN, label="端のある線"), Patch(facecolor=ORANGE, label="くっつく割合10%"), Patch(facecolor=GREEN, label="斜めの隣も入れた"), Patch(facecolor=BLUE, label="1点から")], frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(.5, -.13), fontsize=9.5, columnspacing=1.2)
    ax.set_title("2倍を超えるか届かないかは、線の長さと端の決まりで変わる"); save(fig, "a3448_by_way.png", "出典：作成者が置いた架空の場（乱数の種 3448。1点からは 3441）。棒の先の細い線は95%の幅", y=-.08)


if __name__ == "__main__":
    main()
