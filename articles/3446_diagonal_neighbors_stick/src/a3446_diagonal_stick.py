"""3446 斜めの隣でもくっつく決まりにすると、同じ300個の模様の半径は何%広がり、枝の先の数は増えるのか、減るのか、何倍になるのか？（枝模様の育て方）

ふつうの側は共通の場（場の種3441）の始めの300個、斜めの側は場面の種3446で300個。歩く向きはどちらも上下左右の4つ。
枝の先は、それぞれのくっつく決まりと同じ隣で数える。作り直しは 344101〜344105 と、それぞれに50を足した種。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3441 と 3446）"
N = 300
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


def wider(g, f, fn=far, n=N):
    """g の側が f の側より何%大きいか（別々に育てた模様どうし）"""
    return [100 * (v - 1) for v in ratio_band(fn(g, n), fn(f, n), False)]


def compare(f, g, n=N):
    """半径の広がりと、枝の先（それぞれのくっつく決まりと同じ隣で数える）"""
    a, b = tips(f, n), tips(g, n, True)
    return {"radius": [mean_band(far(f, n)), mean_band(far(g, n))], "wider_pct": wider(g, f, n=n), "tips": [mean_band(a), mean_band(b)], "tips_times": ratio_band(b, a, False)}


def main():
    f = grow(); out = checked(f); g = grow(3446, grains=N, slant=True); out["main"] = compare(f, g); out["mean_away_wider_pct"] = wider(g, f, mean_away)
    f4, f8, g4, g8 = tips(f, N), tips(f, N, True), tips(g, N), tips(g, N, True)
    out["by_count"] = {k: {"plain": mean_band(a), "slant": mean_band(b), "times": ratio_band(b, a, False)} for k, a, b in (("own_rule", f4, g8), ("both_4", f4, g4), ("both_8", f8, g8))}
    alone = np.array([(neighbors(x, y) == 0).sum() for x, y in zip(g["x"], g["y"])]); out["slant_no_4_neighbor"] = mean_band(alone)
    out["by_grains"] = {str(n): compare(f, g, n) for n in (100, 200, 300)}
    out["stick_10"] = compare(grow(3446, grains=N, stick=.1), grow(3446, grains=N, stick=.1, slant=True))
    out["remake"] = {str(s): compare(grow(s, grains=N), grow(s + 50, grains=N, slant=True)) for s in REMAKES}
    for k in ("wider_pct", "tips_times"):
        r = [b[k][0] for b in out["remake"].values()]; out["remake_range_" + k] = [min(r), max(r)]
    dump(out, "a3446_main.json")
    rows = [("grains_" + k, r) for k, r in out["by_grains"].items()] + [("stick_10", out["stick_10"])] + [("remake_" + k, r) for k, r in out["remake"].items()]
    write(RES / "by_way.csv", [{"way": k, "radius_plain": r["radius"][0][0], "radius_slant": r["radius"][1][0], "wider_pct": r["wider_pct"][0], "wider_low": r["wider_pct"][1], "wider_high": r["wider_pct"][2],
                                "tips_plain": r["tips"][0][0], "tips_slant": r["tips"][1][0], "tips_times": r["tips_times"][0], "tips_low": r["tips_times"][1], "tips_high": r["tips_times"][2]} for k, r in rows])
    write(DATA / "per_sheet.csv", [{"sheet": i + 1, "radius_plain": float(far(f, N)[i]), "radius_slant": float(far(g, N)[i]), "tips_plain_4": int(f4[i]), "tips_plain_8": int(f8[i]), "tips_slant_4": int(g4[i]), "tips_slant_8": int(g8[i])} for i in range(SHEETS)])

    P, Q = dict(color=BLUE, width=.36), dict(color=GREEN, width=.36)
    two = [Patch(facecolor=BLUE, label="上下左右の隣だけ"), Patch(facecolor=GREEN, label="斜めの隣も入れた")]
    # 図1：1枚目どうし
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.4)); m = max(far(f, N)[0], far(g, N)[0]) + 2
    for p, z, c, w, n in ((ax[0], f, BLUE, "上下左右の隣だけでくっつく", f4[0]), (ax[1], g, GREEN, "斜めの隣でもくっつく", g8[0])):
        cells(p, z["x"][0, :N], z["y"][0, :N], facecolor=c, edgecolor="none"); cells(p, [0], [0], facecolor=INK, edgecolor="none")
        p.set(xlim=(-m, m), ylim=(-m, m), xticks=[], yticks=[]); p.spines[:].set_color(GRAY); p.spines[:].set_visible(True); p.set_title(f"{w}\n半径{t(far(z, N)[0])}マス、枝の先{n}個", fontsize=11.5)
    fig.legend(handles=two + [Patch(facecolor=INK, label="始めの粒")], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.03)); fig.suptitle(f"1枚目の模様（300個、同じ縮尺。200枚の平均では、半径は{t(out['main']['wider_pct'][0])}%広がる）", y=1.0); fig.tight_layout()
    save(fig, "a3446_first_sheets.png", SRC + "。くっつく割合100%、1点から、歩く向きは4つ", y=-.04)

    # 図2：枝の先の数え方3通り
    fig, ax = plt.subplots(figsize=(9.5, 5)); names = {"own_rule": "それぞれの決まりと\n同じ隣（主）", "both_4": "どちらも\n上下左右の4つ", "both_8": "どちらも\n斜めも入れた8つ"}
    for i, (k, w) in enumerate(names.items()):
        r = out["by_count"][k]
        for d, z, o in ((-.19, "plain", P), (.19, "slant", Q)):
            b = r[z]; ax.bar(i + d, b[0], **o); ax.vlines(i + d, b[1], b[2], color=INK, lw=1.4); ax.text(i + d, b[2] + 1.5, t(b[0], 2), ha="center", fontsize=10.5)
    ax.set_xticks(range(3), [f"{w}\n{t(out['by_count'][k]['times'][0], 2)}倍" for k, w in names.items()]); ax.set(ylim=(0, 128), ylabel="枝の先の数（300個のうち）"); ax.legend(handles=two, frameon=False, loc="upper right")
    ax.set_title("枝の先の倍率は、どの隣を見て数えるかで0.99倍にも3.73倍にもなる"); save(fig, "a3446_tips_by_count.png", SRC + "。200枚の平均。棒の先の細い線は95%の幅")

    # 図3：粒の数とくっつく割合を変える
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.8)); R = [("100個", out["by_grains"]["100"]), ("200個", out["by_grains"]["200"]), ("300個\n（主）", out["by_grains"]["300"]), ("300個\n割合10%どうし", out["stick_10"])]
    for p, k, u, nd, top, tl in ((ax[0], "wider_pct", "%", 1, 46, "半径の広がり"), (ax[1], "tips_times", "倍", 2, 1.25, "枝の先の倍率")):
        for i, (w, r) in enumerate(R):
            b = r[k]; p.bar(i, b[0], width=.6, color=ORANGE if i == 3 else GREEN); p.vlines(i, b[1], b[2], color=INK, lw=1.4); p.text(i, b[2] + top * .015, t(b[0], nd) + u, ha="center", fontsize=10.5)
        p.set_xticks(range(4), [w for w, _ in R], fontsize=10); p.set_ylim(0, top); p.set_title(tl, fontsize=12)
    ax[1].axhline(1, color=INK, ls=":", lw=1.2, label="1倍（変わらない）"); ax[0].set_ylabel("上下左右だけの模様より広い分（%）"); ax[1].set_ylabel("上下左右だけの模様の何倍か（倍）")
    fig.legend(handles=[Patch(facecolor=GREEN, label="くっつく割合100%"), Patch(facecolor=ORANGE, label="くっつく割合10%")] + ax[1].get_legend_handles_labels()[0], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.suptitle("半径はどれも3割あまり広がり、枝の先は、割合10%どうしなら減る", fontsize=13); fig.tight_layout(); save(fig, "a3446_grains_and_stick.png", SRC + "。棒の先の細い線は95%の幅", y=-.06)


if __name__ == "__main__":
    main()
