"""3452 1個の粒がくっつくまでに歩く歩数は、125個目のあたりと500個目のあたりとで何倍違うのか？（枝模様の育て方）

116〜135個目と481〜500個目の歩数を枚ごとに平均して比べる。粒を出す円が模様と一緒に広がる場と、大きさを固定した場を並べ、
やり直す円の大きさ、くっつく決まりを変えた場合、作り直し5通りも比べる。
"""
import json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (grow, far, mean_band, ratio_band, field_check, rounded, round_half_up, save, FIELD_EXPECTED, RES, DATA,
                    BLUE, ORANGE, GREEN, INK)

SRC = "出典：作成者が置いた架空の枝模様（記事3452。乱数の種 3441、決まりを変えた分は 3452）"
SEED = 3452
REMAKE = [344101, 344102, 344103, 344104, 344105]


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def check_field(f=None):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, at, bands, faces, edges=None, hatches=None, width=0.6, nd=1, gap=0.02, unit=""):
    """棒と95%の幅と値"""
    high = max(b[2] for b in bands)
    for i, (p, b) in enumerate(zip(at, bands)):
        ax.bar(p, b[0], width, color=faces[i], edgecolor=(edges or faces)[i], linewidth=1.2, hatch=(hatches or [None] * len(bands))[i])
        ax.errorbar(p, b[0], yerr=[[b[0] - b[1]], [b[2] - b[0]]], color=INK, lw=1, capsize=3)
        ax.text(p, b[2] + high * gap, show(b[0], nd) + unit, ha="center", va="bottom", fontsize=9)


def two(f):
    """枚ごとの、116〜135個目と481〜500個目の歩数の平均"""
    s = f["steps"]
    return s[:, 115:135].mean(1), s[:, 480:500].mean(1)


def one(name, f):
    a, b = two(f)
    return {"name": name, "early": mean_band(a), "late": mean_band(b), "times": ratio_band(b, a), "radius_125": far(f, 125).mean(),
            "radius_490": far(f, 490).mean(), "radius_500": far(f, 500).mean(), "radius_500_max": far(f, 500).max()}


def main():
    t0 = time.time()
    f = grow(); out = {"field_check": check_field(f)}; s = f["steps"]
    mid = np.median(s[:, 115:135]), np.median(s[:, 480:500])
    out["main"] = {**one("main", f), "median_early": mid[0], "median_late": mid[1], "median_times": mid[1] / mid[0],
                   "wide_window_times": ratio_band(s[:, 450:].mean(1), s[:, 100:150].mean(1)),
                   "radius_squared_times": (far(f, 490) ** 2).mean() / (far(f, 125) ** 2).mean(),
                   "again_early": f["again"][:, 115:135].mean(), "again_late": f["again"][:, 480:500].mean()}
    rows = [one("main", f)]; keep = {"main": s}
    for name, k in (("fixed60", {"out_fixed": 60}), ("fixed50", {"out_fixed": 50}), ("fixed60_back80", {"out_fixed": 60, "back": (1, 20)}),
                    ("back1.2+10", {"back": (1.2, 10)}), ("back3+20", {"back": (3, 20)}), ("stick10", {"stick": .1}), ("slant", {"slant": True})):
        g = grow(SEED, **k); rows.append(one(name, g)); keep[name] = g["steps"]
        print(name, round(time.time() - t0, 1), flush=True)
    out["variants"] = {r["name"]: r for r in rows}
    again = []
    for z in REMAKE:
        a, b = two(grow(z)); again.append({"seed": z, "early": a.mean(), "late": b.mean(), "times": b.mean() / a.mean()})
    out["remake"] = [min(r["times"] for r in again), max(r["times"] for r in again)]
    with open(RES / "a3452_main.json", "w", encoding="utf-8") as w:
        json.dump(r4(out), w, ensure_ascii=False, indent=1)
    write_csv(RES / "variants.csv", [{"name": r["name"], **{f"{k}{e}": r[k][i] for k in ("early", "late", "times") for i, e in enumerate(("", "_low", "_high"))},
                                      "radius_125": r["radius_125"], "radius_490": r["radius_490"], "radius_500": r["radius_500"], "radius_500_max": r["radius_500_max"]} for r in rows])
    write_csv(RES / "remake.csv", again)
    cut = [(i, i + 20) for i in range(21, 501, 20)]
    line = [{"from": i, "to": j - 1, "moving": keep["main"][:, i - 1:j - 1].mean(), "fixed60": keep["fixed60"][:, i - 1:j - 1].mean()} for i, j in cut]
    write_csv(DATA / "steps_by_order.csv", line)
    v = out["variants"]

    # 図1：出し方で向きが逆になる
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for ax, n, face, edge, name in ((axes[0], "main", BLUE, BLUE, "出す円が模様と一緒に広がる\n（半径＋5）"), (axes[1], "fixed60", "white", INK, "出す円の半径を60マスに固定")):
        r = v[n]; bars(ax, [0, 1], [r["early"], r["late"]], [face] * 2, [edge] * 2, width=.5, nd=0, unit="歩")
        ax.set_xticks([0, 1], ["125個目のあたり\n（116〜135個目）", "500個目のあたり\n（481〜500個目）"]); ax.set_ylim(0, max(r["early"][2], r["late"][2]) * 1.15)
        ax.set_ylabel("1個の歩数（200枚の平均）"); ax.set_title(f"{name}：{show(r['times'][0])}倍", fontsize=11.5)
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    fig.legend(handles=[Patch(color=BLUE, label="一緒に広がる円から出す"), Patch(facecolor="white", edgecolor=INK, label="固定した円から出す"), Line2D([], [], color=INK, lw=1, label="95%の幅")],
               loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("後の粒の歩数が増えるか減るかは、粒の出し方で変わる（縦の目盛りは左右で違う）", y=1.0, fontsize=12.5); fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, "a3452_two_ways.png", SRC)

    # 図2：何個目かと歩数
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3)); at = [(r["from"] + r["to"]) / 2 for r in line]
    for ax, k, c, face, name in ((axes[0], "moving", BLUE, BLUE, "一緒に広がる円から出す"), (axes[1], "fixed60", INK, "white", "半径60マスに固定した円から出す")):
        ax.plot(at, [r[k] for r in line], "-o", color=c, mfc=face, ms=5, lw=1.4, label="20個ずつの平均"); ax.set_ylim(0, None); ax.set_xlim(0, 510)
        ax.set_xlabel("くっついた順の何個目か"); ax.set_ylabel("1個の歩数（200枚の平均）"); ax.set_title(name, fontsize=11.5); ax.legend(frameon=False, fontsize=9)
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    fig.suptitle("粒が増えるにつれての歩数（縦の目盛りは左右で違う）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3452_by_order.png", SRC)

    # 図3：決まりごとの倍率
    names = [("main", "主な場（出す円は半径＋5、やり直す円は×2＋20）", BLUE, BLUE), ("back1.2+10", "やり直す円を×1.2＋10に狭める", BLUE, BLUE), ("back3+20", "やり直す円を×3＋20に広げる", BLUE, BLUE),
             ("stick10", "くっつく割合10%", ORANGE, ORANGE), ("slant", "斜めの隣でもくっつく", GREEN, GREEN),
             ("fixed60", "出す円を60に固定（やり直す円は140）", "white", INK), ("fixed60_back80", "出す円を60に固定（やり直す円は80）", "white", INK), ("fixed50", "出す円を50に固定（やり直す円は120）", "white", INK)]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    for i, (n, _, face, edge) in enumerate(names):
        z = v[n]["times"]; ax.barh(i, z[0], .6, color=face, edgecolor=edge, linewidth=1.2)
        ax.errorbar(z[0], i, xerr=[[z[0] - z[1]], [z[2] - z[0]]], color=INK, lw=1, capsize=3); ax.text(z[2] + .05, i, f"{show(z[0])}倍", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, ls=":", lw=1.3); ax.set_yticks(range(len(names)), [n[1] for n in names]); ax.invert_yaxis(); ax.set_xlim(0, 3.4)
    ax.set_xlabel("500個目のあたりの歩数÷125個目のあたりの歩数（倍）")
    ax.legend(handles=[Patch(color=BLUE, label="出す円が一緒に広がる"), Patch(color=ORANGE, label="割合10%"), Patch(color=GREEN, label="斜めの隣も"), Patch(facecolor="white", edgecolor=INK, label="出す円を固定"),
                       Line2D([], [], color=INK, ls=":", label="1倍（同じ歩数）"), Line2D([], [], color=INK, lw=1, label="95%の幅")],
              frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.3, -.14), ncol=6, columnspacing=1.2)
    ax.set_title("粒を出す円を固定した置き方だけ、1倍を下回る")
    save(fig, "a3452_by_rule.png", SRC, y=-.09)
    print("done", round(time.time() - t0, 1), "cpu", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
