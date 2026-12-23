"""3338 直径が3分の1の小さい粒とまざった粒で、大きい粒の個数の割合を5%・25%・50%と変えると、粒の占める割合は何ポイント動き、いちばん詰まるのはどこなのか？（粒の詰まり方）

共通の場（場の種3333）の乱数から大小の粒の列を作る。面積の合計は、どの割合でも直径1の粒100個分にそろえる。場面の乱数は使わない。
"""
import csv
import json
import math
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (REPS, FIELD_SEED, FIELD_EXPECTED, GRAINS_MAX, LOWEST, ABOVE, ROLL, RES, DATA, GREEN, ORANGE, PURPLE, INK,
                    draws, mixed_size, pack, worst_overlap, fill_share, mean_band, share_band, field_check, rounded, save)

SRC = "出典：作成者が置いた架空の容器と粒（乱数の種 3333）。平らな（2次元の）容器の値"
REMAKE = (333301, 333302, 333303, 333304, 333305)
THREE = (0.05, 0.25, 0.5)
MORE = (0.1, 0.2, 0.3, 0.4, 0.6, 0.75, 0.9, 1.0)
THIRD = 1 / 3


def grains_for(p, small, base):
    """面積の合計を、直径1の粒 base 個分とそろえた粒の数"""
    return int(math.floor(base / (p + (1 - p) * small ** 2) + 0.5))


def one(p, small=THIRD, W=5.0, base=100, mode=LOWEST, seed=FIELD_SEED, check=False, keep=None, uneven=0.0):
    """uneven：同じ大きさの粒がちょうど同じにならないよう、直径を±uneven の割合だけずらす（0なら ずらさない）"""
    n = grains_for(p, small, base); assert n <= GRAINS_MAX
    u, v, x = draws(seed, REPS, n); D = mixed_size(v, p, small) * (1 + uneven * (2 * u - 1)); X, Y = pack(D, x, W, mode); a = fill_share(Y, D, W)
    r = {"grains": n, "area_share_of_big_pct": 100 * p / (p + (1 - p) * small ** 2), "fill_pct": mean_band(a), "sway": float(a.std(ddof=1)),
         "fill_to_top_pct": float(fill_share(Y, D, W, 1).mean())}
    if check:
        r["worst_overlap"] = worst_overlap(X, Y, D, W)
    if keep is not None:
        keep += [[key(p), i + 1, "%.6f" % d, "%.6f" % s, "%.6f" % t] for i, (d, s, t) in enumerate(zip(D[0], X[0], Y[0]))]
    return r, a


def key(p):
    return "%g" % (100 * p)


def group(ps, extra=(), check=False, keep=None, **k):
    """割合ごとの値と、5・25・50%どうしの差"""
    q = {p: one(p, check=check, keep=keep if p in THREE else None, **k) for p in tuple(ps) + tuple(extra)}
    r = {"by_share": {key(p): q[p][0] for p in sorted(q)}}
    for a, b in ((0.25, 0.05), (0.5, 0.05), (0.5, 0.25)):
        d = q[a][1] - q[b][1]
        r["diff_%s_%s" % (key(a), key(b))] = {"point": mean_band(d), "runs_first_higher_pct": share_band(d > 0)}
    m = [q[p][0]["fill_pct"][0] for p in THREE]
    r["move_point"] = max(m) - min(m); r["best_of_three"] = key(THREE[m.index(max(m))])
    return r


def compute():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("共通の場の確かめ", out["field_check"]["all_equal"], flush=True)
    sample = []
    out["main"] = group(THREE, MORE, keep=sample); print("主", flush=True)
    out["main"]["worst_overlap"] = max(one(p, check=True)[0]["worst_overlap"] for p in THREE)
    out["above"] = group(THREE, mode=ABOVE, check=True); print("上から届く所だけ", flush=True)
    out["roll"] = group(THREE, mode=ROLL, check=True); print("近くで止まる", flush=True)
    out["half"] = group(THREE, (0.0, 1.0), small=0.5, base=130); print("半分", flush=True)
    out["half_width10"] = group(THREE, small=0.5, W=10.0, base=200)
    out["third_width7"] = group(THREE, W=7.0); print("幅", flush=True)
    out["uneven_0.1"] = {"main": group(THREE, check=True, uneven=1e-3), "above": group(THREE, mode=ABOVE, check=True, uneven=1e-3),
                         "half": group(THREE, (0.0, 1.0), small=0.5, base=130, check=True, uneven=1e-3)}; print("直径に±0.1%のずれ", flush=True)
    out["remake"] = {str(s): group(THREE, seed=s) for s in REMAKE}
    z = out["remake"].values(); q = lambda f: [min(map(f, z)), max(map(f, z))]
    out["remake_range"] = {"move_point": q(lambda r: r["move_point"]), "diff_50_25": q(lambda r: r["diff_50_25"]["point"][0]),
                           "best_of_three": [r["best_of_three"] for r in z],
                           "fill_pct": {key(p): q(lambda r: r["by_share"][key(p)]["fill_pct"][0]) for p in THREE}}
    with open(RES / "a3338_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    names = (("main", "主（小さい粒3分の1・幅5）"), ("above", "上から届く所だけ"), ("roll", "落とした所の近くで止まる"), ("half", "小さい粒が半分・幅5"),
             ("half_width10", "小さい粒が半分・幅10"), ("third_width7", "小さい粒3分の1・幅7"))
    rows = [(label, out[k]) for k, label in names] + [(label + "・直径に±0.1%のずれ", out["uneven_0.1"][k]) for k, label in (names[0], names[1], names[3])]
    with open(RES / "by_share.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["置き方", "大きい粒の個数の割合%", "粒の数", "大きい粒の面積の割合%", "占める割合%", "幅の下", "幅の上", "1回の振れ"])
        for label, z in rows:
            for s, r in z["by_share"].items():
                w.writerow([label, s, r["grains"]] + ["%.4f" % t for t in [r["area_share_of_big_pct"]] + r_list(r)])
    with open(DATA / "sample_run1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["大きい粒の個数の割合%", "番号", "直径", "横", "高さ"]); w.writerows(sample)


def r_list(r):
    return list(r["fill_pct"]) + [r["sway"]]


def draw():
    out = json.load(open(RES / "a3338_main.json", encoding="utf-8")); two = lambda a: "%.2f" % rounded({"a": a}, 2)["a"]
    # 図1：割合を変えたときの線
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for k, ls, mk, lab in (("main", "-", "o", "小さい粒の直径が3分の1（主）"), ("half", "--", "s", "小さい粒の直径が半分")):
        b = out[k]["by_share"]; ps = [s for s in b if s != "100" and (k == "main" or s in ("5", "25", "50"))]
        ax.plot([float(s) for s in ps], [b[s]["fill_pct"][0] for s in ps], ls=ls, marker=mk, color=GREEN, lw=2, ms=6, label=lab)
        for s in ("5", "25", "50"):
            ax.text(float(s), b[s]["fill_pct"][0] + (0.22 if s != "5" else -0.5), two(b[s]["fill_pct"][0]), ha="center", fontsize=9.5)
    e = out["main"]["by_share"]["100"]["fill_pct"][0]; ax.plot([100], [e], "o", color=ORANGE, ms=8, label="全部が大きい粒"); ax.text(100, e - 0.55, two(e), ha="center", fontsize=9.5)
    ax.set_ylim(75, 84); ax.set_xlim(0, 104); ax.set_xticks([5, 25, 50, 75, 100]); ax.set_xlabel("大きい粒の個数の割合（%）"); ax.set_ylabel("粒の占める割合（%）")
    ax.text(0.01, 0.02, "縦の軸は75%から", transform=ax.transAxes, fontsize=9); ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.08), fontsize=10)
    ax.set_title("30〜60%はほぼ平ら。小さい粒の大きさで、いちばん詰まる所が変わる", fontsize=12.5)
    save(fig, "a3338_by_share.png", SRC + "。幅5、1,000回の平均")
    # 図2：置き方ごと
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.3), sharey=True)
    for ax, k, t, fc, ec in ((axes[0], "main", "囲まれた下のすき間へも\n入れる（主な置き方）", GREEN, GREEN), (axes[1], "above", "上から届く所だけ\n（白抜き）", "white", GREEN),
                             (axes[2], "roll", "落とした所の近くで\n止まる", PURPLE, PURPLE)):
        b = out[k]["by_share"]; y = [b[s]["fill_pct"][0] for s in ("5", "25", "50")]; m = y.index(max(y))
        ax.plot(range(3), y, color=ec, lw=1.6, zorder=1); ax.scatter(range(3), y, s=75, fc=fc, ec=ec, lw=1.6, zorder=2)
        for i, z in enumerate(y):
            ax.text(i, z + 0.35, two(z), ha="center", va="bottom", fontsize=9.5)
            ax.plot([i, i], b[("5", "25", "50")[i]]["fill_pct"][1:], color=INK, lw=1.2, zorder=3)
        ax.set_xticks(range(3)); ax.set_xticklabels([s + ("\nいちばん\n詰まる" if i == m else "") for i, s in enumerate(("5%", "25%", "50%"))]); ax.set_xlim(-0.6, 2.6); ax.set_title(t, fontsize=11.5); ax.set_xlabel("大きい粒の個数の割合")
    axes[0].set_ylim(75, 85); axes[0].set_ylabel("粒の占める割合（%）"); axes[0].text(0.03, 0.03, "縦の軸は75%から", transform=axes[0].transAxes, fontsize=9)
    fig.suptitle("いちばん詰まる割合は、置き方で50%・25%・5%と動く", y=1.05)
    save(fig, "a3338_by_placing.png", SRC + "。小さい粒の直径は3分の1、幅5、1,000回の平均", y=-0.13)
    # 図3：見本
    rows = list(csv.DictReader(open(DATA / "sample_run1.csv", encoding="utf-8")))
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 8), sharey=True)
    for ax, s in zip(axes, ("5", "25", "50")):
        g = [r for r in rows if r["大きい粒の個数の割合%"] == s]
        for r in g:
            ax.add_patch(Circle((float(r["横"]), float(r["高さ"])), float(r["直径"]) / 2, fc=GREEN, ec="white", lw=0.5))
        ax.plot([0, 0, 5, 5], [22.5, 0, 0, 22.5], color=INK, lw=1.4); ax.set_aspect("equal"); ax.set_xlim(-0.3, 5.3); ax.set_ylim(-0.3, 23)
        ax.set_xticks([0, 5]); ax.set_title("大きい粒%s%%\n（%d個）" % (s, len(g)), fontsize=11); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("高さ（大きい粒の直径＝1）")
    fig.suptitle("面積の合計をそろえた3つのまぜ方（1回分）", y=0.975, fontsize=13)
    save(fig, "a3338_sample.png", SRC + "。\n囲まれた下のすき間へも入れる置き方", y=0.05)


if __name__ == "__main__":
    compute(); draw()
