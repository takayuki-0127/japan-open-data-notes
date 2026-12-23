"""3337 大小のまざった粒を、大きい順に入れるのと、小さい順に入れるのと、まぜて入れるのとで、同じ粒の積み上がる高さは何%違うのか？（粒の詰まり方）

共通の場（場の種3333）の粒の列を使う。粒は同じで、入れる順だけを変える。場面の乱数は使わない。
高さは、上をならした高さ（横0.01ごとに見た、いちばん上の表面の高さの平均）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (REPS, FIELD_SEED, FIELD_EXPECTED, LOWEST, ABOVE, ROLL, WIDTH, RES, DATA, GREEN, INK, GRAY,
                    draws, spread_size, mixed_size, pack, worst_overlap, fill_share, top_height, level_height,
                    mean_band, share_band, boot_band, field_check, rounded, save)

SRC = "出典：作成者が置いた架空の容器と粒（乱数の種 3333）。平らな（2次元の）容器の値"
REMAKE = (333301, 333302, 333303, 333304, 333305)
ORDERS = ("mixed", "big_first", "small_first")
JP = {"mixed": "まぜて", "big_first": "大きい順", "small_first": "小さい順"}


def low_by(a, b):
    """平均どうしの比：a が b より何%高いか"""
    return 100 * (a.mean() / b.mean() - 1)


def three_orders(kind="mixed", n=297, W=WIDTH, mode=LOWEST, seed=FIELD_SEED, p=0.25, small=0.5, check=False, keep=False, wobble=0.0):
    """wobble：同じ大きさの粒がちょうど同じにならないよう、直径を±wobble の割合だけずらす（0なら ずらさない）。並べる順は、ずらす前の大きさで決める"""
    u, v, x = draws(seed, REPS, n)
    D = mixed_size(v, p, small) if kind == "mixed" else spread_size(u)
    lev, r, over = {}, {"grains": n, "width": W}, np.zeros(REPS, bool); S = D * (1 + wobble * (2 * u - 1))
    for name, E in (("mixed", S), ("big_first", np.take_along_axis(S, np.argsort(-D, 1, kind="stable"), 1)), ("small_first", np.take_along_axis(S, np.argsort(D, 1, kind="stable"), 1))):
        X, Y = pack(E, x, W, mode); lev[name] = level_height(X, Y, E, W); top = top_height(Y, E); fill = fill_share(Y, E, W)
        r[name] = {"level": mean_band(lev[name]), "level_sway": float(lev[name].std(ddof=1)), "top": mean_band(top),
                   "top_minus_level": float((top - lev[name]).mean()), "fill_pct": mean_band(fill)}
        if check:
            g = np.array([worst_overlap(X[t:t + 1], Y[t:t + 1], E[t:t + 1], W) for t in range(REPS)]); over |= g > 1e-6
            r[name]["worst_overlap"] = float(g.max()); r[name]["runs_overlapping"] = int((g > 1e-6).sum())
        if keep:
            r[name]["sample"] = [E[0], X[0], Y[0], float(lev[name][0])]
    for name in ORDERS[1:]:
        r[name]["diff_pct"] = boot_band(low_by, lev[name], lev["mixed"])
        r[name]["top_diff_pct"] = 100 * (r[name]["top"][0] / r["mixed"]["top"][0] - 1)
        r[name]["runs_lower_than_mixed_pct"] = share_band(lev[name] < lev["mixed"])
        if check:
            r[name]["diff_pct_without_overlapping_runs"] = boot_band(low_by, lev[name][~over], lev["mixed"][~over])
    if check:
        r["runs_overlapping_any"] = int(over.sum())
    r["small_over_big_pct"] = boot_band(low_by, lev["small_first"], lev["big_first"])
    r["runs_big_first_lowest_pct"] = share_band((lev["big_first"] < lev["mixed"]) & (lev["big_first"] < lev["small_first"]))
    return r


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def compute():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("共通の場の確かめ", out["field_check"]["all_equal"], flush=True)
    main_ = three_orders(check=True, keep=True); above = three_orders(mode=ABOVE, check=True, keep=True)
    samples = []
    for tag, r, names in (("main", main_, ORDERS), ("main", above, ORDERS)):
        for name in names:
            D, X, Y, h = r[name].pop("sample")
            samples += [["主" if r is main_ else "上から届く所だけ", JP[name], i + 1, "%.6f" % d, "%.6f" % a, "%.6f" % b, "%.6f" % h]
                        for i, (d, a, b) in enumerate(zip(D, X, Y))]
    out["main"] = main_
    v = [("主（幅5）", main_)]
    for label, k in (("幅3.5", dict(n=207, W=3.5)), ("幅7", dict(n=415, W=7.0)), ("幅10", dict(n=594, W=10.0)),
                     ("小さい粒の直径が3分の1", dict(small=1 / 3)), ("大きい粒の個数が50%", dict(p=0.5)),
                     ("±20%ばらつく粒130個", dict(kind="spread", n=130)), ("上から届く所だけ", None),
                     ("落とした所の近くで止まる", dict(mode=ROLL, check=True))):
        v.append((label, above if k is None else three_orders(**k))); print(label, flush=True)
    out["variants"] = dict(v[1:])
    out["wobble"] = {t: three_orders(mode=m, check=True, wobble=1e-4) for t, m in (("主な置き方", LOWEST), ("上から届く所だけ", ABOVE), ("落とした所の近くで止まる", ROLL))}
    out["wobble_variants"] = {t: three_orders(check=True, wobble=1e-4, **k) for t, k in (("幅3.5", dict(n=207, W=3.5)), ("幅7", dict(n=415, W=7.0)), ("幅10", dict(n=594, W=10.0)),
                                                                                    ("小さい粒の直径が3分の1", dict(small=1 / 3)), ("大きい粒の個数が50%", dict(p=0.5)))}
    print("大きさを0.01%ずらす", flush=True)
    out["remake"] = {str(s): three_orders(seed=s) for s in REMAKE}
    q = lambda f: [min(f(r) for r in out["remake"].values()), max(f(r) for r in out["remake"].values())]
    out["remake_range"] = {"big_first_diff_pct": q(lambda r: r["big_first"]["diff_pct"][0]), "small_first_diff_pct": q(lambda r: r["small_first"]["diff_pct"][0]),
                           "small_over_big_pct": q(lambda r: r["small_over_big_pct"][0]), "mixed_level": q(lambda r: r["mixed"]["level"][0])}
    with open(RES / "a3337_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write(RES / "variants.csv", ["置き方", "粒の数", "まぜて", "大きい順", "小さい順", "大きい順の差%", "幅の下", "幅の上", "小さい順の差%", "幅の下", "幅の上"],
          [[k, r["grains"]] + ["%.4f" % r[o]["level"][0] for o in ORDERS] + ["%.4f" % z for o in ORDERS[1:] for z in r[o]["diff_pct"]] for k, r in v])
    write(DATA / "sample_run1.csv", ["置き方", "入れる順", "番号", "直径", "横", "高さ", "ならした高さ"], samples)


def signed(a):
    return ("%+.2f" % rounded({"a": a}, 2)["a"]).replace("-", "−")


def draw():
    out = json.load(open(RES / "a3337_main.json", encoding="utf-8")); above = out["variants"]["上から届く所だけ"]
    rows = list(csv.DictReader(open(DATA / "sample_run1.csv", encoding="utf-8")))
    # 図1：1回目の粒を、順を変えて詰めた見本
    cols = [("主", "まぜて"), ("主", "大きい順"), ("主", "小さい順"), ("上から届く所だけ", "まぜて"), ("上から届く所だけ", "大きい順"), ("上から届く所だけ", "小さい順")]
    fig, axes = plt.subplots(1, 6, figsize=(11, 8.6), sharey=True)
    for ax, (m, o) in zip(axes, cols):
        g = [r for r in rows if r["置き方"] == m and r["入れる順"] == o]
        for r in g:
            ax.add_patch(Circle((float(r["横"]), float(r["高さ"])), float(r["直径"]) / 2, lw=0.5 if m == "主" else 0.9,
                                fc=GREEN if m == "主" else "white", ec="white" if m == "主" else GREEN))
        h = float(g[0]["ならした高さ"]); ax.plot([0, 0, 5, 5], [28, 0, 0, 28], color=INK, lw=1.4)
        ax.plot([-0.4, 5.4], [h, h], color=INK, ls=":", lw=1.4); ax.text(2.5, 28.6, "%s\n%.2f" % (o, h), ha="center", va="bottom", fontsize=11)
        ax.set_aspect("equal"); ax.set_xlim(-0.6, 5.6); ax.set_ylim(-0.3, 30.8); ax.set_xticks([0, 5]); ax.set_yticks(range(0, 29, 5))
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
    axes[0].set_ylabel("高さ（大きい粒の直径＝1）")
    fig.subplots_adjust(wspace=0.12, top=0.90)
    fig.text(0.31, 0.89, "囲まれた下のすき間へも入れる（主な置き方）", ha="center", fontsize=11)
    fig.text(0.72, 0.89, "上から届く所だけ（白抜き）", ha="center", fontsize=11)
    fig.suptitle("同じ297個を、入れる順だけ変えて詰めた1回分（点線＝上をならした高さ）", y=0.94, fontsize=13)
    save(fig, "a3337_sample.png", SRC, y=0.06)
    # 図2：平均の高さ
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, r, t, fc in ((axes[0], out["main"], "囲まれた下のすき間へも入れる\n（主な置き方）", GREEN), (axes[1], above, "上から届く所だけ", "white")):
        for i, o in enumerate(ORDERS):
            a, lo, hi = r[o]["level"]; ax.bar(i, a, 0.6, color=fc, ec=GREEN, lw=1.6); ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
            ax.text(i, a + 0.5, "%.4f" % rounded({"a": a})["a"] + ("" if o == "mixed" else "\n（%s%%）" % signed(r[o]["diff_pct"][0])), ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels([JP[o] for o in ORDERS]); ax.set_title(t, fontsize=12); ax.set_ylim(0, 31)
    axes[0].set_ylabel("上をならした高さの平均")
    fig.suptitle("入れる順による差は2%以内。置き方が変わると順番も入れかわる", y=1.04)
    save(fig, "a3337_height_by_order.png", SRC + "。1,000回の平均。かっこの中は、まぜて入れたときとの差")
    # 図3：置き方を変えたときの差
    v = [("主（幅5）", out["main"])] + list(out["variants"].items())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), sharey=True, sharex=True)
    for ax, o in zip(axes, ORDERS[1:]):
        for i, (k, r) in enumerate(v):
            a, lo, hi = r[o]["diff_pct"]; ax.barh(i, a, 0.62, fc="white", ec=INK, lw=1.2, hatch="///" if i == 0 else None); ax.plot([lo, hi], [i, i], color=INK, lw=2.4)
            ax.text(max(hi, 0) + 0.12 if a > 0 else min(lo, 0) - 0.12, i, signed(a), va="center", ha="left" if a > 0 else "right", fontsize=9.5)
        ax.axvline(0, color=INK, ls=":", lw=1.2); ax.set_title(JP[o] + "に入れたとき"); ax.set_xlabel("まぜて入れたときとの高さの差（%）")
    axes[0].set_yticks(range(len(v))); axes[0].set_yticklabels([k for k, _ in v]); axes[0].invert_yaxis(); axes[0].set_xlim(-3.2, 6.8)
    fig.suptitle("高さの差の向きは、幅や置き方で変わる（右＝高い、左＝低い）", y=1.0)
    save(fig, "a3337_diff_by_setting.png", SRC + "。棒＝差、太い線＝95%の幅、斜線の棒＝主な場。\n大小の粒は、直径が2種類にぴったりそろったときの値（±0.01%以内でずらすと、幅7と10の小さい順は「高い」に変わる）")


if __name__ == "__main__":
    compute(); draw()
