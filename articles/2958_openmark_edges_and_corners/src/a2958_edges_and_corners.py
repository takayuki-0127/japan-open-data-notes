"""2958 運に頼る手で開けることになる割合の、真ん中・端・角の比べ（マスを開けるパズル）"""
import json, time
from common import *

NO = 2958
NM = {SMALL: "9×9", LARGE: "30×16"}
KEY = {SMALL: "small", LARGE: "large"}
RULE = {True: "周りも", False: "1マスだけ"}


def src(seeds="2949"):
    """図の下の出典の行"""
    return f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 {seeds}）"


def R(x, nd=6):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数10桁にそろえる"""
    return round_half_up(round(float(x), 10), nd)


def pct(x):
    """割合（%）と95%の幅（値±1.96×標準誤差）"""
    p = 100 * float(np.mean(x)); s = se_pct(p, len(x))
    return {"pct": R(p), "se": R(s), "lo": R(p - 1.96 * s), "hi": R(p + 1.96 * s), "n": len(x)}


def avg(x, k=1.0):
    """平均（k 倍）と95%の幅。盤ごとの差を渡せば、同じ盤どうしの差の幅になる"""
    m = k * float(np.mean(x)); s = k * se_mean(x)
    return {"mean": R(m), "se": R(s), "lo": R(m - 1.96 * s), "hi": R(m + 1.96 * s)}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check():
    """共通の場の確かめの値との照らし合わせ"""
    got = field_check()
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bars(ax, x, rows, m="pct", **kw):
    """点と95%の幅の棒（棒は黒の細い線）"""
    y = [r[m] for r in rows]
    ax.errorbar(x, y, yerr=[[r[m] - r["lo"] for r in rows], [r["hi"] - r[m] for r in rows]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    ax.plot(x, y, **kw)


from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

PLACE = ("真ん中", "端", "角")
PK = ("middle", "edge", "corner")
BOOT = 300
HOW = {"low": "低い", "random": "でたらめ"}


def rates(gm, size, rng):
    """盤ごと・場所別の、運に頼って開けたマスの割合。比の幅は盤を選び直して数え直す"""
    kd = place_kind(size); n = len(gm)
    per = np.stack([gm[:, kd == i].mean(1) for i in range(3)], 1); m = per.mean(0)
    bs = np.array([per[rng.integers(0, n, n)].mean(0) for _ in range(BOOT)]); r = {}
    for i, k in enumerate(PK):
        a = avg(per[:, i], 100); r.update({f"{k}_pct": a["mean"], f"{k}_lo": a["lo"], f"{k}_hi": a["hi"], f"{k}_moves": int(gm[:, kd == i].sum()), f"{k}_cells": int((kd == i).sum())})
    for i, k in ((1, "edge"), (2, "corner")):
        lo, hi = np.percentile(bs[:, i] / bs[:, 0], [2.5, 97.5]); r.update({f"{k}_ratio": R(m[i] / m[0]), f"{k}_ratio_lo": R(lo), f"{k}_ratio_hi": R(hi)})
    return r


def main():
    t0 = time.time(); out = {"field_check": check()}; rng = np.random.default_rng(NO); rows, maps, marked, split, plain = [], {}, [], [], {}
    for size in (SMALL, LARGE):
        fd = make_field(size); kd = place_kind(size)
        for d in (.15, .20):
            for ar, g in ((True, "low"), (True, "random"), (False, "low")):
                if size == LARGE and (d == .15 or g == "random"): continue
                mk = place(fd, d, around=ar); r = solve(mk, fd, guess=g); gm = r["guess_map"]
                assert int(gm.sum()) == int(r["guesses"].sum())              # 同じマスを2度開けていない
                rows.append({"board": KEY[size], "density_pct": R(100 * d), "marks": n_marks(d, size), "first_rule": RULE[ar], "choice": HOW[g], "moves_per_board": R(r["guesses"].mean()), **rates(gm, size, rng)})
                if ar and g == "low" and d == .20:
                    maps[size] = 100 * gm.mean(0).reshape(size)
                    for i in range(3):
                        z = mk[:, kd == i][gm[:, kd == i]]; marked.append({"board": KEY[size], "place": PLACE[i], **pct(z)})
                if not ar:                                                   # 最初の数が0の盤と、1以上の盤に分ける
                    zero = first_open(mk, fd)[0] == 0
                    for nm, w in (("0", zero), ("1以上", ~zero)):
                        q = gm[w]; v = [100 * float(q[:, kd == i].mean()) for i in range(3)]
                        split.append({"board": KEY[size], "density_pct": R(100 * d), "first_number": nm, "boards": int(w.sum()), "moves_per_board": R(q.sum(1).mean()), **{f"{k}_pct": R(x) for k, x in zip(PK, v)}, "edge_ratio": R(v[1] / v[0]), "corner_ratio": R(v[2] / v[0])})
                print(NM[size], d, RULE[ar], g, round(time.time() - t0, 1), flush=True)
    write_csv(RES / "by_place.csv", rows); write_csv(RES / "first_number_split.csv", split); write_csv(RES / "marked_share.csv", marked)
    out["main"] = rows[3]; out["by_place"], out["first_number_split"], out["marked_share"] = rows, split, marked
    assert out["main"]["density_pct"] == 20 and out["main"]["choice"] == "低い" and out["main"]["first_rule"] == "周りも"
    write_csv(DATA / "rate_by_cell.csv", [{"board": KEY[s], "row": i + 1, "column": j + 1, "rate_pct": R(m[i, j])} for s, m in maps.items() for i in range(s[0]) for j in range(s[1])])
    ring = []                                                        # 真ん中のマスを、端から何列目かで分ける（端＝1列目）
    for s, m in maps.items():
        i, j = np.indices(s); far = np.minimum(np.minimum(i, s[0] - 1 - i), np.minimum(j, s[1] - 1 - j)) + 1
        for nm, w in (("2列目", far == 2), ("3列目", far == 3), ("4列目より内側", far >= 4)):
            ring.append({"board": KEY[s], "from_edge": nm, "cells": int(w.sum()), "rate_pct": R(m[w].mean())})
    write_csv(RES / "middle_by_distance.csv", ring); out["middle_by_distance"] = ring
    dump(out)

    # 図1：マスごとの割合
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1, 1.95], "wspace": .16})
    for ax, s, c in ((axes[0], SMALL, COL["small"]), (axes[1], LARGE, COL["large"])):
        m = maps[s]; im = ax.imshow(m, cmap=LinearSegmentedColormap.from_list("c", ["#ffffff", c]), vmin=0, vmax=m.max(), extent=(.5, s[1] + .5, s[0] + .5, .5))
        ax.set_title(f"{NM[s]}の盤（密度20%）"); ax.set_xlabel("左から何番目"); ax.set_xticks([1, 5, 9] if s == SMALL else [1, 10, 20, 30]); ax.set_yticks([1, 5, 9] if s == SMALL else [1, 8, 16])
        for z in ("top", "right"): ax.spines[z].set_visible(True)
        cb = fig.colorbar(im, ax=ax, fraction=.046 if s == SMALL else .025, pad=.03); cb.set_label("運に頼って開けた割合（%）", fontsize=9.5)
        if s == SMALL:
            for i in range(9):
                for j in range(9): ax.text(j + 1, i + 1, f"{R(m[i, j], 1):.1f}", ha="center", va="center", fontsize=8, color="white" if m[i, j] > 6 else INK)
    axes[0].set_ylabel("上から何番目")
    save(fig, f"a{NO}_rate_map.png", src() + "。盤は大きさごとに10,000枚。色の目盛りは左右で違う。最初の1マスとその周りは印でない決まり", y=.02)

    # 図2：場所別の割合
    big = next(r for r in rows if r["board"] == "large" and r["first_rule"] == "周りも")
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True, gridspec_kw={"wspace": .08})
    for ax, r, s, c in ((axes[0], out["main"], SMALL, COL["small"]), (axes[1], big, LARGE, COL["large"])):
        y = [r[f"{k}_pct"] for k in PK]; ax.bar(range(3), y, color=c, width=.6, label=f"{NM[s]}の盤")
        ax.errorbar(range(3), y, yerr=[[r[f"{k}_pct"] - r[f"{k}_lo"] for k in PK], [r[f"{k}_hi"] - r[f"{k}_pct"] for k in PK]], fmt="none", ecolor=INK, elinewidth=1, capsize=4)
        for i, k in enumerate(PK):
            ax.text(i, r[f"{k}_hi"] + .2, f"{R(y[i], 2):.2f}%" + ("" if i == 0 else f"\n（真ん中の{R(r[f'{k}_ratio'], 2):.2f}倍）"), ha="center", va="bottom", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{p}\n{r[f'{k}_cells']}マス" for p, k in zip(PLACE, PK)]); ax.set_ylim(0, 10.8); ax.legend(frameon=False, fontsize=10, loc="upper left")
    axes[0].set_ylabel("1マスあたり、運に頼って開けた割合（%）"); fig.suptitle("端と角は、運に頼る手で開けることになりやすい（密度20%）", fontsize=13, y=.98)
    save(fig, f"a{NO}_rate_by_place.png", src() + "。黒い棒は95%の幅。最初の1マスとその周りは印でない決まり")

    # 図3：条件を変えた時の比
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"wspace": .22}); sm = [r for r in rows if r["board"] == "small"]
    cl = {("周りも", "低い"): (COL["small"], "周りも印でない・割合の低いマスを選ぶ（主な場）"), ("周りも", "でたらめ"): (COL["random_guess"], "周りも印でない・でたらめに選ぶ"), ("1マスだけ", "低い"): (COL["first_only"], "最初の1マスだけ印でない・割合の低いマスを選ぶ")}
    for ax, k, p in ((axes[0], "edge", "端"), (axes[1], "corner", "角")):
        for r in sm:
            i = list(cl).index((r["first_rule"], r["choice"])); x = (0 if r["density_pct"] == 15 else 1) + (i - 1) * .27; v = r[f"{k}_ratio"]
            ax.bar(x, v, color=cl[r["first_rule"], r["choice"]][0], width=.25); ax.errorbar(x, v, yerr=[[v - r[f"{k}_ratio_lo"]], [r[f"{k}_ratio_hi"] - v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(x, r[f"{k}_ratio_hi"] * 1.015 + .01, f"{R(v, 2):.2f}", ha="center", va="bottom", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": .6}, zorder=5)
        ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_xlim(-.5, 1.5); ax.set_ylim(0, 2.8 if k == "edge" else 11.8); ax.set_xticks([0, 1]); ax.set_xticklabels(["密度15%", "密度20%"]); ax.set_ylabel(f"{p}の割合 ÷ 真ん中の割合（倍）"); ax.set_title(f"{p}は真ん中の何倍か", pad=8)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in cl.values()], frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, f"a{NO}_ratio_by_rule.png", src("2949・2958") + "。9×9の盤。点線は1倍、黒い棒は盤を選び直した2.5〜97.5%点")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
