"""記事3277：測りのぶれがあるときの、組を5から10に増やす効き目"""
import csv, json, resource, time
from common import *

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
SEEDS = [327301, 327302, 327303, 327304, 327305]
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def remake(rows):
    """作り直しの値と、いちばん小さい値・大きい値"""
    OUT["remake"] = {"runs": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}}


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def even(H, A, g=MAIN, reach=REACH):
    """等しい幅の g 組に分け、同じ番号どうしで組む"""
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def sd(P):
    return sd_of(*[x.sum() for x in gap_sums(P)])


def left(P):
    return float(left_pct(P).mean())


def formula(g=MAIN, reach=REACH, sd_shaft=SD_SHAFT, blur=0.0, more=1.0):
    """個数がとても多いときの、すき間の散らばりと残る穴の割合（%）。
    測った値＝本当の寸法＋ぶれ（標準偏差 blur）で組に分ける。more は穴1個あたりの軸の数"""
    cuts = even_cuts(g, reach); dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    def part(s):
        S = math.hypot(s, blur); b = (s / S) ** 2; z = [-math.inf] + [x / S for x in cuts] + [math.inf]; out = []
        for lo, hi in zip(z[:-1], z[1:]):
            p = below(hi) - below(lo); d0, d1 = dens(lo), dens(hi); m = (d0 - d1) / p
            q = 1 + ((lo * d0 if d0 else 0) - (hi * d1 if d1 else 0)) / p
            out.append((p, b * S * m, b * b * S * S * (q - m * m) + s * s * (1 - b)))   # 割合・本当の寸法の平均・分散
        return np.array(out).T
    (ph, mh, vh), (pa, ma, va) = part(SD_HOLE), part(sd_shaft); w = np.minimum(ph, more * pa); m = mh - ma; mean = (w * m).sum() / w.sum()
    return {"sd": float(math.sqrt((w * (vh + va + (m - mean) ** 2)).sum() / w.sum())), "left_pct": float(100 * (ph - w).sum())}

BLUR = 0.3


def blurs(seed, shape):
    """測りのぶれ（標準偏差1）。穴・軸の順に引く"""
    r = np.random.default_rng([3277, seed]); return r.normal(0, 1, shape), r.normal(0, 1, shape)


def fold_ratio(*x):
    """縮む分の割（10割＝ぶれのないときと同じだけ縮む）。x はぶれなし5組・10組、ぶれあり5組・10組の順"""
    return 10 * (sd_of(*x[6:9]) - sd_of(*x[9:])) / (sd_of(*x[:3]) - sd_of(*x[3:6]))


def shrink(*x):
    return sd_of(*x[:3]) - sd_of(*x[3:])


class Field:
    def __init__(self, seed, shaft=None):
        self.H, self.A = make_field(seed); self.E, self.F = blurs(seed, self.H.shape)
        if shaft: self.A *= shaft / SD_SHAFT

    def run(self, e, g, reach=REACH):
        """組は測った値で決め、すき間は本当の寸法で見る。戻り値：回ごとの数・合計・2乗の合計、残る割合（回ごと）"""
        c = even_cuts(g, reach); P = pair_up(self.H, self.A, by_cuts(self.H + e * self.E, c), by_cuts(self.A + e * self.F, c), g)
        return gap_sums(P), left_pct(P)

    def ratio(self, e=BLUR, few=5, many=10, reach=REACH):
        return fold_ratio(*[x.sum() for q, g in ((0, few), (0, many), (e, few), (e, many)) for x in self.run(q, g, reach)[0]])


def ratio_formula(e=BLUR, few=5, many=10, **k):
    f = lambda q, g: formula(g, blur=q, **k)["sd"]; return 10 * (f(e, few) - f(e, many)) / (f(0, few) - f(0, many))


def main():
    t0 = time.time(); check(); F = Field(FIELD_SEED)
    # ---- ぶれの大きさ × 組の数 ----
    keep, rows = {}, []
    for e in (0, .1, .2, .3, .5):
        for g in (3, 5, 10, 20):
            s, l = F.run(e, g); q = formula(g, blur=e); b = boot_band(sd_of, *s) if e in (0, BLUR) and g in (5, 10) else (sd_of(*[x.sum() for x in s]), math.nan, math.nan)
            if g in (5, 10): keep[e, g] = s, l
            rows.append({"blur": float(e), "groups": g, "sd": b[0], "sd_low": b[1], "sd_high": b[2], "sd_formula": q["sd"], "left_pct": float(l.mean()), "left_pct_formula": q["left_pct"]})
    write_csv(RES / "blur_and_groups.csv", rows); OUT["table"] = [{k: (None if v != v else v) for k, v in r.items()} for r in rows]
    T = {(r["blur"], r["groups"]): r for r in rows}
    a, b, c, d = [keep[k][0] for k in ((0, 5), (0, 10), (BLUR, 5), (BLUR, 10))]
    guess = {g: math.sqrt(T[0, g]["sd"] ** 2 + 2 * BLUR ** 2) for g in (5, 10, 20)}
    OUT["main"] = {"no_blur_5": pack(boot_band(sd_of, *a)), "no_blur_10": pack(boot_band(sd_of, *b)), "blur_5": pack(boot_band(sd_of, *c)), "blur_10": pack(boot_band(sd_of, *d)),
                   "shrink_no_blur": pack(boot_band(shrink, *a, *b)), "shrink_blur": pack(boot_band(shrink, *c, *d)), "ratio_wari": pack(boot_band(fold_ratio, *a, *b, *c, *d)),
                   "left_5": [pack(mean_band(keep[e, 5][1])) for e in (0, BLUR)], "left_10": [pack(mean_band(keep[e, 10][1])) for e in (0, BLUR)],
                   "left_change_5": pack(mean_band(keep[BLUR, 5][1] - keep[0, 5][1])), "left_change_10": pack(mean_band(keep[BLUR, 10][1] - keep[0, 10][1]))}
    OUT["formula"] = {"ratio_wari": ratio_formula(), "sd": {"%g_%d" % (e, g): formula(g, blur=e)["sd"] for e in (0, BLUR) for g in (5, 10)}, "left_pct": {"%g_%d" % (e, g): formula(g, blur=e)["left_pct"] for e in (0, BLUR) for g in (5, 10)}}
    OUT["square_sum_guess"] = {"sd_5": guess[5], "sd_10": guess[10], "sd_20": guess[20], "ratio_wari": 10 * (guess[5] - guess[10]) / (T[0, 5]["sd"] - T[0, 10]["sd"])}
    OUT["by_blur"] = [{"blur": float(e), "ratio_wari": pack(boot_band(fold_ratio, *a, *b, *keep[e, 5][0], *keep[e, 10][0])), "formula": ratio_formula(e)} for e in (.1, .2, .3, .5)]
    x = F.H + BLUR * F.E; y = F.A + BLUR * F.F
    OUT["other_group_pct"] = {str(g): [float(100 * (by_cuts(F.H, even_cuts(g)) != by_cuts(x, even_cuts(g))).mean()), float(100 * (by_cuts(F.A, even_cuts(g)) != by_cuts(y, even_cuts(g))).mean())] for g in (5, 10)}
    del x, y; keep.clear(); print("主", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    cs = [{"case": "等分する範囲±%g" % r, "ratio_wari": F.ratio(reach=r), "formula": ratio_formula(reach=r)} for r in (1.5, 2.5, 3, 4)]
    cs += [{"case": "組を%dから%dに増やす" % (p, q), "ratio_wari": F.ratio(few=p, many=q), "formula": ratio_formula(few=p, many=q)} for p, q in ((3, 5), (10, 20))]
    F = None; F = Field(FIELD_SEED, 1.0); cs.append({"case": "軸の散らばり1.0", "ratio_wari": F.ratio(), "formula": ratio_formula(sd_shaft=1.0)})
    OUT["left_shaft_1.0"] = {str(g): [float(F.run(e, g)[1].mean()) for e in (0, BLUR)] for g in (5, 10)}; F = None
    OUT["cases"] = cs; write_csv(RES / "cases.csv", cs); print("置き方", round(time.time() - t0), flush=True)
    re = []
    for s in SEEDS: F = None; F = Field(s); re.append({"seed": s, "ratio_wari": F.ratio()})
    remake(re); F = None; m = OUT["main"]
    write_csv(DATA / "shrink_by_blur.csv", [{"blur": 0.0, "ratio_wari": 10.0, "low": 10.0, "high": 10.0, "formula": 10.0}] + [{"blur": r["blur"], "ratio_wari": r["ratio_wari"][0], "low": r["ratio_wari"][1], "high": r["ratio_wari"][2], "formula": r["formula"]} for r in OUT["by_blur"]])
    # ---- 図1：組の数とすき間の散らばり ----
    fig, ax = plt.subplots(figsize=(8, 5)); G = (3, 5, 10, 20); X = range(4)
    for e, ls, mk, lb in ((0, "-", "o", "ぶれなし"), (BLUR, "--", "s", "ぶれ0.3")):
        v = [T[e, g]["sd"] for g in G]; ax.plot(X, v, ls=ls, marker=mk, color=BLUE, lw=2, ms=7, label=lb)
        for i, z in enumerate(v): ax.text(i + (0 if i == 0 and e == 0 else .08), z + (-.065 if i == 0 and e == 0 else .028), say(z, 3), ha="center" if i == 0 and e == 0 else "left", fontsize=10)
    ax.plot(X[1:], [guess[g] for g in G[1:]], ls="none", marker="D", mfc="none", mec=GRAY, mew=1.6, ms=11, label="2乗の足し算の見込み")
    ax.set_xticks(X, ["%d組" % g for g in G]); ax.set(ylim=(0, 1), xlim=(-.15, 3.4), ylabel="すき間の散らばり（目盛り）", xlabel="組の数（−2〜+2を等分）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title("ぶれ0.3があると、組を増やしても下がり方がゆるい"); save(fig, "a3277_sd_by_groups.png", SRC + "。測りのぶれは種 3277。組は測った値で決め、すき間は本当の寸法")
    # ---- 図2：縮む分 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
    for i, (k, h) in enumerate((("shrink_no_blur", None), ("shrink_blur", "//"))):
        v = m[k]; ax[0].bar(i, v[0], .58, color=BLUE, edgecolor="w", hatch=h, lw=0, yerr=[[v[0] - v[1]], [v[2] - v[0]]], error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3}); ax[0].text(i, v[0] + .006, say(v[0], 4), ha="center")
    ax[0].set_xticks([0, 1], ["ぶれなし", "ぶれ0.3"]); ax[0].set(ylim=(0, .23), xlim=(-.6, 1.6), ylabel="散らばりが縮む分（目盛り）"); ax[0].set_title("5組→10組で縮む分")
    r = OUT["by_blur"]; xs = [0] + [q["blur"] for q in r]; v = np.array([[10, 10, 10]] + [q["ratio_wari"] for q in r])
    ax[1].errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=BLUE, marker="o", lw=2, ecolor=INK, elinewidth=1, capsize=3, label="数えた値"); ax[1].plot(xs, [10] + [q["formula"] for q in r], ls="none", marker="D", mfc="none", mec=GRAY, mew=1.6, ms=11, label="式の値（個数がとても多いとき）")
    for p, q in zip(xs, v[:, 0]): ax[1].text(p + .012, q + .35, say(q, 2) + "割" if p else "10割", fontsize=10)
    ax[1].set(ylim=(0, 11.5), xlim=(-.02, .57), xlabel="測りのぶれの大きさ（標準偏差、目盛り）", ylabel="ぶれなしの縮む分に対する割"); ax[1].legend(frameon=False, loc="lower left"); ax[1].set_title("ぶれが大きいほど、縮む分が減る")
    fig.tight_layout(); save(fig, "a3277_shrink.png", SRC + "。測りのぶれは種 3277。−2〜+2を等分した5組と10組")
    # ---- 図3：残る割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for j, (e, ls, lb) in enumerate(((0, "-", "ぶれなし"), (BLUR, "--", "ぶれ0.3"))):
        v = [T[e, g]["left_pct"] for g in G]; x = np.arange(4) + (j - .5) * .38; ax.bar(x, v, .34, color="w", edgecolor=BLUE, ls=ls, lw=1.6, label=lb)
        ax.plot(x, [T[e, g]["left_pct_formula"] for g in G], ls="none", marker="D", mfc=GRAY, mec=GRAY, ms=6, label="式の残り（個数がとても多いとき）" if j else None)
        for p, z in zip(x, v): ax.text(p, z + .5, say(z, 2), ha="center", fontsize=9.5)
    ax.set_xticks(range(4), ["%d組" % g for g in G]); ax.set(ylim=(0, 19), ylabel="相手がなくて残る穴の割合（%）", xlabel="組の数（−2〜+2を等分）"); ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.5)
    ax.set_title("ぶれ0.3があっても、残る割合は増えない（軸の散らばり1.3）"); save(fig, "a3277_left.png", SRC + "。測りのぶれは種 3277。白抜きは残る部品")
    finish("a3277_main.json", t0)


if __name__ == "__main__":
    main()
