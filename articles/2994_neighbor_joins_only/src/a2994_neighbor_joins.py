"""2994 割れた順に隣どうしのつなぎ目が合った組だけを同じ器とまとめると、器の数は本当の200個の何倍に見えるのか？（かけらの数）

共通の場（場の種2985、2,000回）の片を、割れた順に一列に並べる。続きの番号の2片が両方残ったときだけつながり、
つながったかたまりを1個と数える（1片だけのかたまりも1個）。残る割合を5〜100%で動かし、
いちばん多く見える残る割合（山）がどこに来るか、つながり方を変えると山がどう動くかを数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2994
SRC = "出典：作成者が置いた架空のデータ（記事2994、乱数の種 2985%s）"
REMAKE = tuple(range(299401, 299406))      # 場を作り直す確かめの種
MEAN_N = 0.5 * 4.5 + 0.3 * 7.5 + 0.2 * 12  # 1個あたりの片の数（式）＝6.9
GRID = tuple(round(.05 * i, 2) for i in range(1, 21))
VARIANTS = ("一列で隣だけ（主な場）", "輪につながる", "2つ隣まで合う", "つなぎ目の2割に気づかない", "片の数2倍")


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def runs_of(k, reach=1):
    """前の reach 番以内に残った片がない残った片の数＝つながりのかたまりの数"""
    s = k.copy()
    for r in range(1, reach + 1):
        s[:, :, r:] &= ~k[:, :, :-r]
    return s


def ring_count(F, k):
    """最後の片と最初の片も隣とする。どちらも残り、1周ぜんぶは残っていないとき、かたまりが1つ減る"""
    last = np.take_along_axis(k, (F["n"] - 1)[:, :, None], 2)[:, :, 0]; full = k.sum(2) == F["n"]
    return runs_of(k).sum((1, 2)) - ((last & k[:, :, 0]) & ~full).sum(1)


def missed_joins(k, g, miss=.2):
    """合うつなぎ目の2割（値 g が miss より小さい所）に気づかない"""
    j = k.copy(); j[:, :, 1:] &= ~(k[:, :, :-1] & (g[:, :, 1:] >= miss)); return j.sum((1, 2))


def formula(p, n=MEAN_N):
    """式：1個あたりのかたまりの数"""
    return p + (n - 1) * p * (1 - p)


def formula_joins(p):
    """式：つながり方ごとの、平均の倍率（VARIANTS の順）。輪は、全部残った器だけ1個に戻す"""
    ns = [np.arange(a, b + 1) for a, b in zip(N_LO, N_HI)]; w = np.array(COUNTS) / sum(COUNTS); q = 1 - p
    all_left = sum(z * np.mean(p ** n) for z, n in zip(w, ns))
    return (formula(p), MEAN_N * p * q + all_left, p * (1 + q + (MEAN_N - 2) * q * q), p + (MEAN_N - 1) * p * (1 - .8 * p), formula(p, 2 * MEAN_N))


def naive(F, p, runs=20):
    """別の作り：1片ずつ数えたかたまりの数（20回分）"""
    tot = 0
    for i in range(runs):
        for v in range(F["n"].shape[1]):
            seen = {j for j in range(F["n"][i, v]) if F["u"][i, v, j] < p}; tot += sum(1 for j in seen if j - 1 not in seen)
    return tot


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); kind = F["kind"]; g = np.random.default_rng([NO, 4]).random(F["u"].shape); per = np.array(COUNTS)
    top = MEAN_N / (2 * (MEAN_N - 1))
    res["formula"] = {"by_keep": {str(round(100 * p)): formula(p) for p in GRID}, "peak_keep_pct": 100 * top, "peak_times": formula(top),
                      "same_as_30pct_at_keep_pct": 100 * (MEAN_N / (MEAN_N - 1) - .3), "just_200_at_keep_pct": 100 / (MEAN_N - 1),
                      "peak_keep_pct_by_size": {k: 100 * n / (2 * (n - 1)) for k, n in zip(KINDS, (4.5, 7.5, 12))}}
    rows, curves, size = [], [], []; at30 = None
    for p in GRID:
        k = keep_even(F, p); s = runs_of(k); c = s.sum((1, 2)); L = count_linked(k)
        rows.append({"keep_pct": round(100 * p), "blocks_n": m3(c), "times_200": m3(c / 200), "times_swing": swing(c / 200), "formula_times": formula(p),
                     "linked_n": m3(L), "times_linked": b3(lambda a, b: a / b, c, L), "pieces_per_block": b3(lambda a, b: a / b, count_pieces(k), c)})
        for name, z in zip(VARIANTS, (c, ring_count(F, k), runs_of(k, 2).sum((1, 2)), missed_joins(k, g))):
            curves.append({"joins": name, "keep_pct": round(100 * p), "times_200": m3(z / 200)})
        if p in (.1, .3, .6, .8, .9, 1.):
            for j in range(3):
                size.append({"keep_pct": round(100 * p), "size": KINDS[j], "times_true": m3(s[:, kind == j].sum((1, 2)) / per[j])})
        if p == .3:
            at30 = c; res["naive_check_20runs"] = {"naive": naive(F, p), "this": int(c[:20].sum())}
        if p == .6:
            at60 = c
        if p == .9:
            at90 = c
    res["by_keep"] = rows; res["by_size"] = size
    res["pairs"] = {"runs_60_over_30_pct": m3(100. * (at60 > at30)), "times_60_minus_30": m3((at60 - at30) / 200), "times_90_minus_30": m3((at90 - at30) / 200)}
    fine = [(p / 100, m3(runs_of(keep_even(F, p / 100)).sum((1, 2)) / 200)) for p in (17, 57, 58, 59, 87)]
    res["fine"] = [{"keep_pct": round(100 * p), "times_200": v, "formula_times": formula(p)} for p, v in fine]
    del F, g, k, s
    G = make_field(split=2)
    for p in GRID:
        curves.append({"joins": VARIANTS[4], "keep_pct": round(100 * p), "times_200": m3(runs_of(keep_even(G, p)).sum((1, 2)) / 200)})
    del G
    for z in curves:
        z["formula_times"] = float(formula_joins(z["keep_pct"] / 100)[VARIANTS.index(z["joins"])])
    for z in size:
        z["formula_times"] = formula(z["keep_pct"] / 100, (4.5, 7.5, 12)[KINDS.index(z["size"])])
    res["formula_gap_max"] = {"by_joins": max(abs(z["times_200"][0] - z["formula_times"]) for z in curves), "by_size": max(abs(z["times_true"][0] - z["formula_times"]) for z in size)}
    res["curves"] = curves
    res["peaks_on_5pct_steps"] = []
    for name in VARIANTS:
        r = [z for z in curves if z["joins"] == name]; b = max(r, key=lambda z: z["times_200"][0])
        res["peaks_on_5pct_steps"].append({"joins": name, "keep_pct": b["keep_pct"], "times_200": b["times_200"], "at_100pct": r[-1]["times_200"][0]})
    res["remake"] = []
    for sd in REMAKE:
        H = make_field(sd); res["remake"].append({"seed": sd, **{f"times_{round(100 * p)}pct": float(runs_of(keep_even(H, p)).sum((1, 2)).mean() / 200) for p in (.1, .3, .6, .8, .9)}})
    json.dump(res, open(RES / "a2994_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_keep.csv", rows); write_csv(RES / "by_joins.csv", curves); write_csv(RES / "by_size.csv", size)
    write_csv(DATA / "remake.csv", res["remake"])

    # 図1：6割の山
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); x = [r["keep_pct"] for r in rows]; v, e = err(rows, "times_200")
    ax.bar(x, v, 4, yerr=e, color=LIGHT, edgecolor=INK, lw=.7, hatch="//", error_kw={"ecolor": INK, "elinewidth": 1}, label="隣どうしだけでまとめた数")
    q = np.linspace(.01, 1, 100); ax.plot(100 * q, formula(q), color=GRAY, lw=1.6, label="式の値")
    ax.plot(x, [r["linked_n"][0] / 200 for r in rows], color=BLUE, marker="o", ms=4.5, label="つないだ数（全部正しくまとめる）")
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(103.2, .97, "本当の数\n（1倍）", fontsize=9, ha="left", va="top")
    for r in rows:
        if r["keep_pct"] in (10, 30, 60, 80, 90, 100): ax.text(r["keep_pct"], .07, t(r["times_200"][0]), ha="center", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": .8})
    ax.set_xlim(0, 112); ax.set_ylim(0, 2.75); ax.set_xticks(range(0, 101, 10)); ax.set_xlabel("残る割合（%）"); ax.set_ylabel("本当の200個の何倍に見えるか")
    ax.set_title("この置き方では、残る割合が6割のあたりでいちばん多く見える"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    save(fig, "a2994_peak.png", SRC % "" + "。縦の細い線は2,000回の平均の幅")

    # 図2：つながり方で山が動く
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7))
    look = {VARIANTS[0]: ("-", "o"), VARIANTS[1]: ("--", "s"), VARIANTS[2]: ("-.", "^"), VARIANTS[3]: ((0, (1, 1)), "D"), VARIANTS[4]: ("--", "v")}
    for ax, names, top_y in ((axes[0], VARIANTS[:4], 3.4), (axes[1], (VARIANTS[0], VARIANTS[4]), 4.6)):
        for nm in names:
            r = [z for z in curves if z["joins"] == nm]; y = [z["times_200"][0] for z in r]; i = int(np.argmax(y)); ls, mk = look[nm]
            ax.plot(x, y, color=INK, lw=1, ls=ls, marker=mk, ms=6, mfc=LIGHT, mec=INK, mew=.7, label=nm); ax.plot(x[i], y[i], marker=mk, ms=12, mfc=LIGHT, mec=INK, mew=1.6, ls="none")
        ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xlim(0, 103); ax.set_ylim(0, top_y); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("残る割合（%）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    axes[0].set_ylabel("本当の200個の何倍に見えるか"); axes[0].set_title("つながり方を変える", fontsize=12); axes[1].set_title("片の数を2倍に細かくする", fontsize=12)
    fig.suptitle("山の高さと場所は、つながり方と割れ方で動く", fontsize=13); fig.tight_layout()
    save(fig, "a2994_joins.png", SRC % "・2994" + "。大きい印は5%刻みでいちばん多い所。左右で縦の目盛りが違う")

    # 図3：大きさごと
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ks = (10, 30, 60, 80, 90, 100); X = np.arange(len(ks))
    for dx, nm, h in ((-.27, "小", ""), (0, "中", "//"), (.27, "大", "xx")):
        r = [z for z in size if z["size"] == nm]; v, e = err(r, "times_true"); ax.bar(X + dx, v, .26, yerr=e, color=LIGHT, edgecolor=INK, lw=.7, hatch=h, error_kw={"ecolor": INK, "elinewidth": 1}, label=nm)
        for i, z in zip(X, v): ax.text(i + dx, z + .06, t(z, 1), ha="center", fontsize=9)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(X); ax.set_xticklabels([f"残る{k}%" for k in ks]); ax.set_ylim(0, 4.1); ax.set_ylabel("その大きさの本当の数の何倍か")
    ax.legend(frameon=False, title="器の大きさ", ncol=3, loc="upper right"); ax.set_title("片の数が多い大きい器ほど、多く数えられる")
    save(fig, "a2994_by_size.png", SRC % "" + "。点線は1倍。縦の細い線は2,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
