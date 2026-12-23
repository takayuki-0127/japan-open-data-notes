"""3520 64個の印のうち16個がどの写真でも9割同じになると、違い12個以内の別の写真の組は何倍になるのか？（同じ写真探し）

共通の場（場の種3513。似た構図あり）の印の0〜15番目の元の数に1.2816を足し、どの写真でも9割が1になるようにする。
直した写真にも同じだけ足す。似た構図のない場の値は式で出し、比べる相手にする。場面の種は使わない。
"""
import json
from math import comb
from common import *

REMAKE = [351301, 351302, 351303, 351304, 351305]      # 写真の集まりを作り直す種
SRC = "出典：作成者が置いた架空の写真の印（乱数の種 3513）"
ALL = PHOTOS * (PHOTOS - 1) // 2                       # 別の写真の組の総数


def pct(t):
    return tuple(100 * i for i in t)


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ並んだ値は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def remake_range(main, rows):
    """作り直し5通りの最小・最大と、主の値がその中にあるか"""
    out = {}
    for k in main:
        lo, hi = min(r[k] for r in rows), max(r[k] for r in rows)
        out[k] = {"main": main[k], "min": lo, "max": hi, "main_inside": bool(lo <= main[k] <= hi)}
    return out


def lab(v, nd):
    """図の数字：計算の端数を落としてから四捨五入し、桁をそろえる"""
    return f"{round_half_up(round(float(v), 10), nd):,.{nd}f}"


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]
UP = 1.2815515655446004                                # 1になる割合がちょうど9割になる分
TOPS = 17
VARIANTS = [("片寄る印が8個", dict(many=8), .9), ("片寄る印が32個", dict(many=32), .9), ("16個が7割同じ", dict(up=0.5244005127080407), .7), ("16個が99%同じ", dict(up=2.3263478740408408), .99)]


def lean(X, many=16, up=UP):
    Y = X.copy(); Y[:, :many] += np.float32(up); return Y


def pairs(seed=FIELD_SEED, many=0, up=UP, **kw):
    """違いが線以内の別の写真の組［回×線］"""
    return np.array([pair_counts(pack(lean(make_photos(r, seed, **kw)[0], many, up))).cumsum()[:TOPS] for r in range(RUNS)], float)


def both(seed=FIELD_SEED):
    """もと・片寄りの、別の写真の組［2×回×線］、拾える割合［2×回×線］、もとの写真との違いの平均［2×回×（0〜15番目・残りの48個）］"""
    P, F, D = [[], []], [[], []], [[], []]
    for r in range(RUNS):
        X, _ = make_photos(r, seed); Y, src, _, _ = make_edits(X, r, seed)
        for k, m in enumerate((0, 16)):
            U, V = lean(X, m), lean(Y, m); A, B = pack(U), pack(V); d = differ(B, A[src])
            P[k].append(pair_counts(A).cumsum()[:TOPS]); F[k].append(np.bincount(d, minlength=65).cumsum()[:TOPS] / len(d)); w = (U[src] > 0) != (V > 0); D[k].append([w[:, :16].sum(1).mean(), w[:, 16:].sum(1).mean()])
    return np.array(P, float), np.array(F), np.array(D)


def formula(line, many=16, same=.9):
    """（式）似た構図のない場の2枚が線以内になる割合。片寄る many 個は 2×same×(1−same) の割合で、残りは半分の割合で違う"""
    p = 2 * same * (1 - same); f = lambda k, n, q: comb(n, k) * q ** k * (1 - q) ** (n - k)
    return float(sum(f(a, 64 - many, .5) * f(b, many, p) for a in range(65 - many) for b in range(many + 1) if a + b <= line))


def main():
    out = start(); P, F, D = both(); C, K = P; N = pairs(many=16, share=0)
    line = [{"line": q, "pairs_even": mean_band(C[:, q]), "pairs_lean": mean_band(K[:, q]), "times": ratio_band(K[:, q], C[:, q]), "pairs_even_no_group_formula": chance(q) * ALL, "pairs_lean_no_group_formula": formula(q) * ALL,
             "times_no_group_formula": formula(q) / chance(q), "pairs_lean_no_group_counted": mean_band(N[:, q]), "found_even": pct(mean_band(F[0, :, q])), "found_lean": pct(mean_band(F[1, :, q])), "found_gap_pt": pct(gap_band(F[1, :, q], F[0, :, q]))} for q in range(8, TOPS)]
    at = {r["line"]: r for r in line}; out["main"] = at[12]; out["lines"] = line; wcsv(RES / "by_line.csv", line)
    each = K[:, 12] / C[:, 12]; out["each_run_12"] = {"pairs_even_min_max": [int(C[:, 12].min()), int(C[:, 12].max())], "pairs_lean_min_max": [int(K[:, 12].min()), int(K[:, 12].max())], "times_min_max": [float(each.min()), float(each.max())]}
    out["differ_mean"] = {n: {"lean_16": mean_band(D[k, :, 0]), "other_48": mean_band(D[k, :, 1])} for k, n in enumerate(("even", "lean"))}
    fit = [{"even_line": q, "lean_line": t, "pairs_even": float(C[:, q].mean()), "pairs_lean": float(K[:, t].mean()), "pairs_gap": gap_band(K[:, t], C[:, q]), "found_even": float(100 * F[0, :, q].mean()), "found_lean": float(100 * F[1, :, t].mean()), "found_gap_pt": pct(gap_band(F[1, :, t], F[0, :, q]))}
           for q in (10, 12, 14) for t in (q - 3, q - 2)]
    out["same_pairs"] = fit; wcsv(RES / "same_pairs.csv", fit)
    var = [{"setting": "主な場（16個が9割同じ・似た構図の近さ0.2〜0.6）", "pairs_even": mean_band(C[:, 12]), "pairs_lean": mean_band(K[:, 12]), "times": ratio_band(K[:, 12], C[:, 12]), "times_no_group_formula": formula(12) / chance(12)}]
    for n, kw, same in VARIANTS:
        V = pairs(**{"many": 16, **kw}); var.append({"setting": n, "pairs_even": mean_band(C[:, 12]), "pairs_lean": mean_band(V[:, 12]), "times": ratio_band(V[:, 12], C[:, 12]), "times_no_group_formula": formula(12, kw.get("many", 16), same) / chance(12)})
    for n, near in (("似た構図の近さ0.2〜0.5", (.2, .5)), ("似た構図の近さ0.2〜0.7", (.2, .7))):
        U, V = pairs(near=near), pairs(many=16, near=near); var.append({"setting": n, "pairs_even": mean_band(U[:, 12]), "pairs_lean": mean_band(V[:, 12]), "times": ratio_band(V[:, 12], U[:, 12]), "times_no_group_formula": formula(12) / chance(12)})
    out["variants"] = var; wcsv(RES / "variants.csv", var)

    def one(P, F):
        r = {"pairs_even": float(P[0][:, 12].mean()), "pairs_lean": float(P[1][:, 12].mean())}; r["times"] = r["pairs_lean"] / r["pairs_even"]
        r.update(found_even=float(100 * F[0, :, 12].mean()), found_lean=float(100 * F[1, :, 12].mean())); r["found_gap_pt"] = r["found_lean"] - r["found_even"]
        r.update(lean9_pairs=float(P[1][:, 9].mean()), lean9_found_gap_pt=float(100 * (F[1, :, 9] - F[0, :, 12]).mean()), lean10_pairs=float(P[1][:, 10].mean()), lean10_found_gap_pt=float(100 * (F[1, :, 10] - F[0, :, 12]).mean())); return r
    rem = [{"seed": s, **one(*both(s)[:2])} for s in REMAKE]; wcsv(RES / "remake.csv", rem)
    out["remake"] = remake_range(one(P, F), [{k: v for k, v in r.items() if k != "seed"} for r in rem])
    wcsv(DATA / "runs.csv", [{"run": r + 1, "pairs_even": int(C[r, 12]), "pairs_lean": int(K[r, 12]), "times": float(each[r]), "found_even": float(100 * F[0, r, 12]), "found_lean": float(100 * F[1, r, 12])} for r in range(RUNS)])
    finish(out, "a3520_main.json")

    # 図1：似た構図のある場（数えた）と、ない場（式）
    m = at[12]; fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.6), sharey=True)
    for ax, col, a, b, t, tt in ((axes[0], ORANGE, m["pairs_even"], m["pairs_lean"], m["times"][0], "似た構図のある場（主な場。数えた）"), (axes[1], GRAY, (m["pairs_even_no_group_formula"],) * 3, (m["pairs_lean_no_group_formula"],) * 3, m["times_no_group_formula"], "似た構図のない場（式）")):
        for i, v in enumerate((a, b)):
            ax.bar(i, v[0], width=.55, color=col if i == 0 else "white", edgecolor=col, hatch=None if i == 0 else "///")
            if col == ORANGE: ax.errorbar(i, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
            ax.text(i, v[2] + 18, f"{lab(v[0], 1)}組", ha="center", fontsize=10)
        ax.set_xticks([0, 1], ["もとの印", "16個が\n9割同じ印"]); ax.set_title(f"{tt}\n{lab(t, 1)}倍", fontsize=11.5)
        ax.legend([plt.Rectangle((0, 0), 1, 1, fc=col, ec=col), plt.Rectangle((0, 0), 1, 1, fc="white", ec=col, hatch="///")], ["もとの印", "片寄った印"], frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylim(0, 1250); axes[0].set_ylabel("違い12個以内の別の写真の組（1回）"); fig.suptitle("倍率は似た構図のない場が大きいが、組の数はある場のほうが多い", y=1.02); fig.tight_layout()
    save(fig, "a3520_with_and_without_groups.png", SRC + "。4,000枚・20回の平均。左の黒い細い線は、回ごとの振れから出した95%の幅")

    # 図2：組の数をそろえたときの拾える割合
    fig, ax = plt.subplots(figsize=(8.6, 5)); q = np.arange(8, 15)
    for k, (V, ls, mfc, n) in enumerate(((C, "-", BLUE, "もとの印"), (K, "--", "white", "16個が9割同じ印"))):
        x, y = V[:, q].mean(0), 100 * F[k][:, q].mean(0); ax.plot(x, y, ls, color=BLUE, marker="o", mfc=mfc, mew=1.7, ms=7, label=n)
        for i, j in enumerate(q): ax.annotate(f"線{j}", (x[i], y[i]), xytext=(-5, 7) if k == 0 else (0, -17), textcoords="offset points", ha="right" if k == 0 else "center", fontsize=9)
    ax.axvline(C[:, 12].mean(), color=INK, lw=.8, zorder=0); ax.text(C[:, 12].mean() * 1.06, 66.5, "もとの印の線12と\n同じ組の数", fontsize=9, va="bottom")
    ax.set_xscale("log"); ax.set_xlim(1, 10000); ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"]); ax.set_ylim(65, 100)
    ax.set_xlabel("別の写真の組（1回の平均。目盛りは10倍ごと）"); ax.set_ylabel("拾える割合（%）。縦の軸は65%から"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("別の写真の組の数をそろえると、片寄った印のほうが拾えない")
    save(fig, "a3520_same_pairs.png", SRC + "。20回の平均。点の横の数字は同じとみなす線（個）")

    # 図3：置き方で変わる倍率
    fig, ax = plt.subplots(figsize=(9.2, 4.8)); y = np.arange(len(var))[::-1]
    for i, (yi, r) in enumerate(zip(y, var)):
        v = r["times"]; ax.plot([v[1], v[2]], [yi, yi], color=INK, lw=1, zorder=1); ax.plot(v[0], yi, "o", ms=9, mfc=ORANGE if i == 0 else "white", mec=ORANGE, mew=1.8); ax.text(v[0], yi + .24, f"{lab(v[0], 1)}倍", ha="center", fontsize=9)
        f = r["times_no_group_formula"]; ax.plot(f, yi, "D", ms=7, color=GRAY); ax.text(f, yi + .24, f"{lab(f, 1)}倍", ha="center", fontsize=9, color="#6b6a65")
    ax.set_xscale("log"); ax.set_xlim(1, 100000); ax.set_xticks([1, 10, 100, 1000, 10000, 100000], ["1", "10", "100", "1,000", "10,000", "100,000"]); ax.set_ylim(-.6, len(var) - .2); ax.set_yticks(y, ["主な場（16個が9割・近さ0.2〜0.6）"] + [r["setting"] for r in var[1:]], fontsize=9.5)
    ax.set_xlabel("違い12個以内の別の写真の組が何倍になるか（目盛りは10倍ごと）")
    ax.legend([plt.Line2D([], [], marker=k, ls="", ms=8, mfc=c, mec=e, mew=1.8) for k, c, e in (("o", ORANGE, ORANGE), ("o", "white", ORANGE), ("D", GRAY, GRAY))], ["主な場（似た構図あり）", "置き方を変えた場（似た構図あり）", "似た構図のない場（式）"], frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.4, -.14), ncol=3)
    ax.set_title("片寄る印の個数・片寄り方・構図の近さで、倍率は大きく動く")
    save(fig, "a3520_by_setting.png", SRC + "。黒い細い線は、回ごとの振れから出した95%の幅", y=-.09)


if __name__ == "__main__":
    main()
