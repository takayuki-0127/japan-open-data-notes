"""2957 印をちょうどの個数だけ置く盤と、マスごとにでたらめに置く盤の、解ける割合（マスを開けるパズル）"""
import json, time
from common import *

NO = 2957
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


DENS = (.10, .125, .15, .175, .20, .225, .25)
REMADE = [NO * 100 + k for k in range(1, 6)]
GR = COL["independent"]


def pair(fd, d, around=True):
    """同じ盤番号で、ちょうどの個数と、マスごとにでたらめに置いた時の、解けた盤と印の数"""
    a = place(fd, d, around=around); b = place(fd, d, around=around, independent=True)
    return solve(a, fd, guess=None)["solved"], solve(b, fd, guess=None)["solved"], b.sum(1)


def row(size, d, around, a, b, k):
    m = n_marks(d, size); p, q, z = pct(a), pct(b), avg(b.astype(float) - a, 100)
    r = {"board": KEY[size], "first_rule": RULE[around], "density_pct": R(100 * d), "marks": m, "true_density_pct": R(100 * m / (size[0] * size[1]))}
    r.update({f"exact_{c}": p[c] for c in ("pct", "se", "lo", "hi")}); r.update({f"each_{c}": q[c] for c in ("pct", "se", "lo", "hi")})
    r.update({"diff": z["mean"], "diff_se": z["se"], "diff_lo": z["lo"], "diff_hi": z["hi"], "zero_inside": bool(z["lo"] <= 0 <= z["hi"]),
              "marks_mean": R(k.mean()), "marks_sd": R(k.std())})
    return r


def main():
    t0 = time.time(); out = {"field_check": check()}
    rows, groups, keep = [], [], {}
    for size, dens in ((SMALL, DENS), (LARGE, (.10, .15, .20))):
        fd = make_field(size)
        for ar in (True, False):
            for d in dens:
                if not ar and d not in (.10, .15, .20): continue
                a, b, k = pair(fd, d, ar); rows.append(row(size, d, ar, a, b, k))
                if ar and size == SMALL:
                    keep[d] = (a, b, k); m = n_marks(d, size)
                    for nm, w in (("少ない", k < m), ("同じ", k == m), ("多い", k > m)):
                        groups.append({"density_pct": R(100 * d), "exact_marks": m, "group": nm, **pct(b[w]), "marks_mean": R(k[w].mean()), "exact_pct": R(100 * a.mean())})
        print(NM[size], round(time.time() - t0, 1), flush=True)
    write_csv(RES / "by_density.csv", rows); write_csv(RES / "by_mark_count.csv", groups)
    out["by_density"], out["by_mark_count"] = rows, groups
    out["main"] = {f"density_{int(d * 100)}": next(r for r in rows if r["board"] == "small" and r["first_rule"] == "周りも" and r["density_pct"] == 100 * d) for d in (.15, .20)}

    # 向きの変わるわけ：ちょうど k 個の盤の解ける割合を、でたらめに置いた時の個数の散らばりで重み付けして足す
    fd = make_field(SMALL); top = max(int(keep[d][2].max()) for d in (.10, .15, .175, .20))
    curve = np.array([100 * solve(place(fd, marks=k), fd, guess=None)["solved"].mean() for k in range(top + 1)])
    write_csv(DATA / "solved_by_exact_marks.csv", [{"marks": k, "solved_pct": R(v)} for k, v in enumerate(curve)])
    why, hist = [], []
    for d in (.10, .15, .175, .20):
        a, b, k = keep[d]; m = n_marks(d, SMALL); w = np.bincount(k, minlength=top + 1) / len(k); g = w * (curve - curve[m])
        why.append({"density_pct": R(100 * d), "marks": m, "less_share_pct": R(100 * w[:m].sum()), "same_share_pct": R(100 * w[m]), "more_share_pct": R(100 * w[m + 1:].sum()),
                    "gain_from_less": R(g[:m].sum()), "loss_from_more": R(g[m + 1:].sum()), "sum": R(g.sum()), "counted_diff": R(100 * (b.mean() - a.mean())),
                    "minus3_marks": R(curve[m - 3] - curve[m]), "plus3_marks": R(curve[m + 3] - curve[m])})
        hist += [{"density_pct": R(100 * d), "marks": i, "boards": int(round(w[i] * len(k)))} for i in range(top + 1)]
    write_csv(RES / "why_direction.csv", why); out["why_direction"] = why; write_csv(DATA / "mark_count_hist.csv", hist)
    print("わけ", round(time.time() - t0, 1), flush=True)

    rem = []
    for s in REMADE:
        f = make_field(SMALL, seed=s)
        for d in (.15, .175, .20):
            a, b, k = pair(f, d); z = avg(b.astype(float) - a, 100)
            rem.append({"seed": s, "density_pct": R(100 * d), "exact_pct": R(100 * a.mean()), "each_pct": R(100 * b.mean()), "diff": z["mean"], "diff_lo": z["lo"], "diff_hi": z["hi"]})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    out["remade_range"] = {f"{d:g}": [min(r["diff"] for r in rem if r["density_pct"] == d), max(r["diff"] for r in rem if r["density_pct"] == d)] for d in (15.0, 17.5, 20.0)}
    dump(out)

    main_rows = {s: [r for r in rows if r["board"] == KEY[s] and r["first_rule"] == "周りも"] for s in (SMALL, LARGE)}
    get = lambda r, p: {"pct": r[f"{p}_pct"], "lo": r[f"{p}_lo"], "hi": r[f"{p}_hi"]}
    # 図1：密度ごとの解ける割合
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True, gridspec_kw={"wspace": .08})
    for ax, s, c in ((axes[0], SMALL, COL["small"]), (axes[1], LARGE, COL["large"])):
        q = main_rows[s]; x = [r["density_pct"] for r in q]
        bars(ax, x, [get(r, "exact") for r in q], color=c, marker="o", ms=6, label="ちょうどの個数を置く")
        bars(ax, x, [get(r, "each") for r in q], color=GR, marker="s", ms=6, label="マスごとにでたらめに置く")
        ax.set_xlim(8.5, 26.5); ax.set_ylim(0, 100); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}%\n{r['marks']}個" for v, r in zip(x, q)], fontsize=9.5)
        ax.set_xlabel("印の密度と、ちょうど置く個数"); ax.set_title(f"{NM[s]}の盤"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axes[0].set_ylabel("手がかりだけで解けた盤（%）")
    save(fig, f"a{NO}_solved_by_density.png", src() + "。盤は1点あたり10,000枚、黒い棒は95%の幅", y=-.05)

    # 図2：差の向き
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); q = main_rows[SMALL]; x = [r["density_pct"] for r in q]
    ax.axhline(0, color=INK, lw=1, ls=":")
    bars(ax, x, [{"pct": r["diff"], "lo": r["diff_lo"], "hi": r["diff_hi"]} for r in q], color=GR, marker="s", ms=7, label="主な場の10,000枚（棒は95%の幅）")
    ax.plot([r["density_pct"] + .45 for r in rem], [r["diff"] for r in rem], ls="none", marker="o", mfc="none", mec=GR, ms=5.5, label="盤を作り直した5通り（15・17.5・20%）")
    for r in q:
        ax.text(r["density_pct"], r["diff_hi"] + .2 if r["diff"] > 0 else r["diff_lo"] - .2, f"{R(r['diff'], 2):+.2f}".replace("-", "−"), ha="center", va="bottom" if r["diff"] > 0 else "top", fontsize=10)
    ax.set_xlim(8.2, 26.5); ax.set_ylim(-6.5, 10.5); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}%" for v in x]); ax.set_xlabel("印の密度（9×9の盤）")
    ax.set_ylabel("解ける割合の差（ポイント）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("「マスごとにでたらめ」から「ちょうど」を引いた差は、密度で向きが逆になる")
    save(fig, f"a{NO}_difference.png", src("2949・295701〜295705") + "\n最初の1マスとその周りは印でない決まり。最初の1マスだけの決まりでは、10・15・20%とも+で、逆にならない")

    # 図3：個数の散らばりと、ちょうど k 個の盤の解ける割合
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True, gridspec_kw={"wspace": .08})
    for ax, d in zip(axes, (.15, .20)):
        m = n_marks(d, SMALL); w = np.bincount(keep[d][2], minlength=top + 1) / 100; z = next(v for v in why if v["density_pct"] == 100 * d)
        ax.bar(range(top + 1), w, color=GR, width=.8, label="マスごとにでたらめに置いた盤の、印の数の散らばり")
        ax.plot(range(top + 1), curve, color=COL["small"], marker="o", ms=4.5, label="ちょうどその個数を置いた盤の、解ける割合"); ax.axvline(m, color=INK, lw=1, ls=":")
        ax.text(m + .4, 101, f"ちょうど置く個数 {m}個", fontsize=9.5, va="bottom"); ax.set_xlim(-.6, 31); ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20))
        ax.text(30.8, 52, f"少ない盤の分 {R(z['gain_from_less'], 2):+.2f}\n多い盤の分 {R(z['loss_from_more'], 2):+.2f}\n合わせて {R(z['sum'], 2):+.2f}ポイント".replace("-", "−"), ha="right", va="bottom", fontsize=10)
        ax.set_xlabel("印の数（個）"); ax.set_title(f"密度{int(d * 100)}%", pad=8)
    axes[0].set_ylabel("盤の割合（%）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, .97))
    save(fig, f"a{NO}_why_direction.png", src() + "。9×9の盤、10,000枚")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
