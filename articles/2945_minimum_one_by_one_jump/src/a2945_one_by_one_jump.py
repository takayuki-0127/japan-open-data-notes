"""2945 下限を5人から12人まで1人ずつ上げたとき、中止の割合がいちばん大きく跳ねる所（開く人数の下限）"""
import json, time
from common import *

NO = 2945
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937）"
BIG = 20000                      # 期の数（1位と2位の差が小さいので、共通の場の2,000期の10倍）
REMADE = (293701, 293702, 293703)
MS = range(5, 13)                # 下限
JS = range(6, 13)                # 跳ねを見る所（下限を m-1 人から m 人へ）


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def jumps(n):
    """下限を m-1 人から m 人にしたときの、中止の割合の増え（期ごと）＝ちょうど m-1 人の回の割合"""
    return {m: (n < m).mean(1) - (n < m - 1).mean(1) for m in JS}


def P(count, total):
    """回の数から出す割合（%）。整数どうしで割ってから四捨五入する"""
    return R(100 * int(count) / int(total))


def top_two(j):
    o = sorted(j, key=lambda m: -j[m].mean())
    return o[0], o[1], mean_band(j[o[0]] - j[o[1]])


def formula_peak(M, sp):
    """式で、跳ねがいちばん大きい下限（同じ高さなら2つとも）。5〜12人の外も見る"""
    e = exact_counts(M, sp); return [int(i) + 1 for i in np.flatnonzero(e >= e.max() * (1 - 1e-9))]


def main():
    t0 = time.time(); out = {"field_check": field(), "terms": BIG}
    n = make_field(8, terms=BIG)["apply"]; e = exact_counts(8); j = jumps(n)
    rows = []
    for m in MS:
        s = mean_band((n < m).mean(1)); b = band(mean_band(j[m]), 100) if m in j else [None] * 3
        if m in j: b[0] = P((n == m - 1).sum(), n.size)
        rows.append({"minimum": m, "stop_pct": P((n < m).sum(), n.size), "stop_lo": R(100 * s[1]), "stop_hi": R(100 * s[2]), "stop_formula_pct": R(100 * exact_stop(m, 8)),
                     "jump_pt": b[0], "jump_lo": b[1], "jump_hi": b[2], "jump_formula_pt": R(100 * e[m - 1]) if m in j else None,
                     "ratio": R((n < m).sum() / (n < m - 1).sum()) if m in j else None, "ratio_formula": R(exact_stop(m, 8) / exact_stop(m - 1, 8)) if m in j else None})
    write_csv(RES / "by_minimum.csv", rows)
    a, b, d = top_two(j)
    out["main"] = {"mean": 8, "by_minimum": rows, "top": a, "second": b, "gap_top_second_pt": band(d, 100), "gap_formula_pt": R(100 * (e[a - 1] - e[b - 1])),
                   "third_vs_second_pt": band(mean_band(j[7] - j[9]), 100)}
    # 1期（200回）だけを見たとき、いちばん跳ねる所はどこになるか
    J = np.stack([np.rint(200 * j[m]).astype(int) for m in JS], 1); mx = J == J.max(1, keepdims=True); one = mx.sum(1) == 1
    rows1 = [{"minimum": m, "only_top_pct": R(100 * (mx[:, i] & one).mean()), "top_with_ties_pct": R(100 * mx[:, i].mean()),
              "jump_count_q10": int(q_inv(J[:, i], .1)), "jump_count_q90": int(q_inv(J[:, i], .9))} for i, m in enumerate(JS)]
    write_csv(RES / "one_term_top.csv", rows1)
    i8, i7 = list(JS).index(8), list(JS).index(7)
    out["one_term"] = {"rows": rows1, "tie_at_top_pct": R(100 * (~one).mean()), "jump8_smaller_than_jump7_pct": band(mean_band(J[:, i8] < J[:, i7]), 100), "only_top_8_pct": band(mean_band(mx[:, i8] & one), 100)}
    # 作り直した場
    rem = [{"seed": 2937, "terms": BIG, "top": a, "second": b, "gap_pt": R(100 * d[0]), "gap_lo": R(100 * d[1]), "gap_hi": R(100 * d[2])}]
    for sd in REMADE:
        x, y, g = top_two(jumps(make_field(8, seed=sd, terms=BIG)["apply"])); rem.append({"seed": sd, "terms": BIG, "top": x, "second": y, "gap_pt": R(100 * g[0]), "gap_lo": R(100 * g[1]), "gap_hi": R(100 * g[2])})
    for sd in (2937,) + REMADE:
        x, y, g = top_two(jumps(make_field(8, seed=sd)["apply"])); rem.append({"seed": sd, "terms": TERMS, "top": x, "second": y, "gap_pt": R(100 * g[0]), "gap_lo": R(100 * g[1]), "gap_hi": R(100 * g[2])})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    # 平均とばらつきを変える（いちばん高い所は式、差は数えた値も）
    var = []
    for M, sp in ((8, .3), (10, .3), (12, .3), (8, .1), (8, .5), (10, .5), (12, .5)):
        q = exact_counts(M, sp); pk = formula_peak(M, sp); x, y, g = top_two(j if (M, sp) == (8, .3) else jumps(make_field(M, sp, terms=BIG)["apply"]))
        var.append({"mean": M, "spread": sp, "formula_top_minimum": "と".join(map(str, pk)), "formula_top_jump_pt": R(100 * q[pk[0] - 1]), "counted_top": x, "counted_second": y,
                    "counted_gap_pt": R(100 * g[0]), "gap_lo": R(100 * g[1]), "gap_hi": R(100 * g[2]), "gap_band_has_zero": bool(g[1] <= 0 <= g[2]), "stop_at_mean_formula_pct": R(100 * exact_stop(M, M, sp))})
    write_csv(RES / "variants.csv", var); out["variants"] = var
    pts = [{"mean": M, "spread": sp, "minimum": m, "jump_formula_pt": R(100 * exact_counts(M, sp)[m - 1])} for sp in (.3, .5) for M in (8, 10, 12) for m in range(2, 19)]
    write_csv(DATA / "jump_formula.csv", pts)
    dump(out)

    # 図1：下限ごとの、開いた回と中止になった回
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); x = [r["minimum"] for r in rows]; s = np.array([r["stop_pct"] for r in rows])
    ax.bar(x, s, color=ORANGE, width=.65, label="中止になった回"); ax.bar(x, 100 - s, bottom=s, color=BLUE, width=.65, label="開いた回")
    for m, v in zip(x, s): ax.text(m, v - 1.5, f"{R(v, 1):.1f}%", ha="center", va="top", fontsize=10, color=INK)
    ax.set_ylim(0, 100); ax.set_xticks(x); ax.set_xticklabels([f"{m}人" for m in x]); ax.set_xlabel("下限"); ax.set_ylabel("回の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.0)); ax.set_title("下限を1人ずつ上げたときの中止の割合（見込みの平均8人）", pad=30)
    save(fig, f"a{NO}_stop_by_minimum.png", SRC)

    # 図2：跳ねの大きさと、1位と2位の差
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": .28})
    v = [100 * j[m].mean() for m in JS]; ax.bar(list(JS), v, color=ORANGE, width=.65, label="数えた値（400万回）"); ax.plot(list(JS), [100 * e[m - 1] for m in JS], "o", color=INK, ms=5, label="式の値")
    for m, y in zip(JS, v): ax.text(m, y + .35, f"{R(y, 2):.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(list(JS)); ax.set_xticklabels([f"{m-1}→{m}人" for m in JS], fontsize=9); ax.set_ylim(0, 14); ax.set_ylabel("中止の割合の増え（ポイント）"); ax.set_xlabel("下限の上げ方"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2); ax.set_title("1人上げるごとの跳ね", fontsize=12)
    lab = ["主な場", "作り直し1", "作り直し2", "作り直し3"]
    for k, (T, c, mk, off) in enumerate(((BIG, BLUE, "o", -.13), (TERMS, GRAY, "s", .13))):
        q = [r for r in rem if r["terms"] == T]
        assert all((r["top"], r["second"]) == (8, 7) for r in q)
        g8 = np.array([[r["gap_pt"], r["gap_lo"], r["gap_hi"]] for r in q]); bx.errorbar(np.arange(4) + off, g8[:, 0], yerr=[g8[:, 0] - g8[:, 1], g8[:, 2] - g8[:, 0]], fmt=mk, color=c, capsize=4, label=f"{T:,}期で数えた差")
    bx.axhline(0, color=INK, lw=.8); bx.axhline(100 * (e[7] - e[6]), color=GREEN, lw=1.2, label="式の差")
    bx.set_xticks(range(4)); bx.set_xticklabels(lab, fontsize=9); bx.set_ylim(-.2, .85); bx.set_ylabel("8人の所の跳ね−7人の所の跳ね（ポイント）", fontsize=9.5); bx.legend(frameon=False, fontsize=8.5, loc="upper right"); bx.set_title("1位と2位の差と、その幅", fontsize=12)
    save(fig, f"a{NO}_jump_and_gap.png", SRC + "。作り直しは乱数の種 293701〜293703")

    # 図3：平均とばらつきを変えたときの山（式）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"wspace": .08})
    for ax, sp in zip(axes, (.3, .5)):
        for M, c, mk in ((8, BLUE, "o"), (10, ORANGE, "s"), (12, GRAY, "^")):
            q = 100 * exact_counts(M, sp); x = np.arange(2, 19); pk = formula_peak(M, sp); ax.plot(x, q[x - 1], "-", color=c, lw=1.3, marker=mk, ms=4, label=f"見込みの平均{M}人（山は{'人と'.join(map(str, pk))}人の所）"); ax.plot(pk, q[np.array(pk) - 1], mk, color=c, ms=11, mec=INK, mew=1.2)
        ax.set_xlabel("下限（1人少ない下限から、この人数へ上げる）"); ax.set_xticks(range(2, 19, 2)); ax.set_ylim(0, 15); ax.set_title(f"見込みのばらつき{sp}", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    axes[0].set_ylabel("中止の割合の増え（ポイント、式）")
    save(fig, f"a{NO}_peak_place.png", SRC + "。黒いふちの大きな印が、いちばん高い所")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
