"""3715 4つの枠に順に通すのと、折り返して通すのとで、踏み方がでたらめのとき、3目以上の浮きは何倍違うか（織り柄の糸の浮き）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の布（乱数の種 3705。記事3715）"
DRAFTS = {"straight": [0, 1, 2, 3], "point": [0, 1, 2, 3, 2, 1], "point_double": [0, 1, 2, 3, 3, 2, 1, 0]}
CASES = {"主な場": {}, "続けて同じ踏み方でよい": dict(repeat=True), "上げる枠を1〜3つから": dict(sizes=(1, 2, 3)),
         "80本×80段": dict(ends=80, picks=80), "端に触れた浮きを除く": dict(inner=True)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
LEAST = (3, 4, 5)
WARP, WEFT = KINDS[:2], KINDS[2:]


def line(draft, ends=ENDS):
    d = np.array(DRAFTS[draft]); return d[np.arange(ends) % len(d)]


def hist_of(draft, seed=FIELD_SEED, ends=ENDS, picks=PICKS, sizes=(LIFT,), repeat=False, inner=False, cloth=False):
    u, v = draw_field(seed); t = lift_table(SHAFTS, sizes)
    th = pick_no_repeat(u[:, :ends], SHAFTS) if draft == "random" else np.repeat(line(draft, ends)[None], RUNS, 0)
    c = weave(th, t[(pick_free if repeat else pick_no_repeat)(v[:, :picks], len(t))])
    return c if cloth else float_hist(c, inner)


def long_runs(same, n, least, inner=False):
    """長さ n の並びで、次も同じ側になる見込みが same のとき、least 目以上の続きの数の見込み"""
    total = 0. if inner else same ** (least - 1)                  # 1目目から始まる続き
    for start in range(2, n - least + 2):
        total += (1 - same) * (same ** (least - 1) - (same ** (n - start) if inner else 0))
    return total


def by_formula(draft, least, ends=ENDS, picks=PICKS, sizes=(LIFT,), repeat=False, inner=False):
    """1枚あたりの見込み（縦糸の分、横糸の分）。どの段も、どの上げ方も同じ確率で出る"""
    t = lift_table(SHAFTS, sizes); up = t[:, 0]; m = len(t)
    stay = [(up == s).sum() / m if repeat else ((up == s).sum() - 1) / (m - 1) for s in (True, False)]
    assert abs(stay[0] - stay[1]) < 1e-12
    warp = ends * long_runs(stay[0], picks, least, inner)
    if draft == "random":
        return warp, picks * long_runs(1 / 3, ends, least, inner)  # 2つ上げのとき、隣の縦糸が同じ側に出るのは3つに1つ
    h = float_hist(t[:, line(draft, ends)][:, None, :], inner)
    return warp, float(picks * count_long(h, least, WEFT).mean())


def by_hand(cloth, least):
    """別の作り：1目ずつたどって least 目以上の浮きを数える（布1枚。縦糸の分、横糸の分）"""
    out = []
    for lines in (cloth.T.tolist(), cloth.tolist()):
        n = 0
        for x in lines:
            run = 1
            for a, b in zip(x, x[1:] + [None]):
                if a == b:
                    run += 1
                else:
                    n += run >= least; run = 1
        out.append(n)
    return out


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def summary(h, L):
    return {"count": mean_band(count_long(h, L)), "warp": float(count_long(h, L, WARP).mean()), "weft": float(count_long(h, L, WEFT).mean())}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H = {d: hist_of(d) for d in ("straight", "point", "point_double", "random")}
    out["threading"] = {}
    for L in LEAST:
        out["threading"][L] = {}
        for d, h in H.items():
            r = summary(h, L); r["times"] = ratio_band(count_long(h, L), count_long(H["straight"], L))
            r["formula_warp"], r["formula_weft"] = by_formula(d, L); r["formula_times"] = (r["formula_warp"] + r["formula_weft"]) / sum(by_formula("straight", L))
            out["threading"][L][d] = r
    a, b = count_long(H["straight"], 3), count_long(H["point"], 3)
    wa, wb = longest(H["straight"]), longest(H["point"])
    out["per_cloth"] = {"pct_point_more": float(100 * (b > a).mean()), "smallest_difference": int((b - a).min()),
                        "weft_point_q10_50_90": [int(q_inv(count_long(H["point"], 3, WEFT), q)) for q in (.1, .5, .9)],
                        "times_q10_50_90": [float(q_inv(b / a, q)) for q in (.1, .5, .9)],
                        "longest": [float(wa.mean()), float(wb.mean())], "pct_longest_same": float(100 * (wa == wb).mean()),
                        "longest_weft_max": [int(longest(H[d], WEFT).max()) for d in ("straight", "point")]}
    t = lift_table(); rows = {d: count_long(float_hist(t[:, line(d)][:, None, :]), 3, WEFT) for d in ("straight", "point")}
    out["one_row"] = {d: [int(x) for x in v] for d, v in rows.items()}
    write(DATA / "cloths.csv", ["cloth", "straight_3up", "point_3up", "point_3up_weft"], [(q + 1, int(a[q]), int(b[q]), int(w)) for q, w in enumerate(count_long(H["point"], 3, WEFT))])
    out["cases"] = {}
    for name, m in CASES.items():
        s, p = (H["straight"], H["point"]) if not m else (hist_of("straight", **m), hist_of("point", **m)); out["cases"][name] = {}
        for L in LEAST:
            fs, fp = by_formula("straight", L, **m), by_formula("point", L, **m)
            out["cases"][name][L] = {"straight": summary(s, L), "point": summary(p, L), "times": ratio_band(count_long(p, L), count_long(s, L)),
                                     "formula_straight": fs, "formula_point": fp, "formula_times": sum(fp) / sum(fs)}
    rm = []
    for s in REMAKE:
        x, y = hist_of("straight", seed=s), hist_of("point", seed=s); rm.append([count_long(y, L).mean() / count_long(x, L).mean() for L in LEAST])
        out.setdefault("remake_pct_point_more", []).append(float(100 * (count_long(y, 3) > count_long(x, 3)).mean()))
    out["remake"] = {L: [float(min(r[i] for r in rm)), float(max(r[i] for r in rm))] for i, L in enumerate(LEAST)}
    C = {d: hist_of(d, cloth=True)[:20] for d in ("straight", "point")}
    out["by_hand"] = {"cloths": 20, "same": all(by_hand(C[d][q], L) == [int(count_long(H[d], L, k)[q]) for k in (WARP, WEFT)] for d in C for q in range(20) for L in LEAST)}
    json.dump(out, open(RES / "a3715_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f6 = lambda v: [f"{x:.6f}" for x in v]
    write(RES / "threading.csv", ["least", "threading", "mean", "band_low", "band_high", "warp", "weft", "formula_warp", "formula_weft", "times_of_straight", "times_low", "times_high"],
          [(L, d, *f6((*r["count"], r["warp"], r["weft"], r["formula_warp"], r["formula_weft"], *r["times"]))) for L, x in out["threading"].items() for d, r in x.items()])
    write(RES / "cases.csv", ["case", "least", "straight", "point", "times", "times_low", "times_high", "formula_times", "straight_weft", "point_weft"],
          [(n, L, *f6((r["straight"]["count"][0], r["point"]["count"][0], *r["times"], r["formula_times"], r["straight"]["weft"], r["point"]["weft"]))) for n, x in out["cases"].items() for L, r in x.items()])

    # 図1：縦糸の分と横糸の分
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); r = out["threading"][3]
    for i, (d, c, n) in enumerate((("straight", BLUE, "順に通す"), ("point", ORANGE, "折り返して通す"), ("random", GRAY, "でたらめに通す"))):
        ax.bar(i, r[d]["warp"], .55, color=c); ax.bar(i, r[d]["weft"], .55, bottom=r[d]["warp"], color=c, hatch="///", ec="white", lw=0)
        ax.text(i, r[d]["count"][0] + 7, f"{round_half_up(r[d]['count'][0], 1):g}か所", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["順に通す", "折り返して通す", "でたらめに通す"]); ax.set_ylim(0, 400); ax.set_ylabel("3目以上の浮き（1枚の平均）")
    P = matplotlib.patches.Patch
    ax.legend(handles=[P(fc=LIGHT, ec=INK, label="塗り：縦糸の浮き"), P(fc=LIGHT, ec=INK, hatch="///", label="斜線：横糸の浮き")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("折り返して増えた分は、横糸の浮き（10,000枚）")
    save(fig, "a3715_threading.png", SRC, y=-.03)

    # 図2：何目以上で数えるかと、決まりを変えたとき
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=(1, 1.7)))
    v = [out["threading"][L]["point"]["times"][0] for L in LEAST]; ax[0].bar(range(3), v, .55, color=ORANGE)
    ax[0].set_xticks(range(3)); ax[0].set_xticklabels([f"{L}目以上" for L in LEAST]); ax[0].set_title("数える線を変える（主な場）", fontsize=12)
    n = list(CASES); w = [[out["cases"][k][L]["times"][0] for k in n] for L in (3, 4)]; ax[1].set_xticks(range(5)); ax[1].set_title("決まりを1つ変える", fontsize=12)
    ax[1].bar(np.arange(5) - .2, w[0], .38, color=[ORANGE] + [GRAY] * 4); ax[1].bar(np.arange(5) + .2, w[1], .38, color=[ORANGE] + [GRAY] * 4, hatch="///", ec="white", lw=0)
    ax[1].set_xticklabels(["主な場", "続けて同じ\n踏み方でよい", "上げる枠を\n1〜3つから", "80本×80段", "端に触れた\n浮きを除く"], fontsize=9.5)
    for z, bars in zip(ax, ([(0, v)], [(-.2, w[0]), (.2, w[1])])):
        for dx, y in bars:
            for i, q in enumerate(y):
                z.text(i + dx, q + .04, f"{round_half_up(q, 2):.2f}" + ("倍" if len(bars) == 1 else ""), ha="center", fontsize=10)
        z.set_ylim(0, 2.9); dot = z.axhline(1, color=INK, ls=":", lw=1.4, label="1倍（順に通すのと同じ）")
    ax[0].legend(frameon=False, fontsize=9, loc="upper right")
    ax[1].legend(handles=[P(fc=LIGHT, ec=INK, label="塗り：3目以上"), P(fc=LIGHT, ec=INK, hatch="///", label="斜線：4目以上"), dot], frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax[0].set_ylabel("順に通すときの何倍か"); fig.subplots_adjust(wspace=.16)
    save(fig, "a3715_lines_and_cases.png", SRC, y=-.05)

    # 図3：1枚目の布の左上
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.2)); E, Q = 24, 16
    for k, (d, n) in enumerate((("straight", "順に通す"), ("point", "折り返して通す"))):
        c = C[d][0][:Q, :E]; z = ax[k]
        z.imshow(np.where(c[..., None], matplotlib.colors.to_rgb(INK), (1, 1, 1)), interpolation="nearest")
        for g in range(E + 1): z.plot([g - .5] * 2, [-.5, Q - .5], color=GRAY, lw=.5)
        for g in range(Q + 1): z.plot([-.5, E - .5], [g - .5] * 2, color=GRAY, lw=.5)
        full = C[d][0][:Q]
        for i in range(Q):
            s = 0
            for j in range(1, ENDS + 1):
                if j == ENDS or full[i, j] != full[i, s]:
                    if j - s >= 3 and j <= E:
                        z.add_patch(plt.Rectangle((s - .5, i - .5), j - s, 1, fill=False, ec=BROWN, lw=2.4))
                    s = j
        z.set_xticks(range(E)); z.set_xticklabels(line(d)[:E] + 1, fontsize=8.5); z.xaxis.tick_top(); z.tick_params(length=0); z.set_yticks([]); z.set_title(n, fontsize=12.5, pad=8)
        z.set_xlabel("上の数字は、縦糸を通した枠の番号", fontsize=9)
    fig.legend(handles=[P(fc=INK, label="縦糸が表"), P(fc="white", ec=GRAY, label="横糸が表"), P(fc="white", ec=BROWN, lw=2.4, label="3目続く横糸の浮き")], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, .03))
    fig.suptitle("踏み方が同じ布（1枚目）の、左上の24本×16段", fontsize=13, y=.97)
    save(fig, "a3715_cloth1.png", SRC, y=.02)


if __name__ == "__main__":
    main()
