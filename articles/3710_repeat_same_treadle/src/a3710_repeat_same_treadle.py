"""3710 同じ踏み方を続けて踏んでもよいことにすると、5目以上の浮きは何倍に増えるのか？

共通の場（場の種3705）の布10,000枚で、前の段と違う踏み方だけを選ぶ決まりと、6通りから毎段同じ確率で選ぶ決まりを比べる。
続けて踏む割合を0・6分の1・3分の1・半分に変えた布、線の目数を変えた値、決まりを1つ変えた場、作り直し5通りも数える。
"""
import csv, json, time
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Patch
from common import *

SRC = "出典：作成者が置いた架空の布（記事3710。布の乱数の種 3705）"
MODES = {"①隣の縦糸も同じ枠でよい": dict(end="free"), "③枠に順に通す": dict(end="straight"), "④上げる枠を1〜3つから": dict(sizes=(1, 2, 3)),
         "⑤80本×80段": dict(ends=80, picks=80), "⑥端に触れた浮きを除く": dict(inner=True)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
WARP, WEFT = KINDS[:2], KINDS[2:]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for x in rows:
            w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])


def lo_hi(v):
    return [float(min(v)), float(max(v))]


def boxes(ax, c, warp=True, weft=True, least=LONG):
    """長い浮きを囲む"""
    def runs(line):
        s = 0
        for i in range(1, len(line) + 1):
            if i == len(line) or line[i] != line[s]:
                if i - s >= least: yield s, i - s
                s = i
    if warp:
        for j in range(c.shape[1]):
            for s, n in runs(c[:, j]): ax.add_patch(Rectangle((j - .4, s - .4), .8, n - .2, fill=False, ec=BROWN, lw=1.6))
    if weft:
        for i in range(c.shape[0]):
            for s, n in runs(c[i]): ax.add_patch(Rectangle((s - .4, i - .4), n - .2, .8, fill=False, ec=BROWN, lw=1.6, ls=(0, (2, 1))))


def cloth_ax(ax, c, title):
    ax.imshow(c, cmap=ListedColormap(["white", INK]), vmin=0, vmax=1, interpolation="nearest")
    n, m = c.shape
    ax.vlines(np.arange(-.5, m), -.5, n - .5, color=GRAY, lw=.3); ax.hlines(np.arange(-.5, n), -.5, m - .5, color=GRAY, lw=.3)
    ax.add_patch(Rectangle((-.5, -.5), m, n, fill=False, ec=GRAY, lw=1))
    ax.set_xticks([k for k in range(4, c.shape[1], 5)]); ax.set_xticklabels([k + 1 for k in range(4, c.shape[1], 5)], fontsize=8)
    ax.set_yticks([k for k in range(4, c.shape[0], 5)]); ax.set_yticklabels([k + 1 for k in range(4, c.shape[0], 5)], fontsize=8)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, fontsize=10.5)


def parts(seed=FIELD_SEED, ends=ENDS, picks=PICKS, sizes=(2,), end="no", pick="no"):
    u, v = draw_field(seed); t = lift_table(4, sizes); vv = v[:, :picks]
    th = np.repeat((np.arange(ends) % 4)[None], RUNS, 0) if end == "straight" else (pick_free if end == "free" else pick_no_repeat)(u[:, :ends], 4)
    tr = pick_free(vv, len(t)) if pick == "free" else pick_no_repeat(vv, len(t)) if pick == "no" else pick_with_repeat(vv, len(t), pick)
    return th, t[tr], tr


def hist_of(inner=False, **m):
    th, L, _ = parts(**m); return float_hist(weave(th, L), inner)


def expect(stay, least, threads, eyes):
    """式の値：次の目も同じ側にいる割合が stay の糸 threads 本（1本 eyes 目）で、least 目以上の浮きの数の見込み"""
    return threads * stay ** (least - 1) * (1 + (eyes - least) * (1 - stay))


def stay_of(repeat):
    """続けて踏む割合が repeat のとき、縦糸が次の段も同じ側にいる割合。違う踏み方5通りのうち2通りは、同じ枠を同じ側に置く"""
    return repeat + (1 - repeat) * 2 / 5


def both(repeat, least=LONG):
    a, b = expect(stay_of(repeat), least, ENDS, PICKS), expect(1 / 3, least, PICKS, ENDS)
    return {"warp": a, "weft": b, "all": a + b}


def main():
    t0 = time.time(); got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    A, B = hist_of(), hist_of(pick="free"); a, b = count_long(A), count_long(B); ta, tb = longest(A), longest(B)
    fa, fb = both(0), both(1 / 6)
    out["main"] = {"before": mean_band(a), "after": mean_band(b), "ratio": ratio_band(b, a), "more": mean_band(b - a),
                   "warp": {"before": mean_band(count_long(A, kinds=WARP)), "after": mean_band(count_long(B, kinds=WARP)), "ratio": ratio_band(count_long(B, kinds=WARP), count_long(A, kinds=WARP))},
                   "weft": {"before": mean_band(count_long(A, kinds=WEFT)), "after": mean_band(count_long(B, kinds=WEFT)), "ratio": ratio_band(count_long(B, kinds=WEFT), count_long(A, kinds=WEFT))},
                   "formula": {"before": fa, "after": fb, "ratio": fb["all"] / fa["all"], "warp_ratio": fb["warp"] / fa["warp"]},
                   "longest": {"before": mean_band(ta), "after": mean_band(tb), "more": mean_band(tb - ta), "warp_before": float(longest(A, WARP).mean()), "warp_after": float(longest(B, WARP).mean()),
                               "pct_7up_before": mean_band(100 * (ta >= 7)), "pct_7up_after": mean_band(100 * (tb >= 7)), "max_before": int(ta.max()), "max_after": int(tb.max())}}
    # 別々の布どうしを1枚ずつ比べる：続けてよい布 i と、続けない布 i+5000
    other = np.roll(a, RUNS // 2)
    out["one_by_one"] = {"fewer_pct": mean_band(100 * (b < other)), "same_pct": mean_band(100 * (b == other)),
                         "quantiles_before": [int(q_inv(a, q)) for q in (.1, .5, .9)], "quantiles_after": [int(q_inv(b, q)) for q in (.1, .5, .9)]}
    by = [{"least": L, "before": float(count_long(A, L).mean()), "after": float(count_long(B, L).mean()), **dict(zip(("ratio", "ratio_band_low", "ratio_band_high"), ratio_band(count_long(B, L), count_long(A, L)))),
           "formula_ratio": both(1 / 6, L)["all"] / both(0, L)["all"]} for L in (3, 4, 5, 6, 7)]
    out["by_least"] = by
    lev = []
    for q, name in ((0, "0"), (1 / 6, "6分の1"), (1 / 3, "3分の1"), (1 / 2, "半分")):
        th, L, tr = parts(pick=q); h = float_hist(weave(th, L)); c = count_long(h); t = longest(h)
        lev.append({"repeat": name, "repeat_seen_pct": float(100 * (tr[:, 1:] == tr[:, :-1]).mean()), "long_mean": float(c.mean()), "long_band_low": mean_band(c)[1], "long_band_high": mean_band(c)[2],
                    "ratio": ratio_band(c, a)[0], "formula_long": both(q)["all"], "warp": float(count_long(h, kinds=WARP).mean()), "weft": float(count_long(h, kinds=WEFT).mean()),
                    "longest": float(t.mean()), "longest_band_low": mean_band(t)[1], "longest_band_high": mean_band(t)[2], "pct_7up": float(100 * (t >= 7).mean())})
    out["levels"] = lev; print("levels", round(time.time() - t0, 1), flush=True)
    cases = [{"case": "主な場", "before": float(a.mean()), "after": float(b.mean()), "ratio": float(b.mean() / a.mean()), "longest_before": float(ta.mean()), "longest_after": float(tb.mean()),
              **dict(zip(("longest_more", "longest_more_band_low", "longest_more_band_high"), mean_band(tb - ta)))}]
    for name, m in MODES.items():
        x, y = hist_of(**m), hist_of(**{**m, "pick": "free"}); p, q = count_long(x).mean(), count_long(y).mean()
        cases.append({"case": name, "before": float(p), "after": float(q), "ratio": float(q / p), "longest_before": float(longest(x).mean()), "longest_after": float(longest(y).mean()),
                      **dict(zip(("longest_more", "longest_more_band_low", "longest_more_band_high"), mean_band(longest(y) - longest(x))))})
    out["cases"] = cases
    rm = []
    for s in REMAKE:
        x, y = hist_of(seed=s), hist_of(seed=s, pick="free"); z = count_long(hist_of(seed=s, pick=1 / 3))
        rm.append({"seed": s, "before": float(count_long(x).mean()), "after": float(count_long(y).mean()), "ratio": float(count_long(y).mean() / count_long(x).mean()),
                   "warp_ratio": float(count_long(y, kinds=WARP).mean() / count_long(x, kinds=WARP).mean()), "weft_ratio": float(count_long(y, kinds=WEFT).mean() / count_long(x, kinds=WEFT).mean()),
                   "long_repeat_third": float(z.mean()), "longest_before": float(longest(x).mean()), "longest_after": float(longest(y).mean()), "pct_7up_after": float(100 * (longest(y) >= 7).mean())})
    out["remake"] = {"runs": rm, "range": {k: lo_hi([x[k] for x in rm]) for k in rm[0] if k != "seed"}}
    json.dump(out, open(RES / "a3710_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "levels.csv", lev); wcsv(RES / "by_least.csv", by); wcsv(RES / "cases.csv", cases); wcsv(RES / "remake.csv", rm)
    wcsv(DATA / "cloths.csv", [{"cloth": n + 1, "long_before": int(a[n]), "long_after": int(b[n]), "longest_before": int(ta[n]), "longest_after": int(tb[n])} for n in range(RUNS)])
    print("cases", round(time.time() - t0, 1), flush=True)

    # 図1：見本の布（増える向きの最初の番号）
    n = int(np.flatnonzero((b > a) & (tb > ta))[0]); out_n = n + 1
    fig, ax = plt.subplots(1, 2, figsize=(11, 6.2)); weft_long = 0
    for q, (pk, lab, col) in enumerate((("no", "続けて踏まない", BLUE), ("free", "続けて踏んでもよい", ORANGE))):
        th, L, tr = parts(pick=pk); c = weave(th[n:n + 1], L[n:n + 1])[0]; cloth_ax(ax[q], c, f"{lab}：5目以上 {int((a, b)[q][n])}か所、最長 {int((ta, tb)[q][n])}目")
        ax[q].title.set_color(INK); boxes(ax[q], c)
        for i in np.flatnonzero(tr[n, 1:] == tr[n, :-1]) + 1: ax[q].plot([ENDS - .1, ENDS + .9], [i, i], color=ORANGE, lw=3, clip_on=False)
        ax[q].set_xlim(-.5, ENDS - .5); weft_long += int(count_long(float_hist(c[None]), kinds=WEFT)[0])
        ax[q].set_xlabel("縦糸（本目）", fontsize=9); ax[q].set_ylabel("段（段目）", fontsize=9)
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="縦糸が表の目"), Patch(fc="white", ec=GRAY, label="横糸が表の目"), Patch(fc="white", ec=BROWN, lw=1.6, label="5目以上の浮き（" + ("実線は縦糸、点線は横糸" if weft_long else "この布では縦糸だけ") + "）"),
                        Patch(fc=ORANGE, label="右の印：前の段と同じ踏み方の段")], loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(.5, -.01))
    fig.suptitle(f"{out_n}枚目の布（" + ("" if n == 0 else "5目以上の数と最長がどちらも増える、最初の番号。") + "同じ通し方、同じ乱数）", fontsize=11.5)
    fig.tight_layout(rect=(0, .03, 1, 1)); save(fig, "a3710_cloth.png", SRC)

    # 図2：縦糸と横糸に分ける
    m = out["main"]; fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for q, (k, col, l_) in enumerate((("before", BLUE, "続けて踏まない"), ("after", ORANGE, "続けて踏んでもよい"))):
        for g_, (name, z, f_) in enumerate((("縦糸", m["warp"][k], m["formula"][k]["warp"]), ("横糸", m["weft"][k], m["formula"][k]["weft"]), ("合計", m[k], m["formula"][k]["all"]))):
            x = g_ + (q - .5) * .38; ax.bar(x, z[0], .36, color=col, label=l_ if g_ == 0 else None)
            ax.plot([x - .18, x + .18], [f_] * 2, ls=":", lw=2, color=INK, label="式の値" if g_ == q == 0 else None)
            ax.text(x, z[0] + 1.4, f"{z[0]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(["縦糸の浮き", "横糸の浮き", "合計"]); ax.set_ylim(0, 70); ax.set_ylabel("5目以上の浮き（1枚あたりのか所）")
    ax.set_title("増えるのは縦糸だけで、横糸は変わらない", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left"); save(fig, "a3710_warp_weft.png", SRC)

    # 図3：続けて踏む割合
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2)); x = [0, 1 / 6, 1 / 3, 1 / 2]; xs = np.linspace(0, .5, 60)
    ax[0].plot(xs, [both(q)["all"] for q in xs], ls=":", color=INK, label="式の値")
    for q, l_ in enumerate(lev):
        ax[0].plot(x[q], l_["long_mean"], "o", ms=8, color=BLUE if q == 0 else ORANGE, label={0: "続けて踏まない", 1: "続けて踏む"}.get(q))
        ax[1].plot(x[q], l_["longest"], "o", ms=8, color=BLUE if q == 0 else ORANGE)
        ax[0].text(x[q] + (.015 if q < 3 else 0), l_["long_mean"] - (7 if q < 3 else 15), f"{l_['long_mean']:.2f}", ha="left" if q < 3 else "center", fontsize=9); ax[1].text(x[q] + (.015 if q < 3 else -.015), l_["longest"] - .75, f"{l_['longest']:.2f}", ha="left" if q < 3 else "right", fontsize=9)
    ax[0].set_ylim(0, 135); ax[1].set_ylim(0, 13); ax[0].legend(frameon=False, fontsize=9, loc="upper left")
    for z, yl, tt in ((ax[0], "5目以上の浮き（1枚あたりのか所）", "5目以上の浮きの数"), (ax[1], "いちばん長い浮きの平均（目）", "いちばん長い浮き")):
        z.set_xticks(x); z.set_xticklabels(["0", "6分の1", "3分の1", "半分"]); z.set_xlim(-.05, .56); z.set_xlabel("前の段と同じ踏み方を続ける割合"); z.set_ylabel(yl); z.set_title(tt, fontsize=12)
    fig.tight_layout(); save(fig, "a3710_repeat_share.png", SRC)
    print("done", round(time.time() - t0, 1), round(time.process_time(), 1), "cloth", out_n)


if __name__ == "__main__":
    main()
