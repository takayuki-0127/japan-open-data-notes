"""2929 幅で切ると、語の途中で切れる見出しは切られた見出しの何%で、語の切れ目まで戻して切ると、残る字数は平均何字減るのか？（見出しの切り詰め）

架空の見出し10,000本を100組。表示の幅12・20・32で切り、残した最後の字の後ろが語の切れ目かを見る。
次に、その手前の語の切れ目まで戻し、残る字数がいくつ減るかを数える。この場面で足した乱数はない。
"""
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の見出し（記事2929、乱数の種 2925）"


# ---------------- 書き出しと集計の小さな関数 ----------------
ALT = [("長さのばらつき0.25", dict(sd=.25)), ("長さのばらつき0.45", dict(sd=.45)),
       ("全角だけの見出し1割", dict(kind_p=(.1, .6, .3))), ("全角だけの見出し5割", dict(kind_p=(.5, .4, .1))),
       ("語が短い（全角1〜6字だけ）", dict(full_len=((1, 3, .5), (4, 6, .5)))),
       ("語が長い（7字以上が4割）", dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15))))]
ALT_SETS, SEEDS, SEED_SETS = 20, (292501, 292502, 292503), 30
SEED_CHECK, SEED_CHECK_SETS = tuple(range(292901, 292921)), 30      # 式を外したのが偶然かを見る種20通り
KINDS = ("全角だけ", "まざる", "半角が多い")


def band(v):
    """組ごとの値 → 平均・散らばりの幅・1組（10,000本）の10%点と90%点"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "set_q10": float(q_inv(v, .1)), "set_q90": float(q_inv(v, .9))}


def pct(x, where=None):
    return 100 * by_set(x, where)


def show(d, nd=4):
    return f"{round_half_up(d['mean'], nd)}［{round_half_up(d['lo'], nd)}〜{round_half_up(d['hi'], nd)}］"


def txt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as g:
        ks = list(rows[0]); g.write(",".join(ks) + "\n")
        for r in rows:
            g.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, d):
    return {f"{name}_{k}": v for k, v in d.items()}


def prep(**kw):
    f = make_field(**kw); c, w = cum_width(f)
    return f, c, w


def other_fields(fn, seed_fn=None):
    """置き方を変えた6つ（20組ずつ）と、種を変えて作り直した場（30組ずつ）で fn を流す"""
    a = []
    for name, kw in ALT:
        f, c, w = prep(sets=ALT_SETS, **kw)
        a.append({"setting": name, "width_mean": float(w.mean() / 2), **fn(f, c, w)}); del f, c, w
        print(" ", name, flush=True)
    s = []
    for sd in SEEDS:
        f, c, w = prep(seed=sd, sets=SEED_SETS)
        s.append({"seed": sd, **fn(f, c, w), **(seed_fn(f, c, w) if seed_fn else {})}); del f, c, w
        print(" ", sd, flush=True)
    return a, s


def write_main(name, out):
    with open(RES / name, "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)


def full_only_formula(k, full_len=FULL_LEN):
    """全角だけの見出しを k 字で切るときの、戻した字数 r の割合（式）。
    ひとまとまり＝語（20%の割合で記号1字が付く）。切れ目がちょうど j 字目の後ろに来る割合 u[j] を前から順に足し上げる"""
    c = length_table(full_len); p = np.diff(np.concatenate([[0.0], c]))
    unit = np.zeros(len(p) + 2); unit[1:-1] += (1 - SYM_P) * p; unit[2:] += SYM_P * p
    over = 1 - np.cumsum(unit)                             # ひとまとまりが j 字より長い割合
    u = np.zeros(k + 1); u[0] = 1.0
    for j in range(1, k + 1):
        u[j] = sum(unit[i] * u[j - i] for i in range(1, min(j, len(unit) - 1) + 1))
    return np.array([u[r] * (max(over[k - r], 0.0) if k - r < len(over) else 0.0) for r in range(k + 1)])


def cut_and_back(f, c, w, W):
    """切られるか・幅で切って残る字数・語の切れ目まで戻して残る字数"""
    k = keep_width(c, 2 * (W - MARK))
    return w > 2 * W, k.astype(int), at(last_break(f), k).astype(int)


def two_values(f, c, w):
    cut, k, r = cut_and_back(f, c, w, 20)
    return {**flat("mid", band(pct(r < k, cut))), **flat("less", band(by_set(k - r, cut)))}


def full_only_check(f, c, w):
    """作り直した場で、全角だけの見出しの減る字数を式と比べる"""
    o = {}
    for W in (12, 20):
        cut, k, r = cut_and_back(f, c, w, W); b = band(by_set(k - r, cut & (f["kind"] == 0)))
        e = float((full_only_formula(W - 1) * (W - 1 - np.arange(W))).sum())
        o.update({**flat(f"full_only_less_width{W}", b), f"formula_less_width{W}": e, f"formula_inside_width{W}": bool(b["lo"] <= e <= b["hi"])})
    return o


def one_by_one(f, W, n_check=4000):
    """1本ずつ字の並びをたどる別の作りで、切られるか・残る字数・戻して残る字数を数え直し、合わない数を返す"""
    c, w = cum_width(f); cut, k, r = cut_and_back(f, c, w, W)[:3]; bad = 0
    for i in range(n_check):
        n = int(f["n"][i]); wid = [.5 if v == HALF else 1. for v in f["ch"][i, :n]]; s = 0.; keep = back = 0
        for j in range(n):
            s += wid[j]
            if s > W - MARK:
                break
            keep = j + 1
            if f["end"][i, j]:
                back = j + 1
        is_cut = sum(wid) > W
        bad += is_cut != bool(cut[i]) or (is_cut and (keep != k[i] or back != r[i]))
    return int(bad)


def seed_check(value, formula, widths):
    """数えた幅が式の値を外すのが偶然かを見る。種だけを変え、全角だけの見出しを30組（30万本）ずつ20通り作って式と比べる。
    あわせて、主な場と同じ種で100組の全部を全角だけにした場も数える"""
    def row(seed, sets):
        f, c, w = prep(seed=seed, sets=sets, kind_p=(1., 0., 0.)); o = {"seed": seed}
        for W in widths:
            m, lo, hi = mean_band(value(f, c, w, W)); o.update({f"width{W}_mean": m, f"width{W}_lo": lo, f"width{W}_hi": hi})
        return o
    rows = [row(s, SEED_CHECK_SETS) for s in SEED_CHECK]; o = {"rows": rows, "by_width": {}, "same_seed_all_full": row(FIELD_SEED, SETS)}
    for W in widths:
        e = formula[W]; m = [r[f"width{W}_mean"] for r in rows]; a, lo, hi = mean_band(m)
        gap = [(r[f"width{W}_mean"] - e) / ((r[f"width{W}_hi"] - r[f"width{W}_lo"]) / 3.92) for r in rows]
        o["by_width"][str(W)] = {"formula": e, "mean_above": sum(x > e for x in m), "mean_below": sum(x < e for x in m),
                                 "band_all_above": sum(r[f"width{W}_lo"] > e for r in rows), "band_all_below": sum(r[f"width{W}_hi"] < e for r in rows),
                                 "largest_gap_in_se": max(map(abs, gap)), "min": min(m), "max": max(m), "mean_of_seeds": [a, lo, hi]}
    return o


def full_less(f, c, w, W):
    cut, k, r = cut_and_back(f, c, w, W)
    return by_set(k - r, cut)


def main():
    t0 = time.time()
    f, c, w = prep()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "by_width": {}}
    rows, kinds, dist, form = [], [], [], []
    for W in WIDTHS:
        cut, k, r = cut_and_back(f, c, w, W); mid = r < k; d = k - r
        room_b, room_k = (2 * (W - 1) - at(c, r).astype(int)) / 2, (2 * (W - 1) - at(c, k).astype(int)) / 2
        res = {"cut_all": int(cut.sum()), "mid_all": int((cut & mid).sum()),
               "mid_pct": band(pct(mid, cut)), "mid_pct_of_all_headlines": band(pct(cut & mid)),
               "keep_chars": band(by_set(k, cut)), "back_chars": band(by_set(r, cut)),
               "less_chars": band(by_set(d, cut)), "less_chars_mid_only": band(by_set(d, cut & mid)),
               "less_median": int(q_inv(d[cut], .5)), "less_q90": int(q_inv(d[cut], .9)), "less_max": int(d[cut].max()),
               "unused_width_back": band(by_set(room_b, cut)), "unused_width_cut": band(by_set(room_k, cut))}
        out["by_width"][str(W)] = res
        rows.append({"display_width": W, **flat("mid", res["mid_pct"]), **flat("less", res["less_chars"])})
        for j in range(3):
            q = cut & (f["kind"] == j)
            kinds.append({"display_width": W, "kind": KINDS[j], **flat("mid", band(pct(mid, q))), **flat("less", band(by_set(d, q)))})
        p = full_only_formula(W - 1); q = cut & (f["kind"] == 0)
        a, b = band(pct(mid, q)), band(by_set(d, q)); fm = 100 * (1 - p[-1]); fl = float((p * (W - 1 - np.arange(W))).sum())
        form.append({"display_width": W, "formula_mid": float(fm), "counted_mid": a["mean"], "counted_mid_lo": a["lo"], "counted_mid_hi": a["hi"],
                     "formula_less": fl, "counted_less": b["mean"], "counted_less_lo": b["lo"], "counted_less_hi": b["hi"]})
        if W == 20:
            n = np.bincount(d[cut], minlength=1)
            dist = [{"less_chars": i, "headlines": int(v), "pct": float(100 * v / n.sum())} for i, v in enumerate(n)]
            out["less_7_or_more_pct"] = band(pct(d >= 7, cut)); out["less_10_or_more_pct"] = band(pct(d >= 10, cut))
    out["by_kind"], out["full_only_formula"], out["less_distribution_20"] = kinds, form, dist
    out["formula_word_len"] = [{"setting": n, "formula_mid": float(100 * (1 - full_only_formula(19, L)[-1])),
                                "formula_less": float((full_only_formula(19, L) * (19 - np.arange(20))).sum())}
                               for n, L in (("主な場", FULL_LEN), (ALT[4][0], ALT[4][1]["full_len"]), (ALT[5][0], ALT[5][1]["full_len"]))]
    for x in form:
        x["gap_less_in_se"] = (x["counted_less"] - x["formula_less"]) / ((x["counted_less_hi"] - x["counted_less_lo"]) / 3.92)
    out["one_by_one_mismatch"] = {str(W): one_by_one(f, W) for W in WIDTHS}
    base = two_values(f, c, w); wm = float(w.mean() / 2)
    del f, c, w, cut, k, r, mid, d, q, room_b, room_k
    alt, seeds = other_fields(two_values, full_only_check)
    table = [{"setting": "主な場", "width_mean": wm, **base}] + alt
    out["settings"], out["remade_fields"] = table, seeds
    out["seed_check_less"] = seed_check(full_less, {x["display_width"]: x["formula_less"] for x in form}, WIDTHS)
    write_main("a2929_main.json", out)
    wcsv(RES / "by_width.csv", rows); wcsv(RES / "by_kind.csv", kinds); wcsv(RES / "settings.csv", table)
    wcsv(DATA / "less_chars_width20.csv", dist)

    # 図1：3通りの表示の幅
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, key, yl, top, u in ((axes[0], "mid", "切られた見出しのうち（%）", 100, "%"), (axes[1], "less", "減る字数の平均（字）", 4.2, "字")):
        for i, (x, col) in enumerate(zip(rows, (BLUE, ORANGE, GRAY))):
            ax.bar(i, x[key + "_mean"], color=col, width=.6, label=f"表示の幅{x['display_width']}")
            ax.text(i, x[key + "_mean"] + top * .015, txt(x[key + "_mean"]) + u, ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"幅{x['display_width']}" for x in rows]); ax.set_ylim(0, top); ax.set_ylabel(yl)
    axes[0].set_title("語の途中で切れる見出し"); axes[1].set_title("語の切れ目まで戻すと減る字数")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=3, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.05))
    fig.tight_layout(); save(fig, "a2929_by_width.png", SRC + "。分母は、それぞれの幅で切られた見出し")

    # 図2：減る字数の分かれ方
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar([x["less_chars"] for x in dist], [x["pct"] for x in dist], color=BLUE, width=.75, label="語の切れ目まで戻した見出し（表示の幅20）")
    for x in dist:
        ax.text(x["less_chars"], x["pct"] + .3, txt(x["pct"], 1 if x["pct"] >= .1 else 2), ha="center", fontsize=8.5, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    m = out["by_width"]["20"]["less_chars"]["mean"]
    ax.axvline(m, color=INK, ls=":", lw=1.4, label=f"平均 {txt(m)}字")
    ax.set_ylim(0, 21.5); ax.set_xticks(range(len(dist))); ax.set_xlabel("戻して減る字数（0は、切った所がちょうど語の切れ目）"); ax.set_ylabel("切られた見出しのうち（%）")
    ax.set_title("減る字数は右に長く、平均だけでは大きく減る見出しが見えない"); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a2929_less_distribution.png", SRC)

    # 図3：置き方を変える
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    y = np.arange(len(table))[::-1]
    for ax, key, xl, top, u in ((axes[0], "mid", "語の途中で切れる見出し（%）", 105, "%"), (axes[1], "less", "戻して減る字数の平均（字）", 4.7, "字")):
        ax.barh(y[0], table[0][key + "_mean"], color=GREEN, height=.62, label="主な場")
        ax.barh(y[1:], [x[key + "_mean"] for x in alt], color=LIGHT, height=.62, label="置き方を変えた場")
        for yy, x in zip(y, table):
            ax.text(x[key + "_mean"] + top * .01, yy, txt(x[key + "_mean"]) + u, va="center", fontsize=9)
        ax.set_xlim(0, top); ax.set_xlabel(xl)
    axes[0].set_yticks(y); axes[0].set_yticklabels([x["setting"] for x in table], fontsize=9.5)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, fontsize=9.5, loc="upper center", bbox_to_anchor=(.55, 1.06))
    fig.tight_layout(); save(fig, "a2929_settings.png", SRC + "。表示の幅20。分母は切られた見出し")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
