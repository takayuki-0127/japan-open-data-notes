"""2930 語の切れ目まで戻す決まりで、戻しすぎて表示の幅の半分も残らない見出しは何%出るのか？（見出しの切り詰め）

架空の見出し10,000本を100組。語の切れ目まで戻したあとの幅（「…」は入れない）が、表示の幅の半分に届かない見出しを数える。
分母は切られた見出し。語の字数の置き方を変えた場も並べる。この場面で足した乱数はない。
"""
import json
import time
from common import *

SRC = "出典：作成者が置いた架空の見出し（記事2930、乱数の種 2925）"


# ---------------- 書き出しと集計の小さな関数 ----------------
ALT = [("長さのばらつき0.25", dict(sd=.25)), ("長さのばらつき0.45", dict(sd=.45)),
       ("全角だけの見出し1割", dict(kind_p=(.1, .6, .3))), ("全角だけの見出し5割", dict(kind_p=(.5, .4, .1))),
       ("語が短い（全角1〜6字だけ）", dict(full_len=((1, 3, .5), (4, 6, .5)))),
       ("語が長い（7字以上が4割）", dict(full_len=((1, 3, .25), (4, 6, .35), (7, 10, .25), (11, 15, .15))))]
ALT_SETS, SEEDS, SEED_SETS = 20, (292501, 292502, 292503), 30
SEED_CHECK, SEED_CHECK_SETS = tuple(range(293001, 293021)), 30      # 式を外したのが偶然かを見る種20通り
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
    """切られるか・幅で切って残る字数・戻して残る字数・戻したあとの幅（半角1字＝1）"""
    k = keep_width(c, 2 * (W - MARK)); r = at(last_break(f), k)
    return w > 2 * W, k.astype(int), r.astype(int), at(c, r).astype(int)


def low_share(f, c, w):
    cut, k, r, q = cut_and_back(f, c, w, 20)
    return flat("low", band(pct(q < 20, cut)))


def width12_check(f, c, w):
    """作り直した場で、表示の幅12の割合と、全角だけの見出しの式との差を見る"""
    cut, k, r, q = cut_and_back(f, c, w, 12); low = q < 12
    b = band(pct(low, cut & (f["kind"] == 0))); e = float(100 * full_only_formula(11)[:6].sum())
    return {**flat("low_width12", band(pct(low, cut))), **flat("full_only_low_width12", b), "formula_low_width12": e, "formula_inside_width12": bool(b["lo"] <= e <= b["hi"])}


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


def full_low(f, c, w, W):
    cut, k, r, q = cut_and_back(f, c, w, W)
    return pct(q < W, cut)


def main():
    t0 = time.time()
    f, c, w = prep()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "by_width": {}}
    rows, kinds, form = [], [], []
    for W in (12, 20):
        cut, k, r, q = cut_and_back(f, c, w, W); low = cut & (q < W); mid = r < k
        res = {"cut_all": int(cut.sum()), "low_all": int(low.sum()), "low_pct": band(pct(low, cut)), "low_pct_of_all_headlines": band(pct(low)),
               "low_per_10000": band(PER_SET * by_set(low)), "low_pct_with_mark": band(pct(q + 2 < W, cut)),
               "nothing_left_all": int((cut & (r == 0)).sum()), "nothing_left_pct": band(pct(r == 0, cut)),
               "left_width_when_low": band(by_set(q / 2, low)),
               "low_without_back": int((cut & (at(c, k) < W)).sum()), "less_chars_when_low": band(by_set(k - r, low))}
        # 半分に届かないときだけ、戻さずに幅で切る決まり
        r2 = np.where(low, k, r)
        res["mixed_rule"] = {"mid_pct": band(pct(low & mid, cut)), "less_chars": band(by_set(k - r2, cut)),
                             "low_all": int((cut & (at(c, r2) < W)).sum())}
        res["always_back"] = {"mid_pct": 0.0, "less_chars": band(by_set(k - r, cut))}
        res["never_back"] = {"mid_pct": band(pct(mid, cut)), "less_chars": 0.0}
        out["by_width"][str(W)] = res
        rows.append({"display_width": W, **flat("low", res["low_pct"]), **flat("nothing_left", res["nothing_left_pct"])})
        for j in range(3):
            kinds.append({"display_width": W, "kind": KINDS[j], **flat("low", band(pct(low, cut & (f["kind"] == j))))})
        p = full_only_formula(W - 1); half = (W + 1) // 2; a = band(pct(low, cut & (f["kind"] == 0)))
        form.append({"display_width": W, "formula_low": float(100 * p[:half].sum()), "counted": a["mean"], "counted_lo": a["lo"], "counted_hi": a["hi"]})
        if W == 20:
            nb, nk = np.bincount(q[cut] // 2, minlength=20), np.bincount(at(c, k)[cut].astype(int) // 2, minlength=20)
            dist = [{"width_from": i, "back": int(nb[i]), "back_pct": float(100 * nb[i] / nb.sum()),
                     "no_back": int(nk[i]), "no_back_pct": float(100 * nk[i] / nk.sum())} for i in range(20)]
    # 表示の幅32は本数だけ（割合の比べには使わない）
    cut, k, r, q = cut_and_back(f, c, w, 32)
    out["width32_count_only"] = {"cut_all": int(cut.sum()), "low_all": int((cut & (q < 32)).sum())}
    out["by_kind"], out["full_only_formula"], out["left_width_20"] = kinds, form, dist
    out["formula_word_len"] = [{"setting": n, "formula_low": float(100 * full_only_formula(19, L)[:10].sum())}
                               for n, L in (("主な場", FULL_LEN), (ALT[4][0], ALT[4][1]["full_len"]), (ALT[5][0], ALT[5][1]["full_len"]))]
    for x in form:
        x["gap_in_se"] = (x["counted"] - x["formula_low"]) / ((x["counted_hi"] - x["counted_lo"]) / 3.92)
    out["one_by_one_mismatch"] = {str(W): one_by_one(f, W) for W in (12, 20)}
    base = low_share(f, c, w); wm = float(w.mean() / 2)
    del f, c, w, cut, k, r, q, low, mid, r2
    alt, seeds = other_fields(low_share, width12_check)
    table = [{"setting": "主な場", "width_mean": wm, **base}] + alt
    out["settings"], out["remade_fields"] = table, seeds
    out["seed_check"] = seed_check(full_low, {x["display_width"]: x["formula_low"] for x in form}, (12, 20))
    write_main("a2930_main.json", out)
    wcsv(RES / "by_width.csv", rows); wcsv(RES / "by_kind.csv", kinds); wcsv(RES / "settings.csv", table)
    wcsv(DATA / "left_width_20.csv", dist)

    # 図1：置き方を変える
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    order = [5, 0, 6, 1, 2, 3, 4]; y = np.arange(7)[::-1]; top = 9
    for yy, i in zip(y, order):
        x = table[i]
        ax.barh(yy, x["low_mean"], color=GREEN if i == 0 else LIGHT, height=.62)
        ax.errorbar(x["low_mean"], yy, xerr=[[x["low_mean"] - x["low_lo"]], [x["low_hi"] - x["low_mean"]]], color=INK, lw=1.1, capsize=2.5)
        ax.text(x["low_hi"] + .12, yy, "0%（作りどおり）" if i == 5 else txt(x["low_mean"]) + "%", va="center", fontsize=9.5)
    ax.barh([-9], [0], color=GREEN, label="主な場（全角の語の24%が7字以上）"); ax.barh([-9], [0], color=LIGHT, label="置き方を変えた場")
    ax.errorbar([-9], [-9], xerr=[.1], color=INK, lw=1.1, capsize=2.5, label="散らばりの幅")
    ax.set_xlim(0, top); ax.set_ylim(-.6, 6.6); ax.set_yticks(y); ax.set_yticklabels([table[i]["setting"] for i in order], fontsize=9.5)
    ax.set_xlabel("戻すと表示の幅の半分も残らない見出し（切られた見出しのうち、%）")
    ax.set_title("戻しすぎる見出しの割合は、語の字数の置き方で決まる（表示の幅20）", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right"); save(fig, "a2930_settings.png", SRC)

    # 図2：戻したあとに残る幅の分かれ方
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); xs = np.arange(20)
    ax.bar(xs + .3, [x["back_pct"] for x in dist], width=.4, color=BLUE, label="語の切れ目まで戻す")
    ax.bar(xs + .7, [x["no_back_pct"] for x in dist], width=.4, color=ORANGE, label="戻さない（幅で切る）")
    ax.axvline(10, color=INK, ls=":", lw=1.4, label="表示の幅の半分（10）")
    ax.set_yscale("symlog", linthresh=1, linscale=.6); ax.set_yticks([0, 1, 10, 100]); ax.set_yticklabels(["0", "1", "10", "100"]); ax.set_ylim(0, 130)
    ax.set_xlim(0, 20); ax.set_xticks(range(0, 21, 2))
    ax.set_xlabel("残った幅（「…」は入れない。1きざみ）"); ax.set_ylabel("切られた見出しのうち（%、1より上は対数の目盛）", fontsize=9.5)
    ax.set_title("戻すと、半分の線より左に落ちる見出しが出る（表示の幅20）", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a2930_left_width.png", SRC)

    # 図3：表示の幅12と20
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, (x, col) in enumerate(zip(rows, (BLUE, ORANGE))):
        for s, key in ((0, "low"), (1, "nothing_left")):
            v = x[key + "_mean"]; ax.bar(s + (i - .5) * .36, v, width=.34, color=col, label=f"表示の幅{x['display_width']}" if s == 0 else None)
            ax.text(s + (i - .5) * .36, v + .3, txt(v) + "%" if v else "0%", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["表示の幅の半分も残らない", "そのうち1字も残らず「…」だけ"]); ax.set_ylim(0, 20.5)
    ax.set_ylabel("切られた見出しのうち（%）"); ax.set_title("表示の幅12では、20より戻しすぎる見出しが多い", fontsize=12); ax.legend(frameon=False)
    save(fig, "a2930_width12_20.png", SRC + "。表示の幅32は、100万本のうち2本だけなので並べていない")
    assert out["width32_count_only"]["low_all"] == 2
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
