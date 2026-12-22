"""3077 200語の文で、本当の割合が1%の語が1回も出ない割合と4回以上出る割合は、それぞれ何%か（書き手の見分け）

答えは回数の割合の式で決まる。20万本の文で数えて式と合わせ、共通の場では30個の語のうち1回も出ない語の数を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, write_text, mean_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED, BASE, WORDS, RUNS,
                    DATA, RES, BLUE, GRAY, INK)

NO = 3077
P = 0.01                                    # 語の本当の割合
N = 200                                     # 文の長さ（語）
TEXTS = 200000                              # 数える文の本数
LENGTHS = (100, 200, 300, 500, 1000)        # 確かめる文の長さ
REMAKE = (306901, 306902, 306903, 306904, 306905)      # 場を作り直すときの種
SRC = "出典：作成者が置いた架空のデータ（記事3077）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """組ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def share(m):
    """組ごとの、あてはまる文の割合（%）"""
    return 100.0 * m.mean(1)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3069）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def times(n, p):
    """n 語の文で、割合 p の語が0〜n 回出る割合（式）"""
    k = np.arange(n + 1); lf = np.concatenate([[0], np.cumsum(np.log(np.arange(1, n + 1)))])
    return np.exp(lf[n] - lf[k] - lf[n - k] + k * np.log(p) + (n - k) * np.log1p(-p))


def formula(n, p):
    """1回も出ない割合、見込みの2倍以上出る割合、見込みの回数（整数のとき）ちょうどの割合"""
    a = times(n, p); e = n * p; t = int(np.ceil(2 * e - 1e-9))
    return {"length": n, "rate_pct": 100 * p, "expected_times": e, "zero": float(100 * a[0]), "double_from": t, "double_or_more": float(100 * a[t:].sum()),
            "exactly_expected": float(100 * a[round(e)]) if abs(e - round(e)) < 1e-9 else None, "times_0_to_8": [float(100 * v) for v in a[:9]]}


def ends(c):
    """数えた回数 c から、0回と4回以上の割合"""
    z, f = 100.0 * (c == 0), 100.0 * (c >= 4)
    return {"zero": band(z), "four_or_more": band(f), "either": band(z + f)}


def in_field(seed):
    """場の200語の文：30個のうち1回も出ない語の数と、ふつうの割合が1%の語（10番）の両はし"""
    x = write_text(make_field(seed)["rate"], N, seed)[:, :, :WORDS]; z = (x == 0).sum(2)
    return {"never_seen_words": band(z.mean(1)), "word10_zero": band(share(x[:, :, 9] == 0)), "word10_four_or_more": band(share(x[:, :, 9] >= 4))}, z


def main():
    out = {"field_check": check_field()}
    F = formula(N, P); a = times(N, P)
    out["formula"] = {**F, "four_or_more": float(100 * a[4:].sum()), "either": float(100 * (a[0] + a[4:].sum()))}
    c = np.random.default_rng([NO, 1]).binomial(N, P, TEXTS); cnt = np.bincount(c, minlength=9)
    out["counted"] = {"texts": TEXTS, **ends(c), "times_0_to_8": [band(100.0 * (c == k)) for k in range(9)], "max_times": int(c.max())}
    out["recount"] = [ends(np.random.default_rng([NO, 3, j]).binomial(N, P, TEXTS)) for j in range(1, 6)]
    out["recount_range"] = {k: [min(r[k][0] for r in out["recount"]), max(r[k][0] for r in out["recount"])] for k in ("zero", "four_or_more")}
    out["by_length"] = [formula(n, P) for n in LENGTHS]
    n0 = next(n for n in range(1, 2000) if (1 - P) ** n < .05); out["zero_below_5pct_from"] = {"length": n0, "zero": 100 * (1 - P) ** n0, "one_shorter": 100 * (1 - P) ** (n0 - 1)}
    out["by_rate"] = [formula(N, p) for p in (.04, P, .00375)]
    g = np.random.default_rng([NO, 2]); out["rate_moves"] = []
    for s in (.25, .5):                     # 文ごとに割合が動く（平均は1%のまま）
        p = P * np.exp(s * g.standard_normal(TEXTS) - s * s / 2); out["rate_moves"].append({"move": s, **ends(g.binomial(N, p))})
    out["field"], z = in_field(3069); h = np.bincount(z.ravel(), minlength=WORDS + 1); out["field"]["range"] = [int(z.min()), int(z.max())]
    out["field"]["formula_no_habit"] = float(((1 - BASE[:WORDS]) ** N).sum()); out["field"]["all_30_seen_texts"] = int(h[0])
    out["field_remake"] = [{"seed": s, **in_field(s)[0]} for s in REMAKE]
    out["field_remake_range"] = {k: [min(r[k][0] for r in out["field_remake"]), max(r[k][0] for r in out["field_remake"])] for k in ("never_seen_words", "word10_zero", "word10_four_or_more")}
    (RES / "a3077_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length_and_rate.csv", [{k: ("" if r[k] is None else r[k]) for k in ("length", "rate_pct", "expected_times", "zero", "double_from", "double_or_more", "exactly_expected")} for r in out["by_length"] + [out["by_rate"][0], out["by_rate"][2]]])
    write_csv(DATA / "times_200_words.csv", [{"times": k, "texts": int(cnt[k]), "counted_pct": float(100 * cnt[k] / TEXTS), "formula_pct": float(100 * a[k])} for k in range(len(cnt))])
    write_csv(DATA / "never_seen_words.csv", [{"words_never_seen": k, "texts": int(h[k])} for k in range(WORDS + 1)])

    # ---- 図1：0〜8回の割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); v = out["counted"]["times_0_to_8"]
    for k, b in enumerate(v):
        e = k == 0 or k >= 4
        ax.bar(k, b[0], width=.72, color=BLUE, hatch="///" if e else None, edgecolor="white" if e else BLUE, linewidth=0, label={0: "数えた割合：0回と4回以上", 1: "数えた割合：1〜3回"}.get(k))
        ax.plot([k, k], b[1:], color=INK, lw=1.3); ax.text(k, b[2] + .9, show(b[0]) + "%", ha="center", fontsize=10)
    ax.plot(range(9), F["times_0_to_8"], "o", color=GRAY, mec=INK, mew=.6, ms=7, label="式の値", zorder=3)
    ax.set_xticks(range(9)); ax.set_xticklabels([f"{k}回\n({k / 2:g}%)" for k in range(9)]); ax.set_xlabel("200語の文に出た回数（かっこ内は、その文だけから読んだ割合）"); ax.set_ylabel("文の割合（%）"); ax.set_ylim(0, 34)
    ax.legend(frameon=False, fontsize=10); ax.set_title("本当は1%の語でも、200語では0回の文と4回以上の文がどちらも約14%")
    save(fig, "a3077_times_200_words.png", SRC + "20万本の文。細い縦線は95%の幅、9回以上は図にない", y=-.05)

    # ---- 図2：文の長さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); L = out["by_length"]
    for k, ls, mk, mf, nm in (("zero", "-", "o", GRAY, "1回も出ない（式）"), ("double_or_more", "--", "s", "white", "見込みの2倍以上出る（式）")):
        ax.plot(range(5), [r[k] for r in L], color=GRAY, ls=ls, marker=mk, mfc=mf, ms=7, lw=2, label=nm)
    for i, r in enumerate(L):
        s = lambda v: show(v, 1) if v >= 1 else show(v, 2) if v >= .05 else show(v, 3)
        (x0, y0, h0), (x1, y1, h1) = (((.06, 1.2, "left"), (-.06, -1.6, "right")) if i == 0 else ((-.06, -1.8, "right"), (.06, 1.7, "left")) if i == 1 else ((-.02, -2.4, "center"), (.06, 3.4 if i == 3 else 1.7, "left")))
        ax.text(i + x0, r["zero"] + y0, s(r["zero"]) + "%", fontsize=9.5, ha=h0, va="center"); ax.text(i + x1, r["double_or_more"] + y1, s(r["double_or_more"]) + "%", fontsize=9.5, ha=h1, va="center")
    ax.axhline(5, color=INK, ls=":", lw=1.2); ax.text(4.55, 5.5, "5%", ha="right", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{r['length']:,}語\n（見込み{r['expected_times']:g}回）" for r in L]); ax.set_xlim(-.45, 4.6); ax.set_ylim(-4, 41); ax.set_yticks(range(0, 41, 10)); ax.set_xlabel("文の長さ"); ax.set_ylabel("文の割合（%）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("文を長くすると、1%の語の両はしはどちらも減る")
    save(fig, "a3077_by_length.png", SRC + "回数の割合の式から出した値", y=-.05)

    # ---- 図3：場の30語 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); m = out["field"]["never_seen_words"][0]; top = int(z.max())
    ax.bar(range(top + 1), 100 * h[:top + 1] / h.sum(), width=.8, color=BLUE, label="数えた割合（2万本）"); ax.axvline(m, color=INK, ls=":", lw=1.6, label=f"平均 {show(m, 2)}個")
    ax.set_xticks(range(0, top + 1, 2)); ax.set_xlabel("照らすのに使う30個の語のうち、1回も出なかった語の数"); ax.set_ylabel("文の割合（%）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("200語の文では、30個の語のうち平均7個あまりが1回も出ない")
    save(fig, "a3077_never_seen_words.png", SRC + "書き手10人の組を2,000組、200語の文2万本", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
