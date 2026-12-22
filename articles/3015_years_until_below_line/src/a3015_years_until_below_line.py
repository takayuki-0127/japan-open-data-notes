"""3015 似た語の数が、偶然でも出る線を下回る割合が半分を超えるのは何千年後か（似た語の偶然）

共通の場（場の種3009）の20,000組で、分かれて1〜16千年の2つの言葉を前の100語で比べ、線5組を下回る割合を数える。
語の残りやすさ・音の変わりやすさ・語数・線の引き方を変えて確かめる。場面の乱数は並べ替えの線だけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, related, same, chance_one, tail, line_of, shuffle_lines, field_check, rounded, FIELD_EXPECTED,
                    round_half_up, mean_band, q_inv, save, RES, DATA, KEEP, SHIFT, BLUE, ORANGE, GRAY, INK)

ART = 3015
SRC = "出典：作成者が置いた架空の言葉A・言葉B（記事3015。乱数の種 3009）"
Q0 = chance_one()
L1, L2 = line_of(100, Q0), line_of(200, Q0)
SHUF = 5000
REMAKE = (300901, 300902, 300903, 300904, 300905)


# ---------------- 書き出しと数え方の小さな関数 ----------------
def pct(x):
    """割合（%）と幅。返り値は［平均、幅の下、幅の上］"""
    return list(mean_band(np.asarray(x) * 100.0))


def avg(x):
    """平均と幅、1つずつの振れ（5%点〜95%点）"""
    return {"mean": list(mean_band(x)), "q05": float(q_inv(x, .05)), "q95": float(q_inv(x, .95))}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        keys = list(rows[0]); f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")


def check(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def spread(main, others):
    """作り直した場の値の幅と、主な値がその外に出るか"""
    return {"main": main, "values": others, "min": min(others), "max": max(others),
            "main_outside": bool(main < min(others) or main > max(others))}


def r2(x):
    """図の中の数字：小数2桁に四捨五入"""
    return f"{round_half_up(x, 2):.2f}"


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


# ---------------- 式 ----------------
def one_rate(years, keep=KEEP, shift=SHIFT):
    """同じ元から分かれた2つの言葉で、1組の語がそろう割合"""
    r = keep ** (2 * years); c = (1 + (1 - 2 * shift) ** (2 * years)) / 2
    return r * c * c + (1 - r) * Q0


def below(years, keep=KEEP, shift=SHIFT, n=100, line=None):
    """線を下回る割合（%）。keep は1つの値か、語ごとの値"""
    line = line or line_of(n, Q0)
    if np.ndim(keep) == 0:
        return 100 * (1 - tail(n, one_rate(years, keep, shift), line))
    p = np.array([1.0])
    for k in keep:
        q = one_rate(years, k, shift); p = np.convolve(p, [1 - q, q])
    return 100 * float(p[:line].sum())


def cross(v, first=1):
    """1千年ごとの値の並びから、半分を超える最初の年と、間をまっすぐ結んだ境"""
    for i in range(1, len(v)):
        if v[i - 1] <= 50 < v[i]:
            return {"first": first + i, "line": first + i - 1 + (50 - v[i - 1]) / (v[i] - v[i - 1])}


def main():
    t0 = time.time()
    f = make_field(); out = {"field_check": check(f), "line": {"100": L1, "200": L2, "real_pct_100": 100 * tail(100, Q0, L1), "real_pct_200": 100 * tail(200, Q0, L2)}}

    # ---- 主な値：1〜16千年 ----
    rows, under = [], []
    for T in range(1, 17):
        a, b, both = related(f, T, words=100); m = same(a, b); n = m.sum(1); under.append(n < L1); z = avg(n)
        rows.append({"years": T, "below": pct(n < L1), "formula": below(T), "pairs": z, "kept": float(both.sum(1).mean()),
                     "true_pairs": float((m & both).sum(1).mean()), "chance_pairs": float((m & ~both).sum(1).mean())})
    v = [r["below"][0] for r in rows]
    out["by_years"] = rows; out["main"] = {"cross": cross(v), "cross_formula": cross([below(T) for T in range(1, 31)]), "at9": rows[8], "at10": rows[9]}
    print("years", round(time.time() - t0, 1))

    # ---- 1つの組を追う：はじめて下回る年と、あとで線以上に戻るか ----
    U = np.array(under); ever = U.any(0); first = np.where(ever, U.argmax(0) + 1, 17)
    back = np.array([(~U[k:, i]).any() if k < 16 else False for i, k in enumerate(first)])
    out["one_pair"] = {"first_q05": int(q_inv(first, .05)), "first_q50": int(q_inv(first, .5)), "first_q95": int(q_inv(first, .95)),
                       "never_pct": pct(~ever), "back_pct": pct(back), "first_dist_pct": {str(k): float((first == k).mean() * 100) for k in range(1, 18)}}
    print("one pair", round(time.time() - t0, 1))

    # ---- 置き方を変える ----
    five = lambda lo, hi: np.tile(np.linspace(lo, hi, 5), 20)
    cases = [("主な置き方", {}), ("語の残る割合80%", {"keep": .8}), ("語の残る割合90%", {"keep": .9}), ("音の変わりなし", {"shift": 0.0}), ("音の変わり2%", {"shift": .02}),
             ("200語（線7組）", {"n": 200}), ("線を4組にする", {"line": 4}), ("線を6組にする", {"line": 6}),
             ("語ごとに80〜90%", {"keep": five(.80, .90)}), ("語ごとに75〜95%", {"keep": five(.75, .95)})]
    cs = []
    for name, kw in cases:
        c = cross([below(T, **kw) for T in range(1, 31)]); w, L = kw.get("n", 100), kw.get("line") or line_of(kw.get("n", 100), Q0); r = {"case": name, "formula_first": c["first"], "formula_line": c["line"]}
        for tag, T in (("before", c["first"] - 1), ("at", c["first"])):
            a, b, _ = related(f, T, keep=kw.get("keep", KEEP), shift=kw.get("shift", SHIFT), words=w)
            r[tag] = pct(same(a, b).sum(1) < L); r[tag + "_formula"] = below(T, **kw)
        r["counted_agrees"] = bool(r["before"][0] <= 50 < r["at"][0]); cs.append(r)
    out["cases"] = cs
    print("cases", round(time.time() - t0, 1))
    write_csv(RES / "cases.csv", [{"case": r["case"], "first_year_formula": r["formula_first"], "between_formula": r["formula_line"],
                                   **{f"{t}_{n}": r[t][i] for t in ("before", "at") for i, n in enumerate(("pct", "low", "high"))},
                                   "before_formula": r["before_formula"], "at_formula": r["at_formula"], "counted_agrees": r["counted_agrees"]} for r in cs])
    # 語ごとに残りやすさが違うとき：10・16千年で、どの語が組に残るか
    kp = five(.75, .95); g = []
    for T in (5, 10, 15):
        a, b, both = related(f, T, keep=kp, words=100); m = same(a, b)
        g.append({"years": T, "below": pct(m.sum(1) < L1), "true_pairs": float((m & both).sum(1).mean()), "by_keep": {str(round(100 * k)): float((m & both)[:, np.isclose(kp, k)].sum(1).mean()) for k in np.linspace(.75, .95, 5)}})
    out["uneven_words"] = g

    # ---- 組ごとの並べ替えの線 ----
    s = []
    for T in range(7, 13):
        a, b, _ = related(f, T, words=100); a, b = a[:SHUF], b[:SHUF]; l = shuffle_lines(a, b, [ART, 4])
        s.append({"years": T, "below": pct(same(a, b).sum(1) < l), "lines": {str(k): int(x) for k, x in enumerate(np.bincount(l)) if x}})
    out["shuffle"] = {"rows": s, "cross": cross([r["below"][0] for r in s], 7)}
    print("shuffle", round(time.time() - t0, 1))

    un = same(f["a"][:, :100], f["b"][:, :100]).sum(1); out["unrelated"] = {"pairs": avg(un), "below": pct(un < L1)}
    del f, a, b, both, m

    # ---- 場を作り直す ----
    re = []
    for sd in REMAKE:
        h = make_field(sd); r = {"seed": sd}
        for T in (8, 9, 10, 11):
            a, b, _ = related(h, T, words=100); r[f"y{T}"] = float((same(a, b).sum(1) < L1).mean() * 100)
        r["cross"] = cross([r[f"y{T}"] for T in (8, 9, 10, 11)], 8)["line"]; re.append(r); del h, a, b
    out["remake"] = {"rows": re, "y9": spread(v[8], [r["y9"] for r in re]), "y10": spread(v[9], [r["y10"] for r in re]), "cross": spread(out["main"]["cross"]["line"], [r["cross"] for r in re])}
    write_csv(RES / "by_years.csv", [{"years": r["years"], "below_pct": r["below"][0], "low": r["below"][1], "high": r["below"][2], "formula": r["formula"], "pairs": r["pairs"]["mean"][0],
                                      "pairs_q05": r["pairs"]["q05"], "pairs_q95": r["pairs"]["q95"], "kept_words": r["kept"], "true_pairs": r["true_pairs"], "chance_pairs": r["chance_pairs"]} for r in rows])
    write_csv(DATA / "first_below.csv", [{"years": int(k), "pct": x} for k, x in out["one_pair"]["first_dist_pct"].items()])
    dump(out, "a3015_main.json"); print("remake", round(time.time() - t0, 1))

    # ---- 図1：下回る割合 ----
    xs = [r["years"] for r in rows]; fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(xs, [r["formula"] for r in rows], color=GRAY, lw=1.6, label="式"); ax.plot(xs, v, "o", color=BLUE, ms=6.5, label="数えた値（20,000組）")
    ax.axhline(50, color=INK, ls=":", lw=1.2, label="半分（50%）")
    for T, dx, ha in ((9, -.25, "right"), (10, .3, "left")):
        ax.text(T + dx, v[T - 1] + (2 if T == 9 else -3), f"{T}千年 {r2(v[T - 1])}%", fontsize=9, ha=ha)
    ax.set_xticks(xs); ax.set_ylim(0, 103); ax.set_xlabel("分かれてからの年数（千年）"); ax.set_ylabel("そろう組が線（5組）を下回る割合（%）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("主な置き方では、10千年で半分を超える")
    save(fig, "a3015_below_line.png", SRC + "。100語、1千年に残る割合85%")

    # ---- 図2：置き方ごとの境 ----
    cc = sorted(cs, key=lambda r: r["formula_line"]); fig, ax = plt.subplots(figsize=(8, 4.8)); y = np.arange(len(cc))
    ax.barh(y, [r["formula_first"] for r in cc], height=.6, color=[BLUE if r["case"] == "主な置き方" else "white" for r in cc], edgecolor=BLUE, hatch=None)
    for i, r in enumerate(cc):
        ax.text(r["formula_first"] + .15, i, f"{r['formula_first']}千年" + ("（11千年でほぼ半分）" if r["case"].startswith("200語") else ""), va="center", fontsize=9.5, zorder=3, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.axvline(cs[0]["formula_first"], color=INK, ls=":", lw=1, zorder=1); ax.set_yticks(y); ax.set_yticklabels([r["case"] for r in cc]); ax.set_xlim(0, 17)
    ax.set_xlabel("線を下回る割合が半分を超える、最初の年（千年、式）"); ax.set_title("同じ問いでも、置き方で8千年から15千年まで動く")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec=BLUE), plt.Rectangle((0, 0), 1, 1, fc="white", ec=BLUE), plt.Line2D([], [], color=INK, ls=":", lw=1)],
              labels=["主な置き方", "1つだけ変えた置き方", "主な置き方の年"], frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
    save(fig, "a3015_cases.png", SRC, y=-.07)

    # ---- 図3：似た語の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); t = np.array([r["true_pairs"] for r in rows]); ch = np.array([r["chance_pairs"] for r in rows])
    ax.bar(xs, t, width=.65, color=BLUE, label="両方に元の語が残っている組"); ax.bar(xs, ch, width=.65, bottom=t, color=ORANGE, label="偶然にそろった組")
    ax.axhline(L1, color=INK, ls=":", lw=1.2, label="線（5組）")
    for q, r in zip(xs, rows):
        ax.text(q, r["pairs"]["mean"][0] + 1, f"{r['pairs']['mean'][0]:.1f}", ha="center", va="bottom", fontsize=8.5, bbox={"fc": "white", "ec": "none", "pad": .4})
    ax.set_xticks(xs); ax.set_ylim(0, 76); ax.set_xlabel("分かれてからの年数（千年）"); ax.set_ylabel("100語のうち、そろう組の数（平均）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("似た語は減っていき、偶然にそろった組の割合が増える")
    save(fig, "a3015_pairs.png", SRC + "。1千年に残る割合85%")
    print("done", out["field_check"]["all_equal"], round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
