"""3011 似た語を探す意味の幅を1つから5つに広げると、偶然にそろう組は何倍になるか（似た語の偶然）

共通の場（場の種3009）の20,000組・100語。意味は番号の環に並び、幅5は同じ意味と前後2つずつ。
この場面で足す乱数は、残った意味が隣とずれる置き方だけに使う。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, related, same, chance_one, tail, line_of, mean_band, ratio_band, q_inv, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, SHARE, PAIRS, DATA, RES, BLUE, ORANGE, GRAY, INK)

ART = 3011
SRC = "出典：作成者が置いた架空のデータ（記事3011）。"
REMAKE = [300901, 300902, 300903]
WIDTHS = (1, 3, 5, 7, 9)


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def avg(x):
    """平均・幅の下・幅の上"""
    return list(mean_band(x))


def pct(x):
    return avg(np.asarray(x) * 100.0)


def rat(x, y):
    """平均どうしの比・幅の下・幅の上"""
    return list(ratio_band(x, y))


def swing(x):
    """1つの組での振れ（5%点・95%点）"""
    return [float(q_inv(x, .05)), float(q_inv(x, .95))]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def whisker(ax, x, m, scale=1.0):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1] * scale, m[2] * scale], color=INK, lw=1)


def wide(a, b, w):
    """意味の幅 w（環）で探す。返り値：Aの1語につき1組まで／全部の組／1対1に結ぶ（近い意味から順に、Bの語も1回だけ）／相手が2つ以上あったAの語"""
    h = w // 2
    count = np.zeros(a.shape[:2], np.int8)
    used, one = np.zeros(a.shape[:2], bool), np.zeros(a.shape[:2], bool)
    for d in sorted(range(-h, h + 1), key=lambda v: (abs(v), v)):
        m = same(a, np.roll(b, -d, axis=1))
        count += m
        ok = m & ~one & ~np.roll(used, -d, axis=1)
        one |= ok
        used |= np.roll(ok, d, axis=1)
    return (count > 0).sum(1), count.sum(1), one.sum(1), (count > 1).sum(1)


def counted_line(x):
    """数えた線：つながりのない20,000組のうち、その数以上が5%以下になるいちばん小さい数"""
    return next(k for k in range(100) if (x >= k).mean() <= .05)


def swap_neighbors(b, u, share):
    """隣り合う意味の組のうち share の割合で、Bの語を入れかえる（意味が隣へずれた形）"""
    sw = (u < share)[..., None]
    c = b.copy()
    c[:, 0::2] = np.where(sw, b[:, 1::2], b[:, 0::2])
    c[:, 1::2] = np.where(sw, b[:, 0::2], b[:, 1::2])
    return c


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    q = chance_one()
    L1 = line_of(100, q)
    a, b = f["a"][:, :100], f["b"][:, :100]
    x = same(a, b).sum(1)
    p = np.outer(SHARE, SHARE).ravel()

    rows, lines = [], {}
    for w in WIDTHS:
        hit, al, one, multi = wide(a, b, w)
        ln = L1 if w == 1 else counted_line(hit)
        lines[w] = ln
        fm = 100 * float((p * (1 - (1 - p) ** w)).sum())
        if w == 5:
            hit5 = hit
        rows.append({"width": w, "mean": avg(hit), "swing": swing(hit), "times": rat(hit, x), "formula_mean": fm, "formula_times": fm / (100 * q),
                     "all_mean": avg(al), "all_times": rat(al, x), "one_to_one_mean": avg(one), "one_to_one_times": rat(one, x),
                     "multi_words": avg(multi), "line": ln, "over_line_pct": pct(hit >= ln), "over_old_line_pct": pct(hit >= L1)})
    out["line_width1"] = L1
    out["line_width1_formula_pct"] = tail(100, q, L1) * 100
    out["by_width"] = rows
    out["main"] = rows[2]
    write_csv(RES / "by_width.csv", [{"width": r["width"], "mean": r["mean"][0], "times": r["times"][0], "times_lo": r["times"][1], "times_hi": r["times"][2],
                                      "formula_times": r["formula_times"], "all_times": r["all_times"][0], "one_to_one_times": r["one_to_one_times"][0],
                                      "multi_words": r["multi_words"][0], "line": r["line"], "over_line_pct": r["over_line_pct"][0],
                                      "over_old_line_pct": r["over_old_line_pct"][0]} for r in rows])

    # ---- 同じ元から分かれた言葉での見分け。意味のずれは0〜10割 ----
    u = np.random.default_rng([ART, 4]).random((PAIRS, 50))
    det = []
    for T in (6, 8, 10):
        ra, rb, _ = related(f, T, words=100)
        for sh in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
            rb2 = swap_neighbors(rb, u, sh)
            d1 = same(ra, rb2).sum(1) >= lines[1]
            d5 = wide(ra, rb2, 5)[0] >= lines[5]
            r1, r5, df = pct(d1), pct(d5), pct(d5.astype(float) - d1)
            det.append({"years": T, "shifted": sh, "w1": r1[0], "w1_lo": r1[1], "w1_hi": r1[2], "w5": r5[0], "w5_lo": r5[1], "w5_hi": r5[2],
                        "diff": df[0], "diff_lo": df[1], "diff_hi": df[2]})
    out["detect"] = det
    write_csv(DATA / "detect_by_shift.csv", det)

    # ---- 線の取り方を変えると、入れかわる所は動くか（8千年） ----
    ra, rb, _ = related(f, 8, words=100)
    other = [{"line_w1": i, "line_w5": j, "unrelated_w1": pct(x >= i), "unrelated_w5": pct(hit5 >= j), "rows": []} for i, j in ((5, 13), (5, 14), (4, 12))]
    for sh in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        rb2 = swap_neighbors(rb, u, sh)
        n1, n5 = same(ra, rb2).sum(1), wide(ra, rb2, 5)[0]
        for o in other:
            d1, d5 = n1 >= o["line_w1"], n5 >= o["line_w5"]
            o["rows"].append({"shifted": sh, "w1": pct(d1), "w5": pct(d5), "diff": pct(d5.astype(float) - d1)})
    out["other_lines_8"] = other
    del f, a, b, ra, rb, rb2

    # ---- 場の作り直し ----
    re = []
    for s in REMAKE:
        g = make_field(s)
        a, b = g["a"][:, :100], g["b"][:, :100]
        y = same(a, b).sum(1)
        hit = wide(a, b, 5)[0]
        ln = counted_line(hit)
        ra, rb, _ = related(g, 8, words=100)
        rb2 = swap_neighbors(rb, np.random.default_rng([s, 7]).random((PAIRS, 50)), 0.5)
        re.append({"seed": s, "mean_w1": float(y.mean()), "mean_w5": float(hit.mean()), "times": float(hit.mean() / y.mean()), "line_w5": ln,
                   "w1_8": float((same(ra, rb).sum(1) >= L1).mean() * 100), "w5_8": float((wide(ra, rb, 5)[0] >= ln).mean() * 100),
                   "w1_8_half": float((same(ra, rb2).sum(1) >= L1).mean() * 100), "w5_8_half": float((wide(ra, rb2, 5)[0] >= ln).mean() * 100)})
        del g, a, b, ra, rb, rb2
    out["remake"] = re
    (RES / "a3011_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：幅ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ws = list(WIDTHS)
    ax.plot(ws, ws, color=GRAY, lw=1.4, label="幅と同じ倍率（作りどおりの式）")
    ax.plot(ws, [r["all_times"][0] for r in rows], "s", color=ORANGE, mfc="white", ms=7, label="数えた値：全部の組")
    ax.plot(ws, [r["times"][0] for r in rows], "-o", color=ORANGE, ms=6, lw=2, label="数えた値：言葉Aの1語につき1組まで")
    ax.plot(ws, [r["one_to_one_times"][0] for r in rows], "--^", color=ORANGE, ms=6, lw=1.4, label="数えた値：1対1に結ぶ")
    for r in rows[1:]:
        ax.annotate(f"{num(r['times'][0], 2)}倍", (r["width"], r["times"][0]), xytext=(18, -46), textcoords="offset points", fontsize=9.5, va="top",
                    arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.7})
    ax.set_xticks(ws); ax.set_xlim(0.5, 9.9); ax.set_ylim(0, 9.8)
    ax.set_xlabel("似た語を探す意味の幅（いくつの意味まで見るか）"); ax.set_ylabel("幅1のときに対する倍率（倍）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("幅5で約4.8倍。広げるほど、幅の数との差が開く")
    save(fig, "a3011_times_by_width.png", SRC + "つながりのない2つの言葉、20,000組・100語")

    # ---- 図2：線を直さないとき・直したとき ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x0 = np.arange(len(rows))
    v1, v2 = [r["over_old_line_pct"][0] for r in rows], [r["over_line_pct"][0] for r in rows]
    ax.bar(x0 - 0.2, v1, width=0.38, color=ORANGE, label="幅1の線（5組）のまま")
    ax.bar(x0 + 0.2, v2, width=0.38, color=ORANGE, hatch="//", edgecolor="white", label="幅ごとに引き直した線")
    for i in range(len(rows)):
        ax.text(i - 0.2, max(v1[i] + 1.5, 6.5), f"{num(v1[i], 1)}%", ha="center", fontsize=9)
        if i:
            ax.text(i + 0.2, max(v2[i] + 1.5, 6.5), f"{num(v2[i], 1)}%", ha="center", fontsize=9)
    ax.set_xticks(x0); ax.set_xticklabels([f"幅{r['width']}\n（線{r['line']}組）" for r in rows])
    ax.axhline(5, color=INK, ls=":", lw=1.1)
    ax.set_ylim(0, 112); ax.set_ylabel("「つながりあり」と見る割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("線を直さずに幅を広げると、つながりのない言葉が線に届く")
    save(fig, "a3011_old_line.png", SRC + "つながりのない2つの言葉。点線は5%。（　）の中は引き直した線")

    # ---- 図3：意味のずれと見分け（8千年） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    d8 = [d for d in det if d["years"] == 8]
    xs = [d["shifted"] * 10 for d in d8]
    ax.plot(xs, [d["w1"] for d in d8], "-o", color=BLUE, lw=2, ms=5, label="幅1（線5組）")
    ax.plot(xs, [d["w5"] for d in d8], "--s", color=BLUE, lw=2, ms=5, mfc="white", label="幅5（線13組）")
    for d in d8:
        whisker(ax, d["shifted"] * 10, [d["w1"], d["w1_lo"], d["w1_hi"]]); whisker(ax, d["shifted"] * 10, [d["w5"], d["w5_lo"], d["w5_hi"]])
    ax.set_ylim(0, 100); ax.set_xticks(range(0, 11))
    ax.set_xlabel("隣の意味とずれている割合（割）"); ax.set_ylabel("「つながりあり」と見る割合（%）")
    ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("幅を広げる方が見分けやすいかは、意味のずれの多さで逆になる")
    save(fig, "a3011_detect_by_shift.png", SRC + "同じ元から分かれて8千年の2つの言葉、20,000組・100語")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
