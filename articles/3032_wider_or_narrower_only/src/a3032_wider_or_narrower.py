"""3032 前の年より広いか狭いかだけで照らすと、120年分の当たる割合は何ポイント下がり、幅の相関なら何年分と同じか（年輪の照合）

共通の場（場の種3021）の10,000回。前の年より大きければ「広い」、そうでなければ「狭い」とし、同じ向きの数がいちばん多い位置を選ぶ。
この場面で足す乱数はない（場の乱数だけを使う）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, tree, corr_all, hit_rate, mean_band, q_inv, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, BASE, SHARE, CHUNK, DATA, RES, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3032）。"
REMAKE = [302101, 302102, 302103]


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f)
    got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100.0))


def dif(x, y):
    """同じ回どうしで引いた差（ポイント）"""
    return pct(np.asarray(x, dtype=float) - np.asarray(y, dtype=float))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """3つ組を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def ways(x):
    """前の年より広ければ1、そうでなければ−1"""
    return (np.diff(x, axis=1) > 0).astype(np.float32) * 2 - 1


def agree(x, ref):
    """全部の位置の、向きが同じ年の数（同じ向き−違う向き で数える。整数なので同じ数をそのまま比べられる）"""
    a, b = ways(x), ways(ref)
    w = np.lib.stride_tricks.sliding_window_view(b, a.shape[1], axis=1)
    return np.concatenate([np.einsum("rpk,rk->rp", w[i:i + CHUNK], a[i:i + CHUNK]) for i in range(0, len(a), CHUNK)])


def years_for(cv, h):
    """幅の相関の曲線の上で、割合 h と同じになる年数（10年おきの点をまっすぐ結ぶ）。幅は両方の割合の幅から"""
    ns = sorted(cv); v = [cv[n].mean() * 100 for n in ns]; t = np.mean(h) * 100
    for a, b, p, q in zip(ns, ns[1:], v, v[1:]):
        if p <= t < q:
            w = (t - p) / (q - p); y = a + (b - a) * w
            var = np.var(h * 100.) + (1 - w) ** 2 * np.var(cv[a] * 100.) + w ** 2 * np.var(cv[b] * 100.)
            e = 1.96 * np.sqrt(var / len(h)) / ((q - p) / (b - a))
            return [float(y), float(y - e), float(y + e)]
    return None


def narrowing(x, first, last=.5, scale=20, wobble=.25):
    """太るにつれて狭くなる分を残した幅（mm）"""
    return (last + (first - last) * np.exp(-np.arange(x.shape[1]) / scale)) * np.exp(wobble * x)


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    ref = f["g"][:, :BASE]
    cv = {n: hit_rate(f, n) for n in range(30, 131, 10)}
    out["curve"] = [{"years": n, "hit": pct(h)} for n, h in cv.items()]
    out["by_years"] = []
    for n, share in ((50, .4), (80, .4), (120, .4), (160, .4), (200, .4), (50, .6), (120, .6)):
        x, s = tree(f, n, share)
        m = agree(x, ref); r = np.arange(len(s)); p = m.argmax(1); h = p == s
        full = corr_all(x, ref).argmax(1)
        top = m.max(1); t = m[r, s]
        d = {"years": n, "share": share, "places": BASE - n + 1, "width": pct(full == s), "ways": pct(h), "drop": dif(full == s, h), "tie": pct((m == top[:, None]).sum(1) > 1),
             "true_in_top": pct(t == top), "agree_true": pct((t / (n - 1) + 1) / 2), "agree_top": pct((top / (n - 1) + 1) / 2), "agree_formula": float((.5 + np.arcsin(share) / np.pi) * 100),
             "same_as_years": years_for(cv, h) if share == .4 else None, "away_median_ways": int(q_inv(np.abs(p - s)[~h], .5)),
             "both_right": pct(h & (full == s)), "only_ways": pct(h & (full != s)), "same_wrong_place": pct((p == full) & ~h)}
        out["by_years"].append(d)
        if n == 120 and share == .4:
            out["main"] = d
            m[r, s] = -999
            same = lambda v: ((v + n - 1) / 2).astype(int)        # 119年のうち向きが合った年の数
            true_n, other_n = same(t), same(m.max(1))
            out["other_best_agree"] = pct(other_n / (n - 1)); out["true_below_other_best"] = pct(true_n < other_n)
            dr = np.diff(ref, axis=1)
            avg = ref.mean(1, keepdims=True)
            out["split"] = {"width": d["width"], "difference": pct(corr_all(np.diff(x, axis=1), dr).argmax(1) == s),
                            "above_below": pct(corr_all((x > x.mean(1, keepdims=True)) * 1., (ref > avg) * 1.).argmax(1) == s), "ways": d["ways"]}
        if share == .4 and n in (50, 80, 120):
            for first in (1.0, 2.0, 3.0):
                w = narrowing(x, first)
                a, b = corr_all(w, ref).argmax(1) == s, agree(w, ref).argmax(1) == s
                out.setdefault("narrowing_left_in", []).append({"years": n, "first_mm": first, "width": pct(a), "ways": pct(b), "ways_minus_width": dif(b, a)})
        del m
    del f, ref, x

    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd); rf = g["g"][:, :BASE]
        c = {n: hit_rate(g, n) for n in (30, 40, 50, 60, 120)}
        x, s = tree(g, 120)
        h = agree(x, rf).argmax(1) == s
        w = narrowing(x, 3.0)
        out["remake"].append({"seed": sd, "width": float(c[120].mean() * 100), "ways": float(h.mean() * 100), "drop": float((c[120].mean() - h.mean()) * 100), "same_as_years": years_for(c, h)[0],
                              "narrowing3_width": float((corr_all(w, rf).argmax(1) == s).mean() * 100), "narrowing3_ways": float((agree(w, rf).argmax(1) == s).mean() * 100)})
        del g, rf, x, w
    (RES / "a3032_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_years.csv", [{"years": r["years"], "share": r["share"], **flat("width", r["width"]), **flat("ways", r["ways"]), **flat("drop", r["drop"]), "tie": r["tie"][0], "true_in_top": r["true_in_top"][0],
                                      "agree_true": r["agree_true"][0], "agree_top": r["agree_top"][0], "same_as_years": r["same_as_years"][0] if r["same_as_years"] else ""} for r in out["by_years"]])
    write_csv(RES / "narrowing_left_in.csv", [{"years": r["years"], "first_mm": r["first_mm"], **flat("width", r["width"]), **flat("ways", r["ways"]), **flat("ways_minus_width", r["ways_minus_width"])} for r in out["narrowing_left_in"]])
    ks = np.arange(min(true_n.min(), other_n.min()), max(true_n.max(), other_n.max()) + 1)
    ht, ho = [np.array([(v == k).sum() for k in ks]) for v in (true_n, other_n)]
    write_csv(DATA / "agree_counts.csv", [{"agree_years_of_119": int(k), "true_place": int(a), "best_other_place": int(b)} for k, a, b in zip(ks, ht, ho)])

    Y = [r for r in out["by_years"] if r["share"] == .4]; M = out["main"]
    # ---- 図1：年数と当たる割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(list(cv), [v.mean() * 100 for v in cv.values()], "-o", color=BLUE, lw=2, ms=5, label="幅の相関で照らす")
    ax.plot([r["years"] for r in Y], [r["ways"][0] for r in Y], "--s", color=BLUE, mfc="white", lw=2, ms=6, label="前の年より広いか狭いかだけで照らす")
    for r in Y:
        ax.plot([r["years"]] * 2, r["ways"][1:], color=INK, lw=1)
    y, yr = M["ways"][0], M["same_as_years"][0]
    ax.plot([yr, 120], [y, y], ls=":", color=INK, lw=1.2); ax.plot([yr, yr], [0, y], ls=":", color=INK, lw=1.2)
    ax.text(yr + 2, 4, f"約{num(yr, 0)}年分", fontsize=10.5)
    ax.text(123, y - 5, f"{num(y)}%", fontsize=10.5); ax.text(122, M["width"][0] - 6.5, f"{num(M['width'][0])}%", fontsize=10.5)
    ax.set_xlim(20, 210); ax.set_ylim(0, 105); ax.set_xticks(range(40, 201, 40)); ax.set_xlabel("木の並びの長さ（年分）"); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("120年分を広い・狭いだけで照らすと、幅の相関の43年分ほどの当たり")
    save(fig, "a3032_hit_by_years.png", SRC + "共有の強さ0.4、10,000本ずつ。細い線は平均の幅")

    # ---- 図2：向きが合った年の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.bar(ks, ho, width=.9, color=ORANGE, alpha=.75, label="ほかの280か所の中でいちばん多い所")
    ax.stairs(ht, np.append(ks, ks[-1] + 1) - .5, color=BLUE, lw=2, label="正しい位置")
    ax.axvline(119 * M["agree_formula"] / 100, color=GRAY, lw=2, label=f"正しい位置の式の値（119年の{num(M['agree_formula'], 1)}%）")
    ax.set_xlim(55, 97); ax.set_ylim(0, 2400); ax.set_xlabel("前の年からの向きが合った年の数（119年のうち）"); ax.set_ylabel("木の数（10,000本のうち）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("正しい位置の合い方は、ほかの所でいちばん合う所と重なる")
    save(fig, "a3032_agree_counts.png", SRC + "120年分、共有の強さ0.4")

    # ---- 図3：下がった分の内わけ ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    B = [("幅の数値\nそのまま", "width", None), ("前の年との差\n（数値のまま）", "difference", None), ("平均より広いか\n狭いか", "above_below", "//"), ("前の年より\n広いか狭いか", "ways", "//")]
    for i, (nm, k, ht_) in enumerate(B):
        v = out["split"][k]
        ax.bar(i, v[0], width=.62, color=BLUE if ht_ is None else "white", edgecolor=BLUE, hatch=ht_, label=("数値で照らす" if i == 0 else "2つに分けて照らす" if i == 2 else None))
        ax.plot([i, i], v[1:], color=INK, lw=1.2); ax.text(i, v[0] + 2, f"{num(v[0])}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([b[0] for b in B]); ax.set_ylim(0, 112); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("前の年との差にすることと、2つに分けることの両方で下がる")
    save(fig, "a3032_split.png", SRC + "120年分、281か所、共有の強さ0.4。細い線は平均の幅")

    # ---- 図4：狭くなる分が残っているとき ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    Q = [{"first_mm": None, "width": M["width"], "ways": M["ways"]}] + [r for r in out["narrowing_left_in"] if r["years"] == 120]
    for i, r in enumerate(Q):
        for dx, k, ht_ in ((-.2, "width", None), (.2, "ways", "//")):
            v = r[k]
            ax.bar(i + dx, v[0], width=.37, color=BLUE if ht_ is None else "white", edgecolor=BLUE, hatch=ht_, label=({"width": "幅の数値の相関で照らす", "ways": "前の年より広いか狭いかだけで照らす"}[k] if i == 0 else None))
            ax.plot([i + dx] * 2, v[1:], color=INK, lw=1.2); ax.text(i + dx, v[0] + 2, f"{num(v[0])}%", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(["狭くなる分なし\n（主な場）"] + [f"始めの幅{r['first_mm']:g}mm" for r in Q[1:]]); ax.set_ylim(0, 112)
    ax.set_xlabel("太るにつれて幅が狭くなる分を残した木（終わりは0.5mmに近づく）"); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("狭くなる分が大きく残ると、広い・狭いだけの方が当たる")
    save(fig, "a3032_narrowing_left_in.png", SRC + "120年分、281か所、共有の強さ0.4。細い線は平均の幅", y=-.09)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
