"""2808 腕前が同じでも匹数が倍の選手は、1匹の最大が何割大きく出るのか？（釣り大会の重さ）

匹数をちょうど6匹と12匹に置き（種2808、10万人分。12匹は同じ6匹に6匹を足したもの）、1匹の最大の平均の比を数える。
式の値（数値の積分、g の丸めなし）とも比べる。確かめに、3→6匹・12→24匹、重さの山の幅、共通の場で匹数が同じだった人、
釣れる速さを2倍にした場合、種の作り直し（280801〜280805）を並べる。"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, LIGHT, RES, DATA, save

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2808）。架空の魚の重さ、乱数の種 2808"
N = 100_000


def emax(n, sig=.6, med=400.):
    """n 匹の1匹の最大の平均（g、数値の積分。g の整数への丸めなし）"""
    x = np.linspace(-9, 9, 200001)
    pdf = np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    cdf = np.clip(np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(x))]), 0, 1)
    y = med * np.exp(sig * x) * n * cdf ** (n - 1) * pdf
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())


def double(w, n):
    """同じ人の最初の n 匹と、最初の 2n 匹の1匹の最大を比べる"""
    a, b = w[:, :n].max(1), w[:, :2 * n].max(1)
    r = b / a
    return {"n_from": n, "n_to": 2 * n, "mean_from_g": R(a.mean()), "mean_to_g": R(b.mean()), "up_pct": R((b.mean() / a.mean() - 1) * 100),
            "median_from_g": int(c.q_inv(a, .5)), "median_to_g": int(c.q_inv(b, .5)), "median_up_pct": R((c.q_inv(b, .5) / c.q_inv(a, .5) - 1) * 100),
            "unchanged_pct": R((a == b).mean() * 100), "person_ratio_q90": R(c.q_inv(r, .9)),
            "ratio_2x_or_more_pct": R((r >= 2).mean() * 100), "up_g_when_changed": R((b - a)[b > a].mean()),
            "sum_up_pct": R((w[:, :2 * n].sum(1).mean() / w[:, :n].sum(1).mean() - 1) * 100),
            "formula_from_g": R(emax(n)), "formula_to_g": R(emax(2 * n)), "formula_up_pct": R((emax(2 * n) / emax(n) - 1) * 100)}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def main():
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    z = np.random.default_rng(2808).standard_normal((N, 24)); w = c.weights(z)
    D = {n: double(w, n) for n in (3, 6, 12)}
    a, b = w[:, :6].max(1), w[:, :12].max(1); ratio = b.mean() / a.mean()
    # 平均の比の標準誤差（人ごとの「12匹の最大−比×6匹の最大」の散らばりから）
    out["main"] = {**D[6], "up_pct_se": R(np.std(b - ratio * a, ddof=1) / np.sqrt(N) / a.mean() * 100)}
    out["double"] = [D[n] for n in (3, 6, 12)]
    sig = []
    for sg in (.3, .6, .9):
        u = double(c.weights(z, sg), 6)
        sig.append({"sig": sg, "mean_from_g": u["mean_from_g"], "mean_to_g": u["mean_to_g"], "up_pct": u["up_pct"],
                    "formula_up_pct": R((emax(12, sg) / emax(6, sg) - 1) * 100), "unchanged_pct": u["unchanged_pct"]})
    out["sig"] = sig
    f = c.make_field(); s = c.scores(c.catch(f)); by = []
    for n in range(1, 21):
        v = s["max"][s["count"] == n]
        if len(v): by.append({"count": n, "people": int(len(v)), "mean_max_g": R(v.mean()), "formula_g": R(emax(n))})
    out["field_by_count"] = by
    g = {r["count"]: s["max"][s["count"] == r["count"]].mean() for r in by}
    out["field_up_pct"] = {"3_to_6": R((g[6] / g[3] - 1) * 100), "6_to_12": R((g[12] / g[6] - 1) * 100)}
    q = [c.scores(c.catch(f, mult=m, skill=np.ones(100))) for m in (1, 2)]
    out["rate_x2"] = {"mean_count": [R(x["count"].mean()) for x in q], "mean_max_g": [R(x["max"].mean()) for x in q],
                      "up_pct": R((q[1]["max"].mean() / q[0]["max"].mean() - 1) * 100)}
    out["remake"] = []
    for k in range(1, 6):
        d = double(c.weights(np.random.default_rng(280800 + k).standard_normal((N, 24))), 6)
        out["remake"].append({"k": k, **{x: d[x] for x in ("mean_from_g", "mean_to_g", "up_pct", "unchanged_pct")}})
    with open(RES / "a2808_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    wcsv(RES / "double.csv", out["double"]); wcsv(RES / "sig.csv", sig); wcsv(RES / "field_by_count.csv", by)
    edges = np.arange(0, 3001, 100)
    ha, hb = np.histogram(np.minimum(a, 2999), edges)[0], np.histogram(np.minimum(b, 2999), edges)[0]
    wcsv(DATA / "max_histogram.csv", [{"from_g": int(edges[i]), "below_g": int(edges[i + 1]) if i < 29 else "", "people_6": int(ha[i]), "people_12": int(hb[i])} for i in range(30)])

    # 図1：最大の散らばり
    fig, ax = plt.subplots(figsize=(8, 4.3)); m = out["main"]
    ax.stairs(ha / N * 100, edges, color=BLUE, fill=True, alpha=.45, label=f"6匹（平均 {c.round_half_up(m['mean_from_g'], 1):,.1f}g）")
    ax.stairs(hb / N * 100, edges, color=ORANGE, lw=2.2, label=f"12匹（平均 {c.round_half_up(m['mean_to_g'], 1):,.1f}g）")
    ax.axvline(m["mean_from_g"], color=BLUE, ls="--", lw=1.4); ax.axvline(m["mean_to_g"], color=ORANGE, ls="--", lw=1.4)
    ax.set_xlim(0, 3000); ax.set_ylim(0, None); ax.set_xlabel("1匹の最大（g、100g ごと。右端は2,900g 以上をまとめた）"); ax.set_ylabel("人の割合（%、10万人分）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("匹数を倍にしても、1匹の最大の山は少し右へ動くだけ")
    save(fig, "a2808_max_histogram.png", SRC + "。点線は平均")

    # 図2：匹数と最大の平均
    fig, ax = plt.subplots(figsize=(8, 4.3)); ns = np.arange(1, 25)
    ax.plot(ns, [emax(int(n)) for n in ns], color=GRAY, lw=2, label="式（g の丸めなし）")
    pts = {3: D[3]["mean_from_g"], 6: m["mean_from_g"], 12: m["mean_to_g"], 24: D[12]["mean_to_g"]}
    ax.plot(list(pts), list(pts.values()), "o", color=BLUE, ms=8, label="10万人分で数えた値")
    for n, v in pts.items(): ax.annotate(f"{n}匹\n{c.round_half_up(v, 1):,.1f}g", (n, v), xytext=(0, -36), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xlim(0, 25.5); ax.set_ylim(0, 1550); ax.set_xticks([1, 3, 6, 12, 18, 24]); ax.set_xlabel("匹数"); ax.set_ylabel("1匹の最大の平均（g）")
    ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("匹数が増えるほど、1匹の最大の伸びはゆるくなる")
    save(fig, "a2808_mean_by_count.png", SRC)

    # 図3：何割大きいか
    rows = [("3→6匹", D[3]["up_pct"], LIGHT), ("6→12匹（主）", m["up_pct"], BLUE), ("12→24匹", D[12]["up_pct"], LIGHT),
            ("6→12匹\n山の幅0.3", sig[0]["up_pct"], ORANGE), ("6→12匹\n山の幅0.9", sig[2]["up_pct"], ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(5), [r[1] for r in rows], color=[r[2] for r in rows], width=.6)
    for x, r in enumerate(rows): ax.text(x, r[1] + .7, f"＋{c.round_half_up(r[1], 2):.2f}%", ha="center", fontsize=10)
    ax.set_xticks(range(5)); ax.set_xticklabels([r[0] for r in rows], fontsize=9.5); ax.set_ylim(0, 40)
    ax.set_ylabel("1匹の最大の平均の増え（%）"); ax.set_title("匹数が倍のとき、1匹の最大が大きくなる割合")
    save(fig, "a2808_up_pct.png", SRC + "。青と水色の重さの山の幅は0.6")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False), got == c.FIELD_EXPECTED)


if __name__ == "__main__":
    main()
