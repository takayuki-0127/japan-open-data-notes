"""3031 前の年に似る性質が基準と木の両方にあると、関係のない50年分どうしの相関の振れは何倍になるか（年輪の照合）

共通の場（場の種3021）の10,000回。今年＝似る強さ×前の年＋√(1−似る強さ²)×新しい値（標準偏差は1のまま）を、基準と木の両方に入れる。
新しい値は共通の場の乱数をそのまま使う。この場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, start_of, cut_out, corr_all, mean_band, q_inv, rounded, round_half_up, field_check, save,
                    FIELD_EXPECTED, BASE, SHARE, DATA, RES, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3031）。"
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


def ar(z, phi):
    """前の年の値に似る並び。1年目はそのまま、あとは 似る強さ×前の年＋√(1−似る強さ²)×新しい値"""
    o = np.empty(z.shape); o[:, 0] = z[:, 0]; k = np.sqrt(1 - phi ** 2)
    for i in range(1, z.shape[1]):
        o[:, i] = phi * o[:, i - 1] + k * z[:, i]
    return o


def long_formula(q):
    """長い並びでの倍率の式。q は基準と木の似る強さの積"""
    return float(np.sqrt((1 + q) / (1 - q)))


def cut_formula(q, n):
    """n 年で切った式"""
    k = np.arange(1, n)
    return float(np.sqrt(1 + 2 * ((1 - k / n) * q ** k).sum()))


def times_sd(c, c0):
    """振れ（0のまわりの大きさ）どうしの比と幅。1回ごとの2乗の平均を1つの単位にする"""
    v, w = (c ** 2).mean(1), (c0 ** 2).mean(1)
    r = v.mean() / w.mean()
    e = 1.96 * (v - r * w).std(ddof=1) / np.sqrt(len(v)) / w.mean()
    return [float(np.sqrt(z)) for z in (r, r - e, r + e)]


def plain(f, n=50):
    """ばらばらの組の相関（全部の位置）"""
    return corr_all(f["own"][0][:, :n], f["g"][:, :BASE])


def alike(f, a, b, n=50):
    """似る強さ a の基準と、似る強さ b の関係のない木"""
    return corr_all(ar(f["own"][0][:, :n], b), ar(f["g"][:, :BASE], a))


def related_tree(f, phi, n=50):
    """関係のある木（共有の強さ0.4）。増え減りも、その木だけのばらつきも似る性質を持つ"""
    g, own = ar(f["g"][:, :BASE], phi), ar(f["own"][0], phi)
    s = start_of(f, n)
    return SHARE * cut_out(g, s, n) + np.sqrt(1 - SHARE ** 2) * own[:, :n], s, g


def main():
    f = make_field()
    out = {"field_check": check_field(f)}
    c0 = plain(f)
    out["plain"] = {"sd": float(c0.std()), "formula_sd": 1 / 7, "best_mean": list(mean_band(c0.max(1)))}
    out["by_strength"] = []
    edges = np.round(np.arange(-1, 1.001, .04), 2)
    hist = {0: np.histogram(c0, edges)[0]}
    for a, b in ((.5, .5), (.3, .3), (.7, .7), (.9, .9), (.5, 0.), (0., .5), (.5, -.5)):
        c = alike(f, a, b)
        out["by_strength"].append({"base": a, "tree": b, "years": 50, "sd": float(c.std()), "times": times_sd(c, c0), "long_formula": long_formula(a * b),
                                   "cut_formula": cut_formula(a * b, 50), "best_mean": list(mean_band(c.max(1))), "best_times": float(c.max(1).mean() / c0.max(1).mean())})
        if (a, b) == (.5, .5):
            hist[1] = np.histogram(c, edges)[0]
            out["over_04_pct"] = {"plain": float((c0 >= .4).mean() * 100), "alike": float((c >= .4).mean() * 100)}
        del c
    out["main"] = out["by_strength"][0]
    del c0
    out["by_years"] = []
    for n in (30, 50, 100, 200):
        c0, c = plain(f, n), alike(f, .5, .5, n)
        out["by_years"].append({"years": n, "places": BASE - n + 1, "sd_plain": float(c0.std()), "sd": float(c.std()), "times": times_sd(c, c0), "long_formula": long_formula(.25), "cut_formula": cut_formula(.25, n)})
        del c0, c
    out["related"], hit = [], {}
    for phi in (0., .5, .7):
        x, s, g = related_tree(f, phi)
        p = corr_all(x, g).argmax(1); miss = p != s
        hit[phi] = p == s
        away = np.abs(p - s)[miss]
        r = {"strength": phi, "hit": pct(p == s), "away_median": int(q_inv(away, .5)), "away_1or2_pct": pct(away <= 2), "n_miss": int(miss.sum())}
        if phi:
            q = corr_all(x[:, 1:] - phi * x[:, :-1], g[:, 1:] - phi * g[:, :-1]).argmax(1) == s
            r["hit_removed"] = pct(q); r["drop"] = dif(hit[0.], hit[phi]); r["drop_removed"] = dif(hit[0.], q)
        out["related"].append(r)
    del f, x, g

    out["remake"] = []
    for sd in REMAKE:
        h = make_field(sd)
        c0, c = plain(h), alike(h, .5, .5)
        x, s, g = related_tree(h, .5)
        out["remake"].append({"seed": sd, "times": float(c.std() / c0.std()), "best_times": float(c.max(1).mean() / c0.max(1).mean()), "hit_alike": float((corr_all(x, g).argmax(1) == s).mean() * 100)})
        del h, c0, c, x, g
    (RES / "a3031_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_strength.csv", [{"base": r["base"], "tree": r["tree"], "sd": r["sd"], **flat("times", r["times"]), "long_formula": r["long_formula"], "cut_formula": r["cut_formula"], "best_mean": r["best_mean"][0], "best_times": r["best_times"]} for r in out["by_strength"]])
    write_csv(RES / "by_years.csv", [{"years": r["years"], "sd_plain": r["sd_plain"], "sd": r["sd"], **flat("times", r["times"]), "long_formula": r["long_formula"], "cut_formula": r["cut_formula"]} for r in out["by_years"]])
    tot = hist[0].sum()
    write_csv(DATA / "corr_histogram.csv", [{"corr_from": float(a), "corr_to": float(b), "plain_pct": float(i / tot * 100), "alike_pct": float(j / tot * 100)} for a, b, i, j in zip(edges, edges[1:], hist[0], hist[1])])

    # ---- 図1：1か所の相関の広がり ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.stairs(hist[0] / tot * 100, edges, color=ORANGE, lw=1.8, ls="--", label=f"年ごとにばらばら（振れ{num(out['plain']['sd'], 4)}）")
    ax.stairs(hist[1] / tot * 100, edges, color=ORANGE, lw=2.2, label=f"両方が前の年に似る（振れ{num(out['main']['sd'], 4)}）")
    ax.set_xlim(-.8, .8); ax.set_ylim(0, 14); ax.set_xlabel("関係のない50年分どうしの相関（1か所ずつ）"); ax.set_ylabel("割合（%、0.04刻み）")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.text(.4, 6.5, f"振れは{num(out['main']['times'][0], 4)}倍\n（長い並びの式では{num(out['main']['long_formula'], 4)}倍）", fontsize=10.5)
    ax.set_title("前の年に似る並びどうしは、関係がなくても相関が広く散る")
    save(fig, "a3031_corr_spread.png", SRC + "351か所×10,000回。似る強さ0.5")

    # ---- 図2：式とのずれ ----
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.4))
    Y = out["by_years"]; ax = axs[0]; xs = np.arange(len(Y))
    ax.axhline(Y[0]["long_formula"], color=GRAY, lw=2, label="式（長い並び）")
    ax.plot(xs, [r["cut_formula"] for r in Y], "--", color=GRAY, lw=1.6, label="式（その年数で切る）")
    ax.plot(xs, [r["times"][0] for r in Y], "o", color=ORANGE, ms=7, label="数えた値")
    for i, r in enumerate(Y):
        ax.plot([i, i], r["times"][1:], color=INK, lw=1)
        ax.text(i, r["times"][0] - .012, num(r["times"][0], 4), ha="center", va="top", fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{r['years']}年分" for r in Y]); ax.set_xlim(-.5, 3.5); ax.set_ylim(1.15, 1.32)
    ax.set_ylabel("ばらばらの組の振れの何倍か"); ax.set_title("似る強さ0.5・年数を変える", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="lower right")
    S = sorted([r for r in out["by_strength"] if r["base"] == r["tree"]], key=lambda r: r["base"]); ax = axs[1]
    t = np.linspace(0, .92, 93)
    ax.plot(t, [long_formula(v * v) for v in t], color=GRAY, lw=2, label="式（長い並び）")
    ax.plot(t, [cut_formula(v * v, 50) for v in t], "--", color=GRAY, lw=1.6, label="式（50年で切る）")
    ax.plot([r["base"] for r in S], [r["times"][0] for r in S], "o", color=ORANGE, ms=7, label="数えた値")
    for r in S:
        ax.text(r["base"] + .015, r["times"][0] - .06, num(r["times"][0], 4), fontsize=9.5, va="top", ha="left" if r["base"] < .9 else "center")
    ax.set_xlim(0, 1); ax.set_ylim(.9, 3.4); ax.set_xlabel("似る強さ（基準と木で同じ）"); ax.set_title("50年分・似る強さを変える", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("短い並びほど、似る強さが大きいほど、数えた倍率は式より小さい", fontsize=13, y=1.0)
    fig.tight_layout()
    save(fig, "a3031_formula_gap.png", SRC + "左の縦軸は1.15から。細い線は平均の幅")

    # ---- 図3：当たる割合 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    A = out["related"]
    bars = [("似ない", A[0]["hit"]), ("似る\n（そのまま照らす）", A[1]["hit"]), ("似る\n（前の年の分を引いて照らす）", A[1]["hit_removed"])]
    for i, (nm, m) in enumerate(bars):
        ax.bar(i, m[0], color=BLUE, width=.6, label="関係のある木（50年分）" if i == 0 else None)
        ax.plot([i, i], m[1:], color=INK, lw=1.2); ax.text(i, m[0] + 1.8, f"{num(m[0])}%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([b[0] for b in bars]); ax.set_ylim(0, 65); ax.set_ylabel("正しい位置を選べた割合（%）")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("似る性質で当たりは下がり、置いた強さで引くとほぼ戻る")
    save(fig, "a3031_hit.png", SRC + "似る強さ0.5、共有の強さ0.4、351か所。細い線は平均の幅")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
