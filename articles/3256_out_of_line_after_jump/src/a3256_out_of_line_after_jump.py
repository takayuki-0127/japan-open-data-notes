"""3256 急に2だけずれる機械で、±3の外に出た品のうち何%が、ずれた直後の10個に入るのか？毎回2割直す決まりと、±3を越えたら全部直す決まりとでくらべると？（設定の直しすぎ）

共通の場（場の種3249）の10,000回をそのまま使う。品の外れの大きさが3を超えた品を、ずれる前・直後の10個・その後に分けて数える。
場面の種は使わない。
"""
import json
from math import erfc, sqrt
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3249）"
SEEDS = [324901, 324902, 324903, 324904, 324905]


def L3(t, k=1):
    """（値・幅の下・幅の上）を k 倍した列にする"""
    return [float(k * v) for v in t]


def flat_row(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


FIFTH, ALL3 = dict(share=.2), dict(share=1, line=3)


def parts(z, m, rule, first=10):
    """回ごとの、外に出た品の数：（直後の first 個、全部、ずれる前）"""
    o = np.abs(make(z, m, **rule)["out"]) > LINE; at = JUMP_AT - 1
    return o[at:at + first].sum(0), o.sum(0), o[:at].sum(0)


def summary(p):
    a, al, bf = p
    return {"share_pct": L3(ratio_band(a, al), 100), "outside": L3(mean_band(al)), "before": L3(mean_band(bf)), "just_after": L3(mean_band(a)), "later": L3(mean_band(al - a - bf))}


def gap(p, q):
    """2つの決まりの割合の差（ポイント）と幅。同じ回どうしで対にする"""
    (a, x, _), (c, y, _) = p, q; r, s = a.sum() / x.sum(), c.sum() / y.sum()
    h = 1.96 * ((a - r * x) / x.mean() - (c - s * y) / y.mean()).std(ddof=1) / np.sqrt(len(a))
    return [float(100 * v) for v in (r - s, r - s - h, r - s + h)]


def pair(z, m, first=10):
    p, q = parts(z, m, FIFTH, first), parts(z, m, ALL3, first); d = {}
    for nm, x in (("fifth", p), ("line3", q)):
        d.update({f"{nm}_{k}": v for k, v in summary(x).items()})
    d["gap_point"] = gap(p, q); d["outside_ratio"] = L3(ratio_band(q[1], p[1])); return d


def fifth_by_rule(size=JUMP, share=SHARE):
    """毎回同じ割合で直すときの、±3の外に出る割合［個］の式。狙いの外れの平均と散らばりを1個ずつ進める"""
    e = v = 0.0; r = []
    for t in range(1, ITEMS + 1):
        if t == JUMP_AT:
            e += size
        s = sqrt(1 + v); r.append(.5 * erfc((LINE - e) / s / sqrt(2)) + .5 * erfc((LINE + e) / s / sqrt(2)))
        e *= 1 - share; v = (1 - share) ** 2 * v + share ** 2
    return np.array(r)


def main():
    out = {"field_check": checked()}
    z = make_noise(); out["main"] = pair(z, jump())
    f = fifth_by_rule(); out["rule_fifth"] = {"before": float(f[:100].sum()), "just_after": float(f[100:110].sum()), "later": float(f[110:].sum()), "outside": float(f.sum()), "share_pct": float(100 * f[100:110].sum() / f.sum())}
    # ---- 何個目に、外に出るか ----
    P = {n: 100 * (np.abs(make(z, jump(), **r)["out"]) > LINE).mean(1) for n, r in (("fifth", FIFTH), ("line3", ALL3))}
    wcsv(DATA / "by_piece.csv", [{"piece": t + 1, "fifth_pct": float(P["fifth"][t]), "line3_pct": float(P["line3"][t]), "fifth_rule_pct": float(100 * f[t])} for t in range(ITEMS)])
    out["by_piece"] = {n: {"piece101": float(p[100]), "piece105": float(p[104]), "piece110": float(p[109]), "mean_1_100": float(p[:100].mean()), "mean_101_110": float(p[100:110].mean()), "mean_111_500": float(p[110:].mean())} for n, p in P.items()}
    # ---- 数え方・ずれの大きさ ----
    rows = [flat_row("主な場", out["main"])]
    rows.append(flat_row("150個で終える", pair(z[:150], jump(items=150))))
    rows += [flat_row(f"直後を{n}個にする", pair(z, jump(), n)) for n in (5, 20)]
    rows += [flat_row(f"ずれ{s}", pair(z, jump(s))) for s in (1, 3, 4, 6)]
    # ---- ほかの決まり ----
    ru = [flat_row(n, summary(parts(z, jump(), r))) for n, r in (("直さない", dict(share=0)), ("毎回1割", dict(share=.1)), ("毎回2割", FIFTH), ("毎回4割", dict(share=.4)), ("毎回全部", dict(share=1)), ("線±3で全部", ALL3), ("線±3で半分", dict(share=.5, line=3)))]
    out["rules"] = ru; wcsv(RES / "rules.csv", ru); del z
    # ---- ばらつきの形 ----
    for sh, nm in (("flat", "均しいばらつき"), ("tails", "時々大きいばらつき"), ("alike", "隣どうしが似るばらつき")):
        y = make_noise(shape=sh); rows.append(flat_row(nm, pair(y, jump())))
        if sh == "tails":
            rows += [flat_row(f"{nm}・ずれ{s}", pair(y, jump(s))) for s in (1, 4, 6)]
        del y
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    out["remake"] = [flat_row(str(s), pair(make_noise(s), jump())) for s in SEEDS]
    out["remake_tails"] = [flat_row(str(s), pair(make_noise(s, shape="tails"), jump())) for s in SEEDS]
    dump("a3256_main.json", out)

    # ---- 図1：3つに分けた個数 ----
    m = out["main"]; fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1, 2.1]})
    for j, (n, c, lb) in enumerate((("fifth", BLUE, "毎回2割直す"), ("line3", GREEN, "線±3を越えたら全部直す"))):
        v = m[n + "_share_pct"]; axes[0].bar(j, v[0], .6, color=c); axes[0].plot([j, j], v[1:], color=INK, lw=1.2); axes[0].text(j, v[2] + .4, lab(v[0]) + "%", ha="center", fontsize=10)
        for i, k in enumerate(("before", "just_after", "later")):
            y = m[f"{n}_{k}"]; axes[1].bar(i + (j - .5) * .38, y[0], .36, color=c, label=lb if i == 0 else None); axes[1].plot([i + (j - .5) * .38] * 2, y[1:], color=INK, lw=1); axes[1].text(i + (j - .5) * .38, y[2] + .35, lab(y[0], 4), ha="center", fontsize=9)
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["毎回\n2割", "線±3で\n全部"]); axes[0].set_ylim(0, 20); axes[0].set_ylabel("外に出た品のうち、直後の10個の割合（%）", fontsize=9.5); axes[0].set_title("割合", fontsize=12)
    axes[1].set_xticks(range(3)); axes[1].set_xticklabels(["ずれる前\n（1〜100個目）", "直後の10個\n（101〜110個目）", "その後\n（111〜500個目）"]); axes[1].set_ylim(0, 22); axes[1].set_ylabel("±3の外に出た品（1回あたりの個数）", fontsize=9.5)
    axes[1].set_title("個数", fontsize=12); axes[1].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3256_three_parts.png", SRC + "。101個目から急に2ずれる機械、500個×10,000回")

    # ---- 図2：何個目に出るか ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(91, 151); ax.axvspan(100.5, 110.5, color=LIGHT, alpha=.45, lw=0, label="直後の10個（101〜110個目）")
    ax.plot(x, P["line3"][90:150], "-", marker="s", ms=3.5, color=GREEN, label="線±3を越えたら全部直す"); ax.plot(x, P["fifth"][90:150], "-", marker="o", ms=3.5, color=BLUE, label="毎回2割直す"); ax.plot(x, 100 * f[90:150], "--", color=GRAY, lw=1.6, label="毎回2割直すときの式の値")
    ax.set_ylim(0, 20); ax.set_xlim(90.5, 150.5); ax.set_xticks([91, 101, 110, 120, 130, 140, 150]); ax.set_xlabel("何個目の品か"); ax.set_ylabel("±3の外に出た回の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("線で全部直す決まりは、直後を過ぎても外に出続ける", fontsize=12)
    save(fig, "a3256_by_piece.png", SRC + "。101個目から急に2ずれる機械、10,000回")

    # ---- 図3：ばらつきの形とずれの大きさ ----
    by = {r["case"]: r for r in rows}; fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, pre, tt in ((axes[0], "", "ばらつきが左右対称の山の形"), (axes[1], "時々大きいばらつき・", "時々大きくばらつく形")):
        for i, s in enumerate((1, 2, 4, 6)):
            r = by[("主な場" if not pre else "時々大きいばらつき") if s == 2 else f"{pre}ずれ{s}"]
            for j, (n, c, lb) in enumerate((("fifth", BLUE, "毎回2割直す"), ("line3", GREEN, "線±3を越えたら全部直す"))):
                v = r[n + "_share_pct"]; ax.bar(i + (j - .5) * .4, v, .38, color=c, label=lb if i == 0 else None); ax.plot([i + (j - .5) * .4] * 2, [r[n + "_share_pct_low"], r[n + "_share_pct_high"]], color=INK, lw=1); ax.text(i + (j - .5) * .4, r[n + "_share_pct_high"] + 1, lab(v), ha="center", fontsize=8.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "4", "6"]); ax.set_xlabel("急なずれの大きさ"); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(0, 72); axes[0].set_ylabel("外に出た品のうち、直後の10個の割合（%）", fontsize=9.5); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a3256_shape_and_size.png", SRC + "。500個×10,000回")


if __name__ == "__main__":
    main()
