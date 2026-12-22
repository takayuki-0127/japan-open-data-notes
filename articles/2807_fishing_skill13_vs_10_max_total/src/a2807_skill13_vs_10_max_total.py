"""2807 腕前1.3倍の選手と1.0倍の選手で、1匹の最大が前者の方が大きい大会は何%で、合計なら何%なのか？（釣り大会の重さ）

共通の場の100人ではなく2人だけを置き（種2807、10万大会）、同じ釣れ方から1匹の最大と合計の両方を取って、
腕前1.3倍の選手の方が大きい大会の割合を数える。g の整数どうしの式の値（乱数なし）とも比べる。
確かめに、腕前の組、重さの山の幅、大会の時間、種の作り直し（280701〜280705）を並べる。"""
import json
from math import erf, exp, log, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, LIGHT, RES, DATA, save

R = lambda x, n=4: c.round_half_up(x, n)
SRC = "出典：作成者が置いた架空のデータ（記事2807）。架空の釣り大会の2人、乱数の種 2807"
KEYS = ("max", "total", "count", "top5")
N = 100_000


def pair(a, b=1.0, seed=2807, n=N, **kw):
    """2人の大会を n 回。物差しごとに、前者が大きい・同じ・小さい大会の割合（%）"""
    s = c.scores(c.catch(c.make_field(seed=seed, n_tour=n, skill=[a, b]), **kw))
    o = {}
    for q in KEYS:
        x, y = s[q][:, 0], s[q][:, 1]; hi, tie = (x > y).mean() * 100, (x == y).mean() * 100
        o[q] = {"higher_pct": R(hi), "tie_pct": R(tie), "lower_pct": R((x < y).mean() * 100),
                "higher_plus_half_tie_pct": R(hi + tie / 2), "se_pt": R(np.sqrt(hi * (100 - hi) / n))}
    return o, s


def exact_total(a, b, hours=5, sig=.6):
    """合計で前者が大きい割合と、同じになる割合（%、g の整数の式）"""
    p, q = c.total_pmf(1.2 * hours * a, sig), c.total_pmf(1.2 * hours * b, sig)
    return float((p * (np.cumsum(q) - q)).sum() * 100), float((p * q).sum() * 100)


def exact_max(a, b, hours=5, sig=.6, size=1 << 16):
    """1匹の最大で前者が大きい割合と、同じになる割合（%、g の整数の式）。1匹も釣れなければ0g"""
    F = np.array([0.5 * (1 + erf(log((g + .5) / 400) / sig / sqrt(2))) for g in range(size)])
    P, Q = np.exp(-1.2 * hours * a * (1 - F)), np.exp(-1.2 * hours * b * (1 - F))   # 最大が g 以下の割合
    p, q = np.diff(P, prepend=0), np.diff(Q, prepend=0)
    return float((p * (Q - q)).sum() * 100), float((p * q).sum() * 100)


def ratio_max(a, b, hours=5):
    """1匹の最大で前者が大きい割合（%、g の丸めなしの式）：a÷(a＋b)×（どちらかが1匹でも釣れる割合）。重さの分布によらない"""
    return a / (a + b) * (1 - exp(-1.2 * hours * (a + b))) * 100


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def main():
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    m, s = pair(1.3)
    et, em = exact_total(1.3, 1.0), exact_max(1.3, 1.0)
    a_max, a_tot = s["max"][:, 0] > s["max"][:, 1], s["total"][:, 0] > s["total"][:, 1]
    out["main"] = {**m, "total_minus_max_pt": R((a_tot.mean() - a_max.mean()) * 100),
                   "total_minus_max_se": R(np.std(a_tot.astype(float) - a_max, ddof=1) / np.sqrt(N) * 100)}
    out["both"] = {"both_higher_pct": R((a_max & a_tot).mean() * 100), "only_total_higher_pct": R((~a_max & a_tot).mean() * 100),
                   "only_max_higher_pct": R((a_max & ~a_tot).mean() * 100), "neither_pct": R((~a_max & ~a_tot).mean() * 100)}
    out["means"] = {q: [R(s[q][:, 0].mean()), R(s[q][:, 1].mean()), R(s[q][:, 0].mean() / s[q][:, 1].mean())] for q in KEYS}
    out["formula"] = {"max_ratio_pct": R(1.3 / 2.3 * 100), "max_minus_no_fish_pct": R(ratio_max(1.3, 1.0)),
                      "max_in_g_higher_pct": R(em[0]), "max_in_g_tie_pct": R(em[1]), "total_higher_pct": R(et[0]), "total_tie_pct": R(et[1]),
                      "total_minus_max_pt": R(et[0] - 1.3 / 2.3 * 100)}
    rob = []

    def add(name, r, a, b, hours=5, sig=.6):
        rob.append({"variant": name, "max_higher": r["max"]["higher_pct"], "max_formula": R(ratio_max(a, b, hours)), "max_tie": r["max"]["tie_pct"],
                    "total_higher": r["total"]["higher_pct"], "total_formula": R(exact_total(a, b, hours, sig)[0]), "total_tie": r["total"]["tie_pct"],
                    "count_higher": r["count"]["higher_pct"], "count_tie": r["count"]["tie_pct"], "top5_higher": r["top5"]["higher_pct"],
                    "gap_pt": R(r["total"]["higher_pct"] - r["max"]["higher_pct"])})
    add("主な置き方（1.3倍と1.0倍）", m, 1.3, 1.0)
    add("腕前1.1倍と1.0倍", pair(1.1)[0], 1.1, 1.0)
    add("腕前1.3倍と0.7倍", pair(1.3, .7)[0], 1.3, .7)
    for sg in (.3, .9): add(f"重さの山の幅{sg}", pair(1.3, sig=sg)[0], 1.3, 1.0, sig=sg)
    for h in (2.5, 10): add(f"大会の時間{h:g}時間", pair(1.3, hours=h)[0], 1.3, 1.0, hours=h)
    for k in range(1, 6): add(f"種の作り直し{k}", pair(1.3, seed=280700 + k)[0], 1.3, 1.0)
    out["robust"] = rob
    curve = [{"hours": h, "max_formula": R(ratio_max(1.3, 1.0, h)), "total_formula": R(exact_total(1.3, 1.0, h)[0]),
              "no_fish_both_pct": R(exp(-1.2 * h * 2.3) * 100)} for h in range(1, 21)]
    out["hours_formula"] = curve
    with open(RES / "a2807_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob); wcsv(DATA / "hours_formula.csv", curve)
    wcsv(DATA / "first1000_tournaments.csv", [{"tournament": t + 1, **{f"{q}_{n}": int(s[q][t, i]) for q in ("count", "max", "total")
                                               for i, n in ((0, "skill13"), (1, "skill10"))}} for t in range(1000)])

    # 図1：1匹の最大と合計
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for y, q in ((1, "max"), (0, "total")):
        h, t, l = m[q]["higher_pct"], m[q]["tie_pct"], m[q]["lower_pct"]
        ax.barh(y, h, color=BLUE, height=.5, label="1.3倍の選手の方が大きい" if y else None)
        ax.barh(y, l, left=h + t, color=LIGHT, height=.5, label="1.0倍の選手の方が大きい" if y else None)
        ax.text(h / 2, y, f"{h:.3f}%", ha="center", va="center", color="white", fontsize=11)
        ax.text(h + t + l / 2, y, f"{l:.3f}%", ha="center", va="center", fontsize=11)
    ax.axvline(50, color=INK, ls="--", lw=1.2, label="五分五分 50%")
    ax.set_yticks([1, 0]); ax.set_yticklabels(["1匹の最大", "合計"]); ax.set_xlim(0, 100); ax.set_ylim(-.45, 1.45)
    ax.set_xlabel("大会の割合（%、10万大会）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.17))
    ax.set_title("合計で比べる方が、腕前1.3倍の選手が上に出やすい", pad=36, fontsize=12.5)
    save(fig, "a2807_share_max_total.png", SRC + f"。残りは同じ値（最大{m['max']['tie_pct']:g}%・合計{m['total']['tie_pct']:g}%）", y=-.04)

    # 図2：大会の時間
    fig, ax = plt.subplots(figsize=(8, 4.3))
    hx = [r["hours"] for r in curve]
    ax.plot(hx, [r["total_formula"] for r in curve], color=BLUE, lw=2, label="合計（式）")
    ax.plot(hx, [r["max_formula"] for r in curve], color=ORANGE, lw=2, label="1匹の最大（式）")
    for n, (h, r) in enumerate({5: rob[0], 2.5: rob[5], 10: rob[6]}.items()):
        ax.plot(h, r["total_higher"], "o", color=BLUE, ms=7, label="合計（10万大会で数えた値）" if n == 0 else None)
        ax.plot(h, r["max_higher"], "o", color=ORANGE, ms=7, label="1匹の最大（10万大会で数えた値）" if n == 0 else None)
    ax.axhline(50, color=GRAY, ls="--", lw=1.2); ax.text(20, 50.3, "五分五分 50%", fontsize=8.5, color=GRAY, ha="right", va="bottom")
    ax.set_ylim(48, 90); ax.set_xlim(0, 20.5); ax.set_xlabel("大会の時間（時間）"); ax.set_ylabel("1.3倍の選手の方が大きい大会の割合（%）", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("合計は時間とともに上がり、1匹の最大は3時間から先ほぼ同じ")
    save(fig, "a2807_hours.png", SRC + "。縦の軸は48%から")

    # 図3：腕前の組
    rows = [rob[1], rob[0], rob[2]]; x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - .19, [r["max_higher"] for r in rows], .36, color=ORANGE, label="1匹の最大")
    ax.bar(x + .19, [r["total_higher"] for r in rows], .36, color=BLUE, label="合計")
    for xx, r in zip(x, rows):
        ax.text(xx - .19, r["max_higher"] + 1, f"{r['max_higher']:.3f}%", ha="center", fontsize=9)
        ax.text(xx + .19, r["total_higher"] + 1, f"{r['total_higher']:.3f}%", ha="center", fontsize=9)
    ax.axhline(50, color=GRAY, ls="--", lw=1.2, label="五分五分 50%")
    ax.set_xticks(x); ax.set_xticklabels(["1.1倍と1.0倍", "1.3倍と1.0倍（主）", "1.3倍と0.7倍"]); ax.set_ylim(0, 108)
    ax.set_ylabel("腕前の高い方が大きい大会の割合（%）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title("腕前の差が開くほど、合計と1匹の最大の割合も開く")
    save(fig, "a2807_skill_pairs.png", SRC)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False), got == c.FIELD_EXPECTED)


if __name__ == "__main__":
    main()
