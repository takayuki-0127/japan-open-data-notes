"""2859 前から10番までは目で探し、なければ名前で探す決まりにすると、前へ戻す並べ方で名前で探す回数は全体の何%なのか？（前に戻す並べ方）

落ち着いた後（50,001〜100,000回目）に、使う物が11番以後にあった使い方を「名前で探した」と数える。目で見る数は10で止める。場の種2853。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

R = lambda x, n=4: c.round_half_up(x, n)


def B(v):
    """回ごとの値の平均と幅（平均、下、上）"""
    return [R(z) for z in c.mean_band(v)]


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして1,000回引き直した幅（2.5〜97.5%）。引き直しの種は1"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return [R(z) for z in (a.mean() / b.mean(), *np.quantile(r, [.025, .975]))]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2859、乱数の種 2853）"
RULES = ("front", "swap", "count"); NAME = {"front": "前へ戻す", "swap": "1つ前と入れかえる", "count": "使った回数の順"}
COL = {"front": BLUE, "swap": GREEN, "count": ORANGE}; WIDTHS = (5, 10, 20)


def main():
    t0 = time.time(); out = start(); F = c.make_field(); p = F["p"]; x = F["x"][c.SETTLED:]; S = {}; name = {}; look = {}; item = {}
    for r in RULES:
        k = c.run_rule(F, r)[c.SETTLED:]; d = {}
        for w in WIDTHS:
            miss = k > w; nm = miss.mean(0) * 100; lk = np.minimum(k, w).mean(0); name[r, w], look[r, w] = nm, lk
            d[str(w)] = {"name_pct": B(nm), "look_mean": B(lk), "look_wasted_mean": B(w * nm / 100), "look_wasted_pct": R(w * nm.mean() / 100 / lk.mean() * 100)}
        h = np.bincount(k.ravel(), minlength=101)[1:]; d["name_pct_by_width"] = [R((1 - v) * 100) for v in np.cumsum(h) / h.sum()]
        S[r] = d
        m10 = k > 10; use = np.bincount(x.ravel(), minlength=100); ms = np.bincount(x[m10], minlength=100); item[r] = ms / use * 100
        top = x < 10; d["top10_items"] = {"name_pct": B((m10 & top).sum(0) / top.sum(0) * 100), "share_of_name_search_pct": B((m10 & top).sum(0) / m10.sum(0) * 100)}
        d["other_items_name_pct"] = B((m10 & ~top).sum(0) / (~top).sum(0) * 100); d["item1_name_pct"] = R(item[r][0]); d["item10_name_pct"] = R(item[r][9])
        # 続く10回の使い方のうち、名前で探した回数
        g = m10[:len(m10) // 10 * 10].reshape(-1, 10, c.RUNS).sum(1); d["per10uses"] = {"mean": R(g.mean()), "q10": int(c.q_inv(g, .1)), "q90": int(c.q_inv(g, .9))}
    out["rules"] = S
    out["compare_front_vs_count_10"] = {"name_diff_points": B(name["front", 10] - name["count", 10]), "name_ratio": ratio_band(name["front", 10], name["count", 10]),
                                        "within10_ratio": ratio_band(100 - name["front", 10], 100 - name["count", 10])}
    out["widen_front"] = {}
    for a, b in ((5, 10), (10, 20)):
        dn, dl = name["front", a] - name["front", b], look["front", b] - look["front", a]
        out["widen_front"][f"{a}to{b}"] = {"name_fewer_points": B(dn), "look_more": B(dl), "look_more_per_name_saved": ratio_band(dl * 100, dn)}
    out["formula_front_pct"] = {str(w): R(c.front_tail(p, w) * 100) for w in WIDTHS}; out["always_top_pct"] = {str(w): R(p[w:].sum() * 100) for w in WIDTHS}
    out["shares_formula"] = {str(s): {"front_pct": R(c.front_tail(c.shares(100, s), 10) * 100), "always_top_pct": R((1 - s) * 100)} for s in (.3, .6, .9)}
    q = c.shares_two_level(); out["two_level_formula"] = {"front_pct": R(c.front_tail(q, 10) * 100), "always_top_pct": R(q[10:].sum() * 100)}
    out["main"] = {"name_pct": S["front"]["10"]["name_pct"], "formula_pct": out["formula_front_pct"]["10"], "look_mean": S["front"]["10"]["look_mean"]}
    dump(2859, out)
    wcsv(RES / "by_width.csv", ["rule", "width", "name_pct", "name_lo", "name_hi", "look_mean", "look_lo", "look_hi", "look_wasted_mean"],
         [[NAME[r], w, *S[r][str(w)]["name_pct"], *S[r][str(w)]["look_mean"], S[r][str(w)]["look_wasted_mean"][0]] for r in RULES for w in WIDTHS])
    wcsv(DATA / "name_pct_by_width.csv", ["width"] + list(RULES), [[i + 1, *(S[r]["name_pct_by_width"][i] for r in RULES)] for i in range(100)])
    wcsv(DATA / "name_pct_by_item.csv", ["item", "use_share_pct"] + list(RULES), [[i + 1, R(p[i] * 100), *(R(item[r][i]) for r in RULES)] for i in range(100)])
    wcsv(DATA / "runs_name_pct.csv", ["run"] + list(RULES), [[i + 1, *(R(name[r, 10][i]) for r in RULES)] for i in range(c.RUNS)])

    # 図1：目で探す幅と、名前で探す割合・目で見る数
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4)); xx = np.arange(3)
    n = [S["front"][str(w)]["name_pct"][0] for w in WIDTHS]; l = [S["front"][str(w)]["look_mean"][0] for w in WIDTHS]; ws = [S["front"][str(w)]["look_wasted_mean"][0] for w in WIDTHS]
    a1.bar(xx, n, .55, color=[LIGHT, BLUE, LIGHT]); a1.set_ylim(0, 100); a1.set_ylabel("名前で探す割合（全体の%）"); a1.set_title("名前で探す回数は減る", fontsize=12)
    a2.bar(xx, ws, .55, color=GRAY, label="見ても見つからず、名前で探した分"); a2.bar(xx, np.array(l) - ws, .55, bottom=ws, color=BLUE, label="見て見つかった分"); a2.set_ylim(0, 16); a2.set_ylabel("目で見る数の平均（1回あたり、個）"); a2.set_title("目で見る数は増える", fontsize=12); a2.legend(frameon=False, fontsize=9, loc="upper left")
    for i in range(3):
        a1.text(i, n[i] + 1.5, f"{R(n[i], 1):.1f}%", ha="center", fontsize=10); a2.text(i, l[i] + .2, f"{R(l[i], 2):.2f}個", ha="center", fontsize=10)
    for a in (a1, a2):
        a.set_xticks(xx); a.set_xticklabels(["5番まで", "10番まで（主）", "20番まで"]); a.set_xlabel("目で探す範囲")
    fig.tight_layout(); save(fig, "a2859_width_tradeoff.png", SRC + "。前へ戻す並べ方、落ち着いた後")

    # 図2：3つの並べ方
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = np.arange(1, 41)
    for r in RULES:
        ax.plot(g, S[r]["name_pct_by_width"][:40], color=COL[r], lw=2, ls="--" if r == "swap" else "-", label=f"{NAME[r]}（10番までなら {R(S[r]['10']['name_pct'][0], 1):.1f}%）")
    ax.axvline(10, color=INK, lw=1, ls=":"); ax.set_xlim(0, 40); ax.set_ylim(0, 100); ax.set_xlabel("目で探す範囲（前から何番まで）"); ax.set_ylabel("名前で探す割合（全体の%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("目で探す範囲と、名前で探す割合"); save(fig, "a2859_name_share_by_rule.png", SRC)

    # 図3：物ごと
    fig, ax = plt.subplots(figsize=(8, 4.4)); g = np.arange(1, 31)
    ax.plot(g, item["front"][:30], "o-", color=BLUE, lw=1.8, ms=4, label="前へ戻す"); ax.plot(g, item["count"][:30], "s-", color=ORANGE, lw=1.8, ms=4, label="使った回数の順")
    for i in (0, 9):
        ax.annotate(f"{i + 1}番目に使う物 {R(item['front'][i], 1):.1f}%", (i + 1, item["front"][i]), (i + (2.4 if i else 1.5), item["front"][i] + (-7 if i else 1)), fontsize=9, color=BLUE)
    ax.set_xlim(0, 31); ax.set_ylim(-2, 104); ax.set_xticks([1, 5, 10, 15, 20, 25, 30]); ax.set_xlabel("物（使われる回数の多い順）"); ax.set_ylabel("その物を使うとき名前で探す割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("前へ戻す並べ方では、よく使う10個も名前で探すことがある"); save(fig, "a2859_name_share_by_item.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
