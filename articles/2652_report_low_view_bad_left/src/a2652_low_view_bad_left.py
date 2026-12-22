"""2652 見られる数が100回に満たない決まりに外れる投稿は、通報3件の線では、30日たっても何%が隠されずに残るのか？（通報の数）

企画155の共通の場（場の種2649）。線は通報3件・すぐ隠す。外れる投稿のうち30日に見られる数 V が100回未満のものを数える。
比べる式：外れる投稿の通報の件数は二項（V 回、0.5%）。3件に届かない割合＝P(K≤2)。
でたらめに起きる回数の式（平均 λ＝V×0.005）の値も並べる。
この場面は場面の乱数を使わない。場を作り直す確かめは seed 265201〜265205（決まりどおり記事番号2652×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, tally, views_until_hidden, field_check, FIELD_EXPECTED, P_BAD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2652
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（投稿100,000件、乱数 seed 2649）"
BANDS = [(0, 100, "100未満"), (100, 300, "100〜300"), (300, 1_000, "300〜1,000"), (1_000, 3_000, "1,000〜3,000"),
         (3_000, 10_000, "3,000〜1万"), (10_000, 10**7, "1万以上")]


def left_binom(V, p, n):
    """二項（V 回、割合 p）で n 件に届かない割合 P(K≤n−1)（式）"""
    V = np.asarray(V, float)
    term = np.exp(V * np.log1p(-p)); acc = term.copy()
    for k in range(0, n - 1):
        term = term * (V - k) / (k + 1) * p / (1 - p); acc = acc + term
    return acc


def left_poisson(lam, n):
    lam = np.asarray(lam, float)
    term = np.exp(-lam); acc = term.copy()
    for k in range(1, n):
        term = term * lam / k; acc = acc + term
    return acc


def band_rows(F, n, bands, p_bad=P_BAD):
    V, bad = F["V"], F["bad"]
    h = hide_count(F, n)[0]
    K = F["R"]["K"]
    rows = []
    for lo, hi, lab in bands:
        m = bad & (V >= lo) & (V < hi)
        k = int(m.sum())
        qb = left_binom(V[m], p_bad, n)
        rows.append({"band": lab, "v_lo": lo, "v_hi": hi, "bad_posts": k, "left": int((~h[m]).sum()),
                     "left_pct": float((~h[m]).mean() * 100) if k else float("nan"),
                     "formula_binom_left_pct": float(qb.mean() * 100) if k else float("nan"),
                     "formula_poisson_left_pct": float(left_poisson(V[m] * p_bad, n).mean() * 100) if k else float("nan"),
                     "formula_expected_left": float(qb.sum()), "formula_expected_hidden": float((1 - qb).sum()),
                     "formula_sd_left": float(np.sqrt((qb * (1 - qb)).sum())),
                     "any_report_pct": float((K[m] > 0).mean() * 100) if k else float("nan"),
                     "views_sum": int(V[m].sum()), "left_views_sum": int(V[m & ~h].sum())})
    return rows


def under(F, cut, n=3, p_bad=P_BAD):
    return band_rows(F, n, [(0, cut, f"{cut}未満")], p_bad)[0]


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]
    h3, j3, _ = hide_count(F, 3)
    T3 = tally(F, h3)
    r = under(F, 100)
    m = bad & (V < 100)
    miss_views = views_until_hidden(F, j3)[bad & ~h3]
    out["main"] = {
        "line": 3, "bad_posts_V_lt100": r["bad_posts"], "left": r["left"], "left_pct": r["left_pct"],
        "formula_binom_left_pct": r["formula_binom_left_pct"], "formula_poisson_left_pct": r["formula_poisson_left_pct"],
        "formula_expected_hidden": r["formula_expected_hidden"],
        "formula_prob_none_hidden": float(np.prod(left_binom(V[m], P_BAD, 3))),
        "formula_V99_reach_pct": float((1 - left_binom(99, P_BAD, 3)) * 100),
        "formula_V99_mean_reports": 99 * P_BAD,
        "any_report_pct": r["any_report_pct"], "any_report_posts": int((F["R"]["K"][m] > 0).sum()),
        "max_reports": int(F["R"]["K"][m].max()),
        "views_sum": r["views_sum"], "V_min": int(V[m].min()), "V_median": float(np.median(V[m])), "V_max": int(V[m].max()),
        "miss_total": T3["miss"], "share_of_miss_pct": r["left"] / T3["miss"] * 100,
        "miss_views_sum": int(miss_views.sum()), "share_of_miss_views_pct": r["views_sum"] / miss_views.sum() * 100,
        "bad_total": int(bad.sum()), "bad_views_until_hidden_sum": int(views_until_hidden(F, j3)[bad].sum()),
    }
    bands = band_rows(F, 3, BANDS)
    out["bands_n3"] = bands
    # 確かめ：線1件・2件
    lines = []
    for n in (1, 2, 3):
        x = under(F, 100, n)
        lines.append({"line": n, "left": x["left"], "left_pct": x["left_pct"], "formula_binom_left_pct": x["formula_binom_left_pct"],
                      "formula_expected_left": x["formula_expected_left"], "formula_sd_left": x["formula_sd_left"],
                      "gap_in_sd": (x["left"] - x["formula_expected_left"]) / x["formula_sd_left"]})
    out["lines_V_lt100"] = lines
    # 確かめ：V＜300・V＜1,000
    cuts = []
    for cut in (100, 300, 1_000):
        x = under(F, cut)
        cuts.append({"cut": cut, "bad_posts": x["bad_posts"], "left": x["left"], "left_pct": x["left_pct"],
                     "formula_binom_left_pct": x["formula_binom_left_pct"], "share_of_miss_pct": x["left"] / T3["miss"] * 100,
                     "views_sum": x["views_sum"]})
    out["cuts"] = cuts
    # 確かめ：場を作り直す、外れる投稿の通報の割合1%
    rob = []
    variants = [("共通の場（seed 2649・外れる0.5%）", None, P_BAD)] + \
               [(f"作り直し seed {NO * 100 + k}", dict(seed=NO * 100 + k), P_BAD) for k in range(1, 6)] + \
               [("外れる投稿の通報の割合1%", dict(p_bad=0.01), 0.01)]
    for name, kw, pb in variants:
        G = F if kw is None else make_field(**kw)
        x = under(G, 100, 3, pb)
        hg = hide_count(G, 3)[0]
        rob.append({"variant": name, "bad_posts": x["bad_posts"], "left": x["left"], "left_pct": x["left_pct"],
                    "formula_binom_left_pct": x["formula_binom_left_pct"], "formula_expected_hidden": x["formula_expected_hidden"],
                    "any_report_pct": x["any_report_pct"], "miss_total": tally(G, hg)["miss"],
                    "share_of_miss_pct": x["left"] / max(tally(G, hg)["miss"], 1) * 100})
        x1 = under(G, 100, 1, pb)
        rob[-1].update({"line1_left_pct": x1["left_pct"], "line1_formula_binom_left_pct": x1["formula_binom_left_pct"]})
    out["robust"] = rob
    out["robust_left_pct_range"] = [min(x["left_pct"] for x in rob[:6]), max(x["left_pct"] for x in rob[:6])]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "bands_n3.csv", bands)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "lines_cuts.csv", [{"kind": "line", "value": L["line"], "left": L["left"], "left_pct": L["left_pct"],
                                    "formula_binom_left_pct": L["formula_binom_left_pct"]} for L in lines] +
         [{"kind": "V_lt", "value": c["cut"], "left": c["left"], "left_pct": c["left_pct"],
           "formula_binom_left_pct": c["formula_binom_left_pct"]} for c in cuts])
    # data：V＜100 の外れる投稿115件
    idx = np.flatnonzero(m)
    with open(DATA / "bad_V_lt100_posts.csv", "w", encoding="utf-8") as f:
        f.write("post_no,V,reports,hidden_n3,formula_left_n3\n")
        for i in idx:
            f.write(f"{i + 1},{V[i]},{F['R']['K'][i]},{int(h3[i])},{left_binom(V[i], P_BAD, 3):.6f}\n")

    # ---- 図1：帯ごとの残る割合（場と式） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(bands))
    lp = [b["left_pct"] for b in bands]; fb = [b["formula_binom_left_pct"] for b in bands]
    ax.bar(x, lp, color=[ORANGE] + [LIGHT] * 5, width=0.62, label="この場で数えた値（外れる投稿のうち残った割合）")
    ax.plot(x, fb, "o", color=INK, ms=5, label="式の見込み（二項、帯の投稿ごとの平均）")
    for xi, v, f_, b in zip(x, lp, fb, bands):
        ax.text(xi, max(v, f_) + 3.5, f"{v:.1f}%\n{b['left']}/{b['bad_posts']}件", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([b["band"] for b in bands], fontsize=9)
    ax.set_xlabel("30日に見られる数の帯（下の端を含み、上の端は含まない）"); ax.set_ylabel("30日たっても隠されない割合（%）")
    ax.set_ylim(0, 125); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("通報3件の線：見られる数の少ない外れる投稿は隠されずに残る")
    save(fig, f"a{NO}_bands_left.png", SRC + "。帯の下の段は「残った件数/外れる投稿の件数」")

    # ---- 図2：見逃し361件の内わけ（件数と見られた回数） ----
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    lab = [b["band"] for b in bands]
    cnt = [b["left"] for b in bands]; vw = [b["left_views_sum"] for b in bands]
    for ax, vals, tt, yl in [(axes[0], cnt, "見逃した件数", "件"), (axes[1], vw, "見逃した投稿が見られた回数の合計", "回")]:
        tot = sum(vals)
        ax.bar(np.arange(len(vals)), vals, color=[ORANGE] + [LIGHT] * 5, width=0.62)
        for xi, v in enumerate(vals):
            ax.text(xi, v + max(vals) * 0.02, f"{v / tot * 100:.1f}%", ha="center", fontsize=7.5)
        ax.set_xticks(np.arange(len(vals))); ax.set_xticklabels(lab, fontsize=7.5, rotation=30)
        ax.set_title(tt, fontsize=11); ax.set_ylabel(yl); ax.set_ylim(0, max(vals) * 1.15)
        ax.ticklabel_format(axis="y", style="plain")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.suptitle("通報3件の線の見逃し361件：100未満の帯は件数では3割を占めるが、見られた回数では1割に満たない", y=1.03, fontsize=12)
    save(fig, f"a{NO}_miss_breakdown.png", SRC + "。棒の上は合計に占める割合", y=-0.08)

    # ---- 図3：線1・2・3件と作り直し ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    rows = [(f"通報{L['line']}件の線", L["left_pct"], L["formula_binom_left_pct"], f"{L['left']}/115件") for L in lines] + \
           [(r_["variant"], r_["left_pct"], r_["formula_binom_left_pct"], f"{r_['left']}/{r_['bad_posts']}件") for r_ in rob[1:]]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r_[1] for r_ in rows], color=[BLUE, BLUE, ORANGE] + [LIGHT] * 6, height=0.6, label="この場で数えた値")
    ax.plot([r_[2] for r_ in rows], y, "o", color=INK, ms=4.5, label="式の見込み（二項）")
    for yi, r_ in zip(y, rows):
        ax.text(103, yi, f"{r_[1]:.1f}%（{r_[3]}）", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r_[0] for r_ in rows], fontsize=8.5)
    ax.set_xlim(0, 130); ax.set_xlabel("見られる数100回未満の外れる投稿のうち、30日たっても隠されない割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2)
    ax.set_title("線を1・2件にするか、場を作り直すか、通報の割合を上げると")
    save(fig, f"a{NO}_lines_robust.png", SRC + "。作り直しは seed 265201〜265205（通報3件の線）", y=-0.1)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
