"""1483 「助けなしでやり終えた」だけを成功に数えるか、「ヒントを1回もらってやり終えた」も入れるかで、課題の成功率と、2つの案のどちらが良いかはどれだけ入れかわるのか？（架空のデータ）

作成者が置いた架空の社内の申請の画面で、課題「交通費の申請を1件出す」を2つの案で行う。
・1人は、まず助けなしで進める。やり終えれば「助けなしで成功」
・つまずいて止まったら、進め方の人がヒントを1回だけ出す。そこからやり終えれば「ヒント1回で成功」。やり終えなければ失敗
・案A：助けなしでやり終える確からしさ55%、ヒントのあとでやり終える確からしさ85%（止まる所はあるが、ひと言で抜けられる）
・案B：助けなしでやり終える確からしさ70%、ヒントのあとでやり終える確からしさ35%（止まる人は少ないが、止まると抜けにくい）
・人ごとの揺れ：1人ずつ、やり終えやすさを対数のオッズで z（平均0・標準偏差0.8）だけずらす。2つの確からしさに同じ z を足す
  （人の違いは、この揺れとして乱数に入れるだけ）
・成功の数え方：①助けなしだけ ②ヒント1回までを入れる ③ヒント1回を半分の成功（0.5）に数える
  揺れがないときの値は、①p0、②p0＋(1−p0)×q、③p0＋(1−p0)×q×0.5（置いた値からの式どおり）
・8人のテスト：同じ8人が両方の案を使う（順番の影響はないと置く）。4,000回
・使う人全体の値は、人ごとの揺れについての数値積分で出す（40万人の乱数でも照らす）
・確かめ：案Aは置いたまま、案Bの p0（45〜85%の9通り）× q（10〜90%の9通り）＝81通り × 人ごとの揺れ（0・0.8・1.5）
seed 1483
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1483
SRC = "架空の社内の申請の画面の課題（作成者が置いたやり終える確からしさ・人ごとの揺れからの乱数、seed 1483）"
DES = {"A": (0.55, 0.85), "B": (0.70, 0.35)}
SD_Z = 0.8
BIG = 400_000
REPS = 4000
NP = 8
DEFS = {"strict": "①助けなしだけ", "hint": "②ヒント1回までを入れる", "half": "③ヒント1回を半分に数える"}


def r(x, d=3):
    return round(float(x), d) + 0.0


def logit(p):
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def attempt(rng, p0, q, z):
    """z（人ごとの揺れ）の数だけ1回ずつ試す。0＝失敗、1＝ヒント1回で成功、2＝助けなしで成功"""
    a = expit(logit(p0) + z); b = expit(logit(q) + z)
    u1 = rng.random(z.shape); u2 = rng.random(z.shape)
    return np.where(u1 < a, 2, np.where(u2 < b, 1, 0))


def scores(o):
    return {"strict": (o == 2).astype(float), "hint": (o >= 1).astype(float),
            "half": np.where(o == 2, 1.0, np.where(o == 1, 0.5, 0.0))}


def pop_rates(rng, pA, pB, sd, n=BIG):
    z = rng.normal(0, sd, n) if sd > 0 else np.zeros(n)
    oa = attempt(rng, *pA, z); ob = attempt(rng, *pB, z)
    sa, sb = scores(oa), scores(ob)
    return {k: (sa[k].mean(), sb[k].mean()) for k in DEFS}


GH_X, GH_W = np.polynomial.hermite_e.hermegauss(80)
GH_W = GH_W / GH_W.sum()


def pop_exact(p0, q, sd):
    """人ごとの揺れ z（平均0・標準偏差 sd）について平均した、使う人全体の値（数値積分）"""
    z = GH_X * sd
    a = expit(logit(p0) + z); b = expit(logit(q) + z)
    strict = float((GH_W * a).sum()); hint1 = float((GH_W * (1 - a) * b).sum())
    return {"strict": strict, "hint": strict + hint1, "half": strict + 0.5 * hint1}


def formula(p0, q):
    return {"strict": p0, "hint": p0 + (1 - p0) * q, "half": p0 + (1 - p0) * q * 0.5}


def winner(a, b, tol=0.0):
    return "A" if a - b > tol else ("B" if b - a > tol else "同じ")


def main():
    rng = np.random.default_rng(SEED)

    # 1) 大勢での成功率
    rows = []
    prs = pop_rates(rng, DES["A"], DES["B"], SD_Z)
    pr0 = pop_rates(rng, DES["A"], DES["B"], 0.0)
    ea, eb = pop_exact(*DES["A"], SD_Z), pop_exact(*DES["B"], SD_Z)
    pr = {k: (ea[k], eb[k]) for k in DEFS}
    fa, fb = formula(*DES["A"]), formula(*DES["B"])
    for k, lab in DEFS.items():
        rows.append({"definition": k, "label": lab,
                     "A_formula_pct": r(fa[k] * 100, 2), "B_formula_pct": r(fb[k] * 100, 2),
                     "A_sim_no_person_sd_pct": r(pr0[k][0] * 100, 2), "B_sim_no_person_sd_pct": r(pr0[k][1] * 100, 2),
                     "A_pct": r(pr[k][0] * 100, 2), "B_pct": r(pr[k][1] * 100, 2),
                     "A_sim_pct": r(prs[k][0] * 100, 2), "B_sim_pct": r(prs[k][1] * 100, 2),
                     "A_minus_B_pt": r((pr[k][0] - pr[k][1]) * 100, 2),
                     "better": winner(pr[k][0], pr[k][1])})
    rates = pd.DataFrame(rows)
    rates.to_csv(RES / "rates.csv", index=False)

    # 2) 8人のテスト
    z = rng.normal(0, SD_Z, (REPS, NP))
    oa = attempt(rng, *DES["A"], z); ob = attempt(rng, *DES["B"], z)
    sa, sb = scores(oa), scores(ob)
    t8 = {}
    for k in DEFS:
        a = sa[k].sum(1); b = sb[k].sum(1)
        t8[k] = np.where(a > b, "A", np.where(b > a, "B", "同じ"))
    trows = []
    for k, lab in DEFS.items():
        w = t8[k]
        trows.append({"definition": k, "label": lab,
                      "A_better_pct": r((w == "A").mean() * 100, 2), "B_better_pct": r((w == "B").mean() * 100, 2),
                      "tie_pct": r((w == "同じ").mean() * 100, 2),
                      "A_success_mean_of_8": r(sa[k].sum(1).mean(), 3), "B_success_mean_of_8": r(sb[k].sum(1).mean(), 3)})
    test8 = pd.DataFrame(trows)
    test8.to_csv(RES / "test8.csv", index=False)
    flip = ((t8["strict"] == "B") & (t8["hint"] == "A")).mean()
    flip_any = ((t8["strict"] != t8["hint"]) & (t8["strict"] != "同じ") & (t8["hint"] != "同じ")).mean()
    same_dir = ((t8["strict"] == t8["hint"]) & (t8["strict"] != "同じ")).mean()
    pd.DataFrame({"rep": np.repeat(np.arange(1000), NP), "person": np.tile(np.arange(NP), 1000),
                  "z": np.round(z[:1000].ravel(), 4),
                  "A_outcome": oa[:1000].ravel(), "B_outcome": ob[:1000].ravel()}).to_csv(
        DATA / "tests8_first1000.csv", index=False)

    # 3) 81通り × 揺れ3通り
    grid = []
    P0S = np.round(np.arange(0.45, 0.851, 0.05), 2)
    QS = np.round(np.arange(0.1, 0.91, 0.1), 2)
    for sd in (0.0, 0.8, 1.5):
        for p0 in P0S:
            for q in QS:
                ea2, eb2 = pop_exact(*DES["A"], sd), pop_exact(p0, q, sd)
                vals = {k: (ea2[k], eb2[k]) for k in DEFS}
                row = {"person_sd": sd, "B_p0": p0, "B_q": q}
                for k in DEFS:
                    row[f"{k}_A_pct"] = r(vals[k][0] * 100, 2); row[f"{k}_B_pct"] = r(vals[k][1] * 100, 2)
                    row[f"{k}_better"] = winner(vals[k][0], vals[k][1], 1e-9)
                row["strict_vs_hint_differ"] = bool(row["strict_better"] != row["hint_better"])
                grid.append(row)
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid.csv", index=False)
    gsum = []
    for sd in (0.0, 0.8, 1.5):
        g = gd[gd["person_sd"] == sd]
        gsum.append({"person_sd": sd, "n": int(len(g)),
                     "strict_vs_hint_differ": int(g["strict_vs_hint_differ"].sum()),
                     "B_by_strict_A_by_hint": int(((g["strict_better"] == "B") & (g["hint_better"] == "A")).sum()),
                     "A_by_strict_B_by_hint": int(((g["strict_better"] == "A") & (g["hint_better"] == "B")).sum()),
                     "strict_vs_half_differ": int((g["strict_better"] != g["half_better"]).sum()),
                     "hint_vs_half_differ": int((g["hint_better"] != g["half_better"]).sum())})
    gs = pd.DataFrame(gsum)
    gs.to_csv(RES / "grid_summary.csv", index=False)

    main_json = {
        "setting": {"A_p0_q": DES["A"], "B_p0_q": DES["B"], "person_sd_logodds": SD_Z,
                    "people_big": BIG, "reps_test8": REPS, "people_per_test": NP},
        "rates_pct": {k: {"A": r(pr[k][0] * 100, 2), "B": r(pr[k][1] * 100, 2)} for k in DEFS},
        "rates_formula_pct": {k: {"A": r(fa[k] * 100, 2), "B": r(fb[k] * 100, 2)} for k in DEFS},
        "max_abs_formula_minus_sim_no_sd_pt": r(max(abs(rates[f"{d}_formula_pct"] - rates[f"{d}_sim_no_person_sd_pct"]).max() for d in ("A", "B")), 2),
        "max_abs_exact_minus_sim_pt": r(max(abs(rates[f"{d}_pct"] - rates[f"{d}_sim_pct"]).max() for d in ("A", "B")), 2),
        "test8_B_by_strict_and_A_by_hint_pct": r(flip * 100, 2),
        "test8_opposite_winners_pct": r(flip_any * 100, 2),
        "test8_same_winner_pct": r(same_dir * 100, 2),
        "grid": gsum,
    }
    (RES / "a1483_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：数え方ごとの成功率
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, rates["A_pct"], w, color=BLUE, label="案A")
    ax.bar(x + w / 2, rates["B_pct"], w, color=ORANGE, label="案B")
    for i in range(3):
        ax.text(i - w / 2, rates.loc[i, "A_pct"] + 1.5, f"{rates.loc[i, 'A_pct']:.2f}%", ha="center", fontsize=9)
        ax.text(i + w / 2, rates.loc[i, "B_pct"] + 1.5, f"{rates.loc[i, 'B_pct']:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["①助けなしだけ", "②ヒント1回までを\n入れる", "③ヒント1回を\n半分に数える"])
    ax.set_ylim(0, 110); ax.set_ylabel("成功率（%）")
    ax.set_title("①では案B、②では案Aが上になった")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1483_rates.png", "出典：" + SRC + "。人ごとの揺れ0.8で平均した値")

    # 図2：81通りでどちらが良いか（揺れ0.8）
    g = gd[gd["person_sd"] == 0.8]
    code = {("B", "A"): 0, ("B", "B"): 1, ("A", "A"): 2, ("同じ", "A"): 3, ("同じ", "B"): 3, ("A", "B"): 4}
    M = np.full((len(QS), len(P0S)), np.nan)
    for _, rw in g.iterrows():
        i = list(QS).index(rw["B_q"]); j = list(P0S).index(rw["B_p0"])
        M[i, j] = code[(rw["strict_better"], rw["hint_better"])]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([ORANGE, LIGHT, BLUE, GRAY, GREEN])
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.imshow(M, origin="lower", cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto")
    ax.set_xticks(range(len(P0S))); ax.set_xticklabels([f"{int(round(v*100))}%" for v in P0S])
    ax.set_yticks(range(len(QS))); ax.set_yticklabels([f"{int(round(v*100))}%" for v in QS])
    ax.set_xlabel("案Bの、助けなしでやり終える確からしさ"); ax.set_ylabel("案Bの、ヒントのあとでやり終える確からしさ")
    jb = list(P0S).index(0.7); ib = list(QS).index(0.4)
    ax.plot(jb, list(QS).index(0.3) + 0.5, marker="*", color=INK, ms=14)
    ax.set_title("案Bの置き方81通りで、どちらが上か（案Aは55%・85%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="①では案B、②では案A（入れかわる）"),
                       Patch(color=LIGHT, label="①②とも案B"), Patch(color=BLUE, label="①②とも案A"),
                       Patch(color=GRAY, label="①では同じ（案Bも55%）"),
                       Patch(color=GREEN, label="①では案A、②では案B")],
              frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, "a1483_grid.png", "出典：" + SRC + "。人ごとの揺れ0.8で平均した値。★は基本の案B（70%・35%）")

    # 図3：8人のテスト
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    y = np.arange(3)
    left = np.zeros(3)
    for col, key, lab in ((BLUE, "A_better_pct", "案Aが上"), (GRAY, "tie_pct", "同じ"), (ORANGE, "B_better_pct", "案Bが上")):
        v = test8[key].values
        ax.barh(y, v, left=left, color=col, label=lab)
        for i in range(3):
            if v[i] >= 6:
                ax.text(left[i] + v[i] / 2, i, f"{v[i]:.2f}%", ha="center", va="center", fontsize=9, color="white" if col != GRAY else INK)
        left += v
    ax.set_yticks(y); ax.set_yticklabels(list(DEFS.values())); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.set_xlabel("8人のテスト4,000回のうちの割合（%）")
    ax.set_title("同じ8人の結果でも、数え方で上の案が変わる", pad=30)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "a1483_test8.png", "出典：" + SRC + "。同じ8人が両方の案を使う（順番の影響はないと置く）")


if __name__ == "__main__":
    main()
