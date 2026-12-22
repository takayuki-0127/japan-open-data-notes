"""2649 通報3件で隠す決まりでは、見られる数が10万回を超える決まりに外れない投稿は、何%が誤って隠されるのか？（通報の数）

企画155の共通の場（場の種2649）。線は通報3件・すぐ隠す。外れない投稿を見られる数の帯に分け、帯ごとに隠された割合を数える。
比べる式：見られる数 V の外れない投稿の通報の件数は二項（V 回、0.01%）。でたらめに起きる回数の式（平均 λ＝V×0.0001）で
3件に届く割合＝1−e^(−λ)(1＋λ＋λ²/2)。二項の値そのもの（式）も並べる。
この場面は場面の乱数を使わない。場を作り直す確かめは seed 264901〜264905（決まりどおり記事番号2649×100＋k。詳しい決まりの例の種と同じ）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, field_check, FIELD_EXPECTED, round_half_up, P_GOOD,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2649
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（投稿100,000件、乱数 seed 2649）"
BANDS = [(0, 1_000, "1,000以下"), (1_000, 10_000, "1,000超〜1万"), (10_000, 100_000, "1万超〜10万"),
         (100_000, 10**7, "10万超")]
FINE = [0, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 1_000_000]


def reach_poisson(lam, n):
    """でたらめに起きる回数の式：平均 lam のとき n 件以上になる割合"""
    lam = np.asarray(lam, float)
    term = np.exp(-lam); acc = term.copy()
    for k in range(1, n):
        term = term * lam / k; acc = acc + term
    return 1 - acc


def reach_binom(V, p, n):
    """二項（V 回、割合 p）で n 件以上になる割合（式）"""
    V = np.asarray(V, float)
    term = np.exp(V * np.log1p(-p)); acc = term.copy()
    for k in range(0, n - 1):
        term = term * (V - k) / (k + 1) * p / (1 - p); acc = acc + term
    return 1 - acc


def band_rows(F, n, bands):
    V, bad = F["V"], F["bad"]
    h = hide_count(F, n)[0]
    rows = []
    for lo, hi, *lab in bands:
        m = (~bad) & (V > lo) & (V <= hi)
        k = int(m.sum())
        qp = reach_poisson(V[m] * P_GOOD, n)
        qb = reach_binom(V[m], P_GOOD, n)
        rows.append({"band": lab[0] if lab else f"{lo}-{hi}", "v_lo": lo, "v_hi": hi, "good_posts": k,
                     "hidden": int(h[m].sum()), "hidden_pct": float(h[m].mean() * 100) if k else float("nan"),
                     "formula_poisson_pct": float(qp.mean() * 100) if k else float("nan"),
                     "formula_binom_pct": float(qb.mean() * 100) if k else float("nan"),
                     "formula_expected_hidden": float(qb.sum()),
                     "formula_expected_not_hidden": float((1 - qb).sum()),
                     "formula_prob_all_hidden": float(np.exp(np.sum(np.log(np.clip(qb, 1e-300, 1))))) if k else float("nan")})
    return rows


def over100k(F, n=3):
    r = band_rows(F, n, [(100_000, 10**7, "10万超")])[0]
    return r


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]

    # 主な値：通報3件、4つの帯
    main_rows = band_rows(F, 3, BANDS)
    top = main_rows[-1]
    m = (~bad) & (V > 100_000)
    lam_min = (V[m].min()) * P_GOOD
    out["main"] = {
        "line": 3, "bands": main_rows,
        "over100k_good_posts": top["good_posts"], "over100k_hidden": top["hidden"], "over100k_hidden_pct": top["hidden_pct"],
        "over100k_formula_poisson_pct": top["formula_poisson_pct"], "over100k_formula_binom_pct": top["formula_binom_pct"],
        "over100k_formula_expected_not_hidden": top["formula_expected_not_hidden"],
        "over100k_formula_prob_all_hidden": top["formula_prob_all_hidden"],
        "over100k_V_min": int(V[m].min()), "over100k_V_median": float(np.median(V[m])), "over100k_V_max": int(V[m].max()),
        "formula_at_V100000_poisson_pct": float(reach_poisson(10.0, 3) * 100),
        "formula_at_V100000_binom_pct": float(reach_binom(100_000, P_GOOD, 3) * 100),
        "formula_at_V100000_not_reach_pct": float((1 - reach_poisson(10.0, 3)) * 100),
        "formula_at_Vmin_poisson_pct": float(reach_poisson(lam_min, 3) * 100),
        "good_posts_total": int((~bad).sum()), "false_hide_total": int((hide_count(F, 3)[0] & ~bad).sum()),
        "false_hide_over100k_share_pct": float(top["hidden"] / (hide_count(F, 3)[0] & ~bad).sum() * 100),
        "over100k_share_of_good_pct": float(top["good_posts"] / (~bad).sum() * 100),
        "band_minus_formula_pt": {r["band"]: r["hidden_pct"] - r["formula_binom_pct"] for r in main_rows},
        "binom_minus_poisson_pt_max": float(max(abs(r["formula_binom_pct"] - r["formula_poisson_pct"]) for r in main_rows)),
    }
    fine_rows = band_rows(F, 3, [(FINE[i], FINE[i + 1]) for i in range(len(FINE) - 1)])
    out["fine_bands_n3"] = fine_rows

    # 確かめ：線10件・30件
    lines = []
    for n in (3, 10, 30):
        rows = band_rows(F, n, BANDS)
        lines.append({"line": n, **{f"{r['band']}": r["hidden_pct"] for r in rows},
                      "over100k_formula_poisson_pct": rows[-1]["formula_poisson_pct"],
                      "over100k_formula_binom_pct": rows[-1]["formula_binom_pct"],
                      "over100k_hidden": rows[-1]["hidden"], "over100k_good_posts": rows[-1]["good_posts"]})
    out["lines"] = lines

    # 確かめ：場を作り直す、見られる数のばらつき
    rob = []
    variants = [("共通の場（seed 2649・ばらつき0.8）", dict())] + \
               [(f"作り直し seed {2649 * 100 + k}", dict(seed=2649 * 100 + k)) for k in range(1, 6)] + \
               [("見られる数のばらつき0.6", dict(sd=0.6)), ("見られる数のばらつき1.0", dict(sd=1.0))]
    for name, kw in variants:
        G = F if not kw else make_field(**kw)
        r = over100k(G, 3)
        b = band_rows(G, 3, BANDS)
        rob.append({"variant": name, "over100k_good_posts": r["good_posts"], "over100k_hidden": r["hidden"],
                    "over100k_hidden_pct": r["hidden_pct"], "over100k_formula_binom_pct": r["formula_binom_pct"],
                    "over100k_formula_expected_not_hidden": r["formula_expected_not_hidden"],
                    "band_10k_100k_hidden_pct": b[2]["hidden_pct"], "band_1k_10k_hidden_pct": b[1]["hidden_pct"],
                    "band_le1k_hidden_pct": b[0]["hidden_pct"]})
    out["robust"] = rob
    out["robust_over100k_range_pct"] = [min(x["over100k_hidden_pct"] for x in rob), max(x["over100k_hidden_pct"] for x in rob)]
    out["robust_10k_100k_range_pct"] = [min(x["band_10k_100k_hidden_pct"] for x in rob),
                                        max(x["band_10k_100k_hidden_pct"] for x in rob)]

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "bands_n3.csv", main_rows)
    wcsv(RES / "lines.csv", lines)
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "fine_bands_n3.csv", fine_rows)

    # ---- 図1：帯ごとの隠された割合（細かい帯、場と式） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(fine_rows))
    hp = [r["hidden_pct"] for r in fine_rows]
    fb = [r["formula_binom_pct"] for r in fine_rows]
    ax.bar(x, hp, color=[LIGHT] * 7 + [ORANGE] * 2, width=0.62, label="この場で数えた値（外れない投稿のうち隠された割合）")
    ax.plot(x, fb, "o", color=INK, ms=5, label="式の見込み（二項、帯の投稿ごとの平均）")
    for xi, v, r in zip(x, hp, fine_rows):
        ax.text(xi, v + 2.5, f"{v:.1f}%\n{r['good_posts']:,}件", ha="center", fontsize=7.5)
    labs = ["〜1千", "1千〜2千", "2千〜5千", "5千〜1万", "1万〜2万", "2万〜5万", "5万〜10万", "10万〜20万", "20万〜100万"]
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_xlabel("30日に見られる数の帯（下の端は含まない）"); ax.set_ylabel("誤って隠された割合（%）")
    ax.set_ylim(0, 122); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("通報3件の線：見られる数が多い外れない投稿ほど隠される")
    save(fig, f"a{NO}_bands_fine.png", SRC + "。帯の下の段の数字は外れない投稿の件数")

    # ---- 図2：線3・10・30件、4つの帯 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    w = 0.26
    cols = [ORANGE, BLUE, GREEN]
    for i, L in enumerate(lines):
        vals = [L[b[2]] for b in BANDS]
        ax.bar(np.arange(4) + (i - 1) * w, vals, width=w, color=cols[i], label=f"通報{L['line']}件の線")
        for xi, v in zip(np.arange(4) + (i - 1) * w, vals):
            ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([b[2] for b in BANDS])
    ax.set_xlabel("30日に見られる数の帯"); ax.set_ylabel("誤って隠された割合（%）"); ax.set_ylim(0, 112)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("線を上げても、見られる数の多い帯から先に隠される")
    save(fig, f"a{NO}_lines_bands.png", SRC)

    # ---- 図3：作り直し・ばらつき ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(rob))[::-1]
    v1 = [r["over100k_hidden_pct"] for r in rob]
    v2 = [r["band_10k_100k_hidden_pct"] for r in rob]
    ax.barh(y + 0.18, v1, height=0.34, color=ORANGE, label="10万超の帯")
    ax.barh(y - 0.18, v2, height=0.34, color=BLUE, label="1万超〜10万の帯")
    for yi, a, b, r in zip(y, v1, v2, rob):
        ax.text(a + 1, yi + 0.18, f"{a:.1f}%（{r['over100k_hidden']:,}/{r['over100k_good_posts']:,}件）", va="center", fontsize=7.5)
        ax.text(b + 1, yi - 0.18, f"{b:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in rob], fontsize=8.5)
    ax.set_xlim(0, 135); ax.set_xlabel("誤って隠された割合（%、通報3件の線）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, -0.12), ncol=2)
    ax.set_title("場を作り直しても、10万超の帯はほぼ全部隠される")
    save(fig, f"a{NO}_robust.png", SRC + "。作り直しは seed 264901〜264905", y=-0.08)
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
