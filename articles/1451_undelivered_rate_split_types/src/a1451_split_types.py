"""1451 不在と、受け取りの断り・宛先の誤りを合わせて「届かなかった率」として数えると、何を読み違え、分けて数えるとどう見えるのか？（架空のデータ）

作成者が置いた架空の1つの営業所の配送の記録。1か月は25日×1日400個＝1万個。
1回目の訪問の結果は、届いた・不在（u）・受け取りの断り（d）・宛先の誤り（w）のどれか1つ。
その後の手間：
  不在 → 次の日にもう一度回る。そこでも確率 v（基本0.3）で不在なら、さらに次の日に回る。3回目も不在なら送り主に戻す。
  受け取りの断り → もう回らずに送り主に戻す。
  宛先の誤り → 調べ直しを1件。確率 f（基本0.6）で正しい宛先が分かればもう一度回って届ける。分からなければ送り主に戻す。
4つの月の内訳（u・d・w）を置く。1〜3か月目は合わせた「届かなかった率」がどれも13%、4か月目は12%。
1万個あたりの再配達の訪問・戻る荷物・調べ直しを式で出し、乱数で1,000回の月を作って月ごとの振れも数える。
確かめ：v（0.2・0.3・0.4）×f（0.4・0.6・0.8）の9通り（式）。次の手間がどれも同じと置いた比べ（式）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1451
SRC = "架空の配送の記録（作成者が置いた1回目の結果の内訳とその後の手間からの乱数、seed 1451）"
DAYS, PER_DAY = 25, 400
N_MONTH = DAYS * PER_DAY
V_BASE, F_BASE = 0.3, 0.6
MONTHS = {"1か月目": (0.12, 0.005, 0.005), "2か月目": (0.09, 0.01, 0.03),
          "3か月目": (0.105, 0.02, 0.005), "4か月目": (0.08, 0.01, 0.03)}
SIMS = 1000


def r(x, d=4):
    return round(float(x), d) + 0.0


def formula(u, d, w, v=V_BASE, f=F_BASE, per=N_MONTH):
    return {"combined": u + d + w,
            "revisits": per * (u * (1 + v) + w * f),
            "returns": per * (u * v * v + d + w * (1 - f)),
            "rechecks": per * w,
            "visits_total": per * (1 + u * (1 + v) + w * f)}


def simulate_month(rng, u, d, w, v=V_BASE, f=F_BASE):
    first = rng.choice(4, size=N_MONTH, p=[1 - u - d - w, u, d, w])
    n_abs, n_ref, n_wrong = (first == 1).sum(), (first == 2).sum(), (first == 3).sum()
    abs2 = rng.binomial(n_abs, v)
    abs3 = rng.binomial(abs2, v)
    found = rng.binomial(n_wrong, f)
    return {"combined": (n_abs + n_ref + n_wrong) / N_MONTH, "absent_rate": n_abs / N_MONTH,
            "refused_rate": n_ref / N_MONTH, "wrong_rate": n_wrong / N_MONTH,
            "revisits": n_abs + abs2 + found, "returns": abs3 + n_ref + (n_wrong - found), "rechecks": n_wrong}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "parcels_per_month": N_MONTH, "revisit_absent_prob": V_BASE, "found_prob": F_BASE, "sims": SIMS}

    # 式の値
    rows = []
    for name, (u, d, w) in MONTHS.items():
        fm = formula(u, d, w)
        rows.append({"month": name, "absent": u, "refused": d, "wrong_address": w, "combined": r(fm["combined"]),
                     "revisits": r(fm["revisits"], 1), "returns": r(fm["returns"], 1), "rechecks": r(fm["rechecks"], 1),
                     "visits_total": r(fm["visits_total"], 1)})
    mt = pd.DataFrame(rows)
    base = mt.iloc[0]
    mt["revisits_vs_m1"] = (mt.revisits / base.revisits).round(3)
    mt["returns_vs_m1"] = (mt.returns / base.returns).round(3)
    # 合わせた率だけから、1か月目の内訳で見込んだ値
    mt["returns_if_m1_mix"] = (base.returns * mt.combined / base.combined).round(1)
    mt["revisits_if_m1_mix"] = (base.revisits * mt.combined / base.combined).round(1)
    mt.to_csv(RES / "months_formula.csv", index=False)
    res["months_formula"] = mt.to_dict(orient="records")

    # 乱数：1,000回の月
    sims = []
    for s in range(SIMS):
        for name, (u, d, w) in MONTHS.items():
            sims.append({"sim": s, "month": name, **simulate_month(rng, u, d, w)})
    sd = pd.DataFrame(sims)
    agg = sd.groupby("month").agg(combined_mean=("combined", "mean"), combined_p10=("combined", lambda x: x.quantile(0.1)),
                                  combined_p90=("combined", lambda x: x.quantile(0.9)),
                                  revisits_mean=("revisits", "mean"), returns_mean=("returns", "mean"),
                                  returns_p10=("returns", lambda x: x.quantile(0.1)),
                                  returns_p90=("returns", lambda x: x.quantile(0.9))).reset_index()
    agg = agg.round(4)
    agg.to_csv(RES / "months_sim.csv", index=False)
    res["months_sim"] = agg.to_dict(orient="records")
    p = sd.pivot(index="sim", columns="month")
    c1, c4, c2 = p["combined"]["1か月目"], p["combined"]["4か月目"], p["combined"]["2か月目"]
    r1, r4, r2 = p["returns"]["1か月目"], p["returns"]["4か月目"], p["returns"]["2か月目"]
    v1, v4 = p["revisits"]["1か月目"], p["revisits"]["4か月目"]
    res["compare_sim"] = {
        "m4_combined_lower_share": r((c4 < c1).mean()), "m4_returns_higher_share": r((r4 > r1).mean()),
        "m4_both_share": r(((c4 < c1) & (r4 > r1)).mean()), "m4_revisits_lower_share": r((v4 < v1).mean()),
        "m2_combined_lower_or_equal_share": r((c2 <= c1).mean()), "m2_returns_higher_share": r((r2 > r1).mean()),
        "m2_combined_diff_p10": r((c2 - c1).quantile(0.1)), "m2_combined_diff_p90": r((c2 - c1).quantile(0.9))}
    # 月ごとの「届かなかった率」と戻る荷物の結びつき（同じ月の中の1,000回）
    corr = {}
    for name in MONTHS:
        x = sd[sd.month == name]
        corr[name] = r(np.corrcoef(x.combined, x.returns)[0, 1], 3)
    res["corr_combined_returns_within_month"] = corr
    sd[sd.sim < 50].round(4).to_csv(DATA / "months_sim_first50.csv", index=False)

    # 確かめ1：v × f の9通り
    grid = []
    for v in [0.2, 0.3, 0.4]:
        for f in [0.4, 0.6, 0.8]:
            fm = {k: formula(*MONTHS[k], v=v, f=f) for k in MONTHS}
            grid.append({"revisit_absent_prob": v, "found_prob": f,
                         "returns_m1": r(fm["1か月目"]["returns"], 1), "returns_m2": r(fm["2か月目"]["returns"], 1),
                         "returns_m3": r(fm["3か月目"]["returns"], 1), "returns_m4": r(fm["4か月目"]["returns"], 1),
                         "returns_m2_vs_m1": r(fm["2か月目"]["returns"] / fm["1か月目"]["returns"], 3),
                         "returns_m4_vs_m1": r(fm["4か月目"]["returns"] / fm["1か月目"]["returns"], 3),
                         "revisits_m2_vs_m1": r(fm["2か月目"]["revisits"] / fm["1か月目"]["revisits"], 3),
                         "revisits_m4_vs_m1": r(fm["4か月目"]["revisits"] / fm["1か月目"]["revisits"], 3)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid9.csv", index=False)
    res["grid9"] = {k: [float(gd[k].min()), float(gd[k].max())] for k in
                    ["returns_m2_vs_m1", "returns_m4_vs_m1", "revisits_m2_vs_m1", "revisits_m4_vs_m1"]}

    # 確かめ2：次の手間がどれも不在と同じなら
    same = []
    for name, (u, d, w) in MONTHS.items():
        fm = formula(u + d + w, 0, 0)
        same.append({"month": name, "combined": r(u + d + w), "revisits": r(fm["revisits"], 1), "returns": r(fm["returns"], 1)})
    pd.DataFrame(same).to_csv(RES / "same_next_step.csv", index=False)
    res["same_next_step"] = same

    # 図1：内訳の積み上げ
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    names = list(MONTHS)
    bottom = np.zeros(4)
    for j, (lab, col) in enumerate([("不在", BLUE), ("受け取りの断り", ORANGE), ("宛先の誤り", GREEN)]):
        vals = np.array([MONTHS[n][j] for n in names])
        ax.bar(names, vals, 0.55, bottom=bottom, color=col, label=lab)
        for i, v in enumerate(vals):
            if v >= 0.01:
                ax.text(i, bottom[i] + v / 2, f"{v*100:g}%", ha="center", va="center", color="white", fontsize=8.5)
        bottom += vals
    for i, b in enumerate(bottom):
        ax.text(i, b + 0.002, f"合わせて{b*100:g}%", ha="center", fontsize=9)
    ax.set_ylim(0, 0.16)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("1回目の訪問で届かなかった割合")
    ax.set_title("合わせた率が同じ月でも、中身は違う（作成者が置いた内訳）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right", ncol=3)
    save(fig, "a1451_mix.png", "出典：" + SRC)

    # 図2：次の手間（1万個あたり）
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 4.0))
    for ax, key, lab, col in zip(axs, ["revisits", "returns", "rechecks"], ["再配達の訪問", "送り主に戻る荷物", "宛先の調べ直し"],
                                 [BLUE, ORANGE, GREEN]):
        vals = mt[key].values
        ax.bar(range(4), vals, 0.6, color=col)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.01 + 0.5, f"{v:g}", ha="center", fontsize=8.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([n.replace("か月目", "") for n in names])
        ax.set_xlabel("か月目")
        ax.set_title(lab + "（件）", fontsize=11)
        ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("合わせた率が同じ・低い月でも、次の手間の数は入れかわった（1万個あたり、式どおり）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1451_next_steps.png", "出典：" + SRC + "。v＝0.3、f＝0.6")

    # 図3：1か月目と4か月目の差（乱数1,000回）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.scatter((c4 - c1) * 100, r4 - r1, s=7, color=BLUE, alpha=0.45)
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlabel("「届かなかった率」の差：4か月目−1か月目（ポイント）")
    ax.set_ylabel("送り主に戻る荷物の差：4か月目−1か月目（件）")
    ax.set_title("合わせた率が下がっても、戻る荷物は1,000回すべてで増えた")
    save(fig, "a1451_m4_vs_m1.png", "出典：" + SRC + "。1か月1万個")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1451_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
