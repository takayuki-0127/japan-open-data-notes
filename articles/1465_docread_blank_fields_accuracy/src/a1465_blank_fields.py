"""1465 空欄の多い書類で、空欄を空欄と読んだ欄も正しさに入れると、書いてある欄の読み取りの正しさはどれだけ高く見えるのか？（架空のデータ）

作成者が置いた架空の2種類の紙の書類（どちらも20欄。欄の値はすべて架空の品番と数字）。
  書類A：任意の欄の多い申込書。1枚ごとの空欄の割合は平均70%（ベータ分布、集中度10）。手書きが多く、書いてある欄の文字の読み違えは1文字1.7%。
  書類B：伝票。空欄の割合は平均20%。印字が多く、文字の読み違えは1文字1%。
書いてある欄は1欄6文字。欄の字がすべて正しく、空欄と読まれなかったときに「正しい」。書いてある欄を空欄と読む見落としは1%。
空欄の欄は、汚れや罫線を字と読む確率0.4%で誤り、それ以外は「空欄」と正しく読む。
紙ごとの読みにくさ：文字の読み違えの確率に、平均1の対数正規の倍率（対数の標準偏差0.3）を掛ける。
正しさ：(a) 空欄も入れた全部の欄の正しさ、(b) 書いてある欄だけの正しさ、(c) 空欄だけの正しさ、(d) 100枚あたりの誤った欄の数。
式：(a) ＝ 空欄の割合×(c) ＋（1−空欄の割合）×(b)。
乱数：1か月に各2,000枚を1,000回。
確かめ1：同じ書類で、様式を改めて任意の欄が増え、空欄の割合が30%から60%に増え、書いてある欄の文字の読み違えが1.2%から1.4%に増えた月。
確かめ2：書類Aの空欄の割合（50・70・90%）×書類Aの文字の読み違え（1.2・1.7・2.2%）×空欄の誤り（0.2・0.4・2%）の27通り（式）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1465
SRC = "架空の書類の読み取り（作成者が置いた空欄の割合と読み違えの確率からの乱数、seed 1465）"
N_FIELDS, FIELD_LEN = 20, 6
MISS = 0.01          # 書いてある欄を空欄と読む
BLANK_ERR = 0.004    # 空欄を字と読む
CONC = 10.0
LEGIBLE_SD = 0.3
N_SHEETS, SIMS = 2000, 1000
FORMS = {"書類A（申込書）": {"blank": 0.70, "p": 0.017}, "書類B（伝票）": {"blank": 0.20, "p": 0.010}}


def r(x, d=4):
    return round(float(x), d) + 0.0


def written_acc_formula(p, miss=MISS):
    return (1 - miss) * (1 - p) ** FIELD_LEN


def overall_formula(blank, p, blank_err=BLANK_ERR, miss=MISS):
    return blank * (1 - blank_err) + (1 - blank) * written_acc_formula(p, miss)


def simulate(rng, n, blank, p, blank_err=BLANK_ERR):
    a = blank * CONC
    sh = rng.beta(a, CONC - a, n)
    is_blank = rng.random((n, N_FIELDS)) < sh[:, None]
    leg = np.exp(rng.normal(-LEGIBLE_SD ** 2 / 2, LEGIBLE_SD, n))
    pc = np.minimum(p * leg, 0.5)
    char_wrong = rng.binomial(FIELD_LEN, np.broadcast_to(pc[:, None], (n, N_FIELDS))) > 0
    missed = rng.random((n, N_FIELDS)) < MISS
    w_wrong = (char_wrong | missed) & ~is_blank
    b_wrong = (rng.random((n, N_FIELDS)) < blank_err) & is_blank
    wrong = w_wrong | b_wrong
    nb, nw = is_blank.sum(), (~is_blank).sum()
    return {"blank_share": nb / is_blank.size, "acc_all": 1 - wrong.mean(), "acc_written": 1 - w_wrong.sum() / nw,
            "acc_blank": 1 - b_wrong.sum() / nb, "wrong_per100": wrong.sum() / n * 100,
            "wrong_written_per100": w_wrong.sum() / n * 100}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "fields": N_FIELDS, "field_len": FIELD_LEN, "miss_written_as_blank": MISS,
           "blank_read_as_text": BLANK_ERR, "beta_concentration": CONC, "legibility_log_sd": LEGIBLE_SD,
           "sheets_per_month": N_SHEETS, "sims": SIMS, "forms": FORMS}

    # 式の値
    frows = []
    for name, v in FORMS.items():
        wa = written_acc_formula(v["p"])
        oa = overall_formula(v["blank"], v["p"])
        frows.append({"form": name, "blank_share": v["blank"], "char_err": v["p"], "acc_written": r(wa, 5),
                      "acc_blank": r(1 - BLANK_ERR, 5), "acc_all": r(oa, 5), "err_written": r(1 - wa, 5), "err_all": r(1 - oa, 5),
                      "gap_points": r((oa - wa) * 100, 3),
                      "wrong_per100": r(N_FIELDS * 100 * (1 - oa), 2),
                      "err_ratio_written_vs_all": r((1 - wa) / (1 - oa), 3)})
    fd = pd.DataFrame(frows)
    fd.to_csv(RES / "forms_formula.csv", index=False)
    res["forms_formula"] = frows
    res["compare_formula"] = {"written_b_minus_a_points": r((frows[1]["acc_written"] - frows[0]["acc_written"]) * 100, 3),
                              "all_a_minus_b_points": r((frows[0]["acc_all"] - frows[1]["acc_all"]) * 100, 3)}

    # 乱数：1,000回の月
    sims = []
    for s in range(SIMS):
        for name, v in FORMS.items():
            sims.append({"sim": s, "form": name, **simulate(rng, N_SHEETS, v["blank"], v["p"])})
    sd = pd.DataFrame(sims)
    agg = sd.groupby("form").agg(**{f"{k}_{st}": (k, f) for k in ["acc_all", "acc_written", "acc_blank", "wrong_per100"]
                                    for st, f in [("mean", "mean"), ("p10", lambda x: x.quantile(0.1)),
                                                  ("p90", lambda x: x.quantile(0.9))]}).reset_index().round(5)
    agg.to_csv(RES / "forms_sim.csv", index=False)
    res["forms_sim"] = agg.to_dict(orient="records")
    pa = sd.pivot(index="sim", columns="form")
    A, B = list(FORMS)
    a_all_higher = pa["acc_all"][A] > pa["acc_all"][B]
    a_written_lower = pa["acc_written"][A] < pa["acc_written"][B]
    res["compare_sim"] = {"a_all_higher_share": r(a_all_higher.mean()), "a_written_lower_share": r(a_written_lower.mean()),
                          "both_share": r((a_all_higher & a_written_lower).mean()),
                          "a_fewer_wrong_per100_share": r((pa["wrong_per100"][A] < pa["wrong_per100"][B]).mean())}
    sd[sd.sim < 50].round(5).to_csv(DATA / "months_sim_first50.csv", index=False)

    # 空欄の割合と (a) の曲線（式）
    curve = []
    for bl in np.round(np.arange(0, 0.951, 0.05), 2):
        for name, v in FORMS.items():
            curve.append({"form": name, "blank_share": float(bl), "acc_all": r(overall_formula(bl, v["p"]), 5),
                          "acc_written": r(written_acc_formula(v["p"]), 5)})
    cd = pd.DataFrame(curve)
    cd.to_csv(RES / "blank_share_curve.csv", index=False)

    # 確かめ1：同じ書類で空欄が増えた月
    m1 = {"blank": 0.30, "p": 0.012}
    m2 = {"blank": 0.60, "p": 0.014}
    mrows = []
    for name, v in [("1か月目（空欄30%）", m1), ("2か月目（任意の欄が増えて空欄60%）", m2)]:
        sm = [simulate(rng, N_SHEETS, v["blank"], v["p"]) for _ in range(300)]
        mrows.append({"month": name, "blank_share": v["blank"], "char_err": v["p"],
                      "acc_all_formula": r(overall_formula(v["blank"], v["p"]), 5),
                      "acc_written_formula": r(written_acc_formula(v["p"]), 5),
                      "acc_all_sim_mean": r(np.mean([x["acc_all"] for x in sm]), 5),
                      "acc_written_sim_mean": r(np.mean([x["acc_written"] for x in sm]), 5),
                      "wrong_written_per100_sim_mean": r(np.mean([x["wrong_written_per100"] for x in sm]), 2),
                      "_all": [x["acc_all"] for x in sm], "_wr": [x["acc_written"] for x in sm]})
    res["two_months"] = [{k: v for k, v in x.items() if not k.startswith("_")} for x in mrows]
    a1, a2 = np.array(mrows[0]["_all"]), np.array(mrows[1]["_all"])
    w1, w2 = np.array(mrows[0]["_wr"]), np.array(mrows[1]["_wr"])
    tm = res["two_months"]
    res["two_months_change_points"] = {"all": r((tm[1]["acc_all_formula"] - tm[0]["acc_all_formula"]) * 100, 3),
                                       "written": r((tm[1]["acc_written_formula"] - tm[0]["acc_written_formula"]) * 100, 3)}
    res["two_months_compare"] = {"all_up_share": r((a2 > a1).mean()), "written_down_share": r((w2 < w1).mean()),
                                 "both_share": r(((a2 > a1) & (w2 < w1)).mean())}
    pd.DataFrame(res["two_months"]).to_csv(RES / "two_months.csv", index=False)

    # 確かめ2：27通り（式）
    grid = []
    wb = written_acc_formula(FORMS[B]["p"])
    ob = overall_formula(FORMS[B]["blank"], FORMS[B]["p"])
    for bl in [0.5, 0.7, 0.9]:
        for p in [0.012, 0.017, 0.022]:
            for be in [0.002, 0.004, 0.02]:
                wa = written_acc_formula(p)
                oa = overall_formula(bl, p, be)
                ob2 = overall_formula(FORMS[B]["blank"], FORMS[B]["p"], be)
                grid.append({"a_blank": bl, "a_char_err": p, "blank_err": be, "a_acc_written": r(wa, 5), "a_acc_all": r(oa, 5),
                             "gap_points": r((oa - wa) * 100, 3), "b_acc_all": r(ob2, 5),
                             "a_looks_better": bool(oa > ob2), "a_really_worse": bool(wa < wb)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = {"gap_points_min": float(gd.gap_points.min()), "gap_points_max": float(gd.gap_points.max()),
                     "reversal_count": int((gd.a_looks_better & gd.a_really_worse).sum()),
                     "a_really_worse_count": int(gd.a_really_worse.sum())}

    # 図1：空欄の割合と見かけの正しさ（式）
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for (name, v), col in zip(FORMS.items(), [ORANGE, BLUE]):
        c = cd[cd.form == name]
        ax.plot(c.blank_share * 100, c.acc_all * 100, color=col, lw=2, label=f"{name}：空欄も入れた正しさ")
        ax.axhline(written_acc_formula(v["p"]) * 100, color=col, lw=1.2, ls="--", label=f"{name}：書いてある欄だけ")
        ax.scatter([v["blank"] * 100], [overall_formula(v["blank"], v["p"]) * 100], color=col, zorder=3, s=40)
        ax.text(v["blank"] * 100 + 1.5, overall_formula(v["blank"], v["p"]) * 100 - 0.55,
                f"{overall_formula(v['blank'], v['p'])*100:.3f}%", fontsize=9, color=col)
    ax.set_xlabel("空欄の割合（%）")
    ax.set_ylabel("正しさ（%）")
    ax.set_xlim(0, 95)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("空欄が多いほど、空欄も入れた正しさは高く見える（式どおり）")
    save(fig, "a1465_blank_curve.png", "出典：" + SRC + "。点は置いた空欄の割合")

    # 図2：2つの書類の (a)(b)
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(2)
    av = [agg.set_index("form").loc[n, "acc_all_mean"] * 100 for n in FORMS]
    wv = [agg.set_index("form").loc[n, "acc_written_mean"] * 100 for n in FORMS]
    ax.bar(x - 0.18, av, 0.34, color=LIGHT, label="空欄も入れた正しさ")
    ax.bar(x + 0.18, wv, 0.34, color=BLUE, label="書いてある欄だけの正しさ")
    for i in range(2):
        ax.text(i - 0.18, av[i] + 1, f"{av[i]:.3f}%", ha="center", fontsize=9)
        ax.text(i + 0.18, wv[i] + 1, f"{wv[i]:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(list(FORMS))
    ax.set_ylim(0, 118)
    ax.set_ylabel("正しさ（%）")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)
    ax.set_title("空欄も入れるとAが上、書いてある欄だけだとBが上（1,000回の平均）")
    save(fig, "a1465_two_forms.png", "出典：" + SRC + "。1か月に各2,000枚")

    # 図3：1,000回の月の散らばり
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    dA = (pa["acc_all"][A] - pa["acc_all"][B]) * 100
    dW = (pa["acc_written"][A] - pa["acc_written"][B]) * 100
    ax.scatter(dW, dA, s=7, color=BLUE, alpha=0.45)
    ax.axhline(0, color=GRAY, lw=1)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlabel("書いてある欄だけの正しさの差：A−B（ポイント）")
    ax.set_ylabel("空欄も入れた正しさの差：A−B（ポイント）")
    ax.set_xlim(min(dW.min() * 1.1, -0.5), 0.5)
    ax.set_title("1,000回の月のすべてで、2つの物差しの向きが逆になった")
    save(fig, "a1465_month_scatter.png", "出典：" + SRC + "。1か月に各2,000枚")

    res["run_sec"] = round(time.time() - t0, 1)
    (RES / "a1465_main.json").write_text(json.dumps({k: v for k, v in res.items() if k != "run_sec"},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
