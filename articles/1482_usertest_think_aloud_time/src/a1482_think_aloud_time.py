"""1482 声に出して考えながら使ってもらった作業の時間から、ふだんの作業の時間を見込むと、どれだけ長く見込み、2つの案の時間の差はどれだけ動くのか？（架空のデータ）

作成者が置いた架空の予約のアプリで、課題「来週の予約を1件入れる」を2つの画面の案で行う。
・案A：画面4枚。ふだんの作業の時間の平均60秒
・案B：画面7枚（1枚ずつは単純）。ふだんの作業の時間の平均52秒（本当は案Bが8秒速い）
・人ごとの速さの揺れ s（平均1、対数の散らばり0.25）、1回ごとの揺れ e（平均1、対数の散らばり0.15）
  ふだんの時間＝案の平均×s×e
・声に出して考えながら使うと、2つの分が足される
  ①操作そのものが遅くなる分：ふだんの時間×g×t（g＝0.2：2割遅くなる）
  ②画面ごとに話す分：画面の枚数×c×t×e2（c＝6秒：1枚あたり6秒話す。e2 は平均1、対数の散らばり0.2）
  t は人ごとの話しやすさの揺れ（平均1、対数の散らばり0.4）。人の違いは、この揺れとして乱数に入れるだけ
・式の見込み：声に出したときの平均＝案の平均×(1＋g)＋画面の枚数×c（揺れの平均がどれも1なので、式どおり）
  差（B−A）が逆向きになるのは、(画面の枚数B−画面の枚数A)×c ＞ (60−52)×(1＋g) のとき（式どおり）
・5人のテスト：同じ5人が両方の案を使う（順番の影響はないと置く）。4,000回
・確かめ：c（0・3・6・9秒）× g（0・0.1・0.2・0.3）× 案Bの画面の枚数（4・5・7・9枚）の64通り（式の値。各2万人の乱数でも照らす）
  話しやすさの揺れ（0・0.4・0.8）で、5人のテストの結果がどう動くか（各4,000回）
seed 1482
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1482
SRC = "架空の予約のアプリの作業の時間（作成者が置いた時間・話す分・揺れからの乱数、seed 1482）"
MEAN = {"A": 60.0, "B": 52.0}
SCR = {"A": 4, "B": 7}
G, C = 0.2, 6.0
SD_S, SD_E, SD_T, SD_E2 = 0.25, 0.15, 0.4, 0.2
BIG = 200_000
REPS = 4000
NP = 5


def r(x, d=3):
    return round(float(x), d) + 0.0


def ln1(rng, sd, size):
    """平均1の対数正規の揺れ（sd＝0なら1）"""
    if sd == 0:
        return np.ones(size)
    return np.exp(rng.normal(-sd * sd / 2, sd, size))


def people(rng, size, g=G, c=C, nB=SCR["B"], sd_t=SD_T):
    """size 人分の、案A・案Bのふだんの時間と声に出したときの時間"""
    s = ln1(rng, SD_S, size)
    t = ln1(rng, sd_t, size)
    out = {}
    for k in ("A", "B"):
        n = SCR["A"] if k == "A" else nB
        base = MEAN[k] * s * ln1(rng, SD_E, size)
        slow = base * g * t
        talk = n * c * t * ln1(rng, SD_E2, size)
        out[k] = {"normal": base, "slow": slow, "talk": talk, "ta": base + slow + talk}
    return out


def formula(g, c, nB):
    a = MEAN["A"] * (1 + g) + SCR["A"] * c
    b = MEAN["B"] * (1 + g) + nB * c
    return a, b


def test5(rng, reps=REPS, sd_t=SD_T):
    """同じ5人が両方を使う5人のテストを reps 回"""
    p = people(rng, reps * NP, sd_t=sd_t)
    res = {}
    for m in ("normal", "ta"):
        a = p["A"][m].reshape(reps, NP); b = p["B"][m].reshape(reps, NP)
        d_mean = b.mean(1) - a.mean(1)
        d_med = np.median(b, 1) - np.median(a, 1)
        res[m] = {"diff_mean": d_mean, "diff_median": d_med,
                  "A_mean": a.mean(1), "B_mean": b.mean(1)}
    return res


def main():
    rng = np.random.default_rng(SEED)

    # 1) 大勢（20万人）での平均
    p = people(rng, BIG)
    rows = []
    for k in ("A", "B"):
        q = p[k]
        fa, fb = formula(G, C, SCR["B"])
        rows.append({"design": k, "screens": SCR["A"] if k == "A" else SCR["B"],
                     "normal_mean_sec": r(q["normal"].mean(), 2),
                     "slow_add_mean_sec": r(q["slow"].mean(), 2),
                     "talk_add_mean_sec": r(q["talk"].mean(), 2),
                     "think_aloud_mean_sec": r(q["ta"].mean(), 2),
                     "formula_think_aloud_sec": r(fa if k == "A" else fb, 2),
                     "ratio_think_aloud_to_normal": r(q["ta"].mean() / q["normal"].mean(), 4),
                     "normal_median_sec": r(np.median(q["normal"]), 2),
                     "think_aloud_median_sec": r(np.median(q["ta"]), 2),
                     "ratio_median": r(np.median(q["ta"]) / np.median(q["normal"]), 4)})
    by = pd.DataFrame(rows)
    by.to_csv(RES / "by_design.csv", index=False)
    diff_normal = p["B"]["normal"].mean() - p["A"]["normal"].mean()
    diff_ta = p["B"]["ta"].mean() - p["A"]["ta"].mean()
    # 1つの倍率（案Aで出した倍率）で割って直すと
    ratioA = p["A"]["ta"].mean() / p["A"]["normal"].mean()
    B_corr = p["B"]["ta"].mean() / ratioA
    # 人ごとの差（B−A）の向き
    d_ind_n = p["B"]["normal"] - p["A"]["normal"]
    d_ind_t = p["B"]["ta"] - p["A"]["ta"]

    # 2) 5人のテスト
    t5 = test5(rng)
    t5rows = []
    for m in ("normal", "ta"):
        d = t5[m]
        t5rows.append({"measure": m,
                       "diff_mean_mean_sec": r(d["diff_mean"].mean(), 2),
                       "diff_mean_p10_sec": r(np.percentile(d["diff_mean"], 10), 2),
                       "diff_mean_p90_sec": r(np.percentile(d["diff_mean"], 90), 2),
                       "B_faster_by_mean_pct": r((d["diff_mean"] < 0).mean() * 100, 2),
                       "B_faster_by_median_pct": r((d["diff_median"] < 0).mean() * 100, 2),
                       "A_mean_mean_sec": r(d["A_mean"].mean(), 2),
                       "B_mean_mean_sec": r(d["B_mean"].mean(), 2)})
    pd.DataFrame(t5rows).to_csv(RES / "test5.csv", index=False)
    pd.DataFrame({"rep": np.arange(1000),
                  "normal_A_mean": np.round(t5["normal"]["A_mean"][:1000], 3),
                  "normal_B_mean": np.round(t5["normal"]["B_mean"][:1000], 3),
                  "think_aloud_A_mean": np.round(t5["ta"]["A_mean"][:1000], 3),
                  "think_aloud_B_mean": np.round(t5["ta"]["B_mean"][:1000], 3)}).to_csv(
        DATA / "tests5_first1000.csv", index=False)

    # 話しやすさの揺れを変えた5人のテスト
    sdrows = []
    for sd_t in (0.0, 0.4, 0.8):
        tt = test5(rng, sd_t=sd_t)
        sdrows.append({"talk_sd": sd_t,
                       "B_faster_normal_pct": r((tt["normal"]["diff_mean"] < 0).mean() * 100, 2),
                       "B_faster_think_aloud_pct": r((tt["ta"]["diff_mean"] < 0).mean() * 100, 2),
                       "diff_ta_p10_sec": r(np.percentile(tt["ta"]["diff_mean"], 10), 2),
                       "diff_ta_p90_sec": r(np.percentile(tt["ta"]["diff_mean"], 90), 2)})
    sdf = pd.DataFrame(sdrows)
    sdf.to_csv(RES / "talk_sd.csv", index=False)

    # 3) 64通り（式の値と2万人の乱数）
    grid = []
    for c in (0.0, 3.0, 6.0, 9.0):
        for g in (0.0, 0.1, 0.2, 0.3):
            for nB in (4, 5, 7, 9):
                fa, fb = formula(g, c, nB)
                q = people(rng, 20_000, g=g, c=c, nB=nB)
                grid.append({"talk_sec_per_screen": c, "slowdown": g, "screens_B": nB,
                             "formula_A_sec": r(fa, 2), "formula_B_sec": r(fb, 2),
                             "ratio_A": r(fa / MEAN["A"], 4), "ratio_B": r(fb / MEAN["B"], 4),
                             "formula_diff_B_minus_A_sec": r(fb - fa, 2),
                             "sim_diff_B_minus_A_sec": r(q["B"]["ta"].mean() - q["A"]["ta"].mean(), 2),
                             "reversed": bool(fb - fa > 0)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid.csv", index=False)
    gd_nontriv = gd[gd["talk_sec_per_screen"] > 0]

    main_json = {
        "setting": {"mean_sec": MEAN, "screens": SCR, "slowdown": G, "talk_sec_per_screen": C,
                    "sd_person_speed": SD_S, "sd_trial": SD_E, "sd_talk": SD_T, "sd_talk_trial": SD_E2,
                    "people_big": BIG, "reps_test5": REPS, "people_per_test": NP},
        "diff_normal_B_minus_A_sec": r(diff_normal, 2),
        "diff_think_aloud_B_minus_A_sec": r(diff_ta, 2),
        "formula_diff_think_aloud_sec": r(formula(G, C, SCR["B"])[1] - formula(G, C, SCR["B"])[0], 2),
        "share_people_B_faster_normal_pct": r((d_ind_n < 0).mean() * 100, 2),
        "share_people_B_faster_think_aloud_pct": r((d_ind_t < 0).mean() * 100, 2),
        "ratio_A_used_for_correction": r(ratioA, 4),
        "B_corrected_by_ratio_A_sec": r(B_corr, 2),
        "B_true_normal_mean_sec": r(p["B"]["normal"].mean(), 2),
        "grid": {"n": int(len(gd)),
                 "ratio_A_range": [r(gd["ratio_A"].min(), 4), r(gd["ratio_A"].max(), 4)],
                 "ratio_B_range": [r(gd["ratio_B"].min(), 4), r(gd["ratio_B"].max(), 4)],
                 "diff_range_sec": [r(gd["formula_diff_B_minus_A_sec"].min(), 2),
                                    r(gd["formula_diff_B_minus_A_sec"].max(), 2)],
                 "n_reversed": int(gd["reversed"].sum()),
                 "n_reversed_talk_positive": int(gd_nontriv["reversed"].sum()),
                 "n_talk_positive": int(len(gd_nontriv)),
                 "ratio_A_range_talk_positive": [r(gd_nontriv["ratio_A"].min(), 4), r(gd_nontriv["ratio_A"].max(), 4)],
                 "ratio_B_range_talk_positive": [r(gd_nontriv["ratio_B"].min(), 4), r(gd_nontriv["ratio_B"].max(), 4)],
                 "max_abs_sim_minus_formula_sec": r((gd["sim_diff_B_minus_A_sec"] - gd["formula_diff_B_minus_A_sec"]).abs().max(), 2)},
    }
    (RES / "a1482_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：平均の時間の内訳
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = ["案A ふだん", "案A 声に出して", "案B ふだん", "案B 声に出して"]
    x = np.arange(4)
    nrm = [by.loc[0, "normal_mean_sec"], by.loc[0, "normal_mean_sec"], by.loc[1, "normal_mean_sec"], by.loc[1, "normal_mean_sec"]]
    slow = [0, by.loc[0, "slow_add_mean_sec"], 0, by.loc[1, "slow_add_mean_sec"]]
    talk = [0, by.loc[0, "talk_add_mean_sec"], 0, by.loc[1, "talk_add_mean_sec"]]
    ax.bar(x, nrm, color=BLUE, label="ふだんの時間")
    ax.bar(x, slow, bottom=nrm, color=LIGHT, label="操作が遅くなった分")
    ax.bar(x, talk, bottom=np.add(nrm, slow), color=ORANGE, label="画面ごとに話した分")
    tot = np.add(np.add(nrm, slow), talk)
    for i, v in enumerate(tot):
        ax.text(i, v + 1.5, f"{v:.2f}秒", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(tot) * 1.15); ax.set_ylabel("作業の時間の平均（秒）")
    ax.set_title("声に出すと案Bのほうが長くなり、速い案が入れかわった")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1482_breakdown.png", "出典：" + SRC + "。20万人の平均")

    # 図2：話す秒数と差（g＝0.2）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    cols = {4: GRAY, 5: GREEN, 7: ORANGE, 9: BLUE}
    sub = gd[gd["slowdown"] == 0.2]
    for nB, col in cols.items():
        s2 = sub[sub["screens_B"] == nB]
        ax.plot(s2["talk_sec_per_screen"], s2["formula_diff_B_minus_A_sec"], marker="o", color=col,
                label=f"案Bの画面{nB}枚")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(diff_normal, color=GRAY, lw=0.8, ls="--")
    ax.text(9.3, diff_normal + 0.6, f"ふだんの差 {diff_normal:.2f}秒", va="bottom", fontsize=8.5, color=GRAY)
    ax.set_xlabel("画面1枚あたりに話す秒数"); ax.set_ylabel("声に出したときの差 B−A（秒）")
    ax.set_title("0より上なら、声に出した時間では案Aが速く見える")
    ax.set_xticks([0, 3, 6, 9]); ax.set_xlim(-0.3, 11.5)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1482_grid.png", "出典：" + SRC + "。操作が2割遅くなると置いたときの式の値（案Aは画面4枚）")

    # 図3：5人のテストの差
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bins = np.arange(-40, 41, 2)
    ax.hist(t5["normal"]["diff_mean"], bins=bins, color=BLUE, alpha=0.75, label="ふだんの時間で測った5人")
    ax.hist(t5["ta"]["diff_mean"], bins=bins, color=ORANGE, alpha=0.6, label="声に出して測った5人")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("5人の平均の差 B−A（秒）。0より左なら案Bが速く見える"); ax.set_ylabel("テストの回数（4,000回のうち）")
    ax.set_title("5人のテストの差の散らばり")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1482_test5.png", "出典：" + SRC + "。同じ5人が両方の案を使う（順番の影響はないと置く）")


if __name__ == "__main__":
    main()
