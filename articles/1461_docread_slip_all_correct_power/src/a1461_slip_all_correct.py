"""1461 1文字を99%正しく読む仕組みで、20欄・120文字の伝票が1枚まるごと正しい割合は、0.99の120乗で見込めるのか？（架空のデータ）

作成者が置いた架空の紙の伝票。1枚は20欄・120文字（日付8文字、品番8・数量3・単価6・金額7の4欄×4行、小計7・合計7・枚数2）。
欄の値はすべて架空の品番と数字で、個人の情報の欄はない。
紙ごとの読みにくさ：紙 s の「1文字を読み違える確率」p_s を、平均 m（基本0.01）・そろい方 kappa（基本20。
小さいほど紙どうしの差が大きく、誤りが読みにくい紙にかたまる）の 0〜1 の山の形の分布から引く（a＝m×kappa、b＝(1−m)×kappa）。
同じ紙の中では、どの文字も p_s で、互いに関係なく読み違えると置く。
見込み：1文字の正しさ（1−m）の120乗。1枚まるごと正しい割合の式：B(a, b＋120)÷B(a, b)（B は2つの山の形の分布の正規化の値）。
基本は1万枚×20回。試しの束：200枚を2,000回引き直し、測った1文字の正しさと1枚まるごと正しい割合の散らばり。
確かめ：m（0.5%・1%・2%）×kappa（5・20・100・1000・差なし）の15通り（式と、1万枚×5回の乱数）。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1461
SRC = "架空の紙の伝票の読み取り（作成者が置いた紙ごとの読み違えの確率からの乱数、seed 1461）"
FIELDS = [("日付", 8)]
for i in range(1, 5):
    FIELDS += [(f"品番{i}", 8), (f"数量{i}", 3), (f"単価{i}", 6), (f"金額{i}", 7)]
FIELDS += [("小計", 7), ("合計", 7), ("枚数", 2)]
LENS = np.array([L for _, L in FIELDS])
NCH = int(LENS.sum())
NF = len(FIELDS)
N, REPS = 10000, 20
M_BASE, K_BASE = 0.01, 20.0
MS = [0.005, 0.01, 0.02]
KS = [5.0, 20.0, 100.0, 1000.0, None]
TEST_N, TEST_DRAWS = 200, 2000


def r(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), d) + 0.0


def draw_p(rng, n, m, kappa):
    if kappa is None:
        return np.full(n, m)
    return rng.beta(m * kappa, (1 - m) * kappa, n)


def formula_all_correct(m, kappa, n=NCH):
    if kappa is None:
        return (1 - m) ** n
    a, b = m * kappa, (1 - m) * kappa
    return math.exp(math.lgamma(b + n) + math.lgamma(a + b) - math.lgamma(b) - math.lgamma(a + b + n))


def read_slips(rng, n, m, kappa):
    p = draw_p(rng, n, m, kappa)
    err = rng.binomial(LENS[None, :], p[:, None])  # 紙×欄の読み違えた文字の数
    return p, err


def stats(p, err):
    n_err = err.sum(1)
    char_acc = 1 - n_err.sum() / (len(p) * NCH)
    all_ok = (n_err == 0).mean()
    field_acc = (err == 0).mean()
    if p.std() > 0:  # 読みにくさの上位1割の紙に入った誤りの割合（差なしのときは数えない）
        top = p >= np.quantile(p, 0.9)
        worst10 = n_err[top].sum() / max(n_err.sum(), 1)
    else:
        worst10 = float("nan")
    with_err = n_err[n_err > 0]
    return {
        "char_acc": char_acc, "all_correct": all_ok, "field_acc": field_acc,
        "power_est": char_acc ** NCH, "field_power_est": field_acc ** NF,
        "worst10_share_of_errors": worst10,
        "mean_errors_on_slips_with_error": with_err.mean() if len(with_err) else 0.0,
        "share_slips_3plus_errors": (n_err >= 3).mean(),
        "implied_char_acc_from_all_correct": all_ok ** (1 / NCH),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_slips": N, "reps": REPS, "fields": NF, "chars_per_slip": NCH,
           "field_lengths": {k: int(v) for k, v in FIELDS}, "m_base": M_BASE, "kappa_base": K_BASE}
    res["power_099_120"] = r((1 - M_BASE) ** NCH)
    res["formula_base"] = r(formula_all_correct(M_BASE, K_BASE))

    # 基本と「紙どうしの差なし」の対照（1万枚×20回）
    base = {}
    hist = {}
    one = None
    for lab, kap in [("base", K_BASE), ("no_diff", None)]:
        rows = []
        for rep in range(REPS):
            p, err = read_slips(rng, N, M_BASE, kap)
            rows.append(stats(p, err))
            if rep == 0:
                ne = err.sum(1)
                hist[lab] = np.bincount(np.minimum(ne, 10), minlength=11) / N
                if lab == "base":
                    one = (p, err)
        df = pd.DataFrame(rows)
        d = {k: r(df[k].mean()) for k in df.columns}
        d["all_correct_min"] = r(df.all_correct.min())
        d["all_correct_max"] = r(df.all_correct.max())
        base[lab] = d
    res["base"] = base
    res["errors_per_slip_hist"] = {lab: [r(x) for x in h] for lab, h in hist.items()}

    # 試しの束：200枚を2,000回
    test = {}
    for lab, kap in [("base", K_BASE), ("no_diff", None)]:
        ca, ac, pe = [], [], []
        for _ in range(TEST_DRAWS):
            p, err = read_slips(rng, TEST_N, M_BASE, kap)
            s = stats(p, err)
            ca.append(s["char_acc"]); ac.append(s["all_correct"]); pe.append(s["power_est"])
        ca, ac, pe = map(np.array, (ca, ac, pe))
        test[lab] = {
            "char_acc_p10": r(np.quantile(ca, 0.1), 6), "char_acc_p90": r(np.quantile(ca, 0.9), 6),
            "char_acc_sd": r(ca.std(), 6),
            "all_correct_p10": r(np.quantile(ac, 0.1)), "all_correct_p90": r(np.quantile(ac, 0.9)),
            "power_est_p10": r(np.quantile(pe, 0.1)), "power_est_p90": r(np.quantile(pe, 0.9)),
            "share_char_acc_below_0985": r((ca < 0.985).mean()),
        }
    res["test_200"] = test
    res["test_sd_ratio_base_vs_no_diff"] = r(test["base"]["char_acc_sd"] / test["no_diff"]["char_acc_sd"], 3)

    # 確かめ：15通り
    grid = []
    for m in MS:
        for kap in KS:
            rows = [stats(*read_slips(rng, N, m, kap)) for _ in range(5)]
            df = pd.DataFrame(rows)
            f = formula_all_correct(m, kap)
            pw = (1 - m) ** NCH
            grid.append({
                "char_error_mean": m, "kappa": "差なし" if kap is None else kap,
                "power_est": r(pw), "formula_all_correct": r(f), "sim_all_correct": r(df.all_correct.mean()),
                "formula_minus_power_pt": r((f - pw) * 100, 2), "ratio_formula_to_power": r(f / pw, 3),
                "sim_worst10_share_of_errors": r(df.worst10_share_of_errors.mean()),
                "implied_char_acc_from_all_correct": r(f ** (1 / NCH), 5),
            })
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid15.csv", index=False)
    res["grid_summary"] = {
        "max_abs_sim_minus_formula_pt": r((g.sim_all_correct - g.formula_all_correct).abs().max() * 100, 2),
        "gap_pt_min_with_diff": r(g[g.kappa != "差なし"].formula_minus_power_pt.min(), 2),
        "gap_pt_max_with_diff": r(g[g.kappa != "差なし"].formula_minus_power_pt.max(), 2),
        "ratio_min_with_diff": r(g[g.kappa != "差なし"].ratio_formula_to_power.min(), 3),
        "ratio_max_with_diff": r(g[g.kappa != "差なし"].ratio_formula_to_power.max(), 3),
    }

    # data：基本の1回目の1万枚
    p, err = one
    out = pd.DataFrame({"slip_id": np.arange(1, N + 1), "char_error_prob": np.round(p, 6),
                        "n_error_chars": err.sum(1), "n_error_fields": (err > 0).sum(1),
                        "all_correct": (err.sum(1) == 0).astype(int)})
    out.to_csv(DATA / "slips_one_run.csv", index=False)
    pd.DataFrame([{"setting": k, **v} for k, v in base.items()]).to_csv(RES / "base_vs_no_diff.csv", index=False)

    # 図1：見込みと実際
    b = base["base"]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["0.99の120乗\n（見込み）", "紙どうしの差なし\n（乱数）", "読みにくい紙に誤りが\nかたまる（式）", "読みにくい紙に誤りが\nかたまる（乱数）"]
    vals = [res["power_099_120"], base["no_diff"]["all_correct"], res["formula_base"], b["all_correct"]]
    cols = [GRAY, LIGHT, BLUE, BLUE]
    ax.bar(range(4), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v*100:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 0.8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("1枚まるごと正しい伝票の割合")
    ax.set_title("1文字の正しさが同じ99%でも、1枚まるごと正しい割合は違った")
    save(fig, "a1461_all_correct.png", "出典：" + SRC + "。1万枚×20回の平均。1文字の正しさはどれも99.0%前後")

    # 図2：1枚あたりの誤りの数
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    xs = np.arange(11)
    w = 0.38
    ax.bar(xs - w / 2, hist["no_diff"], w, color=LIGHT, label="紙どうしの差なし")
    ax.bar(xs + w / 2, hist["base"], w, color=BLUE, label="読みにくい紙に誤りがかたまる（基本）")
    ax.set_xticks(xs); ax.set_xticklabels([str(i) for i in range(10)] + ["10以上"])
    ax.set_ylim(0, 0.75)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_xlabel("1枚の中で読み違えた文字の数")
    ax.set_ylabel("伝票の割合")
    ax.set_title("誤りがかたまると、誤りのない紙と誤りの多い紙に分かれた")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1461_errors_per_slip.png", "出典：" + SRC + "。1万枚の1回分。1文字の誤りの平均はどちらも1%")

    # 図3：15通り
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    klabs = ["5", "20\n（基本）", "100", "1000", "差なし"]
    w = 0.26
    for i, m in enumerate(MS):
        sub = g[g.char_error_mean == m]
        xs = np.arange(5) + (i - 1) * w
        ax.bar(xs, sub.formula_all_correct, w, color=[LIGHT, BLUE, INK][i], label=f"1文字の誤り {m*100:g}%")
        ax.hlines((1 - m) ** NCH, -0.45, 4.45, colors=[LIGHT, BLUE, INK][i], linestyles="--", lw=1)
        for xx, v in zip(xs, sub.formula_all_correct):
            ax.text(xx, v + 0.012, f"{v*100:.2f}", ha="center", fontsize=6.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(klabs)
    ax.set_xlabel("紙どうしのそろい方（小さいほど誤りが読みにくい紙にかたまる）")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("1枚まるごと正しい割合（式）")
    ax.set_title("かたまり方が強いほど、掛け算の見込み（破線）より高く出た")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1461_grid.png", "出典：" + SRC + "。破線は1文字の正しさの120乗。数字は%", y=-0.07)

    with open(RES / "a1461_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: res[k] for k in ["power_099_120", "formula_base", "base", "test_200", "test_sd_ratio_base_vs_no_diff", "grid_summary"]}, ensure_ascii=False, indent=1))
    print(g.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
