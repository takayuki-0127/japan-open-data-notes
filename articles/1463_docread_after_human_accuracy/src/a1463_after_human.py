"""1463 人が直したあとの正しさを「読み取りの正しさ」と書くと、仕組みだけの正しさとどれだけ違い、人の手間をどれだけ隠すのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1461・1462 と同じ形：1枚20欄・120文字、欄の値はすべて架空の品番と数字）。
紙 s の1文字を読み違える確率 p_s は、平均 M・そろい方20の 0〜1 の山の形の分布から引く。欄の文字を1つでも読み違えたら「誤りの欄」。
自信の値は 1÷(1＋exp(−z))。z は、正しい欄：平均3.0−0.3×（紙の読みにくさの標準化した値）、
ふつうの誤りの欄：平均 3.0−SEP、自信のある誤りの欄（誤りの欄の20%）：平均3.0。散らばりはどれも1。
自信の値が線（基本0.9）より低い欄を人に回す。人は誤りの欄の97%を直し、正しい欄の0.2%を誤って書きかえる。
3つの「正しさ」を数える：
  仕組みだけの正しさ：人が手を入れる前に、正しく読めた欄の割合
  人が直したあとの正しさ：人が直したあとの、正しい欄の割合
  自動で通した欄の正しさ：人に回らなかった欄のうち、正しい欄の割合
人の手間：人に回した欄の割合（1万欄あたりの数）。
読み取りの仕組みの12通り：M（0.5・1・2・4%）×SEP（1.5・2.5・3.5）。線は0.9と0.95の2通り。各2,000枚（4万欄）×10回。
確かめ：人が誤りの欄を直す割合（90・97・99%）。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1463
SRC = "架空の紙の伝票の読み取り（作成者が置いた読み違えの確率と自信の値の分布からの乱数、seed 1463）"
FIELDS = [("日付", 8)]
for i in range(1, 5):
    FIELDS += [(f"品番{i}", 8), (f"数量{i}", 3), (f"単価{i}", 6), (f"金額{i}", 7)]
FIELDS += [("小計", 7), ("合計", 7), ("枚数", 2)]
LENS = np.array([L for _, L in FIELDS])
NF = len(FIELDS)
N_SLIPS, REPS = 2000, 10
KAPPA, MU_C, GAMMA, C = 20.0, 3.0, 0.3, 0.2
MS = [0.005, 0.01, 0.02, 0.04]
SEPS = [1.5, 2.5, 3.5]
LINES = [0.9, 0.95]
FIX_BASE, SPOIL = 0.97, 0.002
FIXES = [0.90, 0.97, 0.99]
BASE = (0.01, 2.5, 0.9)
PER = 10000


def r(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), d) + 0.0


def simulate(rng, m, sep):
    p = rng.beta(m * KAPPA, (1 - m) * KAPPA, N_SLIPS)
    lp = np.log(p)
    h = np.repeat((lp - lp.mean()) / lp.std(), NF)
    is_err = (rng.binomial(LENS[None, :], p[:, None]) > 0).ravel()
    confident = is_err & (rng.random(is_err.size) < C)
    mu = np.where(~is_err, MU_C - GAMMA * h, np.where(confident, MU_C, MU_C - sep))
    conf = 1 / (1 + np.exp(-rng.normal(mu, 1.0)))
    return {"is_err": is_err, "confident": confident, "conf": conf,
            "u_fix": rng.random(is_err.size), "u_spoil": rng.random(is_err.size)}


def measure(d, line, fix):
    e = d["is_err"]
    n = e.size
    routed = d["conf"] < line
    fixed = e & routed & (d["u_fix"] < fix)
    spoiled = ~e & routed & (d["u_spoil"] < SPOIL)
    after_err = (e & ~fixed) | spoiled
    auto = ~routed
    return {
        "system_only_acc": 1 - e.mean(),
        "after_human_acc": 1 - after_err.mean(),
        "auto_passed_acc": 1 - (e & auto).sum() / max(auto.sum(), 1),
        "routed_share": routed.mean(),
        "routed_per_10000": routed.mean() * PER,
        "changed_by_human_per_10000": (fixed.sum() + spoiled.sum()) / n * PER,
        "errors_before_per_10000": e.mean() * PER,
        "errors_after_per_10000": after_err.mean() * PER,
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_slips": N_SLIPS, "fields_per_slip": NF, "reps": REPS, "kappa": KAPPA, "mu_correct": MU_C,
           "gamma_hard_paper": GAMMA, "confident_error_share": C, "human_fix_base": FIX_BASE, "human_spoil": SPOIL,
           "base_system": {"char_error_mean": BASE[0], "sep": BASE[1], "line": BASE[2]}}

    rows = []
    fixrows = []
    for m in MS:
        for sep in SEPS:
            for rep in range(REPS):
                d = simulate(rng, m, sep)
                for line in LINES:
                    rows.append({"char_error_mean": m, "sep": sep, "line": line, "rep": rep, **measure(d, line, FIX_BASE)})
                if (m, sep) == BASE[:2]:
                    for fx in FIXES:
                        fixrows.append({"human_fix": fx, "rep": rep, **measure(d, BASE[2], fx)})
    df = pd.DataFrame(rows)
    g = df.groupby(["char_error_mean", "sep", "line"]).mean().drop(columns="rep").reset_index()
    g["gap_after_minus_system_pt"] = (g.after_human_acc - g.system_only_acc) * 100
    g = g.round(6)
    g.to_csv(RES / "systems12_x_lines.csv", index=False)
    fxd = pd.DataFrame(fixrows).groupby("human_fix").mean().drop(columns="rep").reset_index()
    fxd = fxd.round(6)
    fxd.to_csv(RES / "human_fix3.csv", index=False)

    b = g[(g.char_error_mean == BASE[0]) & (g.sep == BASE[1]) & (g.line == BASE[2])].iloc[0]
    bb = df[(df.char_error_mean == BASE[0]) & (df.sep == BASE[1]) & (df.line == BASE[2])]
    res["base"] = {k: r(b[k], 6) for k in g.columns if k not in ("char_error_mean", "sep", "line")}
    res["base_range_10reps"] = {"after_human_acc_min": r(bb.after_human_acc.min(), 6), "after_human_acc_max": r(bb.after_human_acc.max(), 6),
                                "routed_share_min": r(bb.routed_share.min()), "routed_share_max": r(bb.routed_share.max())}
    summ = {}
    for line in LINES:
        s = g[g.line == line]
        summ[f"line_{line}"] = {
            "system_only_acc_min": r(s.system_only_acc.min(), 6), "system_only_acc_max": r(s.system_only_acc.max(), 6),
            "after_human_acc_min": r(s.after_human_acc.min(), 6), "after_human_acc_max": r(s.after_human_acc.max(), 6),
            "auto_passed_acc_min": r(s.auto_passed_acc.min(), 6), "auto_passed_acc_max": r(s.auto_passed_acc.max(), 6),
            "routed_share_min": r(s.routed_share.min()), "routed_share_max": r(s.routed_share.max()),
            "routed_max_over_min": r(s.routed_per_10000.max() / s.routed_per_10000.min(), 3),
            "system_spread_pt": r((s.system_only_acc.max() - s.system_only_acc.min()) * 100, 2),
            "after_spread_pt": r((s.after_human_acc.max() - s.after_human_acc.min()) * 100, 2),
        }
    res["summary_by_line"] = summ
    s9 = g[g.line == 0.9]
    # 同じ仕組みで線だけを0.9→0.95に上げたとき（12通り）
    w9 = g[g.line == 0.9].set_index(["char_error_mean", "sep"])
    w95 = g[g.line == 0.95].set_index(["char_error_mean", "sep"])
    gain = (w95.after_human_acc - w9.after_human_acc) * 100
    rr = w95.routed_per_10000 / w9.routed_per_10000
    res["line_up_same_system"] = {
        "base_after_09": r(w9.loc[BASE[:2]].after_human_acc, 6), "base_after_095": r(w95.loc[BASE[:2]].after_human_acc, 6),
        "base_routed_share_09": r(w9.loc[BASE[:2]].routed_share), "base_routed_share_095": r(w95.loc[BASE[:2]].routed_share),
        "base_routed_ratio": r(rr.loc[BASE[:2]], 3),
        "gain_pt_min": r(gain.min(), 2), "gain_pt_max": r(gain.max(), 2),
        "routed_ratio_min": r(rr.min(), 3), "routed_ratio_max": r(rr.max(), 3),
    }
    # 線0.9の12通りで、人が直した欄の数の幅
    res["changed_by_human_line09"] = {"min": r(s9.changed_by_human_per_10000.min(), 1), "max": r(s9.changed_by_human_per_10000.max(), 1),
                                      "max_over_min": r(s9.changed_by_human_per_10000.max() / s9.changed_by_human_per_10000.min(), 3)}
    # 24の組（仕組み12通り×線2通り）で、人が直したあとの正しさが0.2ポイント以内の2つの組
    pr = []
    gg = g.reset_index(drop=True)
    for i in range(len(gg)):
        for j in range(i + 1, len(gg)):
            a, c = gg.loc[i], gg.loc[j]
            if abs(a.after_human_acc - c.after_human_acc) <= 0.002:
                hi, lo = (a, c) if a.routed_per_10000 >= c.routed_per_10000 else (c, a)
                pr.append({"more_routed": f"{hi.char_error_mean*100:g}%/{hi.sep:g}/{hi.line:g}",
                           "less_routed": f"{lo.char_error_mean*100:g}%/{lo.sep:g}/{lo.line:g}",
                           "after_more": r(hi.after_human_acc, 6), "after_less": r(lo.after_human_acc, 6),
                           "system_more": r(hi.system_only_acc, 6), "system_less": r(lo.system_only_acc, 6),
                           "routed_more": r(hi.routed_share), "routed_less": r(lo.routed_share),
                           "routed_ratio": r(hi.routed_per_10000 / lo.routed_per_10000, 3)})
    pp = pd.DataFrame(pr).sort_values("routed_ratio", ascending=False)
    pp.to_csv(RES / "pairs_close_after_human.csv", index=False)
    res["pairs_close_after_human"] = {"count": int(len(pp)), "routed_ratio_max": r(pp.routed_ratio.max(), 3),
                                      "top": pp.iloc[0].to_dict(),
                                      "system_diff_pt_max": r(((pp.system_less - pp.system_more).abs()).max() * 100, 2)}
    # 24の組のうち、仕組みの違う2つの組で、仕組みだけの正しさと人が直したあとの正しさの上下が逆になる割合
    n_pair = n_rev = 0
    for i in range(len(gg)):
        for j in range(i + 1, len(gg)):
            a, c = gg.loc[i], gg.loc[j]
            if (a.char_error_mean, a.sep) == (c.char_error_mean, c.sep):
                continue
            ds = a.system_only_acc - c.system_only_acc
            da = a.after_human_acc - c.after_human_acc
            if abs(ds) < 1e-12 or abs(da) < 1e-12:
                continue
            n_pair += 1
            n_rev += int(ds * da < 0)
    res["order_reversal"] = {"pairs_different_systems": n_pair, "reversed": n_rev, "reversed_share": r(n_rev / n_pair)}
    res["human_fix3"] = [{k: r(v, 6) for k, v in row.items()} for row in fxd.to_dict("records")]
    res["systems12_line09"] = [{k: r(v, 6) for k, v in row.items()} for row in s9.to_dict("records")]

    # data：12通り×線2通りの1回ごとの値
    df.round(6).to_csv(DATA / "systems_each_run.csv", index=False)

    # 図1：基本の3つの正しさと人の手間
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = ["仕組みだけの\n正しさ", "自動で通した\n欄の正しさ", "人が直した\nあとの正しさ"]
    vals = [b.system_only_acc, b.auto_passed_acc, b.after_human_acc]
    ax.bar(range(3), vals, 0.55, color=[GRAY, LIGHT, BLUE])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v*100:.2f}%", ha="center", fontsize=9.5)
    ax.text(1.5, 0.45, f"人に回した欄：{b.routed_share*100:.2f}%",
            ha="center", fontsize=9.5, bbox=dict(fc="white", ec=GRAY))
    ax.set_xticks(range(3)); ax.set_xticklabels(labs)
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("正しい欄の割合")
    ax.set_title("同じ読み取りでも、どの「正しさ」を書くかで数字が違った")
    save(fig, "a1463_three_accuracies.png", "出典：" + SRC + "。1文字の誤り1%・分かれ方2.5・線0.9、2,000枚（4万欄）×10回の平均")

    # 図2：12通りの仕組み（線0.9）：仕組みだけ と 人が直したあと
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    s = s9.reset_index(drop=True)
    xs = np.arange(len(s))
    w = 0.38
    ax.bar(xs - w / 2, s.system_only_acc * 100, w, color=GRAY, label="仕組みだけの正しさ")
    ax.bar(xs + w / 2, s.after_human_acc * 100, w, color=BLUE, label="人が直したあとの正しさ")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{m*100:g}%\n{sp:g}" for m, sp in zip(s.char_error_mean, s.sep)], fontsize=8)
    ax.set_xlabel("読み取りの仕組み（上：1文字の誤りの平均、下：自信の値の分かれ方）")
    ax.set_ylim(0, 105)
    ax.set_ylabel("正しい欄の割合（%）")
    ax.set_title("人が直したあとの正しさでは、仕組みどうしの差が縮んで見えた")
    ax.legend(fontsize=8.5, frameon=False, loc="lower left")
    save(fig, "a1463_systems.png", "出典：" + SRC + "。線0.9。各2,000枚（4万欄）×10回の平均", y=-0.07)

    # 図3：人が直したあとの正しさ と 人の手間
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for (m_, sp_), sub in g.groupby(["char_error_mean", "sep"]):
        sub = sub.sort_values("line")
        ax.plot(sub.routed_share * 100, sub.after_human_acc * 100, color=GRAY, lw=0.8, zorder=1)
    for line, col, mk in [(0.9, BLUE, "o"), (0.95, ORANGE, "s")]:
        sl = g[g.line == line]
        ax.scatter(sl.routed_share * 100, sl.after_human_acc * 100, color=col, marker=mk, s=30, label=f"線{line:g}")
    ax.set_xlim(0, 100)
    ax.set_ylim(90, 100)
    ax.set_xlabel("人に回した欄の割合（%）")
    ax.set_ylabel("人が直したあとの正しさ（%）")
    ax.set_title("同じ仕組みでも、人に回す欄を増やすだけで正しさが上がった")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, "a1463_effort.png", "出典：" + SRC + "。点は読み取りの仕組み12通り、灰色の線は同じ仕組み。縦軸は90%から")

    with open(RES / "a1463_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(g.round(4).to_string())
    print(fxd.round(4).to_string())
    print(json.dumps({k: res[k] for k in ["line_up_same_system", "changed_by_human_line09", "pairs_close_after_human", "order_reversal"]}, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
