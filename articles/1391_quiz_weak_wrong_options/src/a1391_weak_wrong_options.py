"""1391 4択の問題で、選ばれた割合が5%に満たない誤りの選択肢は何問に出て、選ばれ方から数えると問題は実際には何択になっているか（架空の社内のクイズ大会）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1391
SRC = "出典：架空の社内のクイズ大会（作成者が乱数で作成、seed 1391）"
J = 40
LINE_ALL = 0.05     # 線A：答えた人全体の5%未満
LINE_WRONG = 0.10   # 線B：誤答の中の10%未満（作成者が置いた線）
WEAK_W = 0.05       # 引き寄せの弱い誤りの選択肢の重み
BANDS = [(0, 0.5, "50%未満"), (0.5, 0.7, "50〜70%"), (0.7, 0.85, "70〜85%"), (0.85, 1.01, "85%以上")]


def make_quiz(rng, b_mean, weak_share):
    a = rng.uniform(1.0, 2.0, J)
    b = rng.normal(b_mean, 1.0, J)
    weak = rng.random((J, 3)) < weak_share
    w = np.where(weak, WEAK_W, rng.uniform(0.5, 1.5, (J, 3)))
    return a, b, weak, w


def play(rng, a, b, w, n):
    th = rng.normal(0, 1, n)
    pk = 1 / (1 + np.exp(-a[None, :] * (th[:, None] - b[None, :])))
    know = rng.random(pk.shape) < pk
    # 知らない問：正答の重み1と、3つの誤りの選択肢の重みに比例して選ぶ（0＝正答、1〜3＝誤り）
    wt = np.concatenate([np.ones((J, 1)), w], 1)
    cp = np.cumsum(wt / wt.sum(1, keepdims=True), 1)
    u = rng.random(pk.shape)
    pick = (u[:, :, None] > cp[None, :, :-1]).sum(2)
    pick = np.where(know, 0, pick)
    counts = np.stack([(pick == o).sum(0) for o in range(4)], 1)   # J×4
    return counts


def judge(counts, weak):
    n = counts.sum(1)[:, None]
    share = counts / n
    p = share[:, 0]
    wrong = counts[:, 1:].sum(1)[:, None]
    flagA = share[:, 1:] < LINE_ALL
    with np.errstate(invalid="ignore", divide="ignore"):
        sw = np.where(wrong > 0, counts[:, 1:] / np.maximum(wrong, 1), 0.0)
    flagB = sw < LINE_WRONG
    return {
        "p": p, "share": share, "share_in_wrong": sw, "flagA": flagA, "flagB": flagB,
        "optsA": 1 + (~flagA).sum(1), "optsB": 1 + (~flagB).sum(1), "opts_true": 1 + (~weak).sum(1),
    }


def stats(js, weaks):
    fA = np.concatenate([j["flagA"].ravel() for j in js]); fB = np.concatenate([j["flagB"].ravel() for j in js])
    wk = np.concatenate([w.ravel() for w in weaks])
    qA = np.array([j["flagA"].any(1).sum() for j in js])
    oA = np.concatenate([j["optsA"] for j in js]); oB = np.concatenate([j["optsB"] for j in js]); oT = np.concatenate([j["opts_true"] for j in js])
    pct = lambda x: round(float(x) * 100, 2)
    return {
        "questions_with_flagA_mean": round(float(qA.mean()), 2), "questions_with_flagA_pct": pct(qA.mean() / J),
        "flagA_per_quiz": round(float(fA.sum() / len(js)), 2),
        "flagA_truly_weak_pct": pct(wk[fA].mean()) if fA.any() else None,
        "weak_caught_by_A_pct": pct(fA[wk].mean()) if wk.any() else None,
        "flagB_truly_weak_pct": pct(wk[fB].mean()) if fB.any() else None,
        "weak_caught_by_B_pct": pct(fB[wk].mean()) if wk.any() else None,
        "options_A_mean": round(float(oA.mean()), 3), "options_B_mean": round(float(oB.mean()), 3),
        "options_true_mean": round(float(oT.mean()), 3),
        "options_A_minus_true": round(float((oA - oT).mean()), 3), "options_B_minus_true": round(float((oB - oT).mean()), 3),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    js, weaks = [], []
    for r in range(500):
        a, b, weak, w = make_quiz(rng, -0.5, 0.3)
        c = play(rng, a, b, w, 300)
        jj = judge(c, weak)
        js.append(jj); weaks.append(weak)
        if r == 0:
            first = (a, b, weak, w, c, jj)
    base = stats(js, weaks)
    base.update({"reps": 500, "people": 300, "questions": J, "weak_share": 0.3, "difficulty_mean": -0.5})
    P = np.concatenate([j["p"] for j in js])
    base["mean_correct_rate_pct"] = round(float(P.mean()) * 100, 2)
    # 誤りの選択肢が3つとも引き寄せの強い問題（本当に4択）で、線Aに1つ以上かかった割合
    allstrong = np.concatenate([(~w).all(1) for w in weaks]); anyA = np.concatenate([j["flagA"].any(1) for j in js])
    base["all_strong_questions_pct"] = round(float(allstrong.mean()) * 100, 2)
    base["all_strong_flaggedA_pct"] = round(float(anyA[allstrong].mean()) * 100, 2)
    # 正答率85%を超える問題は、誤り3つがすべて5%以上にはなれない（式どおり）
    hi = P > 0.85
    base["over85_questions_pct"] = round(float(hi.mean()) * 100, 2)
    base["over85_flaggedA_pct"] = round(float(anyA[hi].mean()) * 100, 2)
    # 線Aにかかった強い誤りの選択肢の、問題の正答率
    fA = np.concatenate([j["flagA"] for j in js]); wk = np.concatenate(weaks)
    strong_flag_p = np.repeat(P[:, None], 3, 1)[fA & ~wk]
    base["strong_flaggedA_mean_correct_rate_pct"] = round(float(strong_flag_p.mean()) * 100, 2)
    base["strong_flaggedA_correct_rate_ge70_pct"] = round(float((strong_flag_p >= 0.7).mean()) * 100, 2)

    # 正答率の帯ごと
    oA = np.concatenate([j["optsA"] for j in js]); oB = np.concatenate([j["optsB"] for j in js]); oT = np.concatenate([j["opts_true"] for j in js])
    fB = np.concatenate([j["flagB"] for j in js])
    band_rows = []
    for lo, hi_, lab in BANDS:
        m = (P >= lo) & (P < hi_)
        fa, fb, ww = fA[m], fB[m], wk[m]
        band_rows.append({"band": lab, "questions_pct": round(float(m.mean()) * 100, 2),
                          "options_true": round(float(oT[m].mean()), 3), "options_A": round(float(oA[m].mean()), 3),
                          "options_B": round(float(oB[m].mean()), 3),
                          "flagA_truly_weak_pct": round(float(ww[fa].mean()) * 100, 2) if fa.any() else None,
                          "flagB_truly_weak_pct": round(float(ww[fb].mean()) * 100, 2) if fb.any() else None,
                          "strong_flaggedA_pct": round(float(fa[~ww].mean()) * 100, 2)})
    bands = pd.DataFrame(band_rows); bands.to_csv(RES / "by_correct_rate.csv", index=False)

    # 1回目のクイズを残す
    a, b, weak, w, c, jj = first
    rows = []
    for q in range(J):
        for o in range(4):
            rows.append({"question": f"問{q+1}", "option": "正答" if o == 0 else f"誤り{o}",
                         "weight": 1.0 if o == 0 else round(float(w[q, o - 1]), 4),
                         "weak": "" if o == 0 else int(weak[q, o - 1]), "count": int(c[q, o]),
                         "share": round(float(jj["share"][q, o]), 4),
                         "share_in_wrong": "" if o == 0 else round(float(jj["share_in_wrong"][q, o - 1]), 4)})
    pd.DataFrame(rows).to_csv(DATA / "quiz_first_run_options.csv", index=False)
    pd.DataFrame({"question": [f"問{q+1}" for q in range(J)], "slope_a": a.round(4), "difficulty_b": b.round(4),
                  "correct_rate": jj["p"].round(4), "options_true": jj["opts_true"], "options_A": jj["optsA"], "options_B": jj["optsB"]}
                 ).to_csv(DATA / "quiz_first_run_questions.csv", index=False)
    base["first_run"] = {"questions_with_flagA": int(jj["flagA"].any(1).sum()), "flagA": int(jj["flagA"].sum()),
                         "flagA_truly_weak": int((jj["flagA"] & weak).sum()), "weak_options": int(weak.sum())}

    # 確かめ：人数×弱い誤りの割合×問題の易しさ（27通り、各200回）
    grid = []
    for n in (50, 300, 2000):
        for ws in (0.1, 0.3, 0.5):
            for bm in (-1.0, -0.5, 0.5):
                gj, gw, gp = [], [], []
                for _ in range(200):
                    a, b, weak, w = make_quiz(rng, bm, ws)
                    jj = judge(play(rng, a, b, w, n), weak)
                    gj.append(jj); gw.append(weak); gp.append(jj["p"].mean())
                s = stats(gj, gw)
                grid.append({"people": n, "weak_share": ws, "difficulty_mean": bm, "mean_correct_rate_pct": round(float(np.mean(gp)) * 100, 2),
                             "questions_with_flagA": s["questions_with_flagA_mean"],
                             "flagA_truly_weak_pct": s["flagA_truly_weak_pct"], "weak_caught_by_A_pct": s["weak_caught_by_A_pct"],
                             "flagB_truly_weak_pct": s["flagB_truly_weak_pct"], "weak_caught_by_B_pct": s["weak_caught_by_B_pct"],
                             "options_true": s["options_true_mean"], "options_A": s["options_A_mean"], "options_B": s["options_B_mean"]})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    g300 = g[g.people >= 300]
    gs = {"cases": len(g), "reps_each": 200,
          "questions_with_flagA_range": [float(g.questions_with_flagA.min()), float(g.questions_with_flagA.max())],
          "flagA_truly_weak_range": [float(g.flagA_truly_weak_pct.min()), float(g.flagA_truly_weak_pct.max())],
          "flagB_truly_weak_range": [float(g.flagB_truly_weak_pct.min()), float(g.flagB_truly_weak_pct.max())],
          "flagB_truly_weak_range_300plus": [float(g300.flagB_truly_weak_pct.min()), float(g300.flagB_truly_weak_pct.max())],
          "weak_caught_by_B_range_300plus": [float(g300.weak_caught_by_B_pct.min()), float(g300.weak_caught_by_B_pct.max())],
          "B_better_precision_cases": int((g.flagB_truly_weak_pct > g.flagA_truly_weak_pct).sum()),
          "options_A_minus_true_range": [round(float((g.options_A - g.options_true).min()), 3), round(float((g.options_A - g.options_true).max()), 3)],
          "options_B_minus_true_range": [round(float((g.options_B - g.options_true).min()), 3), round(float((g.options_B - g.options_true).max()), 3)],
          "options_B_minus_true_range_300plus": [round(float((g300.options_B - g300.options_true).min()), 3), round(float((g300.options_B - g300.options_true).max()), 3)],
          }
    res = {"base": base, "by_correct_rate": band_rows, "grid_summary": gs}
    with open(RES / "a1391_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：1回目のクイズの誤りの選択肢
    a, b, weak, w, c, jj = first
    pp = np.repeat(jj["p"][:, None], 3, 1)
    sh = jj["share"][:, 1:]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.scatter(pp[~weak] * 100, sh[~weak] * 100, color=BLUE, s=20, label="引き寄せの強い誤り（作成者が置いた）")
    ax.scatter(pp[weak] * 100, sh[weak] * 100, color=ORANGE, s=26, marker="x", label="引き寄せの弱い誤り（作成者が置いた）")
    xs = np.linspace(0, 100, 100)
    ax.plot(xs, (100 - xs) / 3, color=GRAY, lw=1, ls=":")
    ax.text(8, 31.5, "誤りを3つで等分したとき", color=GRAY, fontsize=8)
    ax.axhline(5, color=INK, lw=1, ls="--"); ax.text(1, 5.6, "全体の5%", fontsize=8)
    ax.set_xlim(0, 100); ax.set_ylim(0, max(30, sh.max() * 100 * 1.1))
    ax.set_xlabel("問題の正答率（%）"); ax.set_ylabel("誤りの選択肢を選んだ人の割合（%）")
    ax.set_title("易しい問題では、強い誤りも5%を下回る（1回分の40問）")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "a1391_options_scatter.png", SRC)

    # 図2：正答率の帯ごとの「何択か」
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    xs = np.arange(len(bands)); width = 0.26
    for kk, (col, c_, lab) in enumerate([("options_true", INK, "置いた本当の数"), ("options_A", ORANGE, "線A：全体の5%以上"),
                                          ("options_B", BLUE, "線B：誤答の中の10%以上")]):
        ax.bar(xs + (kk - 1) * width, bands[col], width, color=c_, label=lab)
        for x_, v in zip(xs, bands[col]):
            ax.text(x_ + (kk - 1) * width, v + 0.05, f"{v:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels(bands.band)
    ax.set_ylim(0, 4.6); ax.set_ylabel("何択か（問題あたりの選択肢の数の平均）")
    ax.set_xlabel("問題の正答率")
    ax.set_title("選ばれ方から数えた「何択か」（300人・500回）")
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.15))
    save(fig, "a1391_by_correct_rate.png", SRC, y=-0.1)

    # 図3：27通りでの、線にかかった誤りのうち本当に弱かった割合
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    width = 0.2
    for ax, bm, lab in zip(axes, (-1.0, -0.5, 0.5), ("易しい", "基本", "難しい")):
        sub = g[g.difficulty_mean == bm]
        xs = np.arange(3)
        for kk, (n, col, cc, nm) in enumerate([(300, "flagA_truly_weak_pct", ORANGE, "線A（300人）"),
                                               (50, "flagB_truly_weak_pct", LIGHT, "線B（50人）"),
                                               (300, "flagB_truly_weak_pct", BLUE, "線B（300人）"),
                                               (2000, "flagB_truly_weak_pct", INK, "線B（2,000人）")]):
            v = sub[sub.people == n].sort_values("weak_share")[col].values
            ax.bar(xs + (kk - 1.5) * width, v, width, color=cc, label=nm)
        ax.set_xticks(xs); ax.set_xticklabels(["10%", "30%", "50%"])
        ax.set_xlabel("引き寄せの弱い誤りの割合"); ax.set_title(f"問題の易しさ：{lab}")
    axes[0].set_ylabel("本当に弱かった割合（%）")
    axes[0].set_ylim(0, 105)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("線にかかった誤りの選択肢のうち、本当に弱かった割合（27通り、各200回）", y=1.02)
    save(fig, "a1391_grid.png", SRC, y=-0.13)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
