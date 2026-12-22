"""2922 よく出る文字を多く含む文を問題に選ぶと、でたらめに選んだ文より、戻せる割合は何ポイント上がるのか？

1問につき候補の文を10本作り、表の上位10文字の占める割合がいちばん高い1本を選ぶ。でたらめに選んだ文＝10本の1本目。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

t0 = time.time()


def R(x, nd=4):
    return round_half_up(x, nd)


def P(t, nd=4):
    """［値・下の端・上の端］を％にして丸める"""
    return [R(100 * z, nd) for z in t]


def S(x, nd=1):
    """図に書く値（四捨五入、桁をそろえる）"""
    return f"{R(x, nd):.{nd}f}"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def finish(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    print("秒", round(time.time() - t0, 1))


def start():
    f = make_field(); got = rounded(field_check(f)); ok = got == FIELD_EXPECTED
    print("共通の場の確かめ", ok, flush=True)
    return f, {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}


NO = 2922
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
CAND = 10


def main():
    f, out = start(); r = f["rate"]; order = np.argsort(-r, kind="stable"); picks = []
    for n, m, seed in ((300, 5000, NO), (1000, 1000, 292201)):
        X = FOLD[make_texts(f["Q"], m * CAND, n, seed)]; a = run_rank(X, r, NO); i = np.arange(m)
        tk, kd = a["token"].reshape(m, CAND), a["kind"].reshape(m, CAND); C = a["count"]
        share = {c: (C[:, order[:c]].sum(1) / n).reshape(m, CAND) for c in (5, 10, 20)}
        near = np.abs(C / n - r).sum(1).reshape(m, CAND)      # 文の中の割合と表の割合の差の合計
        for nm, b in (("top10_high", share[10].argmax(1)), ("top10_low", share[10].argmin(1)), ("top5_high", share[5].argmax(1)), ("top20_high", share[20].argmax(1)), ("near_table", near.argmin(1))):
            v = tk[i, b]; t, d1, d2, k = P(mean_band(v)), P(mean_band(v - tk[:, 0])), P(mean_band(v - tk.mean(1))), P(mean_band(kd[i, b] - kd.mean(1)))
            picks.append({"length": n, "problems": m, "pick": nm, "top10_share_%": R(100 * share[10][i, b].mean()), "restored_%": t[0], "low": t[1], "high": t[2],
                          "vs_random_points": d1[0], "vs_random_low": d1[1], "vs_random_high": d1[2], "vs_mean10_points": d2[0], "vs_mean10_low": d2[1], "vs_mean10_high": d2[2],
                          "by_kinds_vs_mean10_points": k[0], "by_kinds_low": k[1], "by_kinds_high": k[2]})
            if (n, nm) == (300, "top10_high"):
                d = v - tk[:, 0]; oth = b != 0
                out["picked_vs_random_300"] = {"picked_lower_%": P(share_band(d < 0)), "equal_%": P(share_band(d == 0)), "picked_is_the_random_one_%": P(share_band(~oth)),
                                               "diff_points_q10_q50_q90": [R(100 * q_inv(d, q)) for q in (.1, .5, .9)]}
        out[f"base_{n}"] = {"random_%": P(mean_band(tk[:, 0])), "mean_of_10_%": P(mean_band(tk.mean(1))), "top10_share_mean_%": R(100 * share[10].mean()),
                            "corr_top10_share_and_restored": R(np.corrcoef(share[10].ravel(), tk.ravel())[0, 1]), "corr_distance_to_table_and_restored": R(np.corrcoef(near.ravel(), tk.ravel())[0, 1])}
        if n == 300:
            s, v = 100 * share[10].ravel(), 100 * tk.ravel(); e = np.r_[0, np.arange(48, 64, 2), 100]; bins = []
            for lo, hi in zip(e[:-1], e[1:]):
                w = v[(s >= lo - 1e-9) & (s < hi - 1e-9)]; bins.append({"share_from_%": int(lo), "share_below_%": int(hi), "texts": len(w), "mean_%": R(w.mean()), "q10_%": R(q_inv(w, .1)), "q50_%": R(q_inv(w, .5)), "q90_%": R(q_inv(w, .9))})
            write_csv(DATA / "share_bins_300.csv", bins); out["share_bins_300"] = bins; assert sum(z["texts"] for z in bins) == len(v)
        print(n, round(time.time() - t0, 1), flush=True); del X, a, C
    write_csv(RES / "picks.csv", picks); out["picks"] = picks; out["table_top10"] = "".join(KANA46[z] for z in order[:10]); out["table_top10_share_%"] = R(100 * r[order[:10]].sum())
    finish(out)
    T = {z["pick"]: z for z in picks if z["length"] == 300}; rd = out["base_300"]["random_%"]

    # 図1：選び方と戻せた割合
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); hi, lo = T["top10_high"], T["top10_low"]
    bars = [("よく出る文字が\nいちばん多い1本", (hi["restored_%"], hi["low"], hi["high"]), ORANGE, "よく出る文字の多い文を選ぶ"), ("でたらめに選んだ\n1本", rd, GRAY, "比べる参考の選び方"), ("よく出る文字が\nいちばん少ない1本", (lo["restored_%"], lo["low"], lo["high"]), GRAY, None)]
    for x, (_, (v, a_, b_), c, lab) in enumerate(bars):
        ax.bar(x, v, .55, color=c, label=lab, yerr=[[v - a_], [b_ - v]], error_kw=dict(ecolor=INK, lw=1, capsize=3)); ax.text(x, v + .5, S(v) + "%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels([z[0] for z in bars]); ax.set_ylim(0, 18); ax.set_ylabel("戻せた割合の平均（％）"); ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"よく出る文字の多い文を選ぶと、でたらめより{S(hi['vs_random_points'])}ポイント上がる")
    save(fig, f"a{NO}_picked_vs_random.png", SRC + "。解き方①（出る回数の順）、300文字、5,000問。候補は1問10本。縦の線は平均の幅")

    # 図2：上位10文字の割合と戻せた割合
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(len(bins)); g = lambda k: [z[k] for z in bins]
    ax.fill_between(x, g("q10_%"), g("q90_%"), color=GRAY, alpha=.3, lw=0, label="10%点〜90%点"); ax.plot(x, g("mean_%"), "o-", color=ORANGE, label="平均")
    for i, v in enumerate(g("mean_%")):
        ax.text(i, v + 1.1, S(v), ha="center", fontsize=10)
    last = len(bins) - 1
    ax.set_xticks(x); ax.set_xticklabels([f"{z['share_below_%']}未満" if i == 0 else f"{z['share_from_%']}以上" if i == last else f"{z['share_from_%']}〜{z['share_below_%']}" for i, z in enumerate(bins)], fontsize=9.5)
    ax.set_ylim(0, 34); ax.set_xlabel("文の中で表の上位10文字が占める割合（％）"); ax.set_ylabel("戻せた割合（％）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("平均は少しずつ上がるが、文ごとの振れの方がずっと大きい")
    save(fig, f"a{NO}_share_and_restored.png", SRC + "。解き方①（出る回数の順）、300文字の候補50,000本")

    # 図3：選ぶ物差しごとの上がり方
    fig, ax = plt.subplots(figsize=(9, 4)); done = set()
    o = [("上位10文字がいちばん多い", "top10_high"), ("上位5文字がいちばん多い", "top5_high"), ("上位20文字がいちばん多い", "top20_high"), ("文字の割合が表にいちばん近い", "near_table"), ("上位10文字がいちばん少ない", "top10_low")]
    for i, (nm, k) in enumerate(o):
        z = T[k]; v = z["vs_mean10_points"]; c = ORANGE if i == 0 else GRAY; lab = "主な選び方" if i == 0 else "選ぶ物差しを変えたとき"
        ax.barh(i, v, .58, color=c, label=None if lab in done else lab, xerr=[[v - z["vs_mean10_low"]], [z["vs_mean10_high"] - v]], error_kw=dict(ecolor=INK, lw=1, capsize=3)); done.add(lab)
        ax.text(z["vs_mean10_high"] + .1 if v > 0 else z["vs_mean10_low"] - .1, i, ("+" if v > 0 else "−") + S(abs(v)), va="center", ha="left" if v > 0 else "right", fontsize=10.5)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(range(5)); ax.set_yticklabels([z[0] for z in o]); ax.set_ylim(4.6, -.6); ax.set_xlim(-3.2, 4.6); ax.set_xlabel("候補10本の平均との差（ポイント）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("表の割合に近い文を選ぶ方が、上がり方は大きい")
    save(fig, f"a{NO}_pick_rules.png", SRC + "。解き方①（出る回数の順）、300文字、5,000問。横の線は平均の差の幅", y=-.04)


if __name__ == "__main__":
    main()
