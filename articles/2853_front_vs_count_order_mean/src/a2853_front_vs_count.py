"""2853 物100で、よく使う1割が使う回数の6割を占めると、前へ戻す並べ方で探す回数の平均は何番目で、使った回数の順に並べたときの何倍なのか？（前に戻す並べ方）

落ち着いた後（50,001〜100,000回目）の探す回数の平均と比を数え、式の値と照らす。場の種 2853。"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *


def R6(o):
    """書き出すとき、小数を6桁に四捨五入する"""
    if isinstance(o, dict):
        return {str(k): R6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [R6(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    return round_half_up(o, 6) if isinstance(o, (float, np.floating)) else o


def band(v):
    """回ごとの値の平均と幅"""
    return dict(zip(("mean", "lo", "hi"), mean_band(v)))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in R6(r)) + "\n")


def f_(x, nd):
    return f"{round_half_up(x, nd):,.{nd}f}"


def checked():
    got = field_check()
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして引き直した1,000回の2.5〜97.5%"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return {"ratio": a.mean() / b.mean(), "lo": np.quantile(r, .025), "hi": np.quantile(r, .975)}


SRC = "出典：作成者が置いた架空の一覧（物100、乱数の種 2853）"
SHARES3 = (0.3, 0.6, 0.9)


def main():
    t0 = time.time(); out = {"field_check": checked()}
    F = make_field(); p = F["p"]; x = F["x"][SETTLED:]
    k, item, win, hist = {}, {}, {}, {}
    for r in ("front", "count"):
        a = run_rule(F, r); win[r] = a.reshape(10, 10_000, RUNS).mean(axis=1)
        a = a[SETTLED:]; k[r] = a.mean(0); hist[r] = np.bincount(a.ravel(), minlength=101)[1:]
        n = np.bincount(x.ravel(), minlength=100)
        item[r] = np.bincount(x.ravel(), weights=a.ravel(), minlength=100) / n
        out[r] = {**band(k[r]), "median": int(q_inv(a.ravel(), .5)), "q90": int(q_inv(a.ravel(), .9)),
                  "within10_pct": float((a <= 10).mean() * 100), "median_by_run_min_max": [int(np.quantile(a, .5, axis=0, method="inverted_cdf").min()), int(np.quantile(a, .5, axis=0, method="inverted_cdf").max())]}
    out["ratio_front_over_count"] = ratio_band(k["front"], k["count"])
    out["diff_front_minus_count"] = band(k["front"] - k["count"])
    fi = front_item_means(p); fm, sm = front_mean(p), sorted_mean(p)
    out["formula"] = {"front": fm, "sorted": sm, "ratio": fm / sm, "front_item_mean": {i: fi[i - 1] for i in (1, 2, 3, 10, 50, 100)}}
    out["count_minus_sorted_formula"] = band(k["count"] - sm); out["front_minus_formula"] = band(k["front"] - fm)
    out["windows_10000"] = {r: win[r].mean(1) for r in win}
    rows = []
    for name, q in [(f"上位1割が{int(s * 10)}割", shares(100, s)) for s in SHARES3] + [("2段の割合（上位1割が6割）", shares_two_level())]:
        rows.append([name, front_mean(q), sorted_mean(q), front_mean(q) / sorted_mean(q)])
    out["by_skew_formula"] = [dict(zip(("setting", "front", "sorted", "ratio"), v)) for v in rows]
    (RES / "a2853_main.json").write_text(json.dumps(R6(out), ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "by_skew_formula.csv", ["setting", "front", "sorted", "ratio"], rows)
    wcsv(RES / "by_item.csv", ["item", "share_pct", "front_formula", "front_counted", "count_counted"],
         [[i + 1, p[i] * 100, fi[i], item["front"][i], item["count"][i]] for i in range(100)])
    wcsv(DATA / "runs_mean.csv", ["run", "front", "count"], [[i + 1, k["front"][i], k["count"][i]] for i in range(RUNS)])
    wcsv(DATA / "search_count_hist.csv", ["search_count", "front_uses", "count_uses"], [[i + 1, hist["front"][i], hist["count"][i]] for i in range(100)])

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    v = [out["front"]["mean"], out["count"]["mean"]]
    ax.bar([0, 1], v, color=[ORANGE, BLUE], width=.5); ax.bar([0], [0], color=GRAY, label="棒：数えた平均（100回）")
    ax.plot([0, 1], [fm, sm], "D", color=INK, ms=6, label="式の値")
    for i, a in enumerate(v):
        ax.text(i, a + 1.3, f"{f_(a, 2)}番目", ha="center", fontsize=11)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["前へ戻す", "使った回数の順"]); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, 30)
    ax.set_ylabel("探す回数の平均（番目）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"前へ戻す並べ方の平均は、使った回数の順の{f_(out['ratio_front_over_count']['ratio'], 2)}倍")
    save(fig, "a2853_mean.png", SRC + "。50,001〜100,000回目の平均。散らばりの幅は±0.03番ほどで、図では見えない", y=-.03)

    fig, ax = plt.subplots(figsize=(7.6, 4.5)); n = np.arange(1, 101)
    ax.plot(n, item["front"], color=ORANGE, lw=2.2, label="前へ戻す（数えた値）"); ax.plot(n, item["count"], color=BLUE, lw=2.2, label="使った回数の順（数えた値）")
    ax.plot(n[::6], fi[::6], "D", color=INK, ms=4, label="前へ戻す（式）"); ax.plot(n, n, ls="--", lw=1, color=GRAY, label="多い順に並びきったとき")
    ax.set_xlabel("物の番号（使われる割合の多い順）"); ax.set_ylabel("その物を使うときの探す回数の平均（番目）")
    ax.set_xlim(0, 101); ax.set_ylim(0, 102); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("前へ戻すと、よく使う物は後ろめに、使わない物は前めに寄る")
    save(fig, "a2853_by_item.png", SRC + "。50,001〜100,000回目", y=-.02)

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    y = [r[3] for r in rows]; lb = ["上位1割が3割", "上位1割が6割（主）", "上位1割が9割", "2段の割合（6割）"]
    ax.bar(range(4), y, color=[LIGHT, ORANGE, LIGHT, GRAY], width=.55); ax.axhline(1, color=INK, lw=1, ls="--")
    for i, a in enumerate(y):
        ax.text(i, a + .02, f"{f_(a, 3)}倍", ha="center", fontsize=10.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(lb, fontsize=10); ax.set_ylim(0, 1.7); ax.set_ylabel("平均の比（前へ戻す÷多い順、倍）")
    ax.set_title("何倍になるかは、偏りの置き方で動く（式の値）")
    save(fig, "a2853_ratio_by_skew.png", "出典：作成者が置いた架空の一覧（物100）の割合から式で出した値。点線は1倍（差なし）", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
