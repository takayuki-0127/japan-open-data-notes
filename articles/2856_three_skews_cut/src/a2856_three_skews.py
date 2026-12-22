"""2856 偏りの大きさを3通りにすると、前へ戻す並べ方の効き目（でたらめの順と比べた探す回数の減り方）は何割ずつなのか？（前に戻す並べ方）

減り方＝1−探す回数の平均÷50.5。上位1割の割合を3割・6割・9割に変える。場の種 2853。"""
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
    return round_half_up(o, 6) + 0.0 if isinstance(o, (float, np.floating)) else o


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
BASE = 50.5                    # でたらめの順で動かさないときの平均（式どおり：1〜100の平均）


def cut(m):
    return (1 - m / BASE) * 100


def main():
    t0 = time.time(); out = {"field_check": checked(), "base": BASE, "by_share": {}}; per = {}
    for s in SHARES3:
        F = make_field(share=s); p = F["p"]; q = shares_two_level(100, s); d = {"exponent": exponent(100, s), "top_item_pct": p[0] * 100}
        m = {r: run_rule(F, r)[SETTLED:].mean(0) for r in ("front", "count", "stay")}
        G = make_field(p=q); m["two"] = run_rule(G, "front")[SETTLED:].mean(0); del F, G
        for r, name in (("front", "front"), ("count", "count"), ("stay", "random_stay"), ("two", "front_two_level")):
            d[name] = {"mean": band(m[r]), "cut_pct": band(cut(m[r]))}
        d["front_share_of_count_cut_pct"] = 100 * ratio_band(cut(m["front"]), cut(m["count"]))["ratio"]
        d["two_level_loss_points"] = band(cut(m["front"]) - cut(m["two"]))
        d["formula"] = {"front": front_mean(p), "front_cut_pct": cut(front_mean(p)), "sorted_cut_pct": cut(sorted_mean(p)), "two_front": front_mean(q),
                        "two_front_cut_pct": cut(front_mean(q)), "two_sorted_cut_pct": cut(sorted_mean(q)), "two_level_loss_points": cut(front_mean(p)) - cut(front_mean(q)),
                        "front_over_sorted_cut_pct": 100 * cut(front_mean(p)) / cut(sorted_mean(p))}
        out["by_share"][s] = d; per[s] = m; print(s, round(time.time() - t0, 1), flush=True)
    out["equal_shares_front_formula"] = front_mean(np.full(100, .01))
    grid = [i / 100 for i in range(10, 96, 5)]
    line = [[100 * g, cut(front_mean(shares(100, g))), cut(sorted_mean(shares(100, g))), cut(front_mean(shares_two_level(100, g)))] for g in grid]
    (RES / "a2856_main.json").write_text(json.dumps(R6(out), ensure_ascii=False, indent=1), encoding="utf-8")
    S = out["by_share"]
    wcsv(RES / "by_share.csv", ["top10_share", "front_mean", "front_cut_pct", "cut_lo", "cut_hi", "formula_cut_pct", "count_cut_pct", "two_level_cut_pct"],
         [[s, d["front"]["mean"]["mean"], *d["front"]["cut_pct"].values(), d["formula"]["front_cut_pct"], d["count"]["cut_pct"]["mean"], d["front_two_level"]["cut_pct"]["mean"]] for s, d in S.items()])
    wcsv(RES / "formula_line.csv", ["top10_share_pct", "front_cut_pct", "sorted_cut_pct", "two_level_front_cut_pct"], line)
    wcsv(DATA / "runs_front_mean.csv", ["run", "share30", "share60", "share90"], [[i + 1, *(per[s]["front"][i] for s in SHARES3)] for i in range(RUNS)])

    lb = ["上位1割が3割", "上位1割が6割", "上位1割が9割"]

    def bars(sets, title, name, note):
        fig, ax = plt.subplots(figsize=(7.8, 4.4)); w = .36
        for j, (key, col, l) in enumerate(sets):
            y = [S[s][key]["cut_pct"]["mean"] for s in SHARES3]; x = np.arange(3) + (j - .5) * w
            ax.bar(x, y, w * .95, color=col, label=l)
            for a, b in zip(x, y):
                ax.text(a, b + 1.5, f"{f_(b, 1)}%", ha="center", fontsize=10)
        ax.set_xticks(range(3)); ax.set_xticklabels(lb); ax.set_ylim(0, 100); ax.set_ylabel("でたらめの順（50.5番目）からの減り（%）")
        ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title(title); save(fig, name, SRC + note, y=-.03)

    bars((("front", ORANGE, "前へ戻す"), ("count", BLUE, "使った回数の順")), "前へ戻す並べ方の減りは、偏りで1.6割から8.6割まで変わる", "a2856_cut_by_share.png", "。50,001〜100,000回目の平均")
    bars((("front", ORANGE, "上位ほど多く使う（主）"), ("front_two_level", GRAY, "2段の割合（1割の中は同じ）")), "上位1割の割合が同じでも、中の分かれ方で減りが変わる", "a2856_two_level.png", "。どちらも前へ戻す並べ方")

    fig, ax = plt.subplots(figsize=(7.8, 4.5)); g = np.array(line)
    ax.plot(g[:, 0], g[:, 2], color=BLUE, lw=2, label="多い順に並べきったとき（式）"); ax.plot(g[:, 0], g[:, 1], color=ORANGE, lw=2.2, label="前へ戻す（式）")
    ax.plot(g[:, 0], g[:, 3], color=GRAY, lw=2, ls="--", label="前へ戻す・2段の割合（式）")
    ax.plot([100 * s for s in SHARES3], [S[s]["front"]["cut_pct"]["mean"] for s in SHARES3], "o", color=INK, ms=7, label="前へ戻す（数えた値）")
    ax.set_xlim(8, 97); ax.set_ylim(0, 100); ax.set_xlabel("よく使う1割が使う回数に占める割合（%）"); ax.set_ylabel("でたらめの順からの減り（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("全部同じ割合（10%）なら減りは0、偏るほど増える")
    save(fig, "a2856_line.png", "出典：作成者が置いた架空の一覧（物100）の割合から式で出した値と、数えた値（乱数の種 2853）", y=-.02)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
