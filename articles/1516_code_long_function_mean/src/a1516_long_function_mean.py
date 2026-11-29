"""1516 とても長い関数が少しまざると、関数の長さの平均はどれだけ動き、「平均30行」から長い関数の割合をどれだけ読み違えるのか？（架空のデータ）

作成者が置いた架空のアプリの関数の長さ（行数）。
・ふつうの関数：長さの対数が正規分布（真ん中 m 行、対数の標準偏差 0.7、基本）
・とても長い関数：長さの対数が正規分布（真ん中 400 行、対数の標準偏差 0.5、基本）。全体の p（基本 2%）だけまざる
・①ふつうの関数を真ん中15行に固定し、p を 0・0.5・1・2・3・5% と変えて、平均・真ん中・100行を超える割合・
  100行を超える関数に入っている行の割合を、式と、2万個の乱数の両方で数える
・②全体の平均がちょうど30行になるよう、p ごとにふつうの関数の真ん中を式で合わせる。
  「平均30行」からの読み：ふつうの関数と同じ散らばり（対数の標準偏差 0.7）の1つの山で平均30行と見て、100行を超える割合を式で出す
・例のアプリ：②の p=2% で 20,000 個の関数を作り、部分A〜H に割りふる
・確かめ：②で p=2% のまま、ふつうの関数の散らばり（0.5・0.7・0.9）×とても長い関数の真ん中（200・400・800行）
  ×「長い」の線（60・100・200行）の27通り（読みの散らばりは、それぞれのふつうの関数の散らばりにそろえる）
seed 1516
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1516
SRC = "出典：架空のアプリの関数の長さ（作成者が置いた長さの分布からの乱数、seed 1516）"
PS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
SO, LMED, SL = 0.7, 400.0, 0.5


def r(x, d=2):
    return round(float(x), d) + 0.0


def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def ln_mean(med, s):
    return med * math.exp(s * s / 2)


def ln_over(med, s, t):
    return 1 - Phi((math.log(t) - math.log(med)) / s)


def ln_lines_over(med, s, t):
    """長さ t を超える関数に入っている行の期待値（1個あたり）"""
    mu = math.log(med)
    return math.exp(mu + s * s / 2) * Phi((mu + s * s - math.log(t)) / s)


def mix(p, mo, so=SO, lmed=LMED, sl=SL, t=100):
    mean = (1 - p) * ln_mean(mo, so) + p * ln_mean(lmed, sl)
    over = (1 - p) * ln_over(mo, so, t) + p * ln_over(lmed, sl, t)
    lines_over = ((1 - p) * ln_lines_over(mo, so, t) + p * ln_lines_over(lmed, sl, t)) / mean
    lo, hi = 0.1, 5000.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        c = (1 - p) * Phi((math.log(mid) - math.log(mo)) / so) + p * Phi((math.log(mid) - math.log(lmed)) / sl)
        lo, hi = (mid, hi) if c < 0.5 else (lo, mid)
    return {"mean": mean, "median": math.sqrt(lo * hi), "over": over * 100, "lines_over": lines_over * 100}


def mo_for_mean(p, target=30.0, so=SO, lmed=LMED, sl=SL):
    return (target - p * ln_mean(lmed, sl)) / ((1 - p) * math.exp(so * so / 2))


def reading_over(target, so, t):
    return ln_over(target / math.exp(so * so / 2), so, t) * 100


def draw(rng, n, p, mo, so=SO, lmed=LMED, sl=SL):
    long_ = rng.random(n) < p
    x = np.where(long_, lmed * np.exp(sl * rng.standard_normal(n)), mo * np.exp(so * rng.standard_normal(n)))
    return np.maximum(1, np.round(x)).astype(int), long_


def stats(x, t=100):
    return {"mean": x.mean(), "median": float(np.median(x)), "over": (x > t).mean() * 100,
            "lines_over": x[x > t].sum() / x.sum() * 100}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ① ふつうの関数を真ん中15行に固定
    rows1 = []
    for p in PS:
        f = mix(p, 15.0)
        x, _ = draw(rng, 20000, p, 15.0)
        s = stats(x)
        rows1.append({"long_share_pct": r(p * 100, 1), "mean_formula": r(f["mean"]), "mean_sim": r(s["mean"]),
                      "median_formula": r(f["median"]), "median_sim": r(s["median"], 1),
                      "over100_formula_pct": r(f["over"]), "over100_sim_pct": r(s["over"]),
                      "lines_in_over100_formula_pct": r(f["lines_over"]), "lines_in_over100_sim_pct": r(s["lines_over"])})
    fixed = pd.DataFrame(rows1)
    fixed.to_csv(RES / "fixed_ordinary.csv", index=False)

    # ② 平均30行にそろえる
    read100 = reading_over(30.0, SO, 100)
    rows2 = []
    for p in PS:
        mo = mo_for_mean(p)
        f = mix(p, mo)
        rows2.append({"long_share_pct": r(p * 100, 1), "ordinary_median": r(mo), "mean": r(f["mean"]),
                      "median": r(f["median"]), "over100_true_pct": r(f["over"]), "over100_reading_pct": r(read100),
                      "true_div_reading": r(f["over"] / read100, 3),
                      "lines_in_over100_pct": r(f["lines_over"]),
                      "over60_true_pct": r(mix(p, mo, t=60)["over"]), "over60_reading_pct": r(reading_over(30.0, SO, 60)),
                      "over200_true_pct": r(mix(p, mo, t=200)["over"]), "over200_reading_pct": r(reading_over(30.0, SO, 200)),
                      "below_mean_pct": r(((1 - p) * Phi((math.log(30) - math.log(mo)) / SO)
                                          + p * Phi((math.log(30) - math.log(LMED)) / SL)) * 100)})
    same = pd.DataFrame(rows2)
    same.to_csv(RES / "same_mean30.csv", index=False)

    # 例のアプリ（p=2%、平均30行）
    p0 = 0.02
    mo0 = mo_for_mean(p0)
    x, long_ = draw(rng, 20000, p0, mo0)
    part = rng.choice(list("ABCDEFGH"), size=len(x))
    pd.DataFrame({"function_id": [f"fn{i:05d}" for i in range(len(x))], "part": part, "lines": x,
                  "kind": np.where(long_, "long", "ordinary")}).to_csv(DATA / "functions.csv", index=False)
    s0 = stats(x)
    xo = x[~long_]
    ex = {"n": int(len(x)), "n_long": int(long_.sum()), "mean": r(s0["mean"]), "median": r(s0["median"], 1),
          "mean_without_long": r(xo.mean()), "median_without_long": r(float(np.median(xo)), 1),
          "over100_pct": r(s0["over"]), "over100_reading_pct": r(read100),
          "over60_pct": r((x > 60).mean() * 100), "over200_pct": r((x > 200).mean() * 100),
          "over200_expected_count_reading": r(reading_over(30.0, SO, 200) / 100 * len(x), 1), "over200_count": int((x > 200).sum()),
          "lines_in_over100_pct": r(s0["lines_over"]), "below_mean_pct": r((x < 30).mean() * 100),
          "over100_from_ordinary": int((xo > 100).sum()), "over100_from_long": int((x[long_] > 100).sum()),
          "long_share_of_lines_pct": r(x[long_].sum() / x.sum() * 100), "ordinary_median_formula": r(mo0),
          "max": int(x.max()),
          "within_20_40_pct": r(((x >= 20) & (x <= 40)).mean() * 100)}
    pm = pd.DataFrame({"part": part, "x": x}).groupby("part")["x"].agg(["mean", "median", "size"])
    pm["over100_pct"] = pd.DataFrame({"part": part, "o": x > 100}).groupby("part")["o"].mean() * 100
    pm = pm.reset_index().rename(columns={"size": "n_functions"})
    pm["mean"] = pm["mean"].map(r); pm["over100_pct"] = pm["over100_pct"].map(r)
    pm.to_csv(RES / "example_by_part.csv", index=False)
    ex["part_mean_range"] = [r(pm["mean"].min()), r(pm["mean"].max())]
    ex["part_over100_range"] = [r(pm["over100_pct"].min()), r(pm["over100_pct"].max())]

    # 確かめ：27通り
    grid = []
    for so in [0.5, 0.7, 0.9]:
        for lmed in [200.0, 400.0, 800.0]:
            for t in [60, 100, 200]:
                mo = mo_for_mean(p0, so=so, lmed=lmed)
                f = mix(p0, mo, so=so, lmed=lmed, t=t)
                rd = reading_over(30.0, so, t)
                grid.append({"ordinary_spread": so, "long_median": int(lmed), "threshold": t, "ordinary_median": r(mo),
                             "median": r(f["median"]), "over_true_pct": r(f["over"]), "over_reading_pct": r(rd),
                             "true_div_reading": r(f["over"] / rd, 3) if rd > 0 else None,
                             "lines_in_over_pct": r(f["lines_over"])})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    g100 = grid[grid.threshold == 100]

    def rg(d, c):
        return [r(d[c].min(), 3), r(d[c].max(), 3)]
    gs = {"true_div_reading_all": rg(grid, "true_div_reading"),
          "true_div_reading_t100": rg(g100, "true_div_reading"),
          "over_true_t100": rg(g100, "over_true_pct"), "over_reading_t100": rg(g100, "over_reading_pct"),
          "median_range": rg(grid, "median"), "lines_in_over_t100": rg(g100, "lines_in_over_pct"),
          "n_true_gt_reading": int((grid["over_true_pct"] > grid["over_reading_pct"]).sum()),
          "by_threshold": {str(t): rg(grid[grid.threshold == t], "true_div_reading") for t in [60, 100, 200]}}
    out = {"fixed_ordinary": rows1, "same_mean30": rows2, "example_p2": ex, "grid_summary": gs,
           "reading_over100_pct": r(read100)}
    with open(RES / "a1516_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    # 図1：ふつうの関数を固定して、長い関数をまぜる
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = fixed["long_share_pct"]
    ax.plot(xs, fixed["mean_formula"], "-o", color=ORANGE, label="平均（式）")
    ax.plot(xs, fixed["median_formula"], "-o", color=BLUE, label="真ん中（式）")
    for xv, yv in zip(xs, fixed["mean_formula"]):
        ax.text(xv, yv + 1.2, f"{yv}", ha="center", fontsize=9, color=ORANGE)
    for xv, yv in zip(xs, fixed["median_formula"]):
        ax.text(xv, yv - 3.2, f"{yv}", ha="center", fontsize=9, color=BLUE)
    ax.set_ylim(0, fixed["mean_formula"].max() * 1.15)
    ax.set_xlabel("とても長い関数のまざる割合（%）"); ax.set_ylabel("関数の長さ（行）")
    ax.set_title("ふつうの関数は同じまま。長い関数が2%まざると平均は"
                 f"{fixed.loc[0,'mean_formula']}→{fixed.loc[3,'mean_formula']}行", fontsize=11.5)
    ax.legend(frameon=False)
    save(fig, "a1516_mix_mean.png", SRC)

    # 図2：平均30行にそろえたとき、線ごとの本当の割合と読み
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axs[0]
    b2 = same.iloc[3]
    tv = [b2["over60_true_pct"], b2["over100_true_pct"], b2["over200_true_pct"]]
    rv = [b2["over60_reading_pct"], b2["over100_reading_pct"], b2["over200_reading_pct"]]
    xi = np.arange(3)
    ax.bar(xi - 0.2, tv, 0.4, color=BLUE, label="本当の割合（式）")
    ax.bar(xi + 0.2, rv, 0.4, color=GRAY, label="「1つの山で平均30行」と見た読み")
    for i_ in range(3):
        ax.text(i_ - 0.2, tv[i_], f"{tv[i_]}", ha="center", va="bottom", fontsize=9)
        ax.text(i_ + 0.2, rv[i_], f"{rv[i_]}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xi); ax.set_xticklabels(["60行を超える", "100行を超える", "200行を超える"])
    ax.set_ylim(0, max(tv + rv) * 1.2); ax.set_ylabel("関数の割合（%）")
    ax.set_title("長い関数2%・平均30行", fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axs[1]
    xi = np.arange(len(same))
    ax.bar(xi - 0.2, same["over200_true_pct"], 0.4, color=BLUE, label="本当の割合（式）")
    ax.bar(xi + 0.2, same["over200_reading_pct"], 0.4, color=GRAY, label="読み")
    for i_, v in enumerate(same["over200_true_pct"]):
        ax.text(i_ - 0.2, v, f"{v}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xi); ax.set_xticklabels([f"{v}%" for v in same["long_share_pct"]])
    ax.set_ylim(0, same["over200_true_pct"].max() * 1.2)
    ax.set_xlabel("とても長い関数のまざる割合（どれも平均30行）"); ax.set_ylabel("200行を超える関数の割合（%）")
    ax.set_title(f"200行を超える割合（読みはどれも{same['over200_reading_pct'].iloc[0]}%）", fontsize=11)
    fig.tight_layout()
    save(fig, "a1516_same_mean30.png", SRC)

    # 図3：例のアプリの長さの分布
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bins = np.unique(np.round(np.logspace(0, np.log10(x.max() + 2), 22))) + 0.5
    ax.hist(x[~long_], bins=bins, color=BLUE, label="ふつうの関数")
    ax.hist(x[long_], bins=bins, color=ORANGE, label="とても長い関数")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1000"])
    ax.axvline(s0["mean"], color=INK, lw=1.2, ls="--"); ax.text(s0["mean"] * 1.05, ax.get_ylim()[1] * 0.9, f"平均 {ex['mean']}行", fontsize=9)
    ax.axvline(s0["median"], color=INK, lw=1.2, ls=":"); ax.text(s0["median"] * 0.95, ax.get_ylim()[1] * 0.8, f"真ん中 {ex['median']}行", fontsize=9, ha="right")
    ax.set_xlabel("関数の長さ（行、対数の目盛り）"); ax.set_ylabel("関数の数")
    ax.set_title(f"例のアプリ（20,000個、長い関数2%）：平均より短い関数が{ex['below_mean_pct']}%", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a1516_example_hist.png", SRC)

    print(fixed.to_string()); print(same.to_string()); print(json.dumps(ex, ensure_ascii=False)); print(json.dumps(gs, ensure_ascii=False))
    print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
