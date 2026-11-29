"""1373 「過去10年で最高」と「過去最高」では、20年目までに出る回数がどれだけ違うのか？（架空のデータ）

作成者が置いた架空の催しの年の来場者数。毎年の来場者数は、平均8,000人・標準偏差600人の正規分布から
毎年べつべつに引く（力が同じ＝毎年同じ分布。小数のまま比べ、同じ値は出ないと置く）。
「過去w年で最高」：その年を含む直近w年の中でいちばん多い（前のw−1年すべてを上回る）。
前の年がw−1年に満たないうちは、ある年すべてと比べる（その間は過去最高と同じ）。
「過去最高」：それまでのすべての年を上回る。
数える年：①記録が1年目から始まる場合の2〜20年目（19年）、②数え始める前に30年分の記録がある場合の
31〜50年目（20年）。
式：t年目（前の年が t−1年）に「過去w年で最高」が出る確率は 1/min(t, w)。過去最高は 1/t。
確かめ：伸びの流れ（毎年 標準偏差の0〜0.5倍）、前の年に引っぱられる度合い（0・0.5・0.8）、分布の形3通り。seed 1373
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1373
SRC = "架空の催しの年の来場者数（作成者が置いた分布からの乱数、seed 1373）"
MU, SD, R = 8000.0, 600.0, 100_000
TMAX = 50
WINDOWS = [3, 5, 10, 0]  # 0＝過去最高（すべての年）
WNAME = {3: "過去3年で最高", 5: "過去5年で最高", 10: "過去10年で最高", 0: "過去最高"}
CASES = {"start1": ("記録が1年目から（2〜20年目）", 2, 20), "prior30": ("前に30年分の記録（31〜50年目）", 31, 50)}
TRENDS = [0.0, 0.05, 0.1, 0.25, 0.5]


def noise(rng, shape, size):
    if shape == "normal":
        return rng.standard_normal(size)
    if shape == "skew":
        s = 0.8
        x = rng.lognormal(0.0, s, size)
        return (x - np.exp(s * s / 2)) / np.sqrt((np.exp(s * s) - 1) * np.exp(s * s))
    if shape == "flat":
        return (rng.random(size) - 0.5) * np.sqrt(12)


def series(rng, r, t=TMAX, trend=0.0, phi=0.0, shape="normal"):
    z = noise(rng, shape, (r, t))
    if phi > 0:
        a = np.sqrt(1 - phi * phi)
        for j in range(1, t):
            z[:, j] = phi * z[:, j - 1] + a * z[:, j]
    return MU + SD * (z + trend * np.arange(1, t + 1))


def flags(x, w):
    """(r×T) 各年が「過去w年で最高」か。1年目は比べる年がないので False"""
    r, t = x.shape
    f = np.zeros((r, t), bool)
    run = np.maximum.accumulate(x, axis=1)
    for j in range(1, t):
        if w == 0 or j < w:
            f[:, j] = x[:, j] > run[:, j - 1]
        else:
            f[:, j] = x[:, j] > x[:, j - w + 1:j].max(1)
    return f


def formula(w, a, b):
    return sum(1.0 / (t if (w == 0 or t < w) else w) for t in range(a, b + 1))


def count_rows(x, label_extra):
    rows = []
    fl = {w: flags(x, w) for w in WINDOWS}
    for key, (cname, a, b) in CASES.items():
        best = fl[0][:, a - 1:b].sum(1).mean()
        for w in WINDOWS:
            c = fl[w][:, a - 1:b].sum(1)
            rows.append({**label_extra, "case": key, "case_name": cname, "window": w, "name": WNAME[w],
                         "count_mean": round(float(c.mean()), 4), "formula_count": round(formula(w, a, b), 4),
                         "ratio_vs_alltime": round(float(c.mean() / best), 4),
                         "none_pct": round(float((c == 0).mean() * 100), 2)})
    return rows, fl


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {}
    x = series(rng, R)
    rows, fl = count_rows(x, {})
    main_df = pd.DataFrame(rows); main_df.to_csv(RES / "counts_windows.csv", index=False)
    out["counts_windows"] = rows

    # 過去10年で最高のうち、過去最高でもあった割合
    both = {}
    for key, (cname, a, b) in CASES.items():
        w10 = fl[10][:, a - 1:b]; al = fl[0][:, a - 1:b]
        both[key] = {"w10_total": int(w10.sum()), "also_alltime_share_pct": round(float((w10 & al).sum() / w10.sum() * 100), 2),
                     "w10_not_alltime_mean": round(float((w10 & ~al).sum(1).mean()), 4)}
    out["w10_also_alltime"] = both
    # 過去最高が一度も出ない確率の式：（数える年の前までの年数 a−1）÷（最後の年 b）
    out["formula_none_alltime_pct"] = {key: round(100 * (a - 1) / b, 2) for key, (cname, a, b) in CASES.items()}

    # 年ごとの出る割合（2〜50年目）
    by = []
    for j in range(1, TMAX):
        t = j + 1
        by.append({"year": t, "w10_pct": round(float(fl[10][:, j].mean() * 100), 2),
                   "alltime_pct": round(float(fl[0][:, j].mean() * 100), 2),
                   "formula_w10_pct": round(100 / min(t, 10), 2), "formula_alltime_pct": round(100 / t, 2)})
    byd = pd.DataFrame(by); byd.to_csv(RES / "rate_by_year.csv", index=False)
    out["rate_by_year"] = by

    # 別の読み方：前の10年すべてを上回る（11年の中で最高）
    alt = []
    for key, (cname, a, b) in CASES.items():
        f11 = flags(x, 11)[:, a - 1:b].sum(1)
        alt.append({"case": key, "window": 11, "count_mean": round(float(f11.mean()), 4), "formula_count": round(formula(11, a, b), 4)})
    out["alt_reading_prev10"] = alt

    # ---- 確かめ：伸びの流れ × 引っぱられる度合い ----
    grid = []
    for g in TRENDS:
        for phi in [0.0, 0.5, 0.8]:
            xs = series(rng, 20_000, trend=g, phi=phi)
            r_, _ = count_rows(xs, {"trend_sd": g, "carry": phi})
            grid += r_
    gd = pd.DataFrame(grid); gd.to_csv(RES / "grid_trend_carry.csv", index=False)
    out["grid_trend_carry"] = grid

    shp = []
    for key, name in [("normal", "正規（左右対称）"), ("skew", "右に裾の長い形"), ("flat", "平らな形")]:
        xs = series(rng, 40_000, shape=key)
        r_, _ = count_rows(xs, {"shape": key, "shape_name": name})
        shp += [r for r in r_ if r["window"] in (10, 0)]
    shd = pd.DataFrame(shp); shd.to_csv(RES / "shapes.csv", index=False)
    out["shapes"] = shp

    # ---- 例：架空の催し1つの50年 ----
    ex = series(np.random.default_rng(SEED + 1), 1)
    exf = {w: flags(ex, w)[0] for w in (10, 0)}
    exd = pd.DataFrame({"year": np.arange(1, TMAX + 1), "visitors": np.round(ex[0], 1),
                        "best_in_10yr": exf[10].astype(int), "best_ever": exf[0].astype(int)})
    exd.to_csv(DATA / "event_50years.csv", index=False)
    out["example"] = {key: {"w10": int(exd.best_in_10yr[a - 1:b].sum()), "alltime": int(exd.best_ever[a - 1:b].sum())}
                      for key, (cname, a, b) in CASES.items()}

    # ---- 図1：年ごとの割合 ----
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(byd.year, byd.formula_w10_pct, color=BLUE, lw=1.2, label="過去10年で最高（式）")
    ax.plot(byd.year, byd.w10_pct, "o", color=BLUE, ms=3)
    ax.plot(byd.year, byd.formula_alltime_pct, color=ORANGE, lw=1.2, label="過去最高（式）")
    ax.plot(byd.year, byd.alltime_pct, "o", color=ORANGE, ms=3)
    ax.axvspan(30.5, 50.5, color=LIGHT, alpha=.25, lw=0)
    ax.text(40.5, 51, "②で数える20年", ha="center", fontsize=9)
    ax.set_ylim(0, 55); ax.set_xlim(1, 51)
    ax.set_xlabel("年"); ax.set_ylabel("その年に出た割合（%）")
    ax.set_title("過去最高は年を追って出にくく、過去10年で最高は10%が続く")
    ax.legend(frameon=False, fontsize=9, loc="center", bbox_to_anchor=(0.45, 0.55))
    save(fig, "a1373_by_year.png", SRC + f"。線は式、点は乱数（{R:,}回）")

    # ---- 図2：回数（2つの場合 × 数える幅） ----
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    w_ = 0.38; xs_ = np.arange(len(WINDOWS))
    for i, (key, col) in enumerate([("start1", LIGHT), ("prior30", BLUE)]):
        d = main_df[main_df.case == key]
        ax.bar(xs_ + (i - 0.5) * w_, d.count_mean, width=w_, color=col, label=CASES[key][0])
        for xx, v in zip(xs_ + (i - 0.5) * w_, d.count_mean):
            ax.text(xx, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs_); ax.set_xticklabels([WNAME[w] for w in WINDOWS], fontsize=9.5)
    ax.set_ylim(0, main_df.count_mean.max() * 1.18)
    ax.set_ylabel("出た回数（平均）")
    ax.set_title("数える幅と、記録が始まってからの年数で回数が変わる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1373_counts.png", SRC + f"。{R:,}回")

    # ---- 図3：伸びの流れがあるときの比 ----
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    d = gd[(gd.carry == 0.0) & (gd.window == 10)]
    for key, col, mk in [("start1", GREEN, "o"), ("prior30", BLUE, "s")]:
        dd = d[d.case == key]
        ax.plot(dd.trend_sd, dd.ratio_vs_alltime, marker=mk, color=col, label=CASES[key][0])
    ax.axhline(1, color=GRAY, lw=.8, ls="--")
    ax.set_ylim(0, d.ratio_vs_alltime.max() * 1.15)
    ax.set_xlabel("伸びの流れ（1年あたり、標準偏差の何倍）"); ax.set_ylabel("過去10年で最高 ÷ 過去最高（回数の比）")
    ax.set_title("伸びの流れが強いと、2つの数え方の差は縮む")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1373_trend.png", SRC + "。前の年に引っぱられる度合い0。各2万回")

    (RES / "a1373_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(main_df.to_string()); print(both); print(alt); print(out["example"])
    print(gd[gd.window.isin([10, 0])].to_string()); print(shd.to_string())
    print("run_sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
