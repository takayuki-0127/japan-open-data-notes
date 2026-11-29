"""A1632 1/100 の図から長さを読むと、図の上の 0.3mm の読みの誤差と、コピーで少し縮んだ図の縮みは、
面積でそれぞれ何倍に効き、区画の大きさでどれだけ違うのか。
企画70の共通の場（区画群A：架空の展示会の区画40個、床B：架空の店の L 字の床 96㎡）。seed 1632"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1632
SRC = "出典：架空の展示会の区画40個と架空の店の床（作成者が置いた本当の寸法と、図の読みの誤差・縮みの乱数、seed 1632）"
SCALE = 100          # 1/100
READ_SD = 0.3        # 図の上の読みの誤差（mm）
SHRINK = 0.98        # コピーの縮み（長さの倍率、縦横とも）
BAR_M = 10.0         # 図の端の縮尺の棒（本当の 10m、図の上 100mm）
N_REP = 200_000
N_REP_TOT = 50_000
N_REP_ROB = 50_000
rng = np.random.default_rng(SEED)


def make_booths(rng):
    w = rng.integers(30, 61, 40) / 10.0   # 間口 3.0〜6.0m（0.1m 刻み）
    d = rng.integers(30, 41, 40) / 10.0   # 奥行き 3.0〜4.0m（0.1m 刻み）
    return pd.DataFrame({"booth": [f"A{i:02d}" for i in range(1, 41)], "width_m": w, "depth_m": d,
                         "area_m2": np.round(w * d, 4)})


def read_len(L_m, rng, n, shrink=1.0, read_sd=READ_SD, scale=SCALE):
    """本当の長さ L_m（m）を図の上で読み、縮みを知らずに m へ戻した値"""
    on_paper = L_m * 1000.0 / scale * shrink               # mm
    r = on_paper + rng.normal(0.0, read_sd, n) if read_sd > 0 else np.full(n, on_paper)
    return r * scale / 1000.0


def bar_factor(rng, n, shrink, read_sd=READ_SD, scale=SCALE):
    """縮尺の棒（本当の 10m）を読み、図の縮みを見込んだ倍率（読み÷本当の図の長さ）"""
    r = read_len(BAR_M, rng, n, shrink, read_sd, scale)
    return r / BAR_M


def rect_area(W, D, rng, n, shrink=(1.0, 1.0), read_sd=READ_SD, scale=SCALE, bar=False):
    w = read_len(W, rng, n, shrink[0], read_sd, scale)
    d = read_len(D, rng, n, shrink[1], read_sd, scale)
    if bar:   # 縮尺の棒は横向きに置かれていると読んだ（横の縮みだけを拾う）
        f = bar_factor(rng, n, shrink[0], read_sd, scale)
        w, d = w / f, d / f
    return w * d


def floorB_area(rng, n, shrink=(1.0, 1.0), read_sd=READ_SD, scale=SCALE, bar=False):
    a = read_len(12.0, rng, n, shrink[0], read_sd, scale)
    b = read_len(9.0, rng, n, shrink[1], read_sd, scale)
    c = read_len(4.0, rng, n, shrink[0], read_sd, scale)
    e = read_len(3.0, rng, n, shrink[1], read_sd, scale)
    if bar:
        f = bar_factor(rng, n, shrink[0], read_sd, scale)
        a, b, c, e = a / f, b / f, c / f, e / f
    return a * b - c * e


def total_area(bo, rng, n, shrink=(1.0, 1.0), read_sd=READ_SD, scale=SCALE, bar=False):
    tot = np.zeros(n)
    f = bar_factor(rng, n, shrink[0], read_sd, scale) if bar else 1.0   # 1枚の図に棒は1本：全区画に共通
    for W, D in zip(bo.width_m, bo.depth_m):
        w = read_len(W, rng, n, shrink[0], read_sd, scale) / f
        d = read_len(D, rng, n, shrink[1], read_sd, scale) / f
        tot += w * d
    return tot


def summ(est, true):
    e = (est / true - 1.0) * 100.0
    return {"mean_pct": round(float(e.mean()), 4), "sd_pct": round(float(e.std()), 4),
            "p10_pct": round(float(np.quantile(e, .1)), 4), "p90_pct": round(float(np.quantile(e, .9)), 4),
            "over1pct_share_pct": round(float((np.abs(e) > 1.0).mean() * 100), 3)}


def main():
    bo = make_booths(rng)
    bo.to_csv(DATA / "booths.csv", index=False)
    TOT = float((bo.width_m * bo.depth_m).sum())
    sig_real = READ_SD * SCALE / 1000.0   # 読みの誤差を本当の長さに直した値（m）

    # 1) 代表の大きさ：3m×3m・6m×4m・床B（96㎡）・区画40個の合計
    cases = [("読みの誤差だけ", (1.0, 1.0), READ_SD, False),
             ("縮みだけ（98%）", (SHRINK, SHRINK), 0.0, False),
             ("読みの誤差と縮み", (SHRINK, SHRINK), READ_SD, False),
             ("読みの誤差と縮み、縮尺の棒で割り戻す", (SHRINK, SHRINK), READ_SD, True)]
    targets = [("区画 3m×3m（9㎡）", 9.0), ("区画 6m×4m（24㎡）", 24.0), ("床B（L字 96㎡）", 96.0),
               ("区画40個の合計", TOT)]
    rows = []
    for cname, sh, rsd, bar in cases:
        for tname, true in targets:
            n = N_REP_TOT if tname == "区画40個の合計" else N_REP
            if tname.startswith("区画 3m"):
                est = rect_area(3.0, 3.0, rng, n, sh, rsd, SCALE, bar)
            elif tname.startswith("区画 6m"):
                est = rect_area(6.0, 4.0, rng, n, sh, rsd, SCALE, bar)
            elif tname.startswith("床B"):
                est = floorB_area(rng, n, sh, rsd, SCALE, bar)
            else:
                est = total_area(bo, rng, n, sh, rsd, SCALE, bar)
            rows.append({"case": cname, "target": tname, "true_m2": round(true, 4), **summ(est, true)})
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(RES / "main_cases.csv", index=False)

    # 式の値（読みの誤差：小さい誤差の近似。縮み：長さの倍率の2乗）
    def f_rect(W, D):
        return 100 * sig_real * np.sqrt(1 / W ** 2 + 1 / D ** 2)
    fB = 100 * sig_real * np.sqrt((9 ** 2 + 12 ** 2 + 3 ** 2 + 4 ** 2)) / 96.0
    fT = 100 * sig_real * np.sqrt(((bo.width_m ** 2) + (bo.depth_m ** 2)).sum()) / TOT
    formula = {"read_sd_real_m": round(sig_real, 4),
               "shrink_area_pct": round((SHRINK ** 2 - 1) * 100, 4),
               "shrink_area_over_length": round((1 - SHRINK ** 2) / (1 - SHRINK), 4),
               "read_area_sd_pct": {"3x3": round(float(f_rect(3, 3)), 4), "6x4": round(float(f_rect(6, 4)), 4),
                                    "floorB": round(float(fB), 4), "total40": round(float(fT), 4)},
               "read_len_sd_pct": {"3m": round(100 * sig_real / 3, 4), "4m": round(100 * sig_real / 4, 4),
                                   "6m": round(100 * sig_real / 6, 4), "12m": round(100 * sig_real / 12, 4)},
               "read_area_over_len_square": round(float(np.sqrt(2)), 4),
               "bar_read_sd_pct": round(100 * READ_SD / (BAR_M * 1000 / SCALE * SHRINK), 4),
               "shrink_area_pct_by_s": {str(s): round((s ** 2 - 1) * 100, 4) for s in [0.99, 0.98, 0.97, 0.95]},
               "bar_area_sd_pct_approx": round(2 * 100 * READ_SD / (BAR_M * 1000 / SCALE * SHRINK), 4)}

    # 2) 40個の区画ごと（読みの誤差だけ・縮みだけ）
    per = []
    for b, W, D in zip(bo.booth, bo.width_m, bo.depth_m):
        e1 = summ(rect_area(W, D, rng, 50_000, (1.0, 1.0), READ_SD), W * D)
        e2 = summ(rect_area(W, D, rng, 10, (SHRINK, SHRINK), 0.0), W * D)
        per.append({"booth": b, "width_m": W, "depth_m": D, "area_m2": round(W * D, 4),
                    "read_sd_pct": e1["sd_pct"], "read_formula_sd_pct": round(float(f_rect(W, D)), 4),
                    "read_over1pct_share_pct": e1["over1pct_share_pct"], "shrink_pct": e2["mean_pct"]})
    per = pd.DataFrame(per)
    per.to_csv(RES / "per_booth.csv", index=False)

    # 3) 確かめ：縮み4通り×読みの誤差3通り×縮尺3通り（36通り）＋縦横の縮みが違う2通り
    rob = []
    for s in [0.99, 0.98, 0.97, 0.95]:
        for rsd in [0.2, 0.3, 0.5]:
            for sc in [50, 100, 200]:
                r33 = summ(rect_area(3.0, 3.0, rng, N_REP_ROB, (s, s), rsd, sc), 9.0)
                r64 = summ(rect_area(6.0, 4.0, rng, N_REP_ROB, (s, s), rsd, sc), 24.0)
                rB = summ(floorB_area(rng, N_REP_ROB, (s, s), rsd, sc), 96.0)
                rob.append({"shrink": s, "read_sd_mm": rsd, "scale": f"1/{sc}",
                            "b33_mean_pct": r33["mean_pct"], "b33_sd_pct": r33["sd_pct"],
                            "b64_mean_pct": r64["mean_pct"], "b64_sd_pct": r64["sd_pct"],
                            "floorB_mean_pct": rB["mean_pct"], "floorB_sd_pct": rB["sd_pct"]})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)
    aniso = []
    for sh in [(0.98, 0.99), (0.99, 0.98)]:
        for bar in [False, True]:
            r33 = summ(rect_area(3.0, 3.0, rng, N_REP_ROB, sh, READ_SD, SCALE, bar), 9.0)
            rT = summ(total_area(bo, rng, 20_000, sh, READ_SD, SCALE, bar), TOT)
            aniso.append({"shrink_w": sh[0], "shrink_d": sh[1], "bar": bar,
                          "b33_mean_pct": r33["mean_pct"], "b33_sd_pct": r33["sd_pct"],
                          "total_mean_pct": rT["mean_pct"], "total_sd_pct": rT["sd_pct"]})
    aniso = pd.DataFrame(aniso)
    aniso.to_csv(RES / "robust_aniso.csv", index=False)

    # 1回分の読み（data）
    one = bo.copy()
    one["read_width_m"] = np.round([read_len(W, rng, 1, SHRINK)[0] for W in bo.width_m], 4)
    one["read_depth_m"] = np.round([read_len(D, rng, 1, SHRINK)[0] for D in bo.depth_m], 4)
    one["read_area_m2"] = np.round(one.read_width_m * one.read_depth_m, 4)
    one["err_pct"] = np.round((one.read_area_m2 / one.area_m2 - 1) * 100, 4)
    one.to_csv(DATA / "readings_one_copy98.csv", index=False)

    rsum = rob[["b33_mean_pct", "b33_sd_pct", "b64_sd_pct", "floorB_sd_pct"]]
    out = {"booths": {"n": 40, "total_m2": round(TOT, 4), "area_min": float(bo.area_m2.min()),
                      "area_max": float(bo.area_m2.max()), "area_median": float(bo.area_m2.median())},
           "formula": formula, "main": rows,
           "per_booth": {"read_sd_min_pct": float(per.read_sd_pct.min()), "read_sd_max_pct": float(per.read_sd_pct.max()),
                         "read_sd_max_booth": per.loc[per.read_sd_pct.idxmax(), "booth"],
                         "read_sd_min_booth": per.loc[per.read_sd_pct.idxmin(), "booth"],
                         "max_abs_diff_vs_formula": round(float((per.read_sd_pct - per.read_formula_sd_pct).abs().max()), 4),
                         "shrink_pct_all": sorted(set(per.shrink_pct.round(4)))},
           "robust": {"b33_sd_range_pct": [float(rsum.b33_sd_pct.min()), float(rsum.b33_sd_pct.max())],
                      "b64_sd_range_pct": [float(rsum.b64_sd_pct.min()), float(rsum.b64_sd_pct.max())],
                      "floorB_sd_range_pct": [float(rsum.floorB_sd_pct.min()), float(rsum.floorB_sd_pct.max())],
                      "shrink_mean_by_s_b33": {str(s): float(rob[rob.shrink == s].b33_mean_pct.mean().round(4)) for s in [0.99, 0.98, 0.97, 0.95]}},
           "one_copy": {"err_min_pct": float(one.err_pct.min()), "err_max_pct": float(one.err_pct.max()),
                        "err_mean_pct": round(float(one.err_pct.mean()), 4)},
           }

    # 図1：区画ごとの読みの誤差（標準偏差）と縮みのずれ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(per.area_m2, per.read_sd_pct, color=BLUE, s=22, label="読みの誤差 0.3mm だけ：面積の誤差の標準偏差（%）")
    ax.scatter(per.area_m2, -per.shrink_pct, color=ORANGE, s=22, marker="s", label="縮み98%だけ：面積が小さく出る分（%）")
    ax.set_ylim(0, 4.5); ax.set_xlim(0, 26)
    ax.set_xlabel("区画の本当の面積（㎡）"); ax.set_ylabel("面積の誤差（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("縮みは区画の大きさによらず3.96%小さく、読みの誤差は小さい区画ほど大きい", fontsize=11.5)
    save(fig, "a1632_per_booth.png", SRC)

    # 図2：代表の大きさごとの面積の誤差（平均と10〜90%）
    fig, axs = plt.subplots(1, 4, figsize=(9.6, 4.0), sharey=True)
    cols = [BLUE, ORANGE, INK, GREEN]
    for ax, (tname, _) in zip(axs, targets):
        g = main_tab[main_tab.target == tname].reset_index(drop=True)
        for i, r in g.iterrows():
            ax.plot([i, i], [r.p10_pct, r.p90_pct], color=cols[i], lw=3)
            ax.plot(i, r.mean_pct, "o", color=cols[i])
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set_xticks(range(4)); ax.set_xticklabels(["読み", "縮み", "両方", "棒で\n割り戻す"], fontsize=8.5)
        ax.set_title(tname, fontsize=9.5)
    axs[0].set_ylabel("面積の誤差（%、点は平均・線は10〜90%）")
    fig.suptitle("縮みは合計しても残り、読みの誤差は合計すると打ち消し合う", fontsize=12)
    save(fig, "a1632_cases.png", SRC)

    # 図3：確かめ（縮尺と読みの誤差で、3m×3m の面積の誤差の標準偏差）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sub = rob[rob.shrink == 0.98]
    for rsd, c in zip([0.2, 0.3, 0.5], [LIGHT, BLUE, INK]):
        g = sub[sub.read_sd_mm == rsd]
        ax.plot(range(3), g.b33_sd_pct, "o-", color=c, label=f"読みの誤差 {rsd}mm")
    for s, ls in zip([0.99, 0.98, 0.97, 0.95], [":", "--", "-.", "-"]):
        ax.axhline(-(s ** 2 - 1) * 100, color=ORANGE, lw=1, ls=ls)
        ax.text(2.78, -(s ** 2 - 1) * 100 + 0.08, f"縮み{int(round(s*100))}%：面積{-(s**2-1)*100:.2f}%小さい", color=ORANGE, fontsize=8, va="bottom", ha="right")
    ax.set_xticks(range(3)); ax.set_xticklabels(["1/50", "1/100", "1/200"]); ax.set_xlim(-0.2, 2.8)
    ax.set_ylim(0, 11); ax.set_xlabel("図の縮尺"); ax.set_ylabel("3m×3m の区画の面積の誤差（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, 0.86))
    ax.set_title("読みの誤差の標準偏差（線）と、縮みで小さく出る分（橙の横線）", fontsize=11.5)
    save(fig, "a1632_robust.png", SRC)

    json.dump(out, open(RES / "a1632_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
    print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
