"""2558 試験の本数を5本から30本に増やすと、10cmの平均の強さの見込みの振れは何分の1に縮むのに、10mの糸の強さの見込みの外れはどれだけしか縮まないのか？（糸の強さ）

企画147の共通の場（場の種2553）。10cm の100万片から n 本（5・30）を復元抽出で選ぶ（default_rng(2558)、2,000回）。
振れ＝n 本の平均の標準偏差。10m の見込みの外れ＝n 本の平均をそのまま10m の強さと見込んだときの、
10m の本当の平均からの外れの2乗平均の平方根（片寄り＝外れの平均、と振れに分けられる：外れ²＝片寄り²＋振れ²）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, q_inv, FIELD_EXPECTED, USE_LENGTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2558）。企画147の共通の場、乱数 seed 2553、試験の片を選ぶ乱数 seed 2558"
R = 2000
NS_MAIN = (5, 30)
NS_MORE = (10, 15, 20, 25)


def draw(rng, flat, n, reps):
    return flat[rng.integers(0, flat.size, (reps, n))].mean(axis=1)


def summ(m, true_test, true_use):
    err = m - true_use
    return {"mean_of_means": float(m.mean()), "spread_sd": float(m.std()),
            "rmse_vs_10m": float(np.sqrt((err ** 2).mean())), "bias_vs_10m": float(err.mean()),
            "rmse_vs_test_mean": float(np.sqrt(((m - true_test) ** 2).mean())),
            "q10": float(q_inv(m, 0.1)), "q90": float(q_inv(m, 0.9))}


def pair_stats(d5, d30, sd_pop, n5=5, n30=30):
    return {"n5": d5, "n30": d30,
            "spread_shrink_times": d5["spread_sd"] / d30["spread_sd"],
            "formula_spread_n5": sd_pop / np.sqrt(n5), "formula_spread_n30": sd_pop / np.sqrt(n30),
            "formula_shrink_times": float(np.sqrt(n30 / n5)),
            "rmse_shrink_pct": (1 - d30["rmse_vs_10m"] / d5["rmse_vs_10m"]) * 100,
            "rmse_shrink_times": d5["rmse_vs_10m"] / d30["rmse_vs_10m"]}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    flat10 = pieces(S, 10).ravel().copy()
    flat1m = pieces(S, 100).ravel().copy()
    t10m = pieces(S, USE_LENGTH)[:, 0].copy()
    del F, S
    true10, true1m, true10m = float(flat10.mean()), float(flat1m.mean()), float(t10m.mean())
    sd10, sd1m = float(flat10.std()), float(flat1m.std())

    # ---- 主な比べ：10cm、5本→30本（同じ rng で 5・30 の順に引き、続けて10・15・20・25 を引く） ----
    rng = np.random.default_rng(2558)
    draws = {}
    for n in NS_MAIN + NS_MORE:
        draws[n] = draw(rng, flat10, n, R)
    d = {n: summ(draws[n], true10, true10m) for n in draws}
    main_res = pair_stats(d[5], d[30], sd10)
    main_res.update({"true_10cm_mean": true10, "true_10m_mean": true10m, "sd_10cm_pieces": sd10,
                     "length_bias_10cm_minus_10m": true10 - true10m})
    # 式：外れ²＝（10cm の平均−10m の平均）²＋片の標準偏差²÷本数
    fr5 = float(np.sqrt((true10 - true10m) ** 2 + sd10 ** 2 / 5)); fr30 = float(np.sqrt((true10 - true10m) ** 2 + sd10 ** 2 / 30))
    main_res.update({"formula_rmse_n5": fr5, "formula_rmse_n30": fr30, "formula_rmse_shrink_pct": (1 - fr30 / fr5) * 100})
    out["main"] = main_res
    out["by_n_10cm"] = [{"n": n, **d[n], "formula_spread": sd10 / np.sqrt(n)} for n in sorted(d)]
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []
    rob.append({"variant": "10cm・2,000回（主な比べ）", **_row(main_res, true10m)})
    rng = np.random.default_rng(2558)
    a = summ(draw(rng, flat1m, 5, R), true1m, true10m); b = summ(draw(rng, flat1m, 30, R), true1m, true10m)
    r1m = pair_stats(a, b, sd1m); r1m.update({"true_test_mean": true1m, "sd_test_pieces": sd1m})
    out["robust_1m"] = r1m
    rob.append({"variant": "試験の長さ1m・2,000回", **_row(r1m, true10m)})
    rng = np.random.default_rng(2558)
    a = summ(draw(rng, flat10, 5, 5000), true10, true10m); b = summ(draw(rng, flat10, 30, 5000), true10, true10m)
    r5k = pair_stats(a, b, sd10)
    out["robust_5000"] = r5k
    rob.append({"variant": "10cm・5,000回", **_row(r5k, true10m)})
    for k in range(1, 6):
        G = make_field(seed=2558 * 100 + k)
        f10 = pieces(G["S"], 10).ravel().copy(); g10m = float(pieces(G["S"], USE_LENGTH).mean())
        del G
        rng = np.random.default_rng(2558)
        a = summ(draw(rng, f10, 5, R), float(f10.mean()), g10m); b = summ(draw(rng, f10, 30, R), float(f10.mean()), g10m)
        rr = pair_stats(a, b, float(f10.std()))
        rob.append({"variant": f"場を作り直す seed {2558 * 100 + k}", **_row(rr, g10m)})
        del f10
        print("seed", k, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2558_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_n_10cm.csv", [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()}
                                  for r in out["by_n_10cm"]])
    with open(DATA / "runs_means_10cm.csv", "w", encoding="utf-8") as f:
        f.write("run,mean_n5,mean_n30\n")
        for i in range(R):
            f.write(f"{i + 1},{draws[5][i]:.6f},{draws[30][i]:.6f}\n")

    # ---- 図1：本数と振れ・外れ ----
    ns = sorted(d)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]
    ax.plot(ns, [d[n]["spread_sd"] for n in ns], "o-", color=BLUE, lw=2, label="10cm の平均の振れ（2,000回）")
    ax.plot(ns, [sd10 / np.sqrt(n) for n in ns], "--", color=INK, lw=1, label="式：片の標準偏差÷√本数")
    ax.set_ylim(0, 5); ax.set_xticks(ns)
    ax.set_xlabel("試験の本数"); ax.set_ylabel("振れ（平均の標準偏差）")
    ax.set_title("振れは本数とともに縮む", fontsize=12); ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    ax.plot(ns, [d[n]["rmse_vs_10m"] for n in ns], "o-", color=ORANGE, lw=2, label="10m の見込みの外れ（2,000回）")
    ax.axhline(true10 - true10m, color=GRAY, lw=1, ls="--", label=f"長さの違いの片寄り {true10 - true10m:.2f}")
    ax.set_ylim(0, 60); ax.set_xticks(ns)
    ax.set_xlabel("試験の本数"); ax.set_ylabel("外れ（2乗平均の平方根）")
    ax.set_title("10m の見込みの外れはほとんど縮まない", fontsize=12); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "a2558_by_n.png", SRC + "。10cm の100万片から復元抽出")

    # ---- 図2：2,000回の平均の分かれ方と10m の本当の平均 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    bins = np.arange(30, 101, 1.0)
    ax.hist(draws[5], bins=bins, color=LIGHT, label="5本の平均")
    ax.hist(draws[30], bins=bins, color=BLUE, alpha=0.85, label="30本の平均")
    ax.axvline(true10m, color=ORANGE, lw=2)
    ax.text(true10m + 1, ax.get_ylim()[1] * 0.9, f"10m の糸の\n本当の平均 {true10m:.3f}", color=ORANGE, fontsize=9, va="top")
    ax.axvline(true10, color=INK, lw=1, ls="--")
    ax.text(true10 - 1, ax.get_ylim()[1] * 0.9, f"10cm の片の\n平均 {true10:.3f}", color=INK, fontsize=9, va="top", ha="right")
    ax.set_xlim(30, 100)
    ax.set_xlabel("選んだ本数の切れる力の平均（10cm の片）"); ax.set_ylabel("回の数（2,000回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="center left")
    ax.set_title("30本にすると山は細くなるが、10m の平均からは離れたまま")
    save(fig, "a2558_hist_means.png", SRC)

    # ---- 図3：外れを片寄りと振れに分ける ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    cases = [("10cm・5本", main_res["n5"]), ("10cm・30本", main_res["n30"]), ("1m・5本", r1m["n5"]), ("1m・30本", r1m["n30"])]
    x = np.arange(len(cases))
    bias = [abs(c["bias_vs_10m"]) for _, c in cases]
    spr = [c["spread_sd"] for _, c in cases]
    rm = [c["rmse_vs_10m"] for _, c in cases]
    w = 0.26
    ax.bar(x - w, bias, w, color=GRAY, label="片寄り（外れの平均）")
    ax.bar(x, spr, w, color=BLUE, label="振れ（平均の標準偏差）")
    ax.bar(x + w, rm, w, color=ORANGE, label="外れ（2乗平均の平方根）")
    for i in range(len(cases)):
        for xo, v in ((-w, bias[i]), (0, spr[i]), (w, rm[i])):
            ax.text(x[i] + xo, v + 0.8, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([c for c, _ in cases])
    ax.set_ylim(0, 62); ax.set_ylabel("10m の本当の平均からの外れ")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("外れのほとんどは長さの違いの片寄り")
    save(fig, "a2558_bias_spread.png", SRC + "。外れ²＝片寄り²＋振れ²")
    print("done", round(time.time() - t0, 1))


def _row(r, t10m):
    return {"spread_n5": r["n5"]["spread_sd"], "spread_n30": r["n30"]["spread_sd"], "spread_shrink_times": r["spread_shrink_times"],
            "rmse_n5": r["n5"]["rmse_vs_10m"], "rmse_n30": r["n30"]["rmse_vs_10m"], "rmse_shrink_pct": r["rmse_shrink_pct"],
            "bias_n5": r["n5"]["bias_vs_10m"], "bias_n30": r["n30"]["bias_vs_10m"], "true_10m_mean": t10m}


if __name__ == "__main__":
    main()
