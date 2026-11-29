"""1614 年に何回か走った中のいちばん速い記録で順位を付けると、本当の速さが同じでも、記録会に多く出た人はどれだけ上に来るのか
企画68の共通の場：架空の地域の大人の記録会。参加者200人（番号1〜200だけ）。1,000mの本当のタイムは平均240秒・標準偏差25秒
（190〜330秒に収める。外れたら引き直す）。その日の調子の振れは1回ごとに標準偏差1.5%（タイム＝本当のタイム×(1＋振れ)）。
機械の時計は0.001秒まで、誤差なし。seed 1614
この場面で足したもの（作成者が置いた）：
- 1年に記録会が8回。人ごとに出る回数を1〜8回の一様の乱数で置く（どの回に出るかもでたらめ）。本当のタイムは1年の中で変わらない
- 年の順位：その人が1年に走った中のいちばん速い記録（年のベスト）の速い順
- 比べる相手：本当のタイムの順（正しい答え）、1年の最初に出た回の記録の順
1年を作り直して4,000回。確かめ：調子の振れ1.0%・2.5%、出る回数1〜4回・1〜12回（記録会の回数も同じだけ）、別の乱数
"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1614
N = 200
REPS = 4000
SRC = "出典：架空の記録会の参加者200人（作成者が置いた本当のタイムと調子の振れからの乱数、seed 1614）"


def r(v, k=3):
    return round(float(v), k)


def true_times(rng, n=N):
    t = rng.normal(240, 25, n)
    bad = (t < 190) | (t > 330)
    while bad.any():
        t[bad] = rng.normal(240, 25, bad.sum())
        bad = (t < 190) | (t > 330)
    return t


def emax(k):
    """標準正規の k 個の最大値の期待値（数値積分、式）"""
    x = np.linspace(-8, 8, 160001)
    phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.array([math.erf(v / math.sqrt(2)) for v in x[::100]]))
    Phi = np.interp(x, x[::100], Phi)
    f = x * k * phi * Phi ** (k - 1)
    return float(np.sum(f) * (x[1] - x[0]))


def rank_of(v):
    """小さいほど上。1始まりの順位"""
    o = np.argsort(v, axis=-1, kind="stable")
    rk = np.empty_like(o)
    np.put_along_axis(rk, o, np.arange(1, v.shape[-1] + 1)[None, :].repeat(v.shape[0], 0), axis=-1)
    return rk


def spearman(a, b):
    ra, rb = rank_of(a).astype(float), rank_of(b).astype(float)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return float(np.mean((ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))))


def sim(rng, reps=REPS, sd=0.015, kmax=8, probe=240.0):
    T = np.stack([true_times(rng) for _ in range(reps)])
    K = rng.integers(1, kmax + 1, (reps, N))
    Z = rng.normal(0, sd, (reps, N, kmax))
    runs = T[:, :, None] * (1 + Z)
    runs = np.round(runs, 3)
    mask = np.arange(kmax)[None, None, :] < K[:, :, None]
    best = np.where(mask, runs, np.inf).min(2)
    first = runs[:, :, 0]
    rk_true, rk_best, rk_first = rank_of(T), rank_of(best), rank_of(first)
    up = rk_true - rk_best  # 正＝上に来た
    out = {"T": T, "K": K, "best": best, "rk_true": rk_true, "rk_best": rk_best, "up": up}
    # 本当のタイムが同じ（probe 秒）の人を1人足したときの順位（ほかの200人の中で）
    zp = rng.normal(0, sd, (reps, kmax))
    pr = probe * (1 + zp)
    probe_rank = {}
    for k in range(1, kmax + 1):
        b = np.round(pr[:, :k].min(1), 3)
        probe_rank[k] = 1 + (best < b[:, None]).sum(1)
    out["probe_rank"] = probe_rank
    out["probe_true_rank"] = float((1 + (T < probe).sum(1)).mean())
    out["probe_best_gain"] = {k: float(np.mean(probe - np.round(pr[:, :k].min(1), 3))) for k in range(1, kmax + 1)}
    out["rho_best"] = spearman(T, best)
    out["rho_first"] = spearman(T, first)
    # 上位20人の顔ぶれ
    top_best = rk_best <= 20
    top_true = rk_true <= 20
    out["top20_overlap"] = float((top_best & top_true).sum(1).mean())
    return out


def by_k(o, kmax):
    rows = []
    for k in range(1, kmax + 1):
        m = o["K"] == k
        rows.append({"meets": k, "share_pct": r(100 * m.mean(), 2),
                     "mean_rank_up": r(o["up"][m].mean(), 2),
                     "mean_gain_sec": r((o["T"] - o["best"])[m].mean(), 3),
                     "gain_pct": r(100 * ((o["T"] - o["best"]) / o["T"])[m].mean(), 3),
                     "share_in_top20_by_best_pct": r(100 * (m & (o["rk_best"] <= 20)).sum() / (o["rk_best"] <= 20).sum(), 2),
                     "share_in_top20_by_true_pct": r(100 * (m & (o["rk_true"] <= 20)).sum() / (o["rk_true"] <= 20).sum(), 2)})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base = sim(rng)
    tk = by_k(base, 8)
    em = {k: emax(k) for k in range(1, 13)}
    tk["formula_gain_pct"] = [r(100 * 0.015 * em[k], 3) for k in tk["meets"]]
    tk["probe240_rank_mean"] = [r(base["probe_rank"][k].mean(), 2) for k in tk["meets"]]
    tk["probe240_rank_p10"] = [int(np.percentile(base["probe_rank"][k], 10)) for k in tk["meets"]]
    tk["probe240_rank_p90"] = [int(np.percentile(base["probe_rank"][k], 90)) for k in tk["meets"]]
    tk["probe240_gain_sec"] = [r(base["probe_best_gain"][k], 3) for k in tk["meets"]]
    tk.to_csv(RES / "by_meets.csv", index=False)

    # 1回分のデータ
    rng1 = np.random.default_rng(SEED + 1)
    T1 = true_times(rng1); K1 = rng1.integers(1, 9, N); Z1 = rng1.normal(0, 0.015, (N, 8))
    R1 = np.round(T1[:, None] * (1 + Z1), 3)
    rows = []
    for i in range(N):
        d = {"runner": i + 1, "true_sec": r(T1[i]), "meets": int(K1[i])}
        for j in range(8):
            d[f"meet{j+1}_sec"] = r(R1[i, j]) if j < K1[i] else ""
        d["season_best_sec"] = r(R1[i, :K1[i]].min())
        rows.append(d)
    d1 = pd.DataFrame(rows)
    d1["rank_true"] = rank_of(d1["true_sec"].values[None, :])[0]
    d1["rank_best"] = rank_of(d1["season_best_sec"].values[None, :])[0]
    d1.to_csv(DATA / "season_one_year.csv", index=False)

    # 確かめ
    checks = []
    for name, sd, kmax in [("基本", 0.015, 8), ("調子の振れ1.0%", 0.010, 8), ("調子の振れ2.5%", 0.025, 8),
                           ("出る回数1〜4回", 0.015, 4), ("出る回数1〜12回", 0.015, 12)]:
        o = base if name == "基本" else sim(np.random.default_rng(SEED + 100 + len(checks)), reps=2000, sd=sd, kmax=kmax)
        t = by_k(o, kmax)
        hi, lo = t.iloc[-1], t.iloc[0]
        checks.append({"case": name, "form_sd_pct": r(100 * sd, 1), "meets_max": kmax,
                       "gain_pct_1": r(lo["gain_pct"]), "gain_pct_max": r(hi["gain_pct"]),
                       "formula_gain_pct_max": r(100 * sd * em[kmax]),
                       "rank_up_1": r(lo["mean_rank_up"], 2), "rank_up_max": r(hi["mean_rank_up"], 2),
                       "probe240_rank_1": r(o["probe_rank"][1].mean(), 2), "probe240_rank_max": r(o["probe_rank"][kmax].mean(), 2),
                       "probe240_rank_diff": r(o["probe_rank"][1].mean() - o["probe_rank"][kmax].mean(), 2),
                       "probe240_true_rank": r(o["probe_true_rank"], 2),
                       "top20_share_max_pct": r(hi["share_in_top20_by_best_pct"], 2), "top20_share_max_true_pct": r(hi["share_in_top20_by_true_pct"], 2),
                       "rho_season_best": r(o["rho_best"], 4), "rho_first_run": r(o["rho_first"], 4),
                       "top20_overlap": r(o["top20_overlap"], 2)})
    ch = pd.DataFrame(checks)
    ch.to_csv(RES / "checks.csv", index=False)

    Tall = base["T"]
    k1, k8 = tk.iloc[0], tk.iloc[-1]
    head = {
        "true_mean_sec": r(Tall.mean()), "true_sd_sec": r(Tall.std()),
        "gain_pct_k1": k1["gain_pct"], "gain_pct_k8": k8["gain_pct"], "formula_gain_pct_k8": k8["formula_gain_pct"],
        "gain_sec_k8": k8["mean_gain_sec"],
        "rank_up_k1": k1["mean_rank_up"], "rank_up_k8": k8["mean_rank_up"],
        "probe240_rank_k1": k1["probe240_rank_mean"], "probe240_rank_k8": k8["probe240_rank_mean"],
        "probe240_true_rank": r(base["probe_true_rank"], 2),
        "probe240_k1_below_true": r(k1["probe240_rank_mean"] - base["probe_true_rank"], 2),
        "probe240_k8_above_true": r(base["probe_true_rank"] - k8["probe240_rank_mean"], 2),
        "gain_step_7_to_8_pct": r(k8["gain_pct"] - tk.iloc[6]["gain_pct"], 3),
        "max_gap_gain_vs_formula_pt": r((tk["gain_pct"] - tk["formula_gain_pct"]).abs().max(), 3),
        "probe240_rank_diff_k1_k8": r(k1["probe240_rank_mean"] - k8["probe240_rank_mean"], 2),
        "top20_share_k8_by_best": k8["share_in_top20_by_best_pct"], "top20_share_k8_by_true": k8["share_in_top20_by_true_pct"],
        "top20_share_k1_by_best": k1["share_in_top20_by_best_pct"], "top20_share_k1_by_true": k1["share_in_top20_by_true_pct"],
        "top20_share_k6to8_by_best": r(tk.iloc[5:]["share_in_top20_by_best_pct"].sum(), 2),
        "top20_share_k6to8_by_true": r(tk.iloc[5:]["share_in_top20_by_true_pct"].sum(), 2),
        "rho_season_best": r(base["rho_best"], 4), "rho_first_run": r(base["rho_first"], 4),
        "top20_overlap": r(base["top20_overlap"], 2),
        "emax": {str(k): r(em[k], 4) for k in range(1, 13)},
        "one_year_rank_up_max": int((d1["rank_true"] - d1["rank_best"]).max()),
        "one_year_rank_up_k8_mean": r((d1["rank_true"] - d1["rank_best"])[d1["meets"] == 8].mean(), 2),
        "one_year_rank_up_k1_mean": r((d1["rank_true"] - d1["rank_best"])[d1["meets"] == 1].mean(), 2),
    }
    out = {"seed": SEED, "reps": REPS, "headline": head, "by_meets": tk.to_dict("records"), "checks": ch.to_dict("records"),
           "run_sec": r(time.time() - t0, 1)}
    out.pop("run_sec")
    with open(RES / "a1614_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：出た回数ごとの年のベストの速くなり方（乱数と式）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(tk["meets"], tk["gain_pct"], color=BLUE, width=0.6, label="乱数（4,000回の平均）")
    ax.plot(tk["meets"], tk["formula_gain_pct"], "o", color=ORANGE, label="式（1.5%×k回の最大の期待値）")
    for x, y in zip(tk["meets"], tk["gain_pct"]):
        ax.text(x, y + 0.04, f"{y:.3f}%", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(tk["gain_pct"]) * 1.2)
    ax.set_xlabel("1年に出た記録会の回数"); ax.set_ylabel("年のベストが本当のタイムより速い分（%）")
    ax.set_title("出た回数が多いほど、年のベストは本当のタイムより速く出る")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1614_gain_by_meets.png", SRC)

    # 図2：本当のタイム240秒の人の年の順位
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(tk["meets"], tk["probe240_rank_mean"], color=LIGHT, width=0.6)
    ax.errorbar(tk["meets"], tk["probe240_rank_mean"],
                yerr=[tk["probe240_rank_mean"] - tk["probe240_rank_p10"], tk["probe240_rank_p90"] - tk["probe240_rank_mean"]],
                fmt="none", ecolor=INK, capsize=3, lw=1)
    for x, y, h in zip(tk["meets"], tk["probe240_rank_mean"], tk["probe240_rank_p90"]):
        ax.text(x, h + 2, f"{y:.2f}位", ha="center", fontsize=8.5)
    ax.axhline(base["probe_true_rank"], color=ORANGE, ls="--", lw=1, label=f"本当のタイムでの順位（{base['probe_true_rank']:.2f}位）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_ylim(0, 170)
    ax.set_xlabel("1年に出た記録会の回数"); ax.set_ylabel("年のベストの順位（200人の中、平均）")
    ax.set_title("本当のタイム240秒の人の年の順位（線は10〜90%）")
    save(fig, "a1614_probe_rank.png", SRC)

    # 図3：上位20人に占める割合
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    w = 0.38
    ax.bar(tk["meets"] - w / 2, tk["share_in_top20_by_true_pct"], w, color=GRAY, label="本当のタイムの上位20人")
    ax.bar(tk["meets"] + w / 2, tk["share_in_top20_by_best_pct"], w, color=BLUE, label="年のベストの上位20人")
    ax.set_ylim(0, 22)
    ax.set_xlabel("1年に出た記録会の回数"); ax.set_ylabel("上位20人に占める割合（%）")
    ax.set_title("年のベストの上位20人は、多く出た人に寄る")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1614_top20_share.png", SRC)
    print(json.dumps(head, ensure_ascii=False, indent=1))
    print("sec", time.time() - t0)


if __name__ == "__main__":
    main()
