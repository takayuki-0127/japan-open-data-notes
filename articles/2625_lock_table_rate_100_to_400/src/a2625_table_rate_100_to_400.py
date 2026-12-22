"""2625 表全体に1つのロックをかけ、1秒の件数を100件から400件に増やすと、ロックが使われている割合は2割から8割になるが、
1件の平均の待ちは何倍に伸びるのか？（ロックの待ち）

企画153の共通の場（場の種2625）。表全体に1つのロック、来た順に並んで待つ決まり、触るデータ1件。
make_field(100) と make_field(400)（i 件目の持つ時間は同じ）で、平均の待ち・使われている割合・1件が終わるまでの時間を数え、
来方がでたらめで1つの窓口のときの待ちの式 λ×E[S²]÷(2×(1−ρ)) と比べる。
確かめ：1秒の件数の途中の値（150〜350件）、持つ時間の山の幅0.5・1.0（同じ z）、場の作り直し（seed 262501〜262503）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, field_check, FIELD_EXPECTED, q_inv, HOLD_MEAN, HOLD_MU, HOLD_SIG, T_SEC,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2625
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画153の共通の場、乱数 seed 2625）"
RATES = (100, 150, 200, 250, 300, 350, 400)


def es2(sig, mean=HOLD_MEAN):
    """持つ時間の2乗の平均（式）：右に長い山 exp(μ＋σz)、μ＝ln(平均)−σ²/2 のとき 平均²×exp(σ²)"""
    return mean * mean * float(np.exp(sig * sig))


def formula_wait(rate, mean=HOLD_MEAN, sig=HOLD_SIG):
    lam = rate / 1000.0
    rho = lam * mean
    return lam * es2(sig, mean) / (2 * (1 - rho))


def measure(F, S=None):
    t = F["t"]
    S = F["S"] if S is None else S
    o = fifo_single(t, S)
    w = o["wait"]
    resp = o["end"] - t
    return {"n_tx": int(len(t)), "busy_pct": float(S.sum() / (T_SEC * 1000) * 100), "S_mean": float(S.mean()),
            "wait_mean": float(w.mean()), "waited_pct": float((w > 0).mean() * 100),
            "wait_q50": float(q_inv(w, 0.5)), "wait_q90": float(q_inv(w, 0.9)), "wait_q99": float(q_inv(w, 0.99)),
            "wait_max": float(w.max()), "resp_mean": float(resp.mean())}, w


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    # ---- 主な値：1秒100件・400件（途中の件数も） ----
    by_rate = []
    waits = {}
    z400 = None
    for rate in RATES:
        F = make_field(rate)
        m, w = measure(F)
        m["rate"] = rate
        m["wait_formula"] = formula_wait(rate)
        m["busy_formula_pct"] = rate / 1000 * HOLD_MEAN * 100
        m["sim_over_formula"] = m["wait_mean"] / m["wait_formula"]
        by_rate.append(m)
        if rate in (100, 400):
            waits[rate] = w
        if rate == 400:
            z400 = (np.log(F["S"]) - HOLD_MU) / HOLD_SIG
        del F
        print("rate", rate, round(time.time() - t0, 1))
    r100 = next(x for x in by_rate if x["rate"] == 100)
    r400 = next(x for x in by_rate if x["rate"] == 400)
    main_ = {
        "rate100": r100, "rate400": r400,
        "ratio_tx": r400["n_tx"] / r100["n_tx"],
        "ratio_busy": r400["busy_pct"] / r100["busy_pct"],
        "ratio_wait_mean": r400["wait_mean"] / r100["wait_mean"],
        "ratio_wait_formula": formula_wait(400) / formula_wait(100),
        "ratio_wait_formula_parts": {"rate_ratio": 4.0, "free_ratio": (1 - 0.2) / (1 - 0.8)},
        "ratio_wait_q99": r400["wait_q99"] / r100["wait_q99"],
        "ratio_resp_mean": r400["resp_mean"] / r100["resp_mean"],
        "ES2_formula": es2(HOLD_SIG),
    }
    out["main"] = main_
    out["by_rate"] = by_rate

    # ---- 確かめ1：持つ時間の山の幅（0.5・1.0。同じ z、平均2ms のまま） ----
    rob = []
    for sig in (0.5, HOLD_SIG, 1.0):
        row = {"variant": f"山の幅{sig:g}", "sig": sig}
        for rate in (100, 400):
            F = make_field(rate)
            n = len(F["t"])
            S = np.exp(np.log(HOLD_MEAN) - sig * sig / 2 + sig * z400[:n])
            m, _ = measure(F, S)
            row[f"busy_{rate}_pct"] = m["busy_pct"]
            row[f"wait_{rate}"] = m["wait_mean"]
            row[f"formula_{rate}"] = formula_wait(rate, sig=sig)
            del F
        row["ratio"] = row["wait_400"] / row["wait_100"]
        row["ratio_formula"] = row["formula_400"] / row["formula_100"]
        rob.append(row)
        print("sig", sig, round(time.time() - t0, 1))

    # ---- 確かめ2：場の作り直し（seed 262501〜262503） ----
    for k in (1, 2, 3):
        sd = NO * 100 + k
        row = {"variant": f"作り直し seed {sd}", "sig": HOLD_SIG}
        for rate in (100, 400):
            F = make_field(rate, seed=sd)
            m, _ = measure(F)
            row[f"busy_{rate}_pct"] = m["busy_pct"]
            row[f"wait_{rate}"] = m["wait_mean"]
            row[f"formula_{rate}"] = formula_wait(rate)
            del F
        row["ratio"] = row["wait_400"] / row["wait_100"]
        row["ratio_formula"] = row["formula_400"] / row["formula_100"]
        rob.append(row)
        print("seed", sd, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rate.csv", by_rate)
    wcsv(RES / "robust.csv", rob)
    # 待ちの分かれ方（0ms と、0.5ms 刻みで40ms まで、それより上は1つ）
    edges = np.concatenate(([0.0], np.arange(0.5, 40.01, 0.5), [np.inf]))
    hist = []
    for rate in (100, 400):
        w = waits[rate]
        zero = int((w == 0).sum())
        c, _ = np.histogram(w[w > 0], bins=np.concatenate(([0.0], edges[1:])))
        hist.append((rate, zero, c, len(w)))
    with open(DATA / "wait_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_from_ms,bin_to_ms,count_100,count_400\n")
        f.write(f"0,0,{hist[0][1]},{hist[1][1]}\n")
        for j in range(len(edges) - 1):
            lo, hi = edges[j], edges[j + 1]
            f.write(f"{lo:g},{'inf' if np.isinf(hi) else f'{hi:g}'},{hist[0][2][j]},{hist[1][2][j]}\n")
    # 式の線（図1のもと）
    with open(DATA / "formula_curve.csv", "w", encoding="utf-8") as f:
        f.write("rate,busy_pct,wait_formula_ms\n")
        for rate in range(50, 451, 10):
            f.write(f"{rate},{rate / 1000 * HOLD_MEAN * 100:.6f},{formula_wait(rate):.6f}\n")

    # ---- 図1：1秒の件数と平均の待ち ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = np.arange(50, 451, 5)
    ax.plot(xs, [formula_wait(x) for x in xs], color=GRAY, lw=1.6, label="式（来方がでたらめなときの待ちの式）")
    rr = [x["rate"] for x in by_rate]; ww = [x["wait_mean"] for x in by_rate]
    ax.plot(rr, ww, "o", color=BLUE, ms=6, label="この場の1時間（全件の平均）")
    for x in by_rate:
        if x["rate"] in (100, 200, 300, 400):
            off, ha, va = {400: ((-12, 0), "right", "center"), 100: ((45, 55), "center", "bottom")}.get(
                x["rate"], ((10, -6), "left", "top"))
            ax.annotate(f"{x['wait_mean']:.3f}ms（使われている割合{x['busy_pct']:.1f}%）", (x["rate"], x["wait_mean"]),
                        textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=8.5,
                        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.8) if x["rate"] == 100 else None)
    ax.set_xlim(50, 450); ax.set_ylim(0, max(ww) * 1.3)
    ax.set_xlabel("1秒に来る処理の件数"); ax.set_ylabel("1件の平均の待ち（ms）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("件数を4倍にすると、平均の待ちは16倍ほどに伸びる")
    save(fig, f"a{NO}_wait_vs_rate.png", SRC + "。表全体に1つのロック、来た順に並んで待つ")

    # ---- 図2：100件→400件で何倍になるか ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["来る件数", "ロックが使われている割合", "1件が終わるまでの時間", "平均の待ち", "99%点の待ち"]
    vals = [main_["ratio_tx"], main_["ratio_busy"], main_["ratio_resp_mean"], main_["ratio_wait_mean"], main_["ratio_wait_q99"]]
    cols = [GRAY, GRAY, GREEN, ORANGE, LIGHT]
    y = np.arange(len(labs))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.25, yi, f"{v:.2f}倍", va="center", fontsize=9.5)
    ax.axvline(main_["ratio_wait_formula"], color=INK, lw=1, ls="--")
    ax.text(main_["ratio_wait_formula"], len(labs) - 0.45, f"式 {main_['ratio_wait_formula']:.0f}倍", ha="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=9.5)
    ax.set_xlim(0, max(vals) * 1.2); ax.set_xlabel("1秒100件 → 400件で何倍になったか")
    ax.set_title("件数と使われている割合は4倍、待ちは16倍")
    save(fig, f"a{NO}_ratios.png", SRC + "。表全体に1つのロック")

    # ---- 図3：待ちの分かれ方（待った件だけ） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (rate, zero, c, n), col in zip(hist, (BLUE, ORANGE)):
        mids = (edges[:-2] + edges[1:-1]) / 2
        ax.plot(mids, c[:-1] / n * 100, color=col, lw=1.6,
                label=f"1秒{rate}件（待たなかった件 {zero / n * 100:.1f}%）")
    ax.set_xlim(0, 40); ax.set_ylim(0, None)
    ax.set_xlabel("待ち（ms、0.5ms 刻み。待ちが0の件は除いて描く）"); ax.set_ylabel("全件に対する割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("400件では8割の件が待ち、長い待ちが残る")
    save(fig, f"a{NO}_wait_hist.png", SRC + "。表全体に1つのロック")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
