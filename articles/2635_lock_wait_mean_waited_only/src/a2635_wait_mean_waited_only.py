"""2635 待ちを「待った件」だけで平均するのと全件で平均するのとで、1秒400件の待ちの数字は何倍違って見えるのか？（ロックの待ち）

企画153の共通の場（場の種2625）のまま：1秒400件・1時間・触るデータ1件・1件ずつのロック（来た順に並んで待つ）。
2つの平均：全件の平均（待たなかった件を0として入れる）と、待った件（待ちが0より大きい件）だけの平均。
比＝待った件だけの平均÷全件の平均＝1÷待つ件の割合（式どおり）。
確かめ：ロックの範囲（塊100個・表全体に1つ）、1秒100・200件。場面の乱数は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, fifo_single, popularity, rank_to_item, field_check, FIELD_EXPECTED, q_inv,
                    round_half_up, HOLD_MU, HOLD_SIG, HOLD_MEAN, BLOCK, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2635
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画153の共通の場（1時間、乱数 seed 2625）"
r4 = lambda x: round_half_up(float(x), 4)
ES2 = float(np.exp(2 * HOLD_MU + 2 * HOLD_SIG ** 2))       # 持つ時間の2乗の平均（式）
P = popularity()
PB = np.bincount(rank_to_item() // BLOCK, weights=P, minlength=100)
SUMSQ = {"row": float((P ** 2).sum()), "block": float((PB ** 2).sum()), "table": 1.0}
RANGES = [("row", "1件ずつ"), ("block", "塊100個"), ("table", "表全体に1つ")]


def key_of(F, rg):
    return {"row": F["item"][:, 0], "block": F["item"][:, 0] // BLOCK, "table": None}[rg]


def measure(w, rate, rg):
    rho = rate * HOLD_MEAN / 1000.0
    share_f = rho * SUMSQ[rg]                      # 式：待つ件の割合＝Σ(触る割合×使われている割合)
    res = {
        "all_mean": r4(w.mean()), "waited_mean": r4(w[w > 0].mean()),
        "ratio": r4(w[w > 0].mean() / w.mean()), "waited_pct": r4((w > 0).mean() * 100),
        "inv_waited_share": r4(1 / (w > 0).mean()),
        "formula_waited_pct": r4(share_f * 100), "formula_ratio": r4(1 / share_f),
        "waited_median": r4(q_inv(w[w > 0], 0.5)), "waited_p90": r4(q_inv(w[w > 0], 0.9)),
        "waited_p99": r4(q_inv(w[w > 0], 0.99)), "all_p99": r4(q_inv(w, 0.99)),
        "n_tx": int(len(w)), "n_waited": int((w > 0).sum()),
    }
    if rg == "table":
        res["formula_all_mean"] = r4(rate / 1000.0 * ES2 / (2 * (1 - rho)))
        res["formula_waited_mean"] = r4(ES2 / (2 * HOLD_MEAN * (1 - rho)))
    return res


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader(); wr.writerows(rows)


def main():
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["formula"] = {"hold_sq_mean": r4(ES2), "residual_hold_mean": r4(ES2 / (2 * HOLD_MEAN)),
                      "sum_p2_row": round_half_up(SUMSQ["row"], 6), "sum_p2_block": round_half_up(SUMSQ["block"], 6)}

    res = {}
    keep = None
    for rate in (100, 200, 400):
        F = make_field(rate)
        for rg, _ in RANGES:
            w = fifo_single(F["t"], F["S"], key_of(F, rg))["wait"]
            res[f"{rg}{rate}"] = measure(w, rate, rg)
            if rate == 400 and rg == "row":
                keep = w[w > 0].copy()
        del F
    out["main"] = res["row400"]
    out["by_range_rate"] = res
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    rows = []
    for rate in (100, 200, 400):
        for rg, lab in RANGES:
            v = res[f"{rg}{rate}"]
            rows.append({"range": rg, "label": lab, "rate": rate, **{k: v[k] for k in
                         ("all_mean", "waited_mean", "ratio", "waited_pct", "formula_waited_pct", "formula_ratio",
                          "waited_median", "waited_p90", "waited_p99")}})
    wcsv(RES / "by_range_rate.csv", rows)

    # data：1件ずつ・1秒400件の、待った件の待ちの分かれ方（0.5ms 刻み、20ms 以上はまとめる）
    edges = list(np.arange(0, 20.0001, 0.5)) + [np.inf]
    h = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (keep > lo) & (keep <= hi) if lo == 0 else (keep > lo) & (keep <= hi)
        h.append({"from_ms": lo, "to_ms": "" if np.isinf(hi) else hi, "n_waited": int(m.sum()), "pct": r4(m.mean() * 100)})
    wcsv(DATA / "waited_hist_row400.csv", h)

    # 図1：2つの平均（1秒400件、範囲ごと）
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    xb = np.arange(3); wdt = 0.36
    am = [res[f"{rg}400"]["all_mean"] for rg, _ in RANGES]
    wm = [res[f"{rg}400"]["waited_mean"] for rg, _ in RANGES]
    ax.bar(xb - wdt / 2, am, wdt, color=GRAY, label="全件の平均")
    ax.bar(xb + wdt / 2, wm, wdt, color=ORANGE, label="待った件だけの平均")
    ax.set_yscale("log"); ax.set_ylim(0.005, 60)
    for xx, v in list(zip(xb - wdt / 2, am)) + list(zip(xb + wdt / 2, wm)):
        ax.text(xx, v * 1.12, f"{v:.4g}ms", ha="center", va="bottom", fontsize=8.5)
    for i, (rg, _) in enumerate(RANGES):
        ax.text(i, 30, f"{res[f'{rg}400']['ratio']:.2f}倍", ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(xb); ax.set_xticklabels([f"{lab}\n（待つ件 {res[f'{rg}400']['waited_pct']:.2f}%）" for rg, lab in RANGES])
    ax.set_ylabel("平均の待ち（ms、対数目盛）")
    ax.set_yticks([0.01, 0.1, 1, 10]); ax.set_yticklabels(["0.01", "0.1", "1", "10"]); ax.minorticks_off()
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1))
    ax.set_title("1秒400件：同じ待ちを2つの平均で書くと（上の数字は比）")
    save(fig, f"a{NO}_two_means.png", SRC + "。1秒400件・触るデータ1件", y=-0.13)

    # 図2：比を1秒の件数ごとに（範囲ごと）、式の値を点で
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    rates = [100, 200, 400]
    for (rg, lab), c in zip(RANGES, [ORANGE, BLUE, GRAY]):
        y = [res[f"{rg}{r}"]["ratio"] for r in rates]
        yf = [res[f"{rg}{r}"]["formula_ratio"] for r in rates]
        ax.plot(rates, y, "-o", color=c, label=f"{lab}（数えた値）")
        ax.plot(rates, yf, "x", color=INK, ms=7)
        for r, v in zip(rates, y):
            ax.text(r, v * 1.15, f"{v:.4g}", ha="center", fontsize=8.5, color=c)
    ax.plot([], [], "x", color=INK, label="式：1÷（使われている割合×Σ触る割合²）")
    ax.set_yscale("log"); ax.set_ylim(0.8, 3000)
    ax.set_yticks([1, 10, 100, 1000]); ax.set_yticklabels(["1", "10", "100", "1,000"]); ax.minorticks_off()
    ax.set_xticks(rates); ax.set_xlabel("1秒の件数"); ax.set_ylabel("待った件だけの平均÷全件の平均（倍、対数目盛）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("2つの平均の比は、待つ件の割合の逆数")
    save(fig, f"a{NO}_ratio_by_rate.png", SRC + "。×は来方がでたらめなときの式の値")

    # 図3：1件ずつ・1秒400件の、待った件の待ちの分かれ方
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    pct = [x["pct"] for x in h]
    ax.bar(np.arange(len(pct) - 1) * 0.5 + 0.25, pct[:-1], 0.45, color=ORANGE)
    ax.bar(20.5, pct[-1], 0.45, color=GRAY)
    ax.text(20.5, pct[-1] + 0.3, "20ms超", ha="center", fontsize=8)
    mw = res["row400"]["waited_mean"]
    ax.axvline(mw, color=INK, lw=1, ls="--")
    ax.text(mw + 0.3, max(pct) * 0.95, f"待った件の平均 {mw:.4g}ms", fontsize=9)
    ax.set_xlabel("待ち（ms、0.5ms 刻み）"); ax.set_ylabel("待った件のうちの割合（%）")
    ax.set_xlim(0, 21.2)
    ax.set_title(f"1件ずつのロック・1秒400件：待った{res['row400']['n_waited']:,}件の待ち")
    save(fig, f"a{NO}_waited_hist.png", SRC + "。全1,440,659件のうち待った件だけ")
    print(out["field_check"]["all_equal"], json.dumps(res["row400"]))


if __name__ == "__main__":
    main()
