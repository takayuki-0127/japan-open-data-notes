"""1682 容器の重さを表示の500gで引くと、容器の個体差で個数は何個ずれ、見本の誤差と合わせるとどれだけ広がるか（重さで数える個数）

企画74の共通の場（種1677）：架空の部品Aのロット20個（平均2.00g・ロットの標準偏差0.02g）、1個の個体差0.06g、
容器100個の本当の重さ（平均500g・標準偏差5g で引いた値。場の値は平均499.2621g・標準偏差5.1817g）。
1回ごとに、ロット → 5,000個の重さ → 見本10個の位置 → 容器（100個から1つ）の順に引く（場面の乱数 seed 1682）。
同じ引きから3通りの個数を出す。
  A 見本の誤差だけ：容器なし（既定）。全体1g、見本0.01g
  B 容器の個体差だけ：容器に入れて量り、表示の500gを引く。1個の重さは数える品の本当の平均（丸めなし）
  C 両方：容器に入れて量り500gを引く。1個の重さは見本の読み÷10
10,000回。確かめに、見本100個、数える量500個、容器の振れを4倍・10倍（場の容器の重さを500gから離す）を並べる。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, SD_A, N_DEFAULT, M_DEFAULT, U_TOTAL, U_SAMPLE, TARE_LABEL)

SEED = 1682
REPS = 10_000
SRC = "出典：架空の部品と容器の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1682 で10,000回）"
KS = (1, 4, 10)   # 容器の振れの倍率（場の容器の重さ−500g を何倍にするか）


def fmt(v):
    """図の数字：results と同じ小数第4位まで（末尾の0は省く）"""
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


def r4(x):
    return float(round(float(x), 4))


def simulate(lots, tares, n=N_DEFAULT, m=M_DEFAULT, keep=False):
    rng = np.random.default_rng(SEED)
    dev = {"A": np.empty(REPS, dtype=np.int64)}
    for k in KS:
        dev[f"B_k{k}"] = np.empty(REPS, dtype=np.int64)
        dev[f"C_k{k}"] = np.empty(REPS, dtype=np.int64)
    rows = []
    for i in range(REPS):
        li = int(rng.integers(0, 20))
        w = rng.normal(lots[li], SD_A, n)
        idx = rng.choice(n, m, replace=False)
        j = int(rng.integers(0, 100))
        t = w.sum()
        sr = float(read(w[idx].sum(), U_SAMPLE))
        unit_s = sr / m
        dev["A"][i] = int(count_from(float(read(t, U_TOTAL)), unit_s)) - n
        rec = {}
        for k in KS:
            tare = TARE_LABEL + k * (tares[j] - TARE_LABEL)
            net = float(read(t + tare, U_TOTAL)) - TARE_LABEL
            dev[f"B_k{k}"][i] = int(count_from(net, t / n)) - n
            dev[f"C_k{k}"][i] = int(count_from(net, unit_s)) - n
            rec[k] = net
        if keep:
            rows.append({"rep": i + 1, "lot": li + 1, "container": j + 1, "container_true_g": round(float(tares[j]), 4),
                         "true_total_g": round(float(t), 4), "sample_read_g": round(sr, 2),
                         "net_read_g": rec[1], "dev_A_sample_only": int(dev["A"][i]),
                         "dev_B_container_only": int(dev["B_k1"][i]), "dev_C_both": int(dev["C_k1"][i])})
    return dev, rows


def summarize(dev, n):
    out = {}
    for key, d in dev.items():
        mt = metrics(d, n)
        out[key] = {k: (r4(x) if isinstance(x, float) else x) for k, x in mt.items()}
        out[key]["share_nonzero"] = r4((d != 0).mean())
    for k in KS:
        sa, sb, sc = out["A"]["sd"], out[f"B_k{k}"]["sd"], out[f"C_k{k}"]["sd"]
        out[f"widen_k{k}"] = {"sd_A": sa, "sd_B": sb, "sd_C": sc, "sqrt_sum_sq": r4(np.hypot(sa, sb)),
                              "sd_C_minus_A": r4(sc - sa), "sd_C_over_A": r4(sc / sa),
                              "q90_C_minus_A": r4(out[f"C_k{k}"]["abs_q90"] - out["A"]["abs_q90"]),
                              "over1pct_C_minus_A_pt": r4(100 * (out[f"C_k{k}"]["share_over_1pct"] - out["A"]["share_over_1pct"]))}
    return out


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    lots, tares = field["lots_a"], field["tares"]
    pd.DataFrame({"lot": np.arange(1, 21), "mean_g": np.round(lots, 6)}).to_csv(DATA / "field_lots_a.csv", index=False)
    pd.DataFrame({"container": np.arange(1, 101), "true_g": np.round(tares, 4)}).to_csv(DATA / "field_containers.csv", index=False)

    dev, rows = simulate(lots, tares, keep=True)
    pd.DataFrame(rows).to_csv(DATA / "runs_default.csv", index=False)
    main_s = summarize(dev, N_DEFAULT)

    conds = [("n5000_m10", N_DEFAULT, 10), ("n5000_m100", N_DEFAULT, 100), ("n500_m10", 500, 10), ("n500_m100", 500, 100)]
    cres, crow = {}, []
    for lab, n, m in conds:
        s = main_s if lab == "n5000_m10" else summarize(simulate(lots, tares, n=n, m=m)[0], n)
        cres[lab] = s
        for k in KS:
            wv = s[f"widen_k{k}"]
            crow.append({"case": lab, "n": n, "m": m, "container_sd_scale": k,
                         "container_sd_g_field": r4(k * tares.std(ddof=1)),
                         "sd_A_sample_only": wv["sd_A"], "sd_B_container_only": wv["sd_B"], "sd_C_both": wv["sd_C"],
                         "sqrt_sum_sq_A_B": wv["sqrt_sum_sq"], "sd_C_minus_A": wv["sd_C_minus_A"],
                         "sd_C_over_A": wv["sd_C_over_A"],
                         "mean_B": s[f"B_k{k}"]["mean"], "share_B_nonzero": s[f"B_k{k}"]["share_nonzero"],
                         "abs_q90_A": s["A"]["abs_q90"], "abs_q90_C": s[f"C_k{k}"]["abs_q90"],
                         "share_over_1pct_A": s["A"]["share_over_1pct"], "share_over_1pct_C": s[f"C_k{k}"]["share_over_1pct"]})
    pd.DataFrame(crow).to_csv(RES / "conditions.csv", index=False)
    diffs = [abs(r["sd_C_both"] - r["sqrt_sum_sq_A_B"]) for r in crow]

    mu_bar = float(lots.mean())
    out = {"field_check": {"got": got, "matches_expected": ok},
           "setting": {"n": N_DEFAULT, "m": M_DEFAULT, "reps": REPS, "scene_seed": SEED, "field_seed": 1677,
                       "tare_label_g": TARE_LABEL},
           "guide": {"container_sd_pieces": r4(tares.std(ddof=1) / 2.0),
                     "container_bias_pieces": r4((tares.mean() - TARE_LABEL) / 2.0),
                     "sample_sd_pieces": r4(N_DEFAULT * SD_A / np.sqrt(M_DEFAULT) / 2.0),
                     "lots_mean_g": r4(mu_bar)},
           "default": main_s, "conditions": cres,
           "max_abs_C_minus_sqrt_sum_sq": r4(max(diffs))}

    # 図1：容器だけのずれの分布
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    d = dev["B_k1"]
    vals, cnts = np.unique(d, return_counts=True)
    ax.bar(vals, cnts, 0.8, color=GREEN)
    ax.set_xlabel("容器の個体差だけで出たずれ（個）")
    ax.set_ylabel("回数（10,000回のうち）")
    ax.set_ylim(0, cnts.max() * 1.12)
    ax.set_xticks(vals)
    ax.set_title(f"容器の重さの違いだけで、ずれは−{-vals.min()}〜+{vals.max()}個（標準偏差{fmt(main_s['B_k1']['sd'])}個）",
                 fontsize=12)
    save(fig, "a1682_container_only.png", SRC)

    # 図2：A・B・C の標準偏差
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["A 見本の誤差だけ\n（容器なし）", "B 容器の個体差だけ", "C 両方"]
    sds = [main_s["A"]["sd"], main_s["B_k1"]["sd"], main_s["C_k1"]["sd"]]
    bars = ax.bar(labs, sds, 0.55, color=[BLUE, GREEN, ORANGE])
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{fmt(b.get_height())}個", ha="center", fontsize=10)
    ax.set_ylabel("ずれの標準偏差（個）")
    ax.set_ylim(0, max(sds) * 1.2)
    ax.set_title(f"5,000個・見本10個：容器を足しても+{fmt(main_s['widen_k1']['sd_C_minus_A'])}個しか広がらない", fontsize=12)
    save(fig, "a1682_sd_abc.png", SRC)

    # 図3：数える量・見本の個数で、A と C の標準偏差（容器は共通の場のまま）
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xs = np.arange(len(conds))
    wdt = 0.27
    for t, (key, lab, col) in enumerate((("A", "A 見本の誤差だけ", BLUE), ("B_k1", "B 容器の個体差だけ", GREEN),
                                         ("C_k1", "C 両方", ORANGE))):
        v = [cres[c][key]["sd"] for c, _, _ in conds]
        bs = ax.bar(xs + (t - 1) * wdt, v, wdt, color=col, label=lab)
        for bb in bs:
            ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.6, f"{fmt(bb.get_height())}", ha="center",
                    fontsize=6.5)
    ax.set_xticks(xs, ["5,000個・見本10個", "5,000個・見本100個", "500個・見本10個", "500個・見本100個"])
    ax.set_ylabel("ずれの標準偏差（個）")
    ax.set_ylim(0, max(cres[c]["C_k1"]["sd"] for c, _, _ in conds) * 1.15)
    bsd = [cres[c]["B_k1"]["sd"] for c, _, _ in conds]
    ax.set_title(f"容器の分（{fmt(min(bsd))}〜{fmt(max(bsd))}個）は、見本の誤差が小さいときほど目立つ", fontsize=12)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "a1682_by_size.png", SRC)

    rs = round(time.time() - t0, 1)
    (RES / "a1682_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"guide": out["guide"], "A": main_s["A"], "B": main_s["B_k1"], "C": main_s["C_k1"],
                      "w": main_s["widen_k1"]}, ensure_ascii=False, indent=1))
    print("sec", rs)


if __name__ == "__main__":
    main()
