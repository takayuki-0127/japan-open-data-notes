"""1688 大きさの違う部品（0.5g・2g・8g）で、見本を「同じ個数（10個）」で取るか「同じ重さ（20g）」で取るかで、個数のずれの割合はどう違うか（重さで数える個数）

企画74の共通の場（種1677）：部品A（2.00g・ロットの標準偏差0.02g・個体差0.06g）、部品B（0.50g・0.005g・0.02g）、
部品C（8.00g・0.08g・0.16g）のロット20個ずつ。どれも10kg分（B 20,000個・A 5,000個・C 1,250個）を数える。
1回ごとに（場面の乱数 seed 1688。部品B → A → C の順に10,000回ずつ）、ロット → n 個の重さ → 同じ個数の見本10個の位置
→ 同じ重さの見本を足す順（rng.permutation(n)）の順に引く。
同じ重さ：足す順に1個ずつ足し、見本の読み（0.01g）が20.00g以上になった所で止める。全体は1g で読む。
確かめに、同じ重さの目安を10g・40g にした場合を、同じ足す順から並べる。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, U_TOTAL, U_SAMPLE)

SEED = 1688
REPS = 10_000
M_COUNT = 10
TARGETS = [10.0, 20.0, 40.0]
PARTS = [  # 名前・n・ロットの平均の鍵・個体差
    ("B", 20_000, "lots_b", 0.02, 0.50),
    ("A", 5_000, "lots_a", 0.06, 2.00),
    ("C", 1_250, "lots_c", 0.16, 8.00),
]
HEAD = 200   # 足す順の先頭から使う個数（B でも200個で約100g あり、40g に必ず届く）
SRC = "出典：架空の部品の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1688 で部品ごとに10,000回）"


def r4(x):
    return float(round(float(x), 4))


def simulate(rng, lots, n, sd):
    dev_cnt = np.empty(REPS, np.int64)
    dev_w = {t: np.empty(REPS, np.int64) for t in TARGETS}
    m_w = {t: np.empty(REPS, np.int64) for t in TARGETS}
    lot_ix = np.empty(REPS, np.int64)
    for i in range(REPS):
        k = int(rng.integers(0, 20))
        w = rng.normal(lots[k], sd, n)
        idx = rng.choice(n, M_COUNT, replace=False)
        perm = rng.permutation(n)
        tot = float(read(w.sum(), U_TOTAL))
        s = float(read(w[idx].sum(), U_SAMPLE))
        dev_cnt[i] = int(count_from(tot, s / M_COUNT)) - n
        cum = np.cumsum(w[perm[:HEAD]])
        cum_read_c = np.floor(cum / U_SAMPLE + 0.5).astype(np.int64)   # 見本の読み（0.01g 単位の整数）
        for t in TARGETS:
            j = int(np.argmax(cum_read_c >= int(round(t / U_SAMPLE))))
            mm = j + 1
            sr = cum_read_c[j] * U_SAMPLE
            dev_w[t][i] = int(count_from(tot, sr / mm)) - n
            m_w[t][i] = mm
        lot_ix[i] = k + 1
    return dev_cnt, dev_w, m_w, lot_ix


def summary(dev, n, extra=None):
    mt = metrics(dev, n)
    out = {k: (r4(v) if isinstance(v, float) else v) for k, v in mt.items()}
    out["sd_pct"] = r4(100 * mt["sd"] / n)
    out["abs_q90_pct"] = r4(100 * mt["abs_q90"] / n)
    out["mean_pct"] = r4(100 * mt["mean"] / n)
    if extra:
        out.update(extra)
    return out


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    pd.DataFrame({"lot": np.arange(1, 21), "part_a_mean_g": np.round(field["lots_a"], 6),
                  "part_b_mean_g": np.round(field["lots_b"], 6),
                  "part_c_mean_g": np.round(field["lots_c"], 6)}).to_csv(DATA / "field_lots_abc.csv", index=False)

    rng = np.random.default_rng(SEED)
    rows, runs = [], []
    res_parts = {}
    for name, n, key, sd, nominal in PARTS:
        lots = field[key]
        dev_cnt, dev_w, m_w, lot_ix = simulate(rng, lots, n, sd)
        cv = sd / nominal
        part = {"n": n, "unit_sd_g": sd, "cv_pct": r4(100 * cv), "threshold_1pct": r4(0.01 * n)}
        part["same_count"] = summary(dev_cnt, n, {"sample_m_mean": M_COUNT,
                                                  "formula_sd_pct": r4(100 * cv / np.sqrt(M_COUNT))})
        rows.append({"part": name, "rule": "同じ個数（10個）", "target_g": None, **part["same_count"]})
        for t in TARGETS:
            mm = m_w[t]
            s = summary(dev_w[t], n, {"sample_m_mean": r4(mm.mean()), "sample_m_min": int(mm.min()),
                                      "sample_m_max": int(mm.max()),
                                      "formula_sd_pct": r4(100 * cv / np.sqrt(mm.mean()))})
            part[f"same_weight_{int(t)}g"] = s
            rows.append({"part": name, "rule": f"同じ重さ（{int(t)}g）", "target_g": t, **s})
        # 同じ重さ20g の見本の個数の分布
        vals, cnts = np.unique(m_w[20.0], return_counts=True)
        part["same_weight_20g_m_dist"] = {int(v): int(c) for v, c in zip(vals, cnts)}
        res_parts[name] = part
        for i in range(REPS):
            runs.append((name, i + 1, int(lot_ix[i]), n, int(dev_cnt[i]), int(m_w[20.0][i]), int(dev_w[20.0][i])))
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_part_rule.csv", index=False)
    pd.DataFrame(runs, columns=["part", "rep", "lot", "n_true", "dev_same_count10", "m_same_weight20g",
                                "dev_same_weight20g"]).to_csv(DATA / "runs_20g_and_10pcs.csv", index=False)

    order_cnt = sorted(res_parts, key=lambda p: res_parts[p]["same_count"]["sd_pct"])
    order_w = sorted(res_parts, key=lambda p: res_parts[p]["same_weight_20g"]["sd_pct"])
    res = {"field_check": got, "field_check_ok": ok, "seed_field": 1677, "seed_scene": SEED, "reps_per_part": REPS,
           "parts": res_parts, "order_sd_small_to_large": {"same_count": order_cnt, "same_weight_20g": order_w}}
    (RES / "a1688_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    label = {"B": "部品B（0.5g）", "A": "部品A（2g）", "C": "部品C（8g）"}
    names = ["B", "A", "C"]

    # 図1：ずれの標準偏差（n に対する割合）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(3); width = 0.36
    v1 = [res_parts[p]["same_count"]["sd_pct"] for p in names]
    v2 = [res_parts[p]["same_weight_20g"]["sd_pct"] for p in names]
    ax.bar(xs - width / 2, v1, width, color=BLUE, label="同じ個数（見本10個）")
    ax.bar(xs + width / 2, v2, width, color=ORANGE, label="同じ重さ（見本20g）")
    for x, v in zip(xs - width / 2, v1):
        ax.text(x, v + 0.03, f"{v:.2f}%", ha="center", fontsize=9)
    for x, v in zip(xs + width / 2, v2):
        ax.text(x, v + 0.03, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([label[p] for p in names])
    ax.set_ylim(0, max(v1 + v2) * 1.2)
    ax.set_ylabel("個数のずれの標準偏差（本当の個数に対する%）")
    ax.set_title("見本の取り方で、ずれの小さい部品の順が入れかわった")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, "a1688_sd_pct.png", SRC)

    # 図2：50個（1%）を超えた回の割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    v1 = [100 * res_parts[p]["same_count"]["share_over_1pct"] for p in names]
    v2 = [100 * res_parts[p]["same_weight_20g"]["share_over_1pct"] for p in names]
    ax.bar(xs - width / 2, v1, width, color=BLUE, label="同じ個数（見本10個）")
    ax.bar(xs + width / 2, v2, width, color=ORANGE, label="同じ重さ（見本20g）")
    for x, v in zip(xs - width / 2, v1):
        ax.text(x, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    for x, v in zip(xs + width / 2, v2):
        ax.text(x, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{label[p]}\n1%＝{res_parts[p]['threshold_1pct']:g}個" for p in names])
    ax.set_ylim(0, 100); ax.set_ylabel("|ずれ| が本当の個数の1%を超えた回（%）")
    ax.set_title("1%を超えた回は、同じ個数ではB、同じ重さではCがいちばん多かった", fontsize=12, pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    save(fig, "a1688_over1pct.png", SRC)

    # 図3：同じ重さの目安を変えた確かめ
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for p, c in zip(names, [GREEN, BLUE, ORANGE]):
        ys = [res_parts[p][f"same_weight_{int(t)}g"]["sd_pct"] for t in TARGETS]
        ax.plot(TARGETS, ys, "o-", color=c, label=f"{label[p]}・同じ重さ")
        ax.axhline(res_parts[p]["same_count"]["sd_pct"], color=c, ls=":", lw=1.2)
    ax.set_xticks(TARGETS); ax.set_xticklabels(["10g", "20g", "40g"])
    ax.set_ylim(0, None)
    ax.set_xlabel("同じ重さの見本の目安"); ax.set_ylabel("個数のずれの標準偏差（%）")
    ax.plot([], [], color=GRAY, ls=":", lw=1.2, label="点線：同じ個数（見本10個。色は部品）")
    ax.set_title("同じ重さの目安を変えても、小さい部品ほどずれが小さかった", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1688_targets.png", SRC)
    print(json.dumps({"ok": ok, "sec": round(time.time() - t0, 1), "order": res["order_sd_small_to_large"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
