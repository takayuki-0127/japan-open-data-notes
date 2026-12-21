"""2623 重さを0.1刻みにした物で表を作って調べると表の大きさは何倍になり、重さを整数に丸めて調べた答えは最良から何%外れるのか？（持ち物の重さ）

企画152の共通の場の作り方で、重さを1.0〜30.0 の0.1刻みにした物の組（make_field(seed=2623, step=0.1)、10,000組・物20種・上限50）。
最良は0.1刻みの表（上限の列501）で出す。整数に丸めて調べた答え＝重さを四捨五入（floor(重さ＋0.5)）した整数で表（列51）を作って選び、
本当の重さで見る。本当の重さで上限50 を超えた組は「上限を超える」とし、超えない組だけで最良との差を出す。
確かめ：切り上げた整数で調べる、超えた組から軽さあたりのいちばん小さい物を外して収める、関係ごと、最初の5組で全部の組を調べる。
場面の乱数：物の組の種 2623（共通の場の種2613の場は field_check にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dp_best, dp_choice, brute_best, gap_pct, q_inv, field_check, FIELD_EXPECTED, RELS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2623
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。重さ0.1刻みの物の組、乱数 seed {NO}"
CAP = 50
EPS = 1e-9


def choose(wint, v, cap=CAP):
    best, take = dp_best(wint, v, cap)
    return dp_choice(take, wint, cap)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(seed=NO, step=0.1)
    w, v, rel = F["w"], F["v"], F["rel"]
    n = w.shape[1]
    cu = int(round(CAP / 0.1))                                     # 500
    best_t, _ = dp_best(F["wu"], v, cu, keep=False)
    V = best_t[:, cu]
    brute = [float(brute_best(w[k], v[k], CAP)) for k in range(5)]
    print("best", round(time.time() - t0, 1))

    # ---- 整数に四捨五入して調べる ----
    wr = np.floor(w + 0.5).astype(np.int64)
    sr = choose(wr, v)
    real_w = (w * sr).sum(1); val_r = (v * sr).sum(1).astype(float)
    over = real_w > CAP + EPS
    ok = ~over
    g_ok = gap_pct(V[ok], val_r[ok])
    # ---- 切り上げた整数で調べる（必ず上限に収まる） ----
    wc = np.ceil(w - EPS).astype(np.int64)
    sc = choose(wc, v)
    val_c = (v * sc).sum(1).astype(float)
    g_c = gap_pct(V, val_c)
    # ---- 超えた組から軽さあたりのいちばん小さい物を外して収める ----
    val_fix = val_r.copy()
    for k in np.where(over)[0]:
        s = sr[k].copy()
        while (w[k] * s).sum() > CAP + EPS:
            idx = np.where(s)[0]
            j = idx[np.argmin(v[k, idx] / w[k, idx])]
            s[j] = False
        val_fix[k] = (v[k] * s).sum()
    g_f = gap_pct(V, val_fix)
    print("choose", round(time.time() - t0, 1))

    excess = real_w[over] - CAP
    main = {
        "table_cols_tenths": cu + 1, "table_cols_int": CAP + 1, "table_ratio": (cu + 1) / (CAP + 1),
        "table_cells_tenths": n * (cu + 1), "table_cells_int": n * (CAP + 1),
        "best_mean": float(V.mean()), "brute_first5": brute, "table_first5": [float(x) for x in V[:5]],
        "brute_equal": bool(np.allclose(brute, V[:5])),
        "round_over_share": float(over.mean() * 100), "round_over_n": int(over.sum()),
        "round_over_excess_mean": float(excess.mean()), "round_over_excess_max": float(excess.max()),
        "round_over_value_gt_best_share": float((val_r[over] > V[over] + EPS).mean() * 100),
        "round_ok_gap_mean": float(g_ok.mean()), "round_ok_gap_max": float(g_ok.max()),
        "round_ok_gap_q90": float(q_inv(g_ok, 0.9)), "round_ok_equal_share": float((g_ok < EPS).mean() * 100),
        "round_ok_equal_share_of_all": float(((g_ok < EPS).sum()) / len(V) * 100),
        "ceil_gap_mean": float(g_c.mean()), "ceil_gap_max": float(g_c.max()), "ceil_equal_share": float((g_c < EPS).mean() * 100),
        "ceil_gap_q90": float(q_inv(g_c, 0.9)),
        "fix_gap_mean": float(g_f.mean()), "fix_gap_max": float(g_f.max()), "fix_equal_share": float((g_f < EPS).mean() * 100),
        "fix_gap_mean_over_only": float(g_f[over].mean()),
        "by_rel": [{"rel": k, "rel_name": RELS[k], "n_sets": int((rel == k).sum()),
                    "round_over_share": float(over[rel == k].mean() * 100),
                    "round_ok_gap_mean": float(gap_pct(V[ok & (rel == k)], val_r[ok & (rel == k)]).mean()),
                    "ceil_gap_mean": float(g_c[rel == k].mean()), "fix_gap_mean": float(g_f[rel == k].mean())}
                   for k in range(3)],
    }
    # 丸めで重さが軽く見える量（選んだ物の本当の重さの合計−丸めた重さの合計）
    main["round_sel_weight_diff_mean_over"] = float((real_w[over] - (wr * sr).sum(1)[over]).mean())
    main["share_of_all"] = {"ok_equal": float((ok & (gap_pct(V, val_r) < EPS)).mean() * 100),
                            "ok_less": float((ok & (gap_pct(V, val_r) >= EPS)).mean() * 100),
                            "over_value_le_best": float((over & (val_r <= V + EPS)).mean() * 100),
                            "over_value_gt_best": float((over & (val_r > V + EPS)).mean() * 100)}
    out["main"] = main

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rel.csv", main["by_rel"])
    meth = [{"method": "四捨五入して調べる（超えない組だけ）", "n_sets": int(ok.sum()), "gap_mean": main["round_ok_gap_mean"],
             "gap_max": main["round_ok_gap_max"], "equal_share": main["round_ok_equal_share"]},
            {"method": "切り上げて調べる", "n_sets": len(V), "gap_mean": main["ceil_gap_mean"],
             "gap_max": main["ceil_gap_max"], "equal_share": main["ceil_equal_share"]},
            {"method": "四捨五入して超えた組から外す", "n_sets": len(V), "gap_mean": main["fix_gap_mean"],
             "gap_max": main["fix_gap_max"], "equal_share": main["fix_equal_share"]}]
    wcsv(RES / "methods.csv", meth)
    with open(DATA / "sets_round.csv", "w", encoding="utf-8") as f:
        f.write("set,rel,best,round_value,round_real_weight,round_over,ceil_value,fix_value\n")
        for i in range(len(V)):
            f.write(f"{i + 1},{rel[i]},{V[i]:.0f},{val_r[i]:.0f},{real_w[i]:.1f},{int(over[i])},{val_c[i]:.0f},{val_fix[i]:.0f}\n")

    # ---- 図1：四捨五入で調べた答えの行き先 ----
    fig, ax = plt.subplots(figsize=(8.4, 2.4))
    eq = ((g_ok < EPS).sum()) / len(V) * 100
    less = ok.mean() * 100 - eq
    ov_gt = (val_r[over] > V[over] + EPS).sum() / len(V) * 100
    ov_le = over.mean() * 100 - ov_gt
    parts = [(eq, "上限内・最良と同じ", BLUE), (less, "上限内・最良より少ない", LIGHT),
             (ov_le, "上限を超える・働きは最良以下", GRAY), (ov_gt, "上限を超える・最良より多く見える", ORANGE)]
    left = 0
    for val, lab, col in parts:
        ax.barh([0], [val], left=left, color=col, height=0.5, label=f"{lab}（{val:.2f}%）")
        left += val
    ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel("組の割合（%）")
    ax.set_title("重さを整数に四捨五入して選んだ答えを本当の重さで見る（10,000組）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2)
    save(fig, f"a{NO}_round_outcome.png", SRC, y=-0.64)

    # ---- 図2：3つの調べ方の、最良からの差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    bins = np.arange(0, 32, 1.0)
    for g, lab, col in [(g_ok, "四捨五入（上限内の組だけ）", BLUE), (g_c, "切り上げ", ORANGE), (g_f, "四捨五入して超えた組から外す", GREEN)]:
        h = np.histogram(np.clip(g, 0, 30.999), bins=bins)[0] / len(g) * 100
        ax.step(bins[:-1], h, where="post", color=col, label=f"{lab}（平均{g.mean():.3f}%）", lw=1.6)
    ax.set_yscale("log"); ax.set_ylim(0.005, 100)
    ax.set_xlabel("最良より何%少ないか（1%ごと。30%以上は右端にまとめた）"); ax.set_ylabel("組の割合（%、対数の目盛り）")
    ax.set_title("整数にして調べた答えと、0.1刻みの最良との差")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_gap_hist.png", SRC)

    # ---- 図3：関係ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    labs = [RELS[k] for k in range(3)]
    v1 = [r["round_over_share"] for r in main["by_rel"]]
    v2 = [r["round_ok_gap_mean"] for r in main["by_rel"]]
    v3 = [r["ceil_gap_mean"] for r in main["by_rel"]]
    axes[0].bar(range(3), v1, color=ORANGE, width=0.55)
    for i, vv in enumerate(v1):
        axes[0].text(i, vv + 0.8, f"{vv:.2f}%", ha="center", fontsize=9)
    axes[0].set_ylim(0, max(v1) * 1.2); axes[0].set_ylabel("組の割合（%）"); axes[0].set_title("四捨五入で上限を超える組", fontsize=12)
    x = np.arange(3); wd = 0.36
    axes[1].bar(x - wd / 2, v2, wd, color=BLUE, label="四捨五入（上限内）")
    axes[1].bar(x + wd / 2, v3, wd, color=LIGHT, label="切り上げ")
    for i in range(3):
        axes[1].text(x[i] - wd / 2, v2[i] + 0.08, f"{v2[i]:.3f}", ha="center", fontsize=8)
        axes[1].text(x[i] + wd / 2, v3[i] + 0.08, f"{v3[i]:.3f}", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(v3) * 1.25); axes[1].set_ylabel("最良より何%少ないか（平均）")
    axes[1].set_title("最良との差", fontsize=12); axes[1].legend(frameon=False, fontsize=8.5, loc="upper left")
    for ax in axes:
        ax.set_xticks(range(3)); ax.set_xticklabels(labs)
    fig.suptitle("重さと働きの関係ごと", y=1.02)
    save(fig, f"a{NO}_by_rel.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
