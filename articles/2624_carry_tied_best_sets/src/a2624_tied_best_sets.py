"""2624 働きの合計が同じ最良の選び方が何通りもある組は何%あり、どれを答えにするかで持ち物の重さはいくつ違うのか？（持ち物の重さ）

企画152の共通の場（場の種2613、物20種・各1個まで・上限50・10,000組）のまま。
dp_ties で、重さちょうど c（0〜50）の最良の働きと、その選び方の数を出し、最良の働き（上限50 の中の最大）になる選び方を全部数える。
重さの違い＝最良の選び方の詰めた重さの最大−最小。dp_choice の決まりで選んだ答えが重さの最小になっている割合も数える。
確かめ：上限20・100、関係ごと、最初の10組と何通りもある最初の5組で全部の組（2^20通り）を調べて数え直す、
働きに小さなばらつきを足す（場面の乱数 seed 2624）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, dp_ties, field_check, FIELD_EXPECTED, W_CAP, RELS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2624
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場、乱数 seed 2613"


def ties(F, cap, v=None):
    v = F["v"] if v is None else v
    f, cnt = dp_ties(F["wu"], v, cap)
    best = f.max(1)
    ism = f == best[:, None]
    nopt = (cnt * ism).sum(1)
    cs = np.arange(cap + 1)[None, :]
    wmax = np.where(ism, cs, -1).max(1)
    wmin = np.where(ism, cs, 10 ** 6).min(1)
    return best, nopt, wmin, wmax


def summary(F, cap, v=None, b=None):
    best, nopt, wmin, wmax = ties(F, cap, v)
    multi = nopt > 1
    dw = wmax - wmin
    r = {"cap": cap, "multi_share": float(multi.mean() * 100), "nopt_mean_when_multi": float(nopt[multi].mean()),
         "nopt_max": int(nopt.max()), "diff_weight_share": float((dw > 0).mean() * 100),
         "dw_mean_when_multi": float(dw[multi].mean()), "dw_mean_when_diff": float(dw[dw > 0].mean()) if (dw > 0).any() else 0.0,
         "dw_max": int(dw.max()),
         "by_rel_multi": [float(multi[F["rel"] == k].mean() * 100) for k in range(3)],
         "by_rel_diff_weight": [float((dw > 0)[F["rel"] == k].mean() * 100) for k in range(3)]}
    if b is not None:
        r["value_equal_to_best_set"] = bool(np.allclose(best, b["value"]))
        r["chosen_is_min_weight_share"] = float(np.isclose(b["weight"], wmin)[multi].mean() * 100)
        r["chosen_is_min_weight_share_when_diff"] = float(np.isclose(b["weight"], wmin)[multi & (dw > 0)].mean() * 100)
        r["chosen_is_max_weight_share"] = float(np.isclose(b["weight"], wmax)[multi & (dw > 0)].mean() * 100)
    return r, best, nopt, wmin, wmax


def brute_ties(w, v, cap):
    """全部の組（2^n）を調べ、最良の働きと、その選び方の数・重さの最小と最大を出す（確かめ用）"""
    w = np.asarray(w, dtype=np.int64); v = np.asarray(v, dtype=np.int64); n = len(w)
    lo = 16
    bits = ((np.arange(1 << lo)[:, None] >> np.arange(lo)[None, :]) & 1).astype(np.int64)
    bw, bv = bits @ w[:lo], bits @ v[:lo]
    top, cnt, wl, wh = -1, 0, None, None
    for hi in range(1 << (n - lo)):
        hb = (hi >> np.arange(n - lo)) & 1
        ww = bw + int(hb @ w[lo:]); vv = bv + int(hb @ v[lo:])
        ok = ww <= cap
        if not ok.any():
            continue
        m = int(vv[ok].max())
        hit = ok & (vv == m)
        if m > top:
            top, cnt, wl, wh = m, int(hit.sum()), int(ww[hit].min()), int(ww[hit].max())
        elif m == top:
            cnt += int(hit.sum()); wl = min(wl, int(ww[hit].min())); wh = max(wh, int(ww[hit].max()))
    return top, cnt, wl, wh


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    b = best_set(F)
    m, best, nopt, wmin, wmax = summary(F, W_CAP, b=b)
    multi = nopt > 1
    dw = wmax - wmin
    # 何通りもある組での、選び方の数の分かれ方
    m["nopt_q50_when_multi"] = float(np.median(nopt[multi]))
    m["nopt_2_share_of_multi"] = float((nopt[multi] == 2).mean() * 100)
    k = int(np.argmax(nopt))
    m["nopt_max_set"] = k + 1; m["nopt_max_set_rel"] = RELS[int(F["rel"][k])]
    m["nopt_max_set_best"] = int(best[k])
    kd = int(np.argmax(dw))
    m["dw_max_set"] = kd + 1; m["dw_max_set_wmin"] = int(wmin[kd]); m["dw_max_set_wmax"] = int(wmax[kd])
    m["dw_max_set_best"] = int(best[kd]); m["dw_max_set_nopt"] = int(nopt[kd])
    m["chosen_weight_mean_multi"] = float(b["weight"][multi].mean())
    m["wmin_mean_multi"] = float(wmin[multi].mean()); m["wmax_mean_multi"] = float(wmax[multi].mean())
    m["nopt_share_pct_1to10_and_11plus"] = [float(x) for x in np.bincount(np.minimum(nopt, 11), minlength=12)[1:] / len(nopt) * 100]
    m["dw_share_pct_of_all_multi_only"] = [float(x) for x in np.bincount(dw[multi], minlength=int(dw.max()) + 1) / len(nopt) * 100]
    m["n_sets_by_rel"] = [int((F["rel"] == r).sum()) for r in range(3)]
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：全部の組を調べて数え直す（最初の10組と、何通りもある最初の5組） ----
    idx = list(range(10))
    extra = [int(i) for i in np.where(multi)[0] if i >= 10][:5]
    rows = []
    for i in idx + extra:
        bt = brute_ties(F["w"][i], F["v"][i], W_CAP)
        rows.append({"set": i + 1, "brute_best": bt[0], "table_best": int(best[i]), "brute_count": bt[1], "table_count": int(nopt[i]),
                     "brute_wmin": bt[2], "table_wmin": int(wmin[i]), "brute_wmax": bt[3], "table_wmax": int(wmax[i])})
    allok = all(r["brute_best"] == r["table_best"] and r["brute_count"] == r["table_count"] and r["brute_wmin"] == r["table_wmin"]
                and r["brute_wmax"] == r["table_wmax"] for r in rows)
    out["brute_check"] = {"rows": rows, "all_equal": allok, "n_sets": len(rows),
                          "n_multi_in_first10": int(multi[:10].sum())}
    print("brute", round(time.time() - t0, 1))

    # ---- 確かめ2：上限20・100 ----
    caps = []
    for cap in (20, 100):
        r = summary(F, cap, b=best_set(F, cap))[0]
        caps.append(r)
    out["caps"] = caps
    # ---- 確かめ3：働きに小さなばらつき（働き×1000＋整数0〜9、seed 2624） ----
    rng = np.random.default_rng(NO)
    noise = rng.integers(0, 10, F["v"].shape)
    vn = F["v"] * 1000 + noise
    rn, bn, nn, _, _ = summary(F, W_CAP, v=vn)
    rn["note"] = "働き×1000＋整数0〜9（20種の足し合わせで最大180＜1000なので、もとの最良の中から選ぶ）"
    rn["best_within_orig_best"] = bool(np.all(np.floor(bn / 1000) == best))
    out["noise"] = rn
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows_:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "brute_check.csv", rows)
    cap_rows = []
    for r in [caps[0], m, caps[1]]:
        cap_rows.append({"cap": r["cap"], "multi_share": r["multi_share"], "nopt_mean_when_multi": r["nopt_mean_when_multi"],
                         "nopt_max": r["nopt_max"], "diff_weight_share": r["diff_weight_share"],
                         "dw_mean_when_multi": r["dw_mean_when_multi"], "dw_max": r["dw_max"],
                         "multi_rel0": r["by_rel_multi"][0], "multi_rel1": r["by_rel_multi"][1], "multi_rel2": r["by_rel_multi"][2]})
    wcsv(RES / "robust_caps.csv", cap_rows)
    with open(DATA / "sets_ties.csv", "w", encoding="utf-8") as f:
        f.write("set,rel,best,n_best_choices,weight_min,weight_max,chosen_weight\n")
        for i in range(len(best)):
            f.write(f"{i + 1},{F['rel'][i]},{best[i]},{nopt[i]},{wmin[i]},{wmax[i]},{b['weight'][i]:.0f}\n")

    # ---- 図1：最良の選び方の数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    vals = np.bincount(np.minimum(nopt, 11))[1:]
    labs = [str(i) for i in range(1, 11)] + ["11以上"]
    vals = np.concatenate([vals, np.zeros(11 - len(vals), int)])
    pct = vals / len(nopt) * 100
    ax.bar(range(11), pct, color=[GRAY] + [BLUE] * 10, width=0.65)
    for i, p in enumerate(pct):
        ax.text(i, p * 1.15, f"{p:.2f}%", ha="center", fontsize=7.5)
    ax.set_yscale("log"); ax.set_ylim(0.005, 300)
    ax.set_xticks(range(11)); ax.set_xticklabels(labs)
    ax.set_xlabel("働きの合計が最良と同じになる選び方の数（通り）"); ax.set_ylabel("組の割合（%、対数の目盛り）")
    ax.set_title("最良の選び方は何通りあるか（10,000組・上限50）")
    save(fig, f"a{NO}_n_choices.png", SRC)

    # ---- 図2：重さの違い ----
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    dmax = int(dw.max())
    cnt_dw = np.bincount(dw[multi], minlength=dmax + 1)
    pct_dw = cnt_dw / len(nopt) * 100
    ax.bar(range(dmax + 1), pct_dw, color=[GRAY] + [ORANGE] * dmax, width=0.65)
    for i, p in enumerate(pct_dw):
        if p > 0:
            ax.text(i, p + 0.3, f"{p:.2f}%", ha="center", fontsize=8)
    ax.set_xticks(range(dmax + 1)); ax.set_ylim(0, pct_dw.max() * 1.15)
    ax.set_xlabel("最良の選び方どうしの詰めた重さの違い（最大−最小）")
    ax.set_ylabel("全10,000組に対する割合（%）")
    ax.set_title(f"最良が何通りもある組（{m['multi_share']:.2f}%）の、重さの違いの分かれ方")
    save(fig, f"a{NO}_weight_diff.png", SRC + "。灰色は、何通りもあっても重さが同じ組")

    # ---- 図3：上限と関係ごとの、何通りもある組の割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(3); wd = 0.25
    for j, (r, col) in enumerate(zip([caps[0], m, caps[1]], [LIGHT, BLUE, INK])):
        ys = r["by_rel_multi"]
        ax.bar(x + (j - 1) * wd, ys, wd, color=col, label=f"上限{r['cap']}（全体{r['multi_share']:.2f}%）")
        for i, yy in enumerate(ys):
            ax.text(x[i] + (j - 1) * wd, yy + 0.8, f"{yy:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([RELS[k] for k in range(3)])
    ax.set_ylabel("最良が何通りもある組（%）")
    ax.set_ylim(0, max(max(r["by_rel_multi"]) for r in [caps[0], m, caps[1]]) * 1.2)
    ax.set_title("重さと働きの関係・重さの上限ごと")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_by_rel_cap.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
