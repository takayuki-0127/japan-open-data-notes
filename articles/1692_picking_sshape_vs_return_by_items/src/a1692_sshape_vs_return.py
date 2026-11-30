"""1692 通路を全部通り抜ける回り方と、品のある通路ごとに奥まで入って戻る回り方は、1回に取る品の数と置き方で、どちらが短くなるのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合は順位の −0.8 乗に比例、1日800件×20日の注文。まとめ方は来た順に k 件まで（1回40品まで）。
k＝1・2・3・5・10・13、置き方は品番の順と出る割合の順。回り方は
  通り抜け：品のある通路を全部通り抜ける（共通の場の既定。m が奇数なら最後の通路は奥の品まで行って戻る）
  奥まで戻る：品のある通路ごとに手前から入り、いちばん奥の品まで行って戻る
確かめ：場面の乱数（seed 1692、場とは別の生成器）で同じ作り方の20日分を50組作り直す（品の順位と λ は場の値のまま）。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    layout_by_number, layout_by_score, batch_fifo, trip_lengths, N_ORDERS, N_AISLES)

SEED = 1692
KS = [1, 2, 3, 5, 10, 13]
SETS = 50
LAYOUTS = {"number": "品番の順", "popular": "出る割合の順"}
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直しの50組は seed 1692）"


def r4(x):
    return float(round(float(x), 4))


def run(ptr, items, aisle, y, k):
    """回ごとの2つの回り方の道のりと、回ごとの品数・通る通路の数"""
    bid = batch_fifo(ptr, k)
    lines = np.diff(ptr)
    bl = np.repeat(bid, lines)
    nt = int(bid.max()) + 1
    al, yl = aisle[items - 1], y[items - 1]
    s = trip_lengths(bl, al, yl, nt, route="s")
    r = trip_lengths(bl, al, yl, nt, route="return")
    has = np.zeros((nt, N_AISLES), dtype=bool)
    has[bl, al - 1] = True
    m = has.sum(axis=1)
    n_lines = np.bincount(bl, minlength=nt)
    return s, r, m, n_lines


def summary(s, r, m, n_lines, n_orders=N_ORDERS):
    ps, pr = s.sum() / n_orders, r.sum() / n_orders
    pb = np.minimum(s, r).sum() / n_orders
    return {"trips": int(len(s)), "lines_per_trip": r4(n_lines.mean()), "aisles_per_trip": r4(m.mean()),
            "per_order_s": r4(ps), "per_order_return": r4(pr), "diff_return_minus_s": r4(pr - ps),
            "return_vs_s_pct": r4(100 * (pr / ps - 1)), "per_order_shorter_each_trip": r4(pb),
            "trips_return_shorter_pct": r4(100 * (r < s).mean()), "trips_equal_pct": r4(100 * (r == s).mean()),
            "trips_s_shorter_pct": r4(100 * (r > s).mean()),
            "trips_m1_pct": r4(100 * (m == 1).mean())}


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    lay = {"number": layout_by_number(), "popular": layout_by_score(f["p"])}

    rows, trip_rows, by_m = [], [], []
    main_res = {}
    for ln, (aisle, y) in lay.items():
        main_res[ln] = {}
        for k in KS:
            s, r, m, nl = run(f["ptr"], f["items"], aisle, y, k)
            sm = summary(s, r, m, nl)
            main_res[ln][str(k)] = sm
            rows.append({"layout": ln, "k": k, **sm})
            trip_rows.append(pd.DataFrame({"layout": ln, "k": k, "trip": np.arange(1, len(s) + 1), "lines": nl,
                                           "aisles": m, "s_m": s, "return_m": r}))
            for mm in range(1, N_AISLES + 1):
                sel = m == mm
                if sel.sum() == 0:
                    continue
                by_m.append({"layout": ln, "k": k, "aisles": mm, "trips": int(sel.sum()),
                             "return_shorter": int((r[sel] < s[sel]).sum()), "equal": int((r[sel] == s[sel]).sum()),
                             "s_shorter": int((r[sel] > s[sel]).sum()),
                             "mean_s": r4(s[sel].mean()), "mean_return": r4(r[sel].mean())})
    cond = pd.DataFrame(rows)
    cond.to_csv(RES / "conditions.csv", index=False)
    bym = pd.DataFrame(by_m)
    bym.to_csv(RES / "by_aisles.csv", index=False)
    trips = pd.concat(trip_rows, ignore_index=True)
    trips.to_csv(DATA / "trips_field.csv", index=False, float_format="%.1f")

    # 通る通路の数ごと（k と置き方をまとめて）
    agg = bym.groupby(["layout", "aisles"])[["trips", "return_shorter", "equal", "s_shorter"]].sum().reset_index()
    by_m_pooled = {}
    for ln in lay:
        a = agg[agg.layout == ln]
        by_m_pooled[ln] = {str(int(x.aisles)): {"trips": int(x.trips),
                                                "return_shorter_pct": r4(100 * x.return_shorter / x.trips),
                                                "equal_pct": r4(100 * x.equal / x.trips),
                                                "s_shorter_pct": r4(100 * x.s_shorter / x.trips)}
                           for x in a.itertuples()}
    # 偶数と奇数の通路の数（m＝2〜10）
    parity = {}
    for ln in lay:
        a = agg[(agg.layout == ln) & (agg.aisles >= 2)]
        for name, sel in (("even", a.aisles % 2 == 0), ("odd", a.aisles % 2 == 1)):
            b = a[sel]
            parity[f"{ln}_{name}"] = {"trips": int(b.trips.sum()),
                                      "return_shorter_pct": r4(100 * b.return_shorter.sum() / b.trips.sum()),
                                      "s_shorter_pct": r4(100 * b.s_shorter.sum() / b.trips.sum())}

    # どの k から通り抜けが短くなるか（場の注文）
    cross = {}
    for ln in lay:
        c = cond[cond.layout == ln]
        s_short = c[c.diff_return_minus_s > 0].k.tolist()
        cross[ln] = {"k_return_shorter": c[c.diff_return_minus_s < 0].k.tolist(), "k_s_shorter": s_short}

    # 確かめ：50組を作り直す
    rng = np.random.default_rng(SEED)
    rob = []
    for st in range(SETS):
        ptr, items, _ = gen_orders(rng, f["p"], f["lam"], fast=True)
        for ln, (aisle, y) in lay.items():
            for k in KS:
                s, r, m, nl = run(ptr, items, aisle, y, k)
                rob.append({"set": st + 1, "layout": ln, "k": k, "per_order_s": r4(s.sum() / N_ORDERS),
                            "per_order_return": r4(r.sum() / N_ORDERS),
                            "diff_return_minus_s": r4((r.sum() - s.sum()) / N_ORDERS)})
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "sets50.csv", index=False)
    rob_sum = {}
    for ln in lay:
        rob_sum[ln] = {}
        for k in KS:
            d = rob[(rob.layout == ln) & (rob.k == k)].diff_return_minus_s
            rob_sum[ln][str(k)] = {"diff_min": r4(d.min()), "diff_max": r4(d.max()), "diff_mean": r4(d.mean()),
                                   "sets_return_shorter": int((d < 0).sum()), "sets_s_shorter": int((d > 0).sum())}

    out = {"field_check": got, "field_check_ok": ok, "main": main_res, "by_aisles_pooled_over_k": by_m_pooled,
           "parity_aisles_2_to_10": parity, "which_shorter_by_k": cross, "sets50": rob_sum,
           "seed_field": 1689, "seed_scene": SEED, "run_sec": round(time.time() - t0, 1)}
    out.pop("run_sec")
    with open(RES / "a1692_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)

    # 図1：k ごとの1件あたりの道のり
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, ln in zip(axes, lay):
        c = cond[cond.layout == ln]
        ax.plot(c.k, c.per_order_s, "-o", color=BLUE, label="通路を全部通り抜ける")
        ax.plot(c.k, c.per_order_return, "-s", color=ORANGE, label="通路ごとに奥まで入って戻る")
        ax.set_xticks(KS)
        ax.set_xlabel("1回にまとめる件数 k（来た順、1回40品まで）")
        ax.set_title(f"置き方：{LAYOUTS[ln]}")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("1件あたりの道のり（m/件）")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("2つの回り方の1件あたりの道のり（場の注文16,000件）", y=1.02)
    save(fig, "a1692_per_order_by_k.png", SRC)

    # 図2：通る通路の数ごとに、どちらが短かった回か
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, ln in zip(axes, lay):
        a = agg[agg.layout == ln]
        xs = a.aisles.values
        rs = 100 * a.return_shorter.values / a.trips.values
        eq = 100 * a.equal.values / a.trips.values
        ss = 100 * a.s_shorter.values / a.trips.values
        ax.bar(xs, rs, color=ORANGE, label="奥まで戻るが短い")
        ax.bar(xs, eq, bottom=rs, color=LIGHT, label="同じ")
        ax.bar(xs, ss, bottom=rs + eq, color=BLUE, label="通り抜けが短い")
        ax.set_xticks(range(1, N_AISLES + 1))
        ax.set_ylim(0, 100)
        ax.set_xlabel("1回で品のある通路の数")
        ax.set_title(f"置き方：{LAYOUTS[ln]}（k の6通りの回を合わせた）")
    axes[0].set_ylabel("回の割合（%）")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("どちらの回り方が短かった回か（品のある通路の数ごと）", y=1.02)
    save(fig, "a1692_trip_winner_by_aisles.png", SRC, y=-0.09)

    # 図3：差（奥まで戻る − 通り抜け）と50組の幅
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    w = 0.38
    xs = np.arange(len(KS))
    for i, (ln, col) in enumerate((("number", BLUE), ("popular", ORANGE))):
        c = cond[cond.layout == ln]
        lo = np.array([rob_sum[ln][str(k)]["diff_min"] for k in KS])
        hi = np.array([rob_sum[ln][str(k)]["diff_max"] for k in KS])
        v = c.diff_return_minus_s.values
        ax.bar(xs + (i - 0.5) * w, v, w, color=col, label=f"{LAYOUTS[ln]}（場の注文）")
        ax.vlines(xs + (i - 0.5) * w, lo, hi, color=INK, lw=1.2)
        ax.hlines(np.r_[lo, hi], np.r_[xs, xs] + (i - 0.5) * w - 0.06, np.r_[xs, xs] + (i - 0.5) * w + 0.06,
                  color=INK, lw=1.2)
        for x0, vv in zip(xs + (i - 0.5) * w, v):
            ax.text(x0, vv + (0.45 if vv >= 0 else -0.45), f"{vv:+.4f}", ha="center",
                    va="bottom" if vv >= 0 else "top", fontsize=7)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"k={k}" for k in KS])
    ax.set_ylabel("奥まで戻る − 通り抜け（m/件）")
    ax.set_title("1件あたりの道のりの差（0より上は通り抜けが短い。線は作り直した50組の最小〜最大）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1692_diff_sets50.png", SRC)
    print(json.dumps({"check": got, "ok": ok}, ensure_ascii=False))
    print(cond.to_string())
    print(json.dumps(rob_sum, ensure_ascii=False))
    print(json.dumps(by_m_pooled, ensure_ascii=False))
    print(json.dumps(parity, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
