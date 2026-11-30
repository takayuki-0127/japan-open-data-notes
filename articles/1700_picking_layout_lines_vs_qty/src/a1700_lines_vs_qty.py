"""1700 置き場所を「出る回数」の順で決めるか「出る個数」の順で決めるかで、歩く道のりはどれだけ違うのか（ピッキングの道のり）

企画75の共通の場（種1689）：架空の倉庫（通路10本×20m・間隔3m・400区画、出口は手前の左の端）、品400、
出る割合 p は順位の −0.8 乗に比例、1行の個数は 1＋ポアソン分布（平均 λ−1、λ は品ごとに1〜10）、1日800件×20日の注文。
置き方：①出る回数の順（p の大きい品から出口に近い区画へ）②出る個数の順（p×λ の大きい品から）。比べに品番の順（既定）。
区画の並べ方は、出口からの x＋y の短い順（同じなら通路の番号の小さい順、同じ通路なら左側が先）。
回り方は通路を全部通り抜ける回り方。k＝1 と k＝10（来た順、1回40品まで。上限は行の数で数え、個数は数えない）。
確かめ：①奥まで入って戻る回り方 ②場の注文で数えた行の数・個数の合計の順で置く ③場面の乱数（seed 1700）で20日分を10組作り直す。
"""
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field, gen_orders,
                    layout_by_number, layout_by_score, slot_order, batch_fifo, per_order_distance, N_ORDERS, N_ITEMS,
                    AISLE_GAP)

SEED = 1700
N_SETS = 10
KS = [1, 10]
NEAR = 80        # 出口に近い80区画（400区画の2割）
SRC = "出典：架空の倉庫と注文（作成者が置いた値。共通の場は乱数 seed 1689、作り直した注文は seed 1700）"
JP = {"lines": "出る回数の順（p）", "qty": "出る個数の順（p×λ）", "number": "品番の順（既定）",
      "obs_lines": "場の注文の行の数の順", "obs_qty": "場の注文の個数の合計の順"}


def r4(x):
    return float(round(float(x), 4))


def run(ptr, items, aisle, y, k, route="s"):
    bid = batch_fifo(ptr, k)
    per, _ = per_order_distance(ptr, items, aisle, y, bid, route=route)
    return r4(per)


def main():
    t0 = time.time()
    f = make_field()
    got, ok = check_field(f)
    ptr, items, qty, p, lam = f["ptr"], f["items"], f["qty"], f["p"], f["lam"]
    obs_lines = np.bincount(items - 1, minlength=N_ITEMS).astype(float)
    obs_qty = np.bincount(items - 1, weights=qty, minlength=N_ITEMS)
    lays = {"number": layout_by_number(), "lines": layout_by_score(p), "qty": layout_by_score(p * lam),
            "obs_lines": layout_by_score(obs_lines), "obs_qty": layout_by_score(obs_qty)}

    # 出口に近い80区画に置かれた品
    sa, sy = slot_order()
    near_set = set(zip(sa[:NEAR].tolist(), sy[:NEAR].tolist()))
    near_info = {}
    for key in ("number", "lines", "qty"):
        a, y = lays[key]
        is_near = np.array([(int(a[n]), float(y[n])) in near_set for n in range(N_ITEMS)])
        line_near = is_near[items - 1]
        near_info[key] = {"share_of_lines_in_near80_pct": r4(100 * line_near.mean()),
                          "share_of_qty_in_near80_pct": r4(100 * qty[line_near].sum() / qty.sum()),
                          "p_sum_of_near80_pct": r4(100 * p[is_near].sum()),
                          "lam_mean_of_near80": r4(lam[is_near].mean()),
                          "line_y_mean_m": r4(y[items - 1].mean()),
                          "line_x_mean_m": r4(AISLE_GAP * (a[items - 1] - 1).mean())}
    # 2つの置き方で上位80品がどれだけ重なるか
    top_lines = set(np.lexsort((np.arange(N_ITEMS), -p))[:NEAR].tolist())
    top_qty = set(np.lexsort((np.arange(N_ITEMS), -(p * lam)))[:NEAR].tolist())
    overlap80 = len(top_lines & top_qty)
    moved = np.array(sorted(top_qty - top_lines))            # 個数の順で近い80区画に入った品（回数の順では入らない）
    dropped = np.array(sorted(top_lines - top_qty))

    rows = []
    for route in ("s", "return"):
        for key in ("number", "lines", "qty", "obs_lines", "obs_qty"):
            a, y = lays[key]
            for k in KS:
                rows.append({"route": route, "layout": key, "k": k, "per_order_m": run(ptr, items, a, y, k, route)})

    def g(route, key, k):
        return next(r["per_order_m"] for r in rows if r["route"] == route and r["layout"] == key and r["k"] == k)

    comp = {}
    for route in ("s", "return"):
        comp[route] = {}
        for k in KS:
            L, Q, N = g(route, "lines", k), g(route, "qty", k), g(route, "number", k)
            comp[route][f"k{k}"] = {"lines_m": L, "qty_m": Q, "number_m": N, "qty_minus_lines_m": r4(Q - L),
                                    "qty_over_lines_pct": r4(100 * (Q / L - 1)),
                                    "cut_vs_number_lines_pct": r4(100 * (1 - L / N)),
                                    "cut_vs_number_qty_pct": r4(100 * (1 - Q / N)),
                                    "qty_keeps_share_of_cut_pct": r4(100 * (N - Q) / (N - L)),
                                    "obs_lines_m": g(route, "obs_lines", k), "obs_qty_m": g(route, "obs_qty", k),
                                    "obs_qty_over_obs_lines_pct": r4(100 * (g(route, "obs_qty", k) /
                                                                            g(route, "obs_lines", k) - 1))}

    # 確かめ③：作り直した注文（置き方は p と p×λ のまま）
    rng = np.random.default_rng(SEED)
    sets = []
    for s in range(N_SETS):
        sp, si, _ = gen_orders(rng, p, lam, fast=True)
        row = {"set": s + 1}
        for key in ("number", "lines", "qty"):
            a, y = lays[key]
            for k in KS:
                row[f"{key}_k{k}"] = run(sp, si, a, y, k)
        for k in KS:
            row[f"qty_over_lines_pct_k{k}"] = r4(100 * (row[f"qty_k{k}"] / row[f"lines_k{k}"] - 1))
        sets.append(row)
    rs = {f"k{k}": {"min": min(r[f"qty_over_lines_pct_k{k}"] for r in sets),
                    "max": max(r[f"qty_over_lines_pct_k{k}"] for r in sets)} for k in KS}

    # 書き出し
    with open(RES / "layouts_by_route.csv", "w", encoding="utf-8") as fh:
        fh.write("route,layout,k,per_order_m\n")
        for r in rows:
            fh.write(f"{r['route']},{r['layout']},{r['k']},{r['per_order_m']}\n")
    sk = list(sets[0].keys())
    with open(RES / "resample_sets.csv", "w", encoding="utf-8") as fh:
        fh.write(",".join(sk) + "\n")
        for r in sets:
            fh.write(",".join(str(r[c]) for c in sk) + "\n")
    with open(DATA / "items_layouts.csv", "w", encoding="utf-8") as fh:
        fh.write("item,rank,share,lam,share_x_lam,field_lines,field_qty,"
                 "lines_aisle,lines_y_m,qty_aisle,qty_y_m,number_aisle,number_y_m\n")
        for n in range(N_ITEMS):
            v = []
            for key in ("lines", "qty", "number"):
                a, y = lays[key]
                v += [str(int(a[n])), f"{y[n]:.1f}"]
            fh.write(f"{n + 1},{int(f['rank'][n])},{p[n]:.6f},{int(lam[n])},{p[n] * lam[n]:.6f},"
                     f"{int(obs_lines[n])},{int(obs_qty[n])}," + ",".join(v) + "\n")

    main_json = {"field_check": got, "field_check_ok": bool(ok), "compare": comp, "near80": near_info,
                 "top80_overlap_items": overlap80,
                 "moved_into_near80_by_qty": {"n": int(moved.size), "lam_mean": r4(lam[moved].mean()),
                                              "p_sum_pct": r4(100 * p[moved].sum())},
                 "dropped_from_near80_by_qty": {"n": int(dropped.size), "lam_mean": r4(lam[dropped].mean()),
                                                "p_sum_pct": r4(100 * p[dropped].sum())},
                 "lam_mean_all": r4(lam.mean()),
                 "same_value_items": {"p": int(N_ITEMS - np.unique(p).size),
                                      "p_x_lam": int(N_ITEMS - np.unique(p * lam).size),
                                      "field_lines": int(N_ITEMS - np.unique(obs_lines).size),
                                      "field_qty": int(N_ITEMS - np.unique(obs_qty).size)},
                 "resample": {"sets": N_SETS, "seed": SEED, "qty_over_lines_pct_range": rs}}
    with open(RES / "a1700_main.json", "w", encoding="utf-8") as fh:
        json.dump(main_json, fh, ensure_ascii=False, indent=1)

    # 図1：3つの置き方の1件あたりの道のり
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    keys = ("number", "lines", "qty")
    cols = (GRAY, BLUE, ORANGE)
    for ax, k in zip(axes, KS):
        v = [g("s", key, k) for key in keys]
        ax.bar(range(3), v, 0.6, color=cols)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.01, f"{vv:.4f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3), [JP[key].replace("の順", "の順\n") for key in keys], fontsize=9)
        ax.set_ylim(0, max(v) * 1.15)
        ax.set_ylabel("1件あたりの道のり（m）")
        ax.set_title("1件ずつ（k＝1）" if k == 1 else "10件まとめ（k＝10）")
    fig.suptitle("置き場所を出る回数の順で決めるか、出る個数の順で決めるか", y=1.02)
    save(fig, "a1700_per_order_layouts.png", SRC + "。通路を全部通り抜ける回り方、1回40品まで")

    # 図2：品ごとの p と λ、近い80区画に入る品
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    base = np.array([n for n in range(N_ITEMS) if n not in top_lines and n not in top_qty], dtype=int)
    both = np.array(sorted(top_lines & top_qty), dtype=int)
    jit = (np.arange(N_ITEMS) % 7 - 3) * 0.05
    ax.scatter(p[base] * 100, lam[base] + jit[base], s=10, color=LIGHT, label="どちらでも近い80区画に入らない")
    ax.scatter(p[both] * 100, lam[both] + jit[both], s=14, color=GRAY, label="どちらでも近い80区画に入る")
    ax.scatter(p[dropped] * 100, lam[dropped] + jit[dropped], s=18, color=BLUE, label="回数の順だけで入る")
    ax.scatter(p[moved] * 100, lam[moved] + jit[moved], s=18, color=ORANGE, label="個数の順だけで入る")
    ax.set_xscale("log")
    ax.set_xlabel("品の出る割合 p（%、対数の目盛り）")
    ax.set_ylabel("1行の個数の平均 λ（重なりを避けて少しずらした）")
    ax.set_yticks(range(1, 11))
    ax.set_title("個数の順にすると、λ の大きい品が出口の近くに入る")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save(fig, "a1700_items_p_lam.png", SRC + "。近い80区画＝出口からの x＋y が短い順に80区画")

    # 図3：確かめ（回り方・場の注文で数えた順）
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    labs = [("s", "通り抜け・p と p×λ"), ("s_obs", "通り抜け・場の注文の行の数と個数"),
            ("return", "奥まで入って戻る・p と p×λ")]
    xs = np.arange(len(KS)); w = 0.26
    for j, ((key, lab), c) in enumerate(zip(labs, (BLUE, GREEN, ORANGE))):
        if key == "s_obs":
            v = [comp["s"][f"k{k}"]["obs_qty_over_obs_lines_pct"] for k in KS]
        else:
            v = [comp[key][f"k{k}"]["qty_over_lines_pct"] for k in KS]
        ax.bar(xs + (j - 1) * w, v, w, color=c, label=lab)
        for xx, vv in zip(xs + (j - 1) * w, v):
            ax.text(xx, vv + 0.4, f"{vv:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs, ["1件ずつ（k＝1）", "10件まとめ（k＝10）"])
    ax.set_ylim(0, max(comp["s"]["k1"]["qty_over_lines_pct"], comp["return"]["k1"]["qty_over_lines_pct"]) * 1.25)
    ax.set_ylabel("個数の順が回数の順より長い割合（%）")
    ax.set_title("置き方の決め方を変えた確かめ")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1700_check.png", SRC + "。%は小数第2位までの表示")
    print("done", round(time.time() - t0, 1), "s", "field ok" if ok else "FIELD MISMATCH")


if __name__ == "__main__":
    main()
