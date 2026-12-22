"""2693 1人が預ける荷物が1〜3個のとき、人数で棚を見込むのと荷物の数で見込むのとで、要る棚の数は何段違うのか？（荷物の預かり）

企画158の共通の場（場の種2685、100日、来る人5,000・預ける3割・窓口4つ・空いた近い棚）の預けた人に、
荷物の数＝floor(3×u_items)+1（1〜3個が同じ割合）を当てる。1段4個。
人数で見込む＝ceil(人数÷4)、荷物の数で見込む＝ceil(荷物の合計÷4)。
足した物差し：1人の荷物を同じ段に置く（分けない。着いた順に詰め、入らなければ次の段）ときに実際に要る段。
場面の乱数は使わない（場面の種2693は使わない。共通の場の u_items をそのまま使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, SLOT_PER_DAN, DAN_PER_TANA,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK)

NO = 2693
SRC0 = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場、乱数 seed 2685、100日"
SRC = SRC0 + "の平均"


def items_uniform(u):
    """1〜3個が同じ割合"""
    return (np.floor(3 * u) + 1).astype(int)


def items_532(u):
    """1個5割・2個3割・3個2割"""
    return np.where(u < 0.5, 1, np.where(u < 0.8, 2, 3)).astype(int)


def dan_nosplit(items, cap):
    """1人の荷物を同じ段に置く（分けない）。着いた順に詰め、入らなければ次の段を開ける"""
    d, left = 0, 0
    for k in items:
        if k > left:
            d += 1
            left = cap
        left -= k
    return d


def ceil_div(a, b):
    return -(-int(a) // b)


def count_day(items, cap):
    n = len(items); s = int(items.sum())
    p = ceil_div(n, cap); i = ceil_div(s, cap); a = dan_nosplit(items, cap)
    return {"n": n, "items": s, "by_people": p, "by_items": i, "nosplit": a,
            "diff_items_people": i - p, "diff_nosplit_people": a - p, "diff_nosplit_items": a - i,
            "formula_actual": (s - n) / cap, "empty_slots_nosplit": a * cap - s}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def run_variant(items_list, cap, mean_items_design):
    rows = [count_day(it, cap) for it in items_list]
    out = {"cap": cap, "mean_items_design": mean_items_design}
    for k in ("n", "items", "by_people", "by_items", "nosplit", "diff_items_people", "diff_nosplit_people",
              "diff_nosplit_items", "formula_actual", "empty_slots_nosplit"):
        out[k] = summ([r[k] for r in rows])
    out["items_per_person_mean"] = float(np.mean([r["items"] / r["n"] for r in rows]))
    out["formula_design"] = float(np.mean([r["n"] for r in rows]) * (mean_items_design - 1) / cap)
    out["empty_share_nosplit_pct"] = float(np.mean([100 * r["empty_slots_nosplit"] / (r["nosplit"] * cap) for r in rows]))
    out["nosplit_over_people"] = float(np.mean([r["nosplit"] for r in rows]) / np.mean([r["by_people"] for r in rows]))
    out["items_over_people"] = float(np.mean([r["by_items"] for r in rows]) / np.mean([r["by_people"] for r in rows]))
    return out, rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    uni, mix = [], []
    share_k = []
    for D in iter_field():
        B = build_day(D)                       # 預けた人（着いた順）
        u = D["u_items"][B["idx"]]
        uni.append(items_uniform(u)); mix.append(items_532(u))
        share_k.append([float(np.mean(uni[-1] == k)) for k in (1, 2, 3)])

    main_v, rows = run_variant(uni, SLOT_PER_DAN, 2.0)
    main_v["share_1_2_3_pct"] = [100 * float(np.mean([s[k] for s in share_k])) for k in range(3)]
    main_v["tana_by_people"] = main_v["by_people"]["mean"] / DAN_PER_TANA
    main_v["tana_by_items"] = main_v["by_items"]["mean"] / DAN_PER_TANA
    main_v["tana_nosplit"] = main_v["nosplit"]["mean"] / DAN_PER_TANA
    main_v["diff_minus_formula_actual_mean"] = main_v["diff_items_people"]["mean"] - main_v["formula_actual"]["mean"]
    out["main"] = main_v

    rob = []
    for name, lst, cap, mdes in [("1段4個・1〜3個が同じ割合（主な値）", uni, 4, 2.0), ("1段6個・1〜3個が同じ割合", uni, 6, 2.0),
                                 ("1段4個・1個5割・2個3割・3個2割", mix, 4, 1.7), ("1段6個・1個5割・2個3割・3個2割", mix, 6, 1.7)]:
        v = main_v if cap == 4 and lst is uni else run_variant(lst, cap, mdes)[0]
        rob.append({"variant": name, "cap": cap, "items_per_person": v["items_per_person_mean"],
                    "by_people": v["by_people"]["mean"], "by_items": v["by_items"]["mean"], "nosplit": v["nosplit"]["mean"],
                    "diff_items_people": v["diff_items_people"]["mean"], "formula_design": v["formula_design"],
                    "formula_actual": v["formula_actual"]["mean"],
                    "diff_nosplit_people": v["diff_nosplit_people"]["mean"], "diff_nosplit_items": v["diff_nosplit_items"]["mean"],
                    "empty_share_nosplit_pct": v["empty_share_nosplit_pct"]})
    out["robust"] = rob

    # ---- 書き出し ----
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "days_dan.csv", "w", encoding="utf-8") as f:
        f.write("day,n_dep,items,dan_by_people,dan_by_items,dan_nosplit,diff_items_people,diff_nosplit_people\n")
        for d, r in enumerate(rows):
            f.write(f"{d + 1},{r['n']},{r['items']},{r['by_people']},{r['by_items']},{r['nosplit']},"
                    f"{r['diff_items_people']},{r['diff_nosplit_people']}\n")

    # ---- 図1：3つの見込み ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    lab = ["人数で見込む\n（人数÷4）", "荷物の数で見込む\n（荷物の合計÷4）", "1人の荷物を\n同じ段に置く（分けない）"]
    v = [main_v["by_people"]["mean"], main_v["by_items"]["mean"], main_v["nosplit"]["mean"]]
    ax.bar(range(3), v, color=[GRAY, BLUE, ORANGE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 12, f"{vv:,.2f}段", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, max(v) * 1.15); ax.set_ylabel("要る段の数（100日の平均）")
    ax.set_title("1人1〜3個の荷物：見込み方で要る段の数が変わる（1段4個）", fontsize=12)
    save(fig, "a2693_dan_three_ways.png", SRC)

    # ---- 図2：日ごとの預けた人数と段 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    nn = np.array([r["n"] for r in rows])
    for key, col, lb in [("nosplit", ORANGE, "1人の荷物を同じ段に置く"), ("by_items", BLUE, "荷物の数で見込む"),
                         ("by_people", GRAY, "人数で見込む")]:
        ax.scatter(nn, [r[key] for r in rows], s=14, color=col, label=lb, alpha=0.85)
    ax.set_xlabel("その日に預けた人数"); ax.set_ylabel("要る段の数")
    ax.set_ylim(0, None)
    ax.legend(fontsize=9, loc="center right", frameon=False)
    ax.set_title("日ごとの段の数（100日、1日1点）", fontsize=12)
    save(fig, "a2693_days_scatter.png", SRC0)

    # ---- 図3：段の大きさと荷物の数の割合を変える ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    w = 0.26; x = np.arange(len(rob))
    for j, (key, col, lb) in enumerate([("by_people", GRAY, "人数で見込む"), ("by_items", BLUE, "荷物の数で見込む"),
                                        ("nosplit", ORANGE, "同じ段に置く（分けない）")]):
        vals = [r[key] for r in rob]
        ax.bar(x + (j - 1) * w, vals, width=w, color=col, label=lb)
        for xi, vv in zip(x, vals):
            ax.text(xi + (j - 1) * w, vv + 8, f"{vv:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["1段4個\n1〜3個が同じ割合", "1段6個\n1〜3個が同じ割合", "1段4個\n1個5割・2個3割・3個2割",
                        "1段6個\n1個5割・2個3割・3個2割"], fontsize=8.5)
    ax.set_ylabel("要る段の数（100日の平均）"); ax.set_ylim(0, max(r["nosplit"] for r in rob) * 1.15)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_title("段の大きさと荷物の数の割合を変える", fontsize=12)
    save(fig, "a2693_robust.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
