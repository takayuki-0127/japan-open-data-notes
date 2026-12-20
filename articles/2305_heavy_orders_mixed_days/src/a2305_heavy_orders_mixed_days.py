"""2305 1件の時間を平均3分として人数を決めると、品の多い注文がまざる日に、締めまでの注文を出しきれない割合はどれだけ高いのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。場面の乱数は default_rng(2305) から perm（90日の並べかえ）→ u（97×8000、一様）の順に引く。
品の多い日＝perm の先頭18個（数える日の番号0〜89。場の日は＋7）。品の多い日だけ、u＜0.15 の注文の品の数に3を足す。
出しきれない割合＝1−当日の割合（締めまで）を、品の多い日・それ以外の日・品の多い日の翌日（品の多い日を除く）で、合計どうしの比で出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, staff_minutes, field_check, FIELD_EXPECTED, round_half_up,
                    WARM_DAYS, DAYS, FIELD_DAYS, MAXN, BASE_ORDERS, PEOPLE, LUNCH_RATIO, WORK_START, WORK_END,
                    LUNCH_START, LUNCH_END, T_BASE, T_ITEM, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2305
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
N_HEAVY, ADD, SHARE = 18, 3, 0.15


def scene_draws():
    rng = np.random.default_rng(NO)
    perm = rng.permutation(DAYS)
    u = rng.random((FIELD_DAYS, MAXN))
    return perm, u


def extra_items(heavy_idx, u, add=ADD, share=SHARE):
    ex = np.zeros((FIELD_DAYS, MAXN), dtype=np.int64)
    for i in heavy_idx:
        d = int(i) + WARM_DAYS
        ex[d] = np.where(u[d] < share, add, 0)
    return ex


def groups(heavy_idx):
    """数える日の番号（0〜89）で、品の多い日・それ以外・品の多い日の翌日（品の多い日を除く）"""
    h = np.zeros(DAYS, dtype=bool); h[np.asarray(heavy_idx)] = True
    nxt = np.zeros(DAYS, dtype=bool)
    for i in heavy_idx:
        if i + 1 < DAYS and not h[i + 1]:
            nxt[i + 1] = True
    return {"heavy": h, "other": ~h, "next": nxt}


def miss_rates(od, res, g):
    dl = daily(od, res)
    out = {}
    for k, m in g.items():
        out[k] = float(1 - dl["n_same"][m].sum() / dl["n_pre"][m].sum())
    s = summary(od, res)
    out["rate_pre_all90"] = float(s["rate_pre"]); out["rate_all_all90"] = float(s["rate_all"])
    out["days_pre_lt70"] = s["days_pre_lt70"]; out["days_left"] = s["days_left"]
    out["days_left_heavy"] = int((dl["left"][g["heavy"]] > 0).sum())
    out["days_left_other"] = int((dl["left"][g["other"]] > 0).sum())
    return out


def proc_mean_by_group(od, g):
    di = od["day"] - WARM_DAYS
    ok = di >= 0
    out = {}
    for k in ("heavy", "other"):
        sel = ok & np.isin(di, np.where(g[k])[0])
        out[k] = float(od["proc_s"][sel].mean() / 60)
        out[k + "_items"] = float(od["items"][sel].mean())
    return out


def run_pair(fld, heavy_idx, u, add=ADD, share=SHARE, base_pair=None):
    g = groups(heavy_idx)
    if base_pair is None:
        od0 = make_orders(fld); r0 = simulate(od0)
    else:
        od0, r0 = base_pair
    od1 = make_orders(fld, extra_items=extra_items(heavy_idx, u, add, share)); r1 = simulate(od1)
    return (od0, r0), (od1, r1), miss_rates(od0, r0, g), miss_rates(od1, r1, g)


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    perm, u = scene_draws()
    heavy = np.sort(perm[:N_HEAVY])
    g = groups(heavy)
    fld = draw_field()
    (od0, r0), (od1, r1), m0, m1 = run_pair(fld, heavy, u)
    pm = proc_mean_by_group(od1, g); pm0 = proc_mean_by_group(od0, g)
    hand_min = int(staff_minutes().sum() // 60)            # 1日の手の量（人・分）
    hours_eq = hand_min / PEOPLE / 60                       # 20人の手の量を時間に直した値（8時間＋昼の1時間の0.8倍）
    people_need_3min = BASE_ORDERS * 3.0 / (hand_min / PEOPLE)
    people_need_heavy = BASE_ORDERS * pm["heavy"] / (hand_min / PEOPLE)
    formula_heavy_min = T_BASE + T_ITEM * (1.8 + SHARE * ADD)

    # 日ごとの値（図とデータ）
    dl0, dl1 = daily(od0, r0), daily(od1, r1)
    with open(DATA / "daily_miss.csv", "w", encoding="utf-8") as f:
        f.write("day,weekday,heavy,next_heavy,n_pre,n_same_base,n_same_heavy,miss_base_pct,miss_heavy_pct,left_base,left_heavy\n")
        for i in range(DAYS):
            f.write(f"{i + 1},{'月火水木金土日'[i % 7]},{int(g['heavy'][i])},{int(g['next'][i])},{dl0['n_pre'][i]},"
                    f"{dl0['n_same'][i]},{dl1['n_same'][i]},{100 * (1 - dl0['rate_pre'][i]):.6f},"
                    f"{100 * (1 - dl1['rate_pre'][i]):.6f},{dl0['left'][i]},{dl1['left'][i]}\n")

    # 確かめ：足す品の数・まざる割合
    variants = [("足す品の数2・15%", 2, 0.15), ("足す品の数3・15%（主な比べ）", 3, 0.15), ("足す品の数4・15%", 4, 0.15),
                ("足す品の数3・10%", 3, 0.10), ("足す品の数3・20%", 3, 0.20)]
    robust = []
    for name, add, sh in variants:
        if add == ADD and sh == SHARE:
            mm = m1
        else:
            _, _, _, mm = run_pair(fld, heavy, u, add, sh, base_pair=(od0, r0))
        robust.append({"variant": name, "add": add, "share": sh, "miss_heavy_pct": 100 * mm["heavy"],
                       "miss_other_pct": 100 * mm["other"], "miss_next_pct": 100 * mm["next"],
                       "rate_pre_all90_pct": 100 * mm["rate_pre_all90"]})

    # 場の種10個（品の多い日の選び方・u は同じ）
    seeds = [int(s) for s in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    seed_rows = []
    for s in seeds:
        f_s = draw_field(s)
        _, _, a0, a1 = run_pair(f_s, heavy, u)
        seed_rows.append({"seed": s, "miss_heavy_base_pct": 100 * a0["heavy"], "miss_heavy_pct": 100 * a1["heavy"],
                          "miss_other_base_pct": 100 * a0["other"], "miss_other_pct": 100 * a1["other"],
                          "miss_next_base_pct": 100 * a0["next"], "miss_next_pct": 100 * a1["next"],
                          "rate_pre_base_pct": 100 * a0["rate_pre_all90"], "rate_pre_pct": 100 * a1["rate_pre_all90"]})
        del f_s

    def rng_of(key):
        v = [r[key] for r in seed_rows]
        return [min(v), max(v)]

    main_out = {
        "heavy_days_index0": [int(i) for i in heavy], "heavy_days_1based": [int(i) + 1 for i in heavy],
        "heavy_weekday_counts": {w: int(sum(1 for i in heavy if i % 7 == k)) for k, w in enumerate("月火水木金土日")},
        "n_next_days": int(g["next"].sum()),
        "miss_pct": {"base": {k: 100 * m0[k] for k in ("heavy", "other", "next")},
                     "heavy_mixed": {k: 100 * m1[k] for k in ("heavy", "other", "next")}},
        "miss_diff_pt": {k: 100 * (m1[k] - m0[k]) for k in ("heavy", "other", "next")},
        "miss_ratio_heavy_vs_base": m1["heavy"] / m0["heavy"],
        "miss_ratio_heavy_vs_other_mixed": m1["heavy"] / m1["other"],
        "n_heavy_days_zero_miss_mixed": int(sum(1 for i in heavy if dl1["left"][i] == 0)),
        "rate_pre_all90_pct": {"base": 100 * m0["rate_pre_all90"], "heavy_mixed": 100 * m1["rate_pre_all90"]},
        "rate_pre_all90_diff_pt": 100 * (m1["rate_pre_all90"] - m0["rate_pre_all90"]),
        "rate_all_all90_pct": {"base": 100 * m0["rate_all_all90"], "heavy_mixed": 100 * m1["rate_all_all90"]},
        "days_pre_lt70": {"base": m0["days_pre_lt70"], "heavy_mixed": m1["days_pre_lt70"]},
        "days_left": {"base": m0["days_left"], "heavy_mixed": m1["days_left"]},
        "days_left_heavy": {"base": m0["days_left_heavy"], "heavy_mixed": m1["days_left_heavy"]},
        "days_left_other": {"base": m0["days_left_other"], "heavy_mixed": m1["days_left_other"]},
        "proc_mean_min": {"heavy_days_mixed": pm["heavy"], "other_days_mixed": pm["other"],
                          "heavy_days_base": pm0["heavy"], "items_heavy_days_mixed": pm["heavy_items"],
                          "items_heavy_days_base": pm0["heavy_items"]},
        "formula": {"hand_person_min_per_day": hand_min, "hours_equiv_per_person": hours_eq,
                    "people_needed_at_3min": people_need_3min, "people_needed_at_heavy_mean": people_need_heavy,
                    "heavy_mean_min_formula": formula_heavy_min},
        "orders_mean_heavy_days": float(dl0["n_all"][g["heavy"]].mean()),
        "orders_mean_other_days": float(dl0["n_all"][g["other"]].mean()),
        "n_pre_mean_heavy_days": float(dl0["n_pre"][g["heavy"]].mean()),
        "n_pre_mean_other_days": float(dl0["n_pre"][g["other"]].mean()),
    }
    out = {"field_check": fc, "main": main_out, "robust": robust,
           "seeds": {"seeds": seeds, "rows": seed_rows,
                     "range": {k: rng_of(k) for k in seed_rows[0] if k != "seed"}}}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,add,share,miss_heavy_pct,miss_other_pct,miss_next_pct,rate_pre_all90_pct\n")
        for r in robust:
            f.write(f"{r['variant']},{r['add']},{r['share']:.2f},{r['miss_heavy_pct']:.6f},{r['miss_other_pct']:.6f},"
                    f"{r['miss_next_pct']:.6f},{r['rate_pre_all90_pct']:.6f}\n")
    with open(RES / "seeds.csv", "w", encoding="utf-8") as f:
        keys = list(seed_rows[0])
        f.write(",".join(keys) + "\n")
        for r in seed_rows:
            f.write(",".join(str(r[k]) if k == "seed" else f"{r[k]:.6f}" for k in keys) + "\n")

    # 図1：日の種類ごとの出しきれない割合
    labels = ["品の多い日\n（18日）", f"品の多い日の翌日\n（{int(g['next'].sum())}日）", "それ以外の日\n（72日）"]
    keys = ["heavy", "next", "other"]
    x = np.arange(3); w = 0.36
    v0 = [100 * m0[k] for k in keys]; v1 = [100 * m1[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    b0 = ax.bar(x - w / 2, v0, w, color=GRAY, label="品の多い注文がまざらない場（同じ日）")
    b1 = ax.bar(x + w / 2, v1, w, color=ORANGE, label="品の多い日に15%の注文へ3品を足した場")
    for bars in (b0, b1):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{round_half_up(b.get_height(), 3):.3f}%",
                    ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("締めまでの注文を出しきれない割合（%）")
    ax.set_ylim(0, max(v1) * 1.25)
    ax.set_title("品の多い日は、締めまでの注文の2割近くを当日に出しきれない")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_miss_by_daytype.png", SRC + "。出しきれない割合＝1−当日の割合（締めまで）、日の種類ごとの合計どうしの比")

    # 図2：日ごとの出しきれない割合
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    days = np.arange(1, DAYS + 1)
    for i in heavy:
        ax.axvspan(i + 0.5, i + 1.5, color=LIGHT, alpha=0.6, lw=0)
    ax.plot(days, 100 * (1 - dl0["rate_pre"]), color=GRAY, lw=1.3, label="まざらない場")
    ax.plot(days, 100 * (1 - dl1["rate_pre"]), color=ORANGE, lw=1.6, label="品の多い日に3品を足した場")
    ax.set_xlim(0.5, DAYS + 0.5); ax.set_ylim(0, None)
    ax.set_xlabel("数える日（1日目＝月曜）"); ax.set_ylabel("出しきれない割合（%）")
    ax.set_title("日ごとの出しきれない割合（青い帯が品の多い日）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_daily_miss.png", SRC + "。締め14:00・17:00便・20人・来た順")

    # 図3：確かめ（足す品の数・まざる割合）
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    names = [r["variant"].replace("（主な比べ）", "\n（主な比べ）").replace("・", "\n", 1) for r in robust]
    xs = np.arange(len(robust))
    ax.bar(xs - 0.2, [r["miss_heavy_pct"] for r in robust], 0.38, color=ORANGE, label="品の多い日")
    ax.bar(xs + 0.2, [r["miss_other_pct"] for r in robust], 0.38, color=BLUE, label="それ以外の日")
    ax.axhline(100 * m0["heavy"], color=GRAY, lw=1, ls="--",
               label=f"まざらない場の同じ18日（{round_half_up(100 * m0['heavy'], 3):.3f}%）")
    for i, r in enumerate(robust):
        ax.text(i - 0.2, r["miss_heavy_pct"] + 0.4, f"{round_half_up(r['miss_heavy_pct'], 1):.1f}", ha="center", fontsize=8.5)
        ax.text(i + 0.2, r["miss_other_pct"] + 0.4, f"{round_half_up(r['miss_other_pct'], 1):.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("出しきれない割合（%）")
    ax.set_title("足す品の数・まざる割合を変えた確かめ")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_checks.png", SRC + "。品の多い日の18日は同じ")

    print(json.dumps({"field_all_equal": fc["all_equal"], "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
