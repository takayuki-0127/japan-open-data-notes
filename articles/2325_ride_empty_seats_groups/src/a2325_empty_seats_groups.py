"""2325 1時間に来る人が240人のとき、組をばらさずに乗せると、空いて出る席は1台あたり何席で、1時間に乗れる人は何人なのか？（乗り物の待ち列）

企画128の共通の場の作り（common.py）で、来る人を10時間とも240人/時にした場（場の種2325）を作り、
基準の乗せ方（2席×4列、組をばらさない、飛ばすのは10組まで）で60日動かす。
10:02〜19:00 に出た270台（T＝3,720〜36,000秒）の空いた席の平均と、乗った人の合計÷9時間を数える。
空いた席は「奇数の組の隣の1席」と「使われなかった列の2席」に分ける。
くり返しの場は seed=[2325, k]（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, field_check, FIELD_EXPECTED, SIZE_P_BASE, HOURS, OPEN_S, ROWS, SEATS_PER_ROW,
                    CAR_INTERVAL, mean_size, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2325
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場の作り、来る人240人/時、60日"
T_FROM, T_TO = 3720, OPEN_S          # 10:02〜19:00 に出た台
RATE = 240.0
VARIANTS = [("skip0", "飛ばさない", {"skip_max": 0}),
            ("skip2", "飛ばすのは2組まで", {"skip_max": 2}),
            ("skip10", "飛ばすのは10組まで（基準）", {}),
            ("seat_only", "列を使わず席の数だけで乗せる（確かめ）", {"row_rule": False})]


def window_stats(res, row_rule=True):
    """10:02〜19:00 の台の空いた席・乗った人と、空いた席の内わけ（奇数の組の隣・使われなかった列）"""
    empty, riders, left, odd, rowfree, left19 = [], [], [], [], [], []
    per_day = []
    for g, c in res:
        m = (c["T"] >= T_FROM) & (c["T"] <= T_TO)
        empty.append(c["empty"][m]); riders.append(c["riders"][m]); left.append(c["left"][m])
        left19.append(int(c["left"][c["T"] == T_TO][0]))
        per_day.append((float(c["empty"][m].mean()), float(c["riders"][m].sum()) / 9))
        if row_rule:
            ok = g["board"] >= 0
            idx = g["board"][ok] // CAR_INTERVAL - 1
            n = len(c["T"])
            rows_used = np.bincount(idx, weights=(g["size"][ok] + 1) // 2, minlength=n)[:n]
            odd_n = np.bincount(idx, weights=g["size"][ok] % 2, minlength=n)[:n]
            odd.append(odd_n[m]); rowfree.append(ROWS - rows_used[m])
    e = np.concatenate(empty); r = np.concatenate(riders); lf = np.concatenate(left)
    out = {"cars_per_day": len(e) / len(res), "empty_per_car": float(e.mean()), "riders_per_car": float(r.mean()),
           "riders_per_hour": float(r.sum()) / len(res) / 9, "share_cars_queue_left_pct": float(100 * np.mean(lf > 0)),
           "left_at_19_mean_people": float(np.mean(left19)),
           "empty_hist": [int(v) for v in np.bincount(e, minlength=SEATS_PER_ROW * ROWS + 1)],
           "empty_hist_pct": [float(100 * v / len(e)) for v in np.bincount(e, minlength=SEATS_PER_ROW * ROWS + 1)]}
    if row_rule:
        o = np.concatenate(odd); fr = np.concatenate(rowfree)
        assert np.array_equal(e, o + SEATS_PER_ROW * fr), "空いた席の内わけが合わない"
        out["empty_odd_per_car"] = float(o.mean())
        out["empty_row_seats_per_car"] = float(SEATS_PER_ROW * fr.mean())
        out["share_cars_row_unused_pct"] = float(100 * np.mean(fr > 0))
    return out, per_day


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 作りどおりの式：4列がいつも埋まるとき ----
    mg = mean_size()
    rows_g = float(np.dot([1, 1, 2, 2, 3], SIZE_P_BASE))
    odd_p = SIZE_P_BASE[0] + SIZE_P_BASE[2] + SIZE_P_BASE[4]
    groups_car = ROWS / rows_g
    f_people = groups_car * mg
    out["formula"] = {"mean_size": mg, "mean_rows_per_group": rows_g, "odd_share": odd_p, "groups_per_full_car": groups_car,
                      "people_per_full_car": f_people, "empty_per_full_car": SEATS_PER_ROW * ROWS - f_people,
                      "empty_odd_per_full_car": groups_car * odd_p, "people_per_hour": f_people * 3600 / CAR_INTERVAL,
                      "seats_per_hour": SEATS_PER_ROW * ROWS * 3600 / CAR_INTERVAL}

    # ---- 主な比べと確かめ（場の種2325、240人/時） ----
    F = make_field(seed=NO, rates=np.full(HOURS, RATE))
    out["field_240"] = {"groups_per_day": float(np.mean([len(d["t"]) for d in F]))}
    main_rows = {}
    per_day_main = None
    for key, name, kw in VARIANTS:
        st, pdays = window_stats(run_field(F, **kw), row_rule=kw.get("row_rule", True))
        st["name"] = name
        main_rows[key] = st
        if key == "skip10":
            per_day_main = pdays
    out["main"] = main_rows
    pdm = np.array(per_day_main)
    out["main_days"] = {"empty_per_car_min": float(pdm[:, 0].min()), "empty_per_car_max": float(pdm[:, 0].max()),
                        "riders_per_hour_min": float(pdm[:, 1].min()), "riders_per_hour_max": float(pdm[:, 1].max()),
                        "riders_per_hour_q10": float(q_inv(pdm[:, 1], 0.1)), "riders_per_hour_q90": float(q_inv(pdm[:, 1], 0.9))}
    print("main", round(time.time() - t0, 1))

    # ---- くり返しの場 seed=[2325, k] ----
    rep = []
    for k in range(1, 6):
        Fk = make_field(seed=[NO, k], rates=np.full(HOURS, RATE))
        row = {"k": k}
        for key, name, kw in VARIANTS:
            st, _ = window_stats(run_field(Fk, **kw), row_rule=kw.get("row_rule", True))
            row[f"{key}_empty_per_car"] = st["empty_per_car"]; row[f"{key}_riders_per_hour"] = st["riders_per_hour"]
        rep.append(row)
    out["repeat"] = rep
    out["repeat_range"] = {f"{key}_{q}": [min(r[f"{key}_{q}"] for r in rep), max(r[f"{key}_{q}"] for r in rep)]
                           for key, _, _ in VARIANTS for q in ("empty_per_car", "riders_per_hour")}
    print("repeat", round(time.time() - t0, 1))

    # ---- 企画の詳しい決まり の見込みとの照らし合わせ ----
    est = {"skip10": (0.7848148148148149, 216.45555555555555), "skip0": (1.478888888888889, 195.63333333333333),
           "skip2": (0.9275308641975308, 212.17407407407407), "seat_only": (0.2887037037037037, 231.3388888888889)}
    out["kbrief_estimate_equal"] = {k: (abs(main_rows[k]["empty_per_car"] - v[0]) < 1e-12 and abs(main_rows[k]["riders_per_hour"] - v[1]) < 1e-9)
                                    for k, v in est.items()}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_rule.csv", "w", encoding="utf-8") as f:
        f.write("rule,name,empty_per_car,empty_odd_per_car,empty_row_seats_per_car,riders_per_car,riders_per_hour,share_cars_queue_left_pct\n")
        for key, name, kw in VARIANTS:
            s = main_rows[key]
            f.write(f"{key},{name},{s['empty_per_car']:.6f},{s.get('empty_odd_per_car', float('nan')):.6f},"
                    f"{s.get('empty_row_seats_per_car', float('nan')):.6f},{s['riders_per_car']:.6f},{s['riders_per_hour']:.6f},"
                    f"{s['share_cars_queue_left_pct']:.6f}\n")
    with open(RES / "repeat.csv", "w", encoding="utf-8") as f:
        ks = list(rep[0].keys()); f.write(",".join(ks) + "\n")
        for r in rep:
            f.write(",".join(str(r[k]) if isinstance(r[k], int) else f"{r[k]:.6f}" for k in ks) + "\n")
    with open(DATA / "empty_hist.csv", "w", encoding="utf-8") as f:
        f.write("empty_seats," + ",".join(k for k, _, _ in VARIANTS) + "\n")
        for e in range(SEATS_PER_ROW * ROWS + 1):
            f.write(f"{e}," + ",".join(str(main_rows[k]["empty_hist"][e]) for k, _, _ in VARIANTS) + "\n")
    with open(DATA / "days_main.csv", "w", encoding="utf-8") as f:
        f.write("day,empty_per_car,riders_per_hour\n")
        for d, (e, r) in enumerate(per_day_main, 1):
            f.write(f"{d},{e:.6f},{r:.6f}\n")

    # ---- 図1：席の数と乗れる人 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    vals = [out["formula"]["seats_per_hour"], out["formula"]["people_per_hour"], main_rows["skip10"]["riders_per_hour"]]
    labs = ["席の数\n（8席×30台）", "式：4列が埋まるとき\n（組の人数と列から）", "数えた値\n（60日、10:02〜19:00）"]
    ax.bar(range(3), vals, color=[GRAY, LIGHT, BLUE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 3, f"{v:.1f}人", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 270); ax.set_ylabel("1時間に乗る人（人/時）")
    ax.set_title("来る人240人/時でも、乗れるのは216人/時ほど")
    save(fig, f"a{NO}_seats_vs_riders.png", SRC)

    # ---- 図2：乗せ方ごとの空いた席の内わけ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    keys = ["skip0", "skip2", "skip10"]
    labs = ["飛ばさない", "飛ばすのは\n2組まで", "飛ばすのは\n10組まで（基準）", "列を使わず\n席の数だけ（確かめ）"]
    odd = [main_rows[k]["empty_odd_per_car"] for k in keys]
    rws = [main_rows[k]["empty_row_seats_per_car"] for k in keys]
    ax.bar(range(3), odd, color=ORANGE, width=0.55, label="奇数の組の隣の1席")
    ax.bar(range(3), rws, bottom=odd, color=LIGHT, width=0.55, label="使われなかった列の2席")
    ax.bar([3], [main_rows["seat_only"]["empty_per_car"]], color=GRAY, width=0.55, label="席の数だけで乗せた場合")
    tot = [main_rows[k]["empty_per_car"] for k in keys] + [main_rows["seat_only"]["empty_per_car"]]
    for i, v in enumerate(tot):
        ax.text(i, v + 0.03, f"{v:.3f}席", ha="center", fontsize=10)
    ax.axhline(out["formula"]["empty_per_full_car"], color=INK, lw=1, ls="--")
    ax.text(3.45, out["formula"]["empty_per_full_car"] + 0.03, "式 0.774席", fontsize=9, ha="right", color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 1.75); ax.set_ylabel("空いて出る席（1台あたり）")
    ax.set_title("空いた席のほとんどは奇数の組の隣")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    save(fig, f"a{NO}_empty_by_rule.png", SRC + "。10:02〜19:00 に出た台")

    # ---- 図3：1台ごとの空いた席の数 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    h = np.array(main_rows["skip10"]["empty_hist"], dtype=float)
    pct = 100 * h / h.sum()
    ax.bar(range(len(h)), pct, color=BLUE, width=0.7)
    for i, v in enumerate(pct):
        if v >= 0.05:
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(h))); ax.set_xlabel("1台の空いた席（席）"); ax.set_ylabel("台の割合（%）")
    ax.set_ylim(0, max(pct) * 1.15)
    ax.set_title(f"1台ごとの空いた席（基準の乗せ方、{int(h.sum()):,}台）")
    save(fig, f"a{NO}_empty_hist.png", SRC + "。10:02〜19:00 に出た台")

    print("done", round(time.time() - t0, 1))
    return out


if __name__ == "__main__":
    main()
