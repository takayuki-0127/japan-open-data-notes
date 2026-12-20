"""2326 ひとり乗りの列を作ると、空いて出る席は1台あたり何席減り、ふつうの列の待ちは何分縮むのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）で、ひとり乗りの列を作る置き方（single_line=True, q_single=0.05）を、
基準（ひとり乗りの列なし）と比べる。空いて出る席（1台あたり・1日の合計）と、ふつうの列の待ちの平均を数える。
書き分けの芯の確かめ：同じ5%の組（u_single＜0.05）が場からいなくなっただけの場合を基準の乗せ方で流し、
ふつうの列の組の乗った時刻が、ひとり乗りの列を作った場合と1組ずつ同じかを数える。
確かめ：q を3%・5%・8%、くり返しの場 seed=[2326, k]（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2326
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
Q_MAIN = 0.05
QS = (0.03, 0.05, 0.08)


def drop_single(field, q):
    """u_single＜q の組を場から抜く（ひとり乗りの列に並ぶはずだった組がいなくなった場合）"""
    return [{k: v[~(d["u_single"] < q)] for k, v in d.items()} for d in field]


def same_board(res_single, res_gone):
    """ひとり乗りの列を作った場合のふつうの列の組と、いなくなった場合の組の、乗った秒が1組ずつ同じか"""
    n = same = 0
    for (g1, _), (g2, _) in zip(res_single, res_gone):
        keep = g1["line"] != 2
        b1 = g1["board"][keep]; b2 = g2["board"]
        assert len(b1) == len(b2)
        n += len(b1); same += int((b1 == b2).sum())
    return n, same


def day_mean_wait(res, line):
    out = []
    for g, c in res:
        ok = (g["board"] >= 0) & (g["line"] == line)
        out.append(float(g["wait_person_sum"][ok].sum()) / float(g["size"][ok].sum()) / 60)
    return out


def compare(field, q):
    base = run_field(field)
    sing = run_field(field, single_line=True, q_single=q)
    gone = run_field(drop_single(field, q))
    n, same = same_board(sing, gone)
    b0, s0 = line_stats(base, 0), seat_stats(base)
    b1, s1, l2 = line_stats(sing, 0), seat_stats(sing), line_stats(sing, 2)
    b2, s2 = line_stats(gone, 0), seat_stats(gone)
    return {"q": q,
            "base_normal": b0, "base_seats": s0,
            "single_normal": b1, "single_seats": s1, "single_line": l2,
            "gone_normal": b2, "gone_seats": s2,
            "normal_groups_compared": n, "normal_groups_same_board": same,
            "drop_normal_wait_min": b0["mean"] - b1["mean"],
            "drop_waste_per_car": s0["waste_per_car"] - s1["waste_per_car"],
            "gone_minus_single_waste_per_car": s2["waste_per_car"] - s1["waste_per_car"],
            "single_riders_per_car": l2["people"] / s1["cars"]}, (base, sing, gone)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    mainc, (base, sing, gone) = compare(F, Q_MAIN)
    out["main"] = mainc
    daily = {"base": day_mean_wait(base, 0), "single": day_mean_wait(sing, 0), "gone": day_mean_wait(gone, 0),
             "single_line": day_mean_wait(sing, 2)}
    dd = np.array(daily["base"]) - np.array(daily["single"])
    out["main_days"] = {"drop_normal_wait_min_min": float(dd.min()), "drop_normal_wait_min_max": float(dd.max()),
                        "days_single_equals_gone": int(np.sum(np.array(daily["single"]) == np.array(daily["gone"])))}
    print("main", round(time.time() - t0, 1))

    rob = []
    for q in QS:
        c = mainc if q == Q_MAIN else compare(F, q)[0]
        rob.append({"q_pct": 100 * q, "normal_wait_base": c["base_normal"]["mean"], "normal_wait_single": c["single_normal"]["mean"],
                    "normal_wait_gone": c["gone_normal"]["mean"], "single_line_wait": c["single_line"]["mean"],
                    "single_people_per_day": c["single_line"]["people"],
                    "waste_per_car_base": c["base_seats"]["waste_per_car"], "waste_per_car_single": c["single_seats"]["waste_per_car"],
                    "waste_per_car_gone": c["gone_seats"]["waste_per_car"],
                    "waste_per_day_single": c["single_seats"]["waste_per_day"], "waste_per_day_gone": c["gone_seats"]["waste_per_day"],
                    "same_board_pct": 100 * c["normal_groups_same_board"] / c["normal_groups_compared"]})
    out["robust_q"] = rob
    print("q", round(time.time() - t0, 1))

    rep = []
    for k in range(1, 6):
        c = compare(make_field(seed=[NO, k]), Q_MAIN)[0]
        rep.append({"k": k, "normal_wait_base": c["base_normal"]["mean"], "normal_wait_single": c["single_normal"]["mean"],
                    "normal_wait_gone": c["gone_normal"]["mean"], "single_line_wait": c["single_line"]["mean"],
                    "waste_per_car_base": c["base_seats"]["waste_per_car"], "waste_per_car_single": c["single_seats"]["waste_per_car"],
                    "waste_per_car_gone": c["gone_seats"]["waste_per_car"],
                    "same_board_pct": 100 * c["normal_groups_same_board"] / c["normal_groups_compared"]})
    out["repeat"] = rep
    out["repeat_range"] = {k: [min(r[k] for r in rep), max(r[k] for r in rep)] for k in rep[0] if k != "k"}
    out["repeat_range"]["drop_normal_wait"] = [min(r["normal_wait_base"] - r["normal_wait_single"] for r in rep),
                                               max(r["normal_wait_base"] - r["normal_wait_single"] for r in rep)]
    out["repeat_range"]["drop_waste_per_car"] = [min(r["waste_per_car_base"] - r["waste_per_car_single"] for r in rep),
                                                 max(r["waste_per_car_base"] - r["waste_per_car_single"] for r in rep)]
    print("repeat", round(time.time() - t0, 1))

    est = {"single_waste": 0.49168747770246163, "single_normal": 20.675551699395218, "single_line": 7.963808896933794,
           "gone_normal": 20.675551699395218, "gone_waste": 0.8498700173310225, "waste_day": 114.85}
    out["kbrief_estimate_equal"] = {
        "single_waste": abs(mainc["single_seats"]["waste_per_car"] - est["single_waste"]) < 1e-12,
        "single_normal": abs(mainc["single_normal"]["mean"] - est["single_normal"]) < 1e-12,
        "single_line": abs(mainc["single_line"]["mean"] - est["single_line"]) < 1e-12,
        "gone_normal": abs(mainc["gone_normal"]["mean"] - est["gone_normal"]) < 1e-12,
        "gone_waste": abs(mainc["gone_seats"]["waste_per_car"] - est["gone_waste"]) < 1e-12,
        "waste_day": abs(mainc["single_seats"]["waste_per_day"] - est["waste_day"]) < 1e-9}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(str(x[k]) if isinstance(x[k], int) else f"{x[k]:.6f}" for k in ks) + "\n")
    wcsv(RES / "robust_q.csv", rob)
    wcsv(RES / "repeat.csv", rep)
    wcsv(DATA / "days_normal_wait.csv", [{"day": d + 1, "base": daily["base"][d], "single_line_made": daily["single"][d],
                                          "gone5": daily["gone"][d], "single_line_wait": daily["single_line"][d]} for d in range(len(F))])

    m = mainc
    # ---- 図1：空いて出る席 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    v = [m["base_seats"]["waste_per_car"], m["gone_seats"]["waste_per_car"], m["single_seats"]["waste_per_car"]]
    labs = ["ひとり乗りの列なし\n（基準）", "5%の組が\nいなくなった場合", "ひとり乗りの列あり\n（5%が並ぶ）"]
    ax.bar(range(3), v, color=[GRAY, LIGHT, BLUE], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.015, f"{x:.3f}席", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 1.0); ax.set_ylabel("空いて出る席（1台あたり）")
    ax.set_title("ひとり乗りの列は、空いて出る席を埋める")
    save(fig, f"a{NO}_empty_seats.png", SRC + "。列に人が残ったまま出た台の空いた席")

    # ---- 図2：ふつうの列の待ち ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    v = [m["base_normal"]["mean"], m["gone_normal"]["mean"], m["single_normal"]["mean"], m["single_line"]["mean"]]
    labs = ["ふつうの列\n（列なし・基準）", "ふつうの列\n（5%の組がいなくなった場合）", "ふつうの列\n（ひとり乗りの列あり）", "ひとり乗りの列\n（列あり）"]
    ax.bar(range(4), v, color=[GRAY, LIGHT, BLUE, ORANGE], width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.5, f"{x:.3f}分", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylim(0, 34); ax.set_ylabel("待ちの平均（分）")
    ax.set_title("ふつうの列の待ちは、5%の組がいなくなった場合と同じ")
    save(fig, f"a{NO}_normal_wait.png", SRC)

    # ---- 図3：q を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    qs = [0] + [r["q_pct"] for r in rob]
    ax = axes[0]
    ax.plot(qs, [m["base_normal"]["mean"]] + [r["normal_wait_single"] for r in rob], "o-", color=BLUE, label="ひとり乗りの列あり", ms=7)
    ax.plot(qs, [m["base_normal"]["mean"]] + [r["normal_wait_gone"] for r in rob], "x--", color=ORANGE, label="その組がいなくなった場合", ms=9)
    ax.set_xlabel("ひとり乗りの列に並ぶ組の割合 q（%）"); ax.set_ylabel("ふつうの列の待ちの平均（分）")
    ax.set_ylim(0, 33); ax.set_xticks(qs); ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.set_title("ふつうの列の待ち（2本は重なる）", fontsize=11)
    ax = axes[1]
    ax.plot(qs, [m["base_seats"]["waste_per_car"]] + [r["waste_per_car_single"] for r in rob], "o-", color=BLUE, label="ひとり乗りの列あり", ms=7)
    ax.plot(qs, [m["base_seats"]["waste_per_car"]] + [r["waste_per_car_gone"] for r in rob], "x--", color=ORANGE, label="その組がいなくなった場合", ms=9)
    ax.set_xlabel("ひとり乗りの列に並ぶ組の割合 q（%）"); ax.set_ylabel("空いて出る席（1台あたり）")
    ax.set_ylim(0, 1.0); ax.set_xticks(qs); ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.set_title("空いて出る席", fontsize=11)
    fig.tight_layout()
    save(fig, f"a{NO}_by_q.png", SRC)

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
