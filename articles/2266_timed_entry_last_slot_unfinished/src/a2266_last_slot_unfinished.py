"""2266 最後の枠（16:30）に入った人のうち、閉館の17:30までに見終わらない人は何%いるのか？（時間指定の入場）

企画123の共通の場（場の種2265）をそのまま使う。枠15（16:30）の来た人のうち exit ＞ 30,600秒（17:30）の人の割合を、
60日を合わせた人数で割って数える。枠ごとの割合も並べる。
確かめ：見て回る時間の平均を60分・90分（部屋の平均に同じ倍を掛ける）、人ごとの係数の振れ0.15・0.5、
最後の枠の人だけ入口を3秒に1人。この場面は場面の乱数を使わない（場面の種2266は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, gate, room_s, field_check, q_inv, FIELD_EXPECTED, ROOM_MEAN_MIN, EXIT_WALK_S,
                    CLOSE_S, N_SLOT, SLOT_S, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2266）。架空の展示館、企画123の共通の場（場の種2265）"
LAST = N_SLOT - 1


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "max": float(x.max())}


def gate_var(ready, gs):
    """入口：ready の早い順（同じなら券の番号の順）に1列。entry_i = max(ready_i, 前の人の entry＋gs_i)（gs_i はその人の通る秒）"""
    order = np.argsort(ready, kind="stable")
    entry = np.empty_like(ready)
    last = -10 ** 9
    for i in order:
        last = ready[i] if ready[i] > last + gs[i] else last + gs[i]
        entry[i] = last
    return entry


def run(field, dur_mean_min=None, sd_p=None, last_gate_s=None):
    """60日の来た人を合わせ、枠ごとの見終わらない人の数と人数、最後の枠の人の値を返す"""
    late = np.zeros(N_SLOT, dtype=np.int64); n = np.zeros(N_SLOT, dtype=np.int64)
    day_share, last_rows = [], []
    for d, (u, za, zp, zr) in enumerate(field, start=1):
        rooms = None
        if dur_mean_min is not None or sd_p is not None:
            f = 1.0 if dur_mean_min is None else (dur_mean_min - EXIT_WALK_S / 60) / sum(ROOM_MEAN_MIN)
            rooms = room_s(zp, zr, room_mean=tuple(m * f for m in ROOM_MEAN_MIN), sd_p=0.3 if sd_p is None else sd_p)
        p = build_day(u, za, zp, zr, rooms=rooms)
        if last_gate_s is not None:
            gs = np.where(p["slot"] == LAST, last_gate_s, 5)
            entry = gate_var(p["ready"], gs)
            p["entry"], p["exit"] = entry, entry + p["dur"]
        lt = p["exit"] > CLOSE_S
        late += np.bincount(p["slot"], weights=lt, minlength=N_SLOT).astype(np.int64)
        n += np.bincount(p["slot"], minlength=N_SLOT)
        m = p["slot"] == LAST
        day_share.append(lt[m].mean())
        for i in np.nonzero(m)[0]:
            last_rows.append((d, int(p["j"][i]), int(p["arrive"][i]), int(p["entry"][i]), int(p["dur"][i]), int(p["exit"][i])))
    return late, n, np.array(day_share), np.array(last_rows)


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED,
                           "n_items": len(FIELD_EXPECTED)}}
    field = list(iter_field())

    # 入口の作りの確かめ：gate_var を全員5秒にすると common.gate と同じ entry になる
    u, za, zp, zr = field[0]
    p = build_day(u, za, zp, zr)
    same_gate = bool(np.array_equal(gate_var(p["ready"], np.full(len(p["ready"]), 5)), p["entry"]))

    late, n, day_share, rows = run(field)
    share = late / n
    S = LAST * SLOT_S
    wait_after_S = (rows[:, 3] - S) / 60
    dur = rows[:, 4] / 60
    left = (CLOSE_S - rows[:, 3]) / 60                     # 入ってから17:30までの分
    over = (rows[:, 5] - CLOSE_S) / 60                     # 17:30 を過ぎた分
    unfinished = rows[:, 5] > CLOSE_S
    out["main"] = {
        "last_slot_people_60days": int(n[LAST]), "last_slot_unfinished_60days": int(late[LAST]),
        "share_last_slot": float(share[LAST]), "share_last_slot_daily_mean": float(day_share.mean()),
        "share_last_slot_daily": summ(day_share),
        "share_slot14_1600": float(share[LAST - 1]), "share_slot13_1530": float(share[LAST - 2]),
        "share_all": float(late.sum() / n.sum()),
        "last_slot_entry_after_S_min": summ(wait_after_S),
        "last_slot_dur_min": summ(dur), "last_slot_time_left_min": summ(left),
        "last_slot_share_dur_over_60min": float(np.mean(dur > 60)),
        "last_slot_share_dur_over_60min_minus_mean_entry_after_S": float(np.mean(dur > 60 - wait_after_S.mean())),
        "unfinished_minutes_after_1730": summ(over[unfinished]),
        "last_exit_hm": f"{9 + int(rows[:, 5].max()) // 3600}:{(int(rows[:, 5].max()) % 3600) // 60:02d}",
        "share_by_slot": [{"slot": k, "start": f"{9 + k // 2}:{30 * (k % 2):02d}", "people": int(n[k]),
                           "unfinished": int(late[k]), "share": float(share[k])} for k in range(N_SLOT)],
        "gate_var_equals_common_gate": same_gate,
    }
    print("main", round(time.time() - t0, 1))

    rob = [{"variant": "共通の場（平均75分、人ごとの振れ0.3、入口5秒に1人）", "share_last_slot": float(share[LAST]),
            "share_slot14": float(share[LAST - 1]), "share_all": float(late.sum() / n.sum()), "dur_mean_min": float(dur.mean())}]
    for name, kw in [("見て回る時間の平均60分", dict(dur_mean_min=60.0)), ("見て回る時間の平均90分", dict(dur_mean_min=90.0)),
                     ("人ごとの係数の振れ0.15", dict(sd_p=0.15)), ("人ごとの係数の振れ0.5", dict(sd_p=0.5)),
                     ("最後の枠だけ入口を3秒に1人", dict(last_gate_s=3))]:
        a, b, _, r = run(field, **kw)
        rob.append({"variant": name, "share_last_slot": float(a[LAST] / b[LAST]), "share_slot14": float(a[LAST - 1] / b[LAST - 1]),
                    "share_all": float(a.sum() / b.sum()), "dur_mean_min": float(r[:, 4].mean() / 60)})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / "a2266_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "share_by_slot.csv", out["main"]["share_by_slot"])
    with open(DATA / "last_slot_people.csv", "w", encoding="utf-8") as f:
        f.write("day,ticket_j,arrive_s,entry_s,dur_s,exit_s,unfinished_1730\n")
        for r, uf in zip(rows, unfinished):
            f.write(",".join(str(int(v)) for v in r) + f",{int(uf)}\n")

    # ---- 図1：枠ごとの見終わらない人の割合 ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(N_SLOT)
    v = 100 * share
    ax.bar(x, v, color=[LIGHT] * 14 + [ORANGE, BLUE], width=0.7)
    for k in range(12, N_SLOT):
        ax.text(k, v[k] + 1.5, f"{v[k]:.3f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{9 + k // 2}:{30 * (k % 2):02d}" for k in x], fontsize=8, rotation=45)
    ax.set_ylim(0, 100); ax.set_xlabel("入った枠"); ax.set_ylabel("17:30 までに見終わらない人（%）")
    ax.set_title("最後の枠では8割が17:30 までに見終わらない")
    save(fig, "a2266_share_by_slot.png", SRC + "。60日を合わせた人数で割った", y=-0.06)

    # ---- 図2：最後の枠の人の、見て回る時間と残りの時間 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    bins = np.arange(20, 182, 2)
    ax.hist(dur, bins=bins, color=BLUE, alpha=0.85, label="見て回る時間")
    ax.hist(left, bins=bins, histtype="step", color=ORANGE, lw=2, label="入ってから17:30 までの時間")
    ax.set_xlim(20, 180); ax.set_xlabel("分"); ax.set_ylabel("人数（60日を合わせた、2分ごと）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("最後の枠：17:30 までの残りは60分以下、見て回る時間は平均75分ほど")
    save(fig, "a2266_last_slot_dur.png", SRC + "。最後の枠（16:30）に入った人")

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    names = ["共通の場", "平均\n60分", "平均\n90分", "人ごとの振れ\n0.15", "人ごとの振れ\n0.5", "最後の枠だけ\n入口3秒に1人"]
    v1 = [100 * r["share_last_slot"] for r in rob]; v2 = [100 * r["share_slot14"] for r in rob]
    xx = np.arange(len(rob))
    ax.bar(xx - 0.2, v1, 0.4, color=BLUE, label="最後の枠（16:30）")
    ax.bar(xx + 0.2, v2, 0.4, color=LIGHT, label="1つ前の枠（16:00）")
    for i in range(len(rob)):
        ax.text(i - 0.2, v1[i] + 1.5, f"{v1[i]:.1f}", ha="center", fontsize=8)
        ax.text(i + 0.2, v2[i] + 1.5, f"{v2[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.5); ax.set_ylim(0, 110)
    ax.set_ylabel("17:30 までに見終わらない人（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("見て回る時間の平均で大きく動く")
    save(fig, "a2266_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
