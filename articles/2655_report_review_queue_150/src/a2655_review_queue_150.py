"""2655 線に届いた投稿を人が確かめるとき、1日に確かめられる件数が150件だと、
確かめを待つ投稿は30日で何件たまるのか？（通報の数）

企画155の共通の場（場の種2649）。線3件。暦の0〜30日で、線に届いた投稿（暦の時刻 s＋t＜30）を
日ごとに数え（届いた数）、1日の終わりに「待ち＝max(0, 前の日の待ち＋その日に届いた数−1日に確かめる件数)」。
30日目の終わりの待ちを答えにする。外れる・外れないに関係なく全部確かめる。
確かめ：1日100・200・250件、1日100〜250件を10件きざみ、線10件。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, field_check, FIELD_EXPECTED, round_half_up,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2655
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の投稿のできる場（場の種2649）"
CAP = 150


def arrivals(F, n):
    """線 n 件に届いた投稿の、暦の日ごとの数（0〜30日、30日以後に届いた分は入れない）"""
    hid, j, t = hide_count(F, n)
    cal = F["s"] + t
    m = hid & (cal < DAYS)
    arr = np.histogram(cal[m], bins=np.arange(DAYS + 1))[0]
    return arr, int(hid.sum()), int(m.sum()), int((hid & F["bad"] & (cal < DAYS)).sum())


def queue(arr, cap):
    q = 0; qs = []
    for a in arr:
        q = max(0, q + int(a) - cap); qs.append(q)
    return qs


def qsum(arr, cap, n):
    qs = queue(arr, cap)
    pos = [d + 1 for d, x in enumerate(qs) if x > 0]
    return {"line": n, "cap_per_day": cap, "end_queue": qs[-1], "max_queue": max(qs),
            "days_with_queue": len(pos), "first_day_with_queue": pos[0] if pos else 0,
            "days_arrivals_over_cap": int((np.asarray(arr) > cap).sum())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    arr3, hid3, in3, bad3 = arrivals(F, 3)
    arr10, hid10, in10, bad10 = arrivals(F, 10)
    q150 = queue(arr3, CAP)
    out["main"] = {**qsum(arr3, CAP, 3), "arrivals_mean_per_day": float(arr3.mean()),
                   "arrivals_total_in30": in3, "hidden_total": hid3, "arrivals_bad_in30": bad3,
                   "arrivals_day1_5": arr3[:5].tolist(), "arrivals_min_day2_30": int(arr3[1:].min()),
                   "arrivals_max": int(arr3.max()), "arrivals_mean_day2_30": float(arr3[1:].mean()),
                   "over_cap_total": int(np.maximum(arr3 - CAP, 0).sum()),
                   "reviewed_total": int(arr3.sum()) - q150[-1], "arrivals_after30": hid3 - in3,
                   "unused_cap_day1": max(0, CAP - int(arr3[0])),
                   "arrivals_day2_30_minus_cap_x29": int(arr3[1:].sum()) - CAP * (DAYS - 1)}
    out["n10"] = {"arrivals_mean_per_day": float(arr10.mean()), "arrivals_total_in30": in10,
                  "hidden_total": hid10, "arrivals_day1_5": arr10[:5].tolist(), "arrivals_max": int(arr10.max()),
                  **{f"cap{c}": qsum(arr10, c, 10) for c in (100, 150, 200, 250)}}
    out["robust"] = [qsum(arr3, c, 3) for c in (100, 150, 200, 250)] + [qsum(arr10, c, 10) for c in (100, 150, 200, 250)]
    sweep = [qsum(arr3, c, 3) for c in range(100, 251, 10)]
    out["cap_sweep_line3"] = sweep

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", out["robust"])
    wcsv(RES / "cap_sweep_line3.csv", sweep)
    Q = {c: queue(arr3, c) for c in (100, 150, 200, 250)}
    wcsv(DATA / "daily.csv", [{"day": d + 1, "arrivals_line3": int(arr3[d]), "arrivals_line10": int(arr10[d]),
                               **{f"queue_cap{c}": Q[c][d] for c in (100, 150, 200, 250)}} for d in range(DAYS)])

    days = np.arange(1, DAYS + 1)
    # ---- 図1：日ごとの届いた数と1日に確かめる件数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ax.bar(days, arr3, color=BLUE, width=0.75, label="線3件に届いた投稿（日ごと）")
    for c, ls in [(150, "-"), (200, "--"), (100, ":")]:
        ax.axhline(c, color=ORANGE if c == 150 else GRAY, lw=1.3 if c == 150 else 1, ls=ls)
        ax.text(DAYS + 0.8, c + 2, f"1日{c}件", va="bottom", fontsize=9, color=ORANGE if c == 150 else INK)
    ax.axhline(arr3.mean(), color=INK, lw=0.8, ls="-.")
    ax.text(0.2, arr3.mean() + 6, f"平均{round_half_up(arr3.mean(), 1)}件", fontsize=9)
    ax.set_xlim(0, DAYS + 4); ax.set_ylim(0, max(arr3.max(), 200) * 1.15)
    ax.set_xlabel("日（暦。1日目＝0〜1日）"); ax.set_ylabel("件数")
    ax.set_title("線3件に届く投稿は、1日目のあとほぼ毎日150件を超える", fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, f"a{NO}_arrivals.png", SRC + "。線3件")

    # ---- 図2：待ちの数の動き ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    for c, col, ls in [(100, GRAY, ":"), (150, ORANGE, "-"), (200, BLUE, "--"), (250, GREEN, "-.")]:
        ax.plot(days, Q[c], ls, color=col, lw=1.8 if c == 150 else 1.2, marker="o" if c == 150 else None, ms=3,
                label=f"1日{c}件")
    ax.text(DAYS, Q[150][-1] + 60, f"{Q[150][-1]:,}件", ha="center", fontsize=10, color=ORANGE)
    ax.text(DAYS, Q[100][-1] + 60, f"{Q[100][-1]:,}件", ha="center", fontsize=9)
    ax.set_xlabel("日（暦）"); ax.set_ylabel("その日の終わりに確かめを待つ投稿（件）")
    ax.set_ylim(0, Q[100][-1] * 1.12)
    ax.set_title("1日に確かめる件数ごとの、確かめを待つ投稿の数（線3件）", fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_queue.png", SRC + "。外れる・外れないに関係なく全部確かめる置き方")

    # ---- 図3：1日に確かめる件数と30日目の終わりの待ち ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cs = [r["cap_per_day"] for r in sweep]; ev = [r["end_queue"] for r in sweep]
    ax.bar(cs, ev, width=7, color=[ORANGE if c == 150 else BLUE for c in cs])
    for c, v in zip(cs, ev):
        ax.text(c, v + 25, f"{v:,}", ha="center", fontsize=8)
    ax.axvline(arr3.mean(), ymin=0.1, color=INK, lw=0.8, ls="-.")
    ax.text(arr3.mean() + 2, max(ev) * 0.9, f"届く数の平均\n1日{round_half_up(arr3.mean(), 1)}件", fontsize=9)
    ax.set_xticks(cs); ax.tick_params(axis="x", labelsize=8.5)
    ax.set_ylim(0, max(ev) * 1.12)
    ax.set_xlabel("1日に確かめる件数"); ax.set_ylabel("30日目の終わりの待ち（件）")
    ax.set_title("届く数の平均より少ないと30日でたまり、多いとほぼたまらない", fontsize=12)
    save(fig, f"a{NO}_end_queue_by_cap.png", SRC + "。線3件")
    print(json.dumps({"main": out["main"], "n10": out["n10"], "robust": out["robust"]}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
