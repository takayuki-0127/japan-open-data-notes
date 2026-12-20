"""2327 優先の券を来る人の20%に配ると、ふつうの列の待ちは何分延びるのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）で、組ごとに u_pri＜0.2 の組に優先の券を配る置き方（p_pri=0.2、
優先の列から入れる割合100%＝4列）を、券なし（0%）と比べる。ふつうの列の待ちの平均・最長の待ち、
優先の列の待ち、全員の待ちの平均を数える。来た時間帯ごとのふつうの列の待ちも数える。
確かめ：配る割合10%・30%・40%、くり返しの場 seed=[2327, k]（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, FIELD_EXPECTED, HOURS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2327
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
P_MAIN = 0.2
PS = (0.0, 0.1, 0.2, 0.3, 0.4)


def all_mean(res):
    W = P = 0
    for g, c in res:
        ok = g["board"] >= 0
        W += int(g["wait_person_sum"][ok].sum()); P += int(g["size"][ok].sum())
    return W / P / 60


def by_hour(res, line=0):
    W = np.zeros(HOURS); P = np.zeros(HOURS)
    for g, c in res:
        ok = (g["board"] >= 0) & (g["line"] == line)
        h = g["t"][ok] // 3600
        W += np.bincount(h, weights=g["wait_person_sum"][ok], minlength=HOURS)
        P += np.bincount(h, weights=g["size"][ok], minlength=HOURS)
    return list(W / P / 60)


def summary(res, has_pri=True):
    n, s = line_stats(res, 0), seat_stats(res)
    p = line_stats(res, 1) if has_pri else None
    return {"normal": n, "pri": p, "all_mean": all_mean(res), "seats": s}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    res = {}
    rows = []
    hours = {}
    for p in PS:
        r = run_field(F, p_pri=p)
        s = summary(r, p > 0)
        res[p] = s
        if p in (0.0, P_MAIN):
            hours[p] = by_hour(r, 0)
        rows.append({"p_pct": 100 * p, "normal_wait": s["normal"]["mean"], "normal_daymax_mean": s["normal"]["max_mean"],
                     "normal_daymax_max": s["normal"]["max_max"], "pri_wait": s["pri"]["mean"] if p > 0 else 0.0,
                     "all_wait": s["all_mean"], "normal_people_per_day": s["normal"]["people"],
                     "pri_people_per_day": s["pri"]["people"] if p > 0 else 0.0, "riders_per_day": s["seats"]["riders"],
                     "cars_per_day": s["seats"]["cars"], "waste_per_car": s["seats"]["waste_per_car"]})
    b, m = res[0.0], res[P_MAIN]
    out["main"] = {"p0": b, "p20": m,
                   "delta_normal_wait_min": m["normal"]["mean"] - b["normal"]["mean"],
                   "delta_normal_daymax_min": m["normal"]["max_mean"] - b["normal"]["max_mean"],
                   "delta_all_wait_min": m["all_mean"] - b["all_mean"],
                   "pri_share_of_people_pct": 100 * m["pri"]["people"] / m["seats"]["riders"],
                   "normal_by_hour_p0": hours[0.0], "normal_by_hour_p20": hours[P_MAIN],
                   "delta_by_hour": [y - x for x, y in zip(hours[0.0], hours[P_MAIN])]}
    out["by_share"] = rows
    print("main", round(time.time() - t0, 1))

    rep = []
    for k in range(1, 6):
        Fk = make_field(seed=[NO, k])
        a = summary(run_field(Fk), False); c = summary(run_field(Fk, p_pri=P_MAIN))
        rep.append({"k": k, "normal_wait_p0": a["normal"]["mean"], "normal_wait_p20": c["normal"]["mean"],
                    "delta_normal_wait": c["normal"]["mean"] - a["normal"]["mean"],
                    "daymax_p0": a["normal"]["max_mean"], "daymax_p20": c["normal"]["max_mean"],
                    "pri_wait_p20": c["pri"]["mean"], "all_wait_p0": a["all_mean"], "all_wait_p20": c["all_mean"]})
    out["repeat"] = rep
    out["repeat_range"] = {k: [min(r[k] for r in rep), max(r[k] for r in rep)] for k in rep[0] if k != "k"}
    print("repeat", round(time.time() - t0, 1))

    est = {"normal20": 36.02206371527778, "daymax20": 74.15416666666668, "pri20": 1.0804397566828505,
           "normal10": 32.133779921731296, "normal40": 47.87194148136846}
    out["kbrief_estimate_equal"] = {"normal20": abs(m["normal"]["mean"] - est["normal20"]) < 1e-12,
                                    "daymax20": abs(m["normal"]["max_mean"] - est["daymax20"]) < 1e-12,
                                    "pri20": abs(m["pri"]["mean"] - est["pri20"]) < 1e-12,
                                    "normal10": abs(res[0.1]["normal"]["mean"] - est["normal10"]) < 1e-12,
                                    "normal40": abs(res[0.4]["normal"]["mean"] - est["normal40"]) < 1e-12}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rr[0].keys()); f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(str(x[k]) if isinstance(x[k], (int, str)) else f"{x[k]:.6f}" for k in ks) + "\n")
    wcsv(RES / "by_share.csv", rows)
    wcsv(RES / "repeat.csv", rep)
    wcsv(DATA / "normal_wait_by_hour.csv", [{"hour_from": f"{9 + h}:00", "normal_wait_p0": hours[0.0][h], "normal_wait_p20": hours[P_MAIN][h]}
                                             for h in range(HOURS)])

    # ---- 図1：列ごとの待ち ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    xs = [0, 1.2, 2.2, 3.2]
    v = [b["normal"]["mean"], m["normal"]["mean"], m["pri"]["mean"], m["all_mean"]]
    cols = [GRAY, BLUE, ORANGE, LIGHT]
    labs = ["券なし\nふつうの列（全員）", "券20%\nふつうの列", "券20%\n優先の列", "券20%\n全員の平均"]
    ax.bar(xs, v, color=cols, width=0.7)
    for x, y in zip(xs, v):
        ax.text(x, y + 0.6, f"{y:.3f}分", ha="center", fontsize=10)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 42); ax.set_ylabel("待ちの平均（分）")
    ax.set_title("券を20%に配ると、ふつうの列の待ちが延びる")
    save(fig, f"a{NO}_wait_by_line.png", SRC)

    # ---- 図2：配る割合ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    px = [r["p_pct"] for r in rows]
    ax = axes[0]
    ax.plot(px, [r["normal_wait"] for r in rows], "o-", color=BLUE, label="ふつうの列")
    ax.plot(px, [r["all_wait"] for r in rows], "s--", color=GRAY, label="全員の平均")
    ax.plot(px[1:], [r["pri_wait"] for r in rows[1:]], "^-", color=ORANGE, label="優先の列")
    for x, y in zip(px, [r["normal_wait"] for r in rows]):
        ax.text(x, y + 1.5, f"{y:.1f}", ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(px); ax.set_xlabel("優先の券を配る割合（%）"); ax.set_ylabel("待ちの平均（分）")
    ax.set_ylim(0, 55); ax.legend(fontsize=9, frameon=False, loc="upper left"); ax.set_title("待ちの平均", fontsize=11)
    ax = axes[1]
    ax.plot(px, [r["normal_daymax_mean"] for r in rows], "o-", color=BLUE, label="1日の最長の待ちの60日平均")
    for x, y in zip(px, [r["normal_daymax_mean"] for r in rows]):
        ax.text(x, y + 3, f"{y:.1f}", ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(px); ax.set_xlabel("優先の券を配る割合（%）"); ax.set_ylabel("ふつうの列の最長の待ち（分）")
    ax.set_ylim(0, 115); ax.legend(fontsize=9, frameon=False, loc="upper left"); ax.set_title("ふつうの列の最長の待ち", fontsize=11)
    fig.tight_layout()
    save(fig, f"a{NO}_by_share.png", SRC)

    # ---- 図3：来た時間帯ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(HOURS)
    ax.bar(x - 0.2, hours[0.0], width=0.4, color=GRAY, label="券なし")
    ax.bar(x + 0.2, hours[P_MAIN], width=0.4, color=BLUE, label="券20%")
    ax.set_xticks(x); ax.set_xticklabels([f"{9 + h}時台" for h in range(HOURS)], fontsize=9)
    ax.set_xlabel("ふつうの列に着いた時間帯"); ax.set_ylabel("ふつうの列の待ちの平均（分）")
    ax.set_ylim(0, max(hours[P_MAIN]) * 1.15); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("延びは、列が長い昼から夕方に大きい")
    save(fig, f"a{NO}_by_hour.png", SRC)

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
