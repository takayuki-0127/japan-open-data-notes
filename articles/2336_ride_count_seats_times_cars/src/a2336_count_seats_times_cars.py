"""2336 乗った人の数を「8席×出た回数」で数えると、1日に乗った人数をどれだけ多く見るのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）・基準の乗せ方（優先なし・ひとり乗りなし・帰る人なし）。
1日の「8席×出た台の数」と、実際に乗った人の数を比べる。出た台＝最初の台（9:02）からその日に最後に人を乗せた台まで。
多く見る席（＝出た台すべての空いた席）を、列に人が残っていたのに空いて出た席（奇数の組の隣の1席・空いた列の2席）と、
列が空で空いて出た席に分ける。
確かめ：台が出た時間帯ごと、優先20%・ひとり乗り5%を入れた場合、くり返しの場 seed=[2336, k]（k＝1〜3）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, seat_stats, line_stats, field_check, FIELD_EXPECTED, SEATS_PER_ROW, ROWS, HOURS, SIZE_P_BASE, mean_size,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT)

NO = 2336
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
CAP = SEATS_PER_ROW * ROWS
NBIN = HOURS + 1          # 9時台〜18時台、19時以後


def detail(res):
    """1日ごとの数え方と、空いた席の内わけ"""
    days = []
    for g, c in res:
        m = c["left"] > 0
        b = g["board"]; ok = (b >= 0) & (g["line"] != 2)
        idx = np.searchsorted(c["T"], b[ok])
        oddg = (g["size"][ok] % 2 == 1).astype(int)
        h_car = np.bincount(idx, weights=oddg, minlength=len(c["T"]))[:len(c["T"])]
        e = c["empty"]
        come = int(g["size"].sum())
        riders = int(c["riders"].sum())
        days.append({"day": len(days) + 1, "cars": len(c["T"]), "seats_8x": CAP * len(c["T"]), "riders": riders, "came": come,
                     "empty_all": int(e.sum()), "empty_queue_left": int(e[m].sum()), "empty_queue_empty": int(e[~m].sum()),
                     "half_seats_queue_left": int(h_car[m].sum()), "row_seats_queue_left": int(e[m].sum() - h_car[m].sum()),
                     "cars_queue_empty": int((~m).sum()), "over_pct": 100 * (CAP * len(c["T"]) / riders - 1)})
    return days


def by_hour(res):
    """台が出た時間帯ごとの 8×台の数÷乗った人"""
    C = np.zeros(NBIN); R = np.zeros(NBIN); E0 = np.zeros(NBIN)
    for g, c in res:
        h = np.minimum((c["T"] - 1) // 3600, NBIN - 1).astype(int)
        C += np.bincount(h, minlength=NBIN); R += np.bincount(h, weights=c["riders"], minlength=NBIN)
        E0 += np.bincount(h, weights=(c["left"] == 0) * c["empty"], minlength=NBIN)
    return C, R, E0


def summary(res):
    s = seat_stats(res); d = detail(res)
    mean = lambda k: float(np.mean([x[k] for x in d]))
    return {"seats": s, "seats_8x_per_day": CAP * s["cars"], "over_pct": (s["over"] - 1) * 100,
            "riders_per_day": s["riders"], "came_per_day": mean("came"),
            "empty_queue_left_per_day": mean("empty_queue_left"), "empty_queue_empty_per_day": mean("empty_queue_empty"),
            "half_seats_queue_left_per_day": mean("half_seats_queue_left"), "row_seats_queue_left_per_day": mean("row_seats_queue_left"),
            "cars_queue_empty_per_day": mean("cars_queue_empty"),
            "over_pct_day_min": float(min(x["over_pct"] for x in d)), "over_pct_day_max": float(max(x["over_pct"] for x in d)),
            "over_pct_day_mean": mean("over_pct")}, d


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "raw": raw, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    base = run_field(F)
    m, days = summary(base)
    m["normal"] = line_stats(base, 0)
    rows_mean = float(np.dot([1, 1, 2, 2, 3], SIZE_P_BASE)); ppl = 8 * mean_size() / (2 * rows_mean)
    m["formula_full_car"] = {"mean_size": mean_size(), "mean_rows": rows_mean, "people_per_full_car": ppl,
                             "over_pct_full_car": (CAP / ppl - 1) * 100}
    m["riders_equal_came_all_days"] = all(x["riders"] == x["came"] for x in days)
    out["main"] = m
    C, R, E0 = by_hour(base)
    hrows = []
    for h in range(NBIN):
        hrows.append({"hour": f"{9 + h}時台" if h < HOURS else "19時以後", "cars_per_day": float(C[h] / len(base)),
                      "riders_per_day": float(R[h] / len(base)), "seats_8x_per_day": float(CAP * C[h] / len(base)),
                      "over_pct": float(100 * (CAP * C[h] / R[h] - 1)), "empty_queue_empty_per_day": float(E0[h] / len(base))})
    out["by_hour"] = hrows
    print("main", round(time.time() - t0, 1))

    var = []
    for name, kw in [("基準（主な比べ）", {}), ("優先の券20%", {"p_pri": 0.2}), ("ひとり乗りの列5%", {"single_line": True, "q_single": 0.05}),
                     ("優先20%とひとり乗り5%", {"p_pri": 0.2, "single_line": True, "q_single": 0.05})]:
        mm = m if not kw else summary(run_field(F, **kw))[0]
        var.append({"variant": name, "cars_per_day": mm["seats"]["cars"], "seats_8x_per_day": mm["seats_8x_per_day"],
                    "riders_per_day": mm["riders_per_day"], "over_pct": mm["over_pct"],
                    "empty_queue_left_per_day": mm["empty_queue_left_per_day"], "empty_queue_empty_per_day": mm["empty_queue_empty_per_day"]})
    out["variants"] = var
    rep = []
    for k in (1, 2, 3):
        mm = summary(run_field(make_field(seed=[NO, k])))[0]
        rep.append({"seed": f"[{NO}, {k}]", "cars_per_day": mm["seats"]["cars"], "riders_per_day": mm["riders_per_day"],
                    "over_pct": mm["over_pct"], "empty_queue_left_per_day": mm["empty_queue_left_per_day"],
                    "empty_queue_empty_per_day": mm["empty_queue_empty_per_day"]})
    out["repeat"] = rep
    print("variants", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_hour.csv", hrows)
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "repeat.csv", rep)
    wcsv(DATA / "days.csv", days)

    # ---- 図1：8席×出た台の数の内わけ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    parts = [("乗った人", m["riders_per_day"], BLUE),
             ("列が残っていたのに空いた席", m["empty_queue_left_per_day"], ORANGE),
             ("列が空で空いた席", m["empty_queue_empty_per_day"], GRAY)]
    left = 0
    for name, v, c in parts:
        ax.barh([0], [v], left=left, color=c, height=0.5, label=f"{name} {v:,.3f}")
        left += v
    ax.barh([1], [m["riders_per_day"]], color=BLUE, height=0.5)
    ax.text(m["riders_per_day"] + 20, 1, f"{m['riders_per_day']:,.1f}人", va="center", fontsize=10)
    ax.text(left + 20, 0, f"{m['seats_8x_per_day']:,.3f}席\n（+{m['over_pct']:.3f}%）", va="center", fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["8席×出た台の数", "乗った人"])
    ax.set_xlim(0, left * 1.22); ax.set_xlabel("1日あたり（60日の平均）")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.5), ncol=3, fontsize=8.5)
    ax.set_title("「8席×出た台の数」は、空いて出た席の分だけ多い")
    save(fig, f"a{NO}_seats_vs_riders.png", SRC + "。基準の乗せ方")

    # ---- 図2：台が出た時間帯ごとの多く見る割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xs = np.arange(NBIN)
    ov = [r["over_pct"] for r in hrows]
    ax.bar(xs, ov, color=[BLUE if h < HOURS else GRAY for h in range(NBIN)], width=0.65)
    for x, v in zip(xs, ov):
        ax.text(x, v + 1, f"{v:.1f}%", ha="center", fontsize=8.5, zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
    ax.axhline(m["over_pct"], color=ORANGE, lw=1.2, ls="--", zorder=1.5)
    ax.text(5, m["over_pct"] + 1.5, f"1日の合計どうしで+{m['over_pct']:.3f}%", color=ORANGE, ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([r["hour"].replace("時台", "時") for r in hrows], fontsize=9)
    ax.set_xlabel("台が出た時間帯"); ax.set_ylabel("8×台の数÷乗った人−1（%）")
    ax.set_ylim(0, max(ov) * 1.15)
    ax.set_title("朝と夕方以後は空の台が多く、多く見る割合が大きい")
    save(fig, f"a{NO}_over_by_hour.png", SRC + "。基準の乗せ方。時間帯は台が出た時刻（9:02〜10:00 の台は9時台）")

    # ---- 図3：日ごとの多く見る割合 ----
    ovd = np.array([d["over_pct"] for d in days])
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(np.arange(1, len(ovd) + 1), ovd, color=BLUE, width=0.75)
    ax.axhline(m["over_pct"], color=ORANGE, lw=1.2, label=f"60日の合計どうしで +{m['over_pct']:.3f}%")
    ax.set_xlabel("日"); ax.set_ylabel("8×台の数÷乗った人−1（%）")
    ax.set_ylim(0, max(ovd) * 1.2); ax.set_xlim(0, len(ovd) + 1)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("日ごとの多く見る割合")
    save(fig, f"a{NO}_over_by_day.png", SRC + "。基準の乗せ方")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
