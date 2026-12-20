"""2274 枠の終わりまで入れる決まりで、枠の終わりの5分に遅れて来る人が2割いると、次の枠の人と重なって、
入口に1分に着く人数の山は何人になるのか？（時間指定の入場）

企画123の共通の場（場の種2265、60日）を使う。
遅れて来る人：1日ごとに rng=np.random.default_rng(2274) から late=rng.random(3000)<0.2、続けて v=rng.random(3000)
（d=1〜60 の順）。late の人のずれ＝1,500＋floor(300×v)（枠の終わりの5分）、ほかは共通の場のずれ。
数える量：per_minute(arrive)（8:45 からの1分ごとに入口に着く人数）の1日の最大を60日で平均。比べ：共通の場。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, iter_field, build_day, offset_s, per_minute, queue_len, count_inside, field_check,
                    FIELD_EXPECTED, SEC_GRID, GRID, N_SLOT, SLOT_S, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2274）。架空の展示館、共通の場の種2265、遅れの乱数 seed 2274、60日"
SCENE_SEED = 2274
POOL = 3000


def late_draws(p_late=0.2):
    """場面の乱数：1日ごとに late（rng.random(3000) < p_late）、続けて v（rng.random(3000)）"""
    rng = np.random.default_rng(SCENE_SEED)
    out = []
    for _ in range(60):
        r = rng.random(POOL)
        v = rng.random(POOL)
        out.append((r < p_late, v))
    return out


def run(p_late=None, lo=1500, width=300, bin_min=1):
    """60日分。p_late=None なら共通の場（遅れなし）。返り値：日ごとの値と、1分ごとの着く人数（60×525）"""
    draws = late_draws(p_late) if p_late is not None else None
    rows, pm_all = [], []
    for d, (u, za, zp, zr) in enumerate(iter_field(), start=1):
        off = offset_s(za)
        n_late = 0
        if draws is not None:
            late, v = draws[d - 1]
            off = off.copy()
            off[late] = lo + np.floor(width * v[late]).astype(np.int64)
        p = build_day(u, za, zp, zr, off=off)
        if draws is not None:
            n_late = int(draws[d - 1][0][p["j"]].sum())
        pm = per_minute(p["arrive"])
        pm_all.append(pm)
        pmb = np.pad(pm, (0, (-len(pm)) % bin_min)).reshape(-1, bin_min).sum(axis=1) if bin_min > 1 else pm   # 8:45 から5分ずつ（最後の箱は足りない分を0で埋める）
        q = queue_len(p["ready"], p["entry"], SEC_GRID)
        ins = count_inside(p["entry"], p["exit"])
        pe = per_minute(p["entry"])
        rows.append({"day": d, "come": int(len(p["j"])), "late_come": n_late, "max_arrive_bin": int(pmb.max()),
                     "max_arrive_bin_start_s": int(-900 + 60 * bin_min * int(np.argmax(pmb))),
                     "max_entry_per_min": int(pe.max()), "max_queue": int(q.max()),
                     "mean_wait_s": float((p["entry"] - p["ready"]).mean()), "peak_inside": int(ins.max())})
    return rows, np.array(pm_all)


def summ(rows, key):
    x = np.array([r[key] for r in rows], dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(np.quantile(x, 0.1, method="inverted_cdf")),
            "q90": float(np.quantile(x, 0.9, method="inverted_cdf")), "max": float(x.max())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    base, pm_b = run(None)
    late, pm_l = run(0.2)
    keys = ["max_arrive_bin", "max_entry_per_min", "max_queue", "mean_wait_s", "peak_inside", "come", "late_come"]
    out["main"] = {"base": {k: summ(base, k) for k in keys}, "late20": {k: summ(late, k) for k in keys},
                   "diff_max_arrive_per_min_mean": summ(late, "max_arrive_bin")["mean"] - summ(base, "max_arrive_bin")["mean"],
                   "late_share_of_come": float(sum(r["late_come"] for r in late) / sum(r["come"] for r in late)),
                   "days_late_higher": int(sum(a["max_arrive_bin"] > b["max_arrive_bin"] for a, b in zip(late, base))),
                   "days_late_equal": int(sum(a["max_arrive_bin"] == b["max_arrive_bin"] for a, b in zip(late, base)))}
    # 1日の中で山が出た分：枠の始まり（S）からの位置（分）
    pos_b = [((r["max_arrive_bin_start_s"]) % SLOT_S) // 60 for r in base]
    pos_l = [((r["max_arrive_bin_start_s"]) % SLOT_S) // 60 for r in late]
    out["main"]["peak_minute_in_slot_base"] = {str(k): int(pos_b.count(k)) for k in sorted(set(pos_b))}
    out["main"]["peak_minute_in_slot_late20"] = {str(k): int(pos_l.count(k)) for k in sorted(set(pos_l))}
    print("main", round(time.time() - t0, 1))

    # 枠の境（枠1〜15の始まり）にそろえた1分ごとの着く人数（60日×15境の平均）：境の−15分〜+29分
    def fold(pm):
        rel = np.arange(-15, 30)
        acc = np.zeros(len(rel))
        for k in range(1, N_SLOT):
            i0 = (k * SLOT_S + 900) // 60       # per_minute の添字：8:45 が0
            acc += pm[:, i0 - 15:i0 + 30].mean(axis=0)
        return rel, acc / (N_SLOT - 1)
    rel, fb = fold(pm_b)
    _, fl = fold(pm_l)
    out["main"]["fold_max_base"] = float(fb.max()); out["main"]["fold_max_base_min"] = int(rel[np.argmax(fb)])
    out["main"]["fold_max_late20"] = float(fl.max()); out["main"]["fold_max_late20_min"] = int(rel[np.argmax(fl)])
    out["main"]["fold_late20_minus5_to_minus1_mean"] = float(fl[(rel >= -5) & (rel <= -1)].mean())
    out["main"]["fold_base_minus5_to_minus1_mean"] = float(fb[(rel >= -5) & (rel <= -1)].mean())
    # 式の見込み：次の枠の早く着く人は2割減り（遅れる人に回る）、前の枠の2割（150×0.92×0.2）が5分に均等に着く
    out["main"]["formula_late_people_per_slot"] = 0.2 * 150 * 0.92
    out["main"]["fold_formula_minus5_to_minus1"] = 0.8 * out["main"]["fold_base_minus5_to_minus1_mean"] + 0.2 * 150 * 0.92 / 5

    # ---- 確かめ ----
    rob = []
    for name, kw, bkw in [("遅れ2割・最後の5分（主な比べ）", None, None), ("遅れ1割・最後の5分", dict(p_late=0.1), None),
                          ("遅れ3割・最後の5分", dict(p_late=0.3), None), ("遅れ2割・最後の10分", dict(p_late=0.2, lo=1200, width=600), None),
                          ("遅れ2割・5分ごとに数える", dict(p_late=0.2, bin_min=5), dict(p_late=None, bin_min=5))]:
        if kw is None:
            a, b = late, base
        else:
            a, _ = run(**kw)
            b = base if bkw is None else run(**bkw)[0]
        bm = 5 if (kw or {}).get("bin_min", 1) == 5 else 1
        rob.append({"variant": name, "bin_min": bm,
                    "max_arrive_bin_mean": summ(a, "max_arrive_bin")["mean"], "base_max_arrive_bin_mean": summ(b, "max_arrive_bin")["mean"],
                    "diff": summ(a, "max_arrive_bin")["mean"] - summ(b, "max_arrive_bin")["mean"],
                    "ratio": summ(a, "max_arrive_bin")["mean"] / summ(b, "max_arrive_bin")["mean"],
                    "max_queue_mean": summ(a, "max_queue")["mean"], "mean_wait_s": summ(a, "mean_wait_s")["mean"]})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2274_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "daily.csv", [{"day": a["day"], "base_max_arrive_per_min": a["max_arrive_bin"], "late20_max_arrive_per_min": b["max_arrive_bin"],
                               "base_max_queue": a["max_queue"], "late20_max_queue": b["max_queue"],
                               "late20_late_come": b["late_come"]} for a, b in zip(base, late)])
    wcsv(DATA / "arrive_by_minute_around_slot_start.csv",
         [{"minute_from_slot_start": int(r), "base_mean": float(x), "late20_mean": float(y)} for r, x, y in zip(rel, fb, fl)])

    # ---- 図1：枠の始まりにそろえた1分ごとの着く人数 ----
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.axvspan(-5, 0, color="#fbe3d8", zorder=0)
    ax.bar(rel + 0.5, fb, width=0.9, color=LIGHT, label="共通の場（遅れなし）")
    ax.step(rel, fl, where="post", color=ORANGE, lw=1.8, label="前の枠の2割が最後の5分に着く")
    ax.axhline(12, color=INK, lw=0.8, ls="--")
    ax.text(9, 12.2, "入口を通れるのは1分12人", ha="center", va="bottom", fontsize=8.5)
    ax.text(-2.5, max(fb.max(), fl.max()) * 1.08, "前の枠の\n最後の5分", ha="center", va="top", fontsize=8.5)
    ax.set_xlim(-15, 30); ax.set_ylim(0, max(fb.max(), fl.max()) * 1.15)
    ax.set_xlabel("枠の始まりからの分（0＝次の枠の始まり）"); ax.set_ylabel("1分に入口に着く人数（平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("遅れた人は、次の枠の早く来た人と同じ分に重なって着く")
    save(fig, "a2274_arrive_around_slot.png", SRC + "。60日×枠の境15か所（9:30〜16:30）の平均")

    # ---- 図2：日ごとの1分の最大 ----
    fig, ax = plt.subplots(figsize=(9, 4.0))
    dd = np.arange(1, 61)
    ax.plot(dd, [r["max_arrive_bin"] for r in base], "o-", color=BLUE, ms=3.5, lw=1, label="共通の場")
    ax.plot(dd, [r["max_arrive_bin"] for r in late], "s-", color=ORANGE, ms=3.5, lw=1, label="遅れ2割（最後の5分）")
    mb, ml = summ(base, "max_arrive_bin")["mean"], summ(late, "max_arrive_bin")["mean"]
    ax.axhline(mb, color=BLUE, lw=0.8, ls=":"); ax.axhline(ml, color=ORANGE, lw=0.8, ls=":")
    ax.text(61, mb + 0.3, f"平均{round_half_up(mb, 3):.3f}", va="bottom", fontsize=8.5, color=BLUE)
    ax.text(61, ml + 0.3, f"平均{round_half_up(ml, 3):.3f}", va="bottom", fontsize=8.5, color=ORANGE)
    ax.set_xlim(0, 67); ax.set_ylim(0, max(r["max_arrive_bin"] for r in late) * 1.15)
    ax.set_xlabel("日"); ax.set_ylabel("1日の中で1分に着く人数の最大")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("1分に入口に着く人数の最大（日ごと）")
    save(fig, "a2274_daily_max.png", SRC)

    # ---- 図3：確かめ（1分の最大の増え） ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    r1 = [r for r in rob if r["bin_min"] == 1]
    x = np.arange(len(r1))
    ax.bar(x - 0.2, [r["base_max_arrive_bin_mean"] for r in r1], 0.4, color=LIGHT, label="共通の場")
    ax.bar(x + 0.2, [r["max_arrive_bin_mean"] for r in r1], 0.4, color=ORANGE, label="遅れて来る人あり")
    for xi, r in zip(x, r1):
        ax.text(xi + 0.2, r["max_arrive_bin_mean"] + 0.3, f"{round_half_up(r['max_arrive_bin_mean'], 3):.3f}", ha="center", fontsize=8.5)
        ax.text(xi - 0.2, r["base_max_arrive_bin_mean"] + 0.3, f"{round_half_up(r['base_max_arrive_bin_mean'], 3):.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["2割・最後の5分\n（主な比べ）", "1割・最後の5分", "3割・最後の5分", "2割・最後の10分"], fontsize=9)
    ax.set_ylabel("1分に着く人数の最大（60日の平均）"); ax.set_ylim(0, max(r["max_arrive_bin_mean"] for r in r1) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("遅れる人の割合と、遅れの幅を変える")
    save(fig, "a2274_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
