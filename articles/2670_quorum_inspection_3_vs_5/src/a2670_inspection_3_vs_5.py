"""2670 1台を点検で止めている間に別の1台が止まると、3台と5台とで、全体が止まる時間は1年に何分になるのか？（台の多数決）

企画156の共通の場（場の種2661）の M1〜M3 と M1〜M5。どの台も30日ごとに1回、4時間（240分）点検で止める。
台 i（0始まり）の点検の始まり＝(30k＋i×(30÷n の切り捨て))日目の600分（10時）、k＝0〜11。点検中も台の止まりはそのまま起きる。
「点検で増えた分」＝点検ありの分−点検なしの分。5台は式を主にし、シミュレーションは照らしにする。
確かめ：点検2時間・8時間、月2回（15日ごと、台を15÷n 日ずつずらす）、場の作り直し（267001〜267005）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, take, count_sweep, system_stats, iter_chunks, down_thr, need_alive, formula_down,
                    field_check, FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, P_DOWN, YEARS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2670
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画156の共通の場（乱数 seed 2661）"


def r(x, nd=4):
    return round_half_up(x, nd)


def inspections(n, years, every=30, times=12, dur=240, hour_min=600):
    gap = every // n
    gs = []
    for i in range(n):
        st = np.array([(every * k + i * gap) * 1440 + hour_min for k in range(times)], dtype=np.int64)
        st2 = np.broadcast_to(st, (years, times)).copy()
        gs.append(((st2, st2 + dur), [i]))
    return gs


def formula(n, p, times, dur, T=T_YEAR):
    f_n = formula_down(n, p)
    f_insp = formula_down(n - 1, p, need_alive(n))      # 点検中：残り n−1 台で過半数（n 台の過半数）が欠ける割合
    tin = times * n * dur
    return {"base_min": r(f_n * T), "in_insp_min": r(tin * f_insp), "out_insp_min": r((T - tin) * f_n),
            "total_min": r(tin * f_insp + (T - tin) * f_n), "extra_min": r(tin * (f_insp - f_n)),
            "insp_down_frac_pct": r(f_insp * 100, 4)}


def run(Fn, n, every=30, times=12, dur=240):
    years = Fn["start"].shape[0]
    gs = inspections(n, years, every, times, dur)
    thr = down_thr(n)
    mins, cnts, lens = [], [], []
    in_min = 0.0
    for y0, S in iter_chunks(Fn, gs):
        rr = system_stats(S, thr)
        mins.append(rr["minutes"]); cnts.append(rr["count"]); lens.append(rr["ep_len"])
        sd = S["down"].sum(1) >= thr
        ins = S["state"][:, n:n + len(gs)].any(1)
        in_min += float((S["length"] * (sd & ins)).sum())
    minutes = np.concatenate(mins); count = np.concatenate(cnts); ep = np.concatenate(lens)
    base = system_stats(count_sweep(Fn), thr)
    return {"n": n, "every_days": every, "times": times, "dur_min": dur,
            "with_min_mean": r(minutes.mean()), "base_min_mean": r(base["minutes"].mean()),
            "extra_min_mean": r(minutes.mean() - base["minutes"].mean()),
            "in_insp_min_mean": r(in_min / years), "out_insp_min_mean": r((minutes.sum() - in_min) / years),
            "count_mean": r(count.mean(), 3), "base_count_mean": r(base["count"].mean(), 3),
            "ep_len_mean": r(ep.mean(), 2) if len(ep) else None,
            "zero_years_pct": r((minutes == 0).mean() * 100, 2), "base_zero_years_pct": r((base["minutes"] == 0).mean() * 100, 2),
            "min_p90": float(q_inv(minutes, .9)), "min_p99": float(q_inv(minutes, .99))}, minutes, base["minutes"]


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    main_, yr = {}, {}
    for n in (3, 5):
        sim, m, b = run(take(F, range(n)), n)
        main_[str(n)] = {"sim": sim, "formula": formula(n, P_DOWN, 12, 240)}
        yr[n] = (m, b)
    out["main"] = main_

    checks = []
    for every, times, dur, lab in ((30, 12, 120, "点検2時間"), (30, 12, 480, "点検8時間"), (15, 24, 240, "月2回（4時間）")):
        for n in (3, 5):
            sim, _, _ = run(take(F, range(n)), n, every, times, dur)
            fm = formula(n, P_DOWN, times, dur)
            checks.append({"setting": lab, "n": n, "every_days": every, "times": times, "dur_min": dur,
                           "sim_with_min": sim["with_min_mean"], "sim_extra_min": sim["extra_min_mean"],
                           "formula_total_min": fm["total_min"], "formula_extra_min": fm["extra_min"]})
    out["checks"] = checks
    del F

    ref = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        row = {"seed": NO * 100 + k}
        for n in (3, 5):
            sim, _, _ = run(take(G, range(n)), n)
            row[f"n{n}_with_min"] = sim["with_min_mean"]; row[f"n{n}_extra_min"] = sim["extra_min_mean"]
        ref.append(row)
        del G
    out["refield"] = ref
    out["refield_range"] = {f"n{n}_{w}": [min(x[f"n{n}_{w}"] for x in ref), max(x[f"n{n}_{w}"] for x in ref)]
                            for n in (3, 5) for w in ("with_min", "extra_min")}

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "main_3_5.csv", [{"n": n, **{f"sim_{k}": v for k, v in main_[str(n)]["sim"].items() if k != "n"},
                                 **{f"formula_{k}": v for k, v in main_[str(n)]["formula"].items()}} for n in (3, 5)])
    wcsv(RES / "checks.csv", checks)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "years_minutes.csv", [{"year": i + 1, "n3_with": int(yr[3][0][i]), "n3_base": int(yr[3][1][i]),
                                       "n5_with": int(yr[5][0][i]), "n5_base": int(yr[5][1][i])} for i in range(YEARS)])

    # 図1：3台と5台、点検なし・点検ありの1年の分（点検中と点検の外に分ける）
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.4))
    for ax, n in zip(axs, (3, 5)):
        s, fm = main_[str(n)]["sim"], main_[str(n)]["formula"]
        x = np.arange(2)
        # 点検なし
        ax.bar(-0.18, s["base_min_mean"], 0.34, color=GRAY, label="点検なし")
        ax.bar(0.18, fm["base_min"], 0.34, color=GRAY, alpha=0.45)
        # 点検あり：点検の外＋点検中
        ax.bar(1 - 0.18, s["out_insp_min_mean"], 0.34, color=BLUE, label="点検ありの、点検の外")
        ax.bar(1 - 0.18, s["in_insp_min_mean"], 0.34, bottom=s["out_insp_min_mean"], color=ORANGE, label="点検ありの、点検中")
        ax.bar(1 + 0.18, fm["out_insp_min"], 0.34, color=BLUE, alpha=0.45)
        ax.bar(1 + 0.18, fm["in_insp_min"], 0.34, bottom=fm["out_insp_min"], color=ORANGE, alpha=0.45)
        top = max(s["with_min_mean"], fm["total_min"])
        for xx, v in ((-0.18, s["base_min_mean"]), (0.18, fm["base_min"]), (1 - 0.18, s["with_min_mean"]), (1 + 0.18, fm["total_min"])):
            ax.text(xx, v + top * 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks([-0.18, 0.18, 1 - 0.18, 1 + 0.18])
        ax.set_xticklabels(["シミュ\nレーション", "式", "シミュ\nレーション", "式"], fontsize=8.5)
        ax.text(0, -top * 0.2, "点検なし", ha="center", fontsize=10)
        ax.text(1, -top * 0.2, "点検あり（月1回・4時間）", ha="center", fontsize=10)
        ax.set_ylim(0, top * 1.15)
        ax.set_ylabel("全体が止まった分（1年の平均）")
        ttl = f"{n}台（{down_thr(n)}台以上止まると全体が止まる）" + ("" if n == 3 else "：式が主")
        ax.set_title(ttl, fontsize=11.5)
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_with_without_3_5.png", SRC + "。薄い色が式（台が独立）", y=-0.06)

    # 図2：点検の長さと回数を変えたときの、点検で増える分（式とシミュレーション）
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2))
    sets = [("点検2時間", 120, 30, 12), ("点検4時間\n（主な置き方）", 240, 30, 12), ("点検8時間", 480, 30, 12), ("月2回\n（4時間）", 240, 15, 24)]
    for ax, n in zip(axs, (3, 5)):
        sv, fv = [], []
        for lab, dur, ev, tm in sets:
            if dur == 240 and ev == 30:
                sv.append(main_[str(n)]["sim"]["extra_min_mean"]); fv.append(main_[str(n)]["formula"]["extra_min"])
            else:
                c = [c for c in checks if c["n"] == n and c["dur_min"] == dur and c["every_days"] == ev][0]
                sv.append(c["sim_extra_min"]); fv.append(c["formula_extra_min"])
        x = np.arange(len(sets))
        ax.bar(x - 0.18, sv, 0.34, color=ORANGE, label="シミュレーション")
        ax.bar(x + 0.18, fv, 0.34, color=LIGHT, label="式")
        for i in range(len(sets)):
            ax.text(i - 0.18, sv[i] + max(fv) * 0.02, f"{sv[i]:.1f}", ha="center", fontsize=8)
            ax.text(i + 0.18, fv[i] + max(fv) * 0.02, f"{fv[i]:.1f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([s_[0] for s_ in sets], fontsize=8.5)
        ax.set_ylim(0, max(max(sv), max(fv)) * 1.15)
        ax.set_ylabel("点検で増えた分（1年の平均、分）")
        ax.set_title(f"{n}台" + ("" if n == 3 else "（式が主）"))
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    save(fig, f"a{NO}_extra_by_setting.png", SRC + "。点検の時間の合計に比例して増える（式）")

    # 図3：3台の年ごとの分（点検なし・あり）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.arange(0, 1300, 25)
    ax.hist(yr[3][1], bins=bins, color=GRAY, alpha=0.7, label=f"点検なし（平均 {main_['3']['sim']['base_min_mean']:.2f}分）")
    ax.hist(yr[3][0], bins=bins, color=BLUE, alpha=0.55, label=f"点検あり（平均 {main_['3']['sim']['with_min_mean']:.2f}分）")
    ax.set_xlabel("その年に全体が止まった分（3台）"); ax.set_ylabel("年の数")
    ax.set_title(f"3台：年ごとの分（1分も止まらない年 {main_['3']['sim']['base_zero_years_pct']:.2f}%→{main_['3']['sim']['zero_years_pct']:.2f}%）")
    ax.legend(frameon=False)
    save(fig, f"a{NO}_years_n3.png", SRC + "。もとの数は data/years_minutes.csv", y=-0.04)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
