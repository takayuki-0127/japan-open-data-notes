"""2328 席を埋めるときに優先の列から入れる割合を100%から50%にすると、優先の列とふつうの列の待ちはどう入れかわるのか？（乗り物の待ち列）

企画128の共通の場（場の種2325、60日）で、優先の券を組の20%に配り（p_pri=0.2）、
1台の4列のうち優先の列から入れる列を4列（100%）・2列（50%）・1列（25%）にして、ふつうの列と優先の列の待ちを数える。
枠の使われ方：優先の組が乗せたあとも優先の列に残ったまま出た台の割合と、
来た時間帯ごとの「優先の組が1台あたりに使いたい列の数」（来た優先の組の列の合計÷日数÷その時間に出る30台）を数える。
確かめ：優先の券を40%に配った場合、くり返しの場 seed=[2328, k]（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, run_field, line_stats, seat_stats, field_check, FIELD_EXPECTED, HOURS, OPEN_S, CAR_INTERVAL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2328
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画128の共通の場（場の種2325）、60日"
PS = (0.2, 0.4)
ROWSET = (4, 2, 1)
RATIO = {4: 100, 2: 50, 1: 25}


def all_mean(res):
    W = P = 0
    for g, c in res:
        ok = g["board"] >= 0
        W += int(g["wait_person_sum"][ok].sum()); P += int(g["size"][ok].sum())
    return W / P / 60


def held_cars(res):
    """乗せたあと、優先の列に組が残ったまま出た台の割合（％）。台は 9:02〜19:00 に出た台（どの日も300台）"""
    held = n = 0
    rows_used = []
    for g, c in res:
        m = g["line"] == 1
        ts = np.sort(g["t"][m]); bs = np.sort(g["board"][m])
        T = c["T"][c["T"] <= OPEN_S]
        waiting = np.searchsorted(ts, T, side="right") - np.searchsorted(bs, T, side="right")
        held += int((waiting > 0).sum()); n += len(T)
        idx = g["board"][m] // CAR_INTERVAL - 1
        ru = np.bincount(idx, weights=(g["size"][m] + 1) // 2, minlength=len(c["T"]))[:len(T)]
        rows_used.append(ru)
    ru = np.concatenate(rows_used)
    return 100 * held / n, float(ru.mean())


def demand_by_hour(field, p):
    """来た時間帯ごとの、優先の組が使いたい列の数（1台あたり）＝その時間帯に来た優先の組の ceil(人数/2) の合計÷日数÷30台"""
    from common import sizes_from_u
    tot = np.zeros(HOURS)
    for d in field:
        m = d["u_pri"] < p
        need = (sizes_from_u(d["u_size"][m]) + 1) // 2
        tot += np.bincount(d["hour"][m], weights=need, minlength=HOURS)
    return list(tot / len(field) / (3600 / CAR_INTERVAL))


def run_case(field, p, rows):
    r = run_field(field, p_pri=p, pri_rows=rows)
    n, q = line_stats(r, 0), line_stats(r, 1)
    h, ru = held_cars(r)
    return {"p_pct": 100 * p, "pri_rows": rows, "ratio_pct": RATIO[rows], "normal": n, "pri": q, "all_mean": all_mean(r),
            "held_cars_pct": h, "pri_rows_used_per_car": ru, "riders": seat_stats(r)["riders"]}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    cases = {}
    for p in PS:
        for rws in ROWSET:
            cases[(p, rws)] = run_case(F, p, rws)
    m4, m2 = cases[(0.2, 4)], cases[(0.2, 2)]
    out["main"] = {"p20_rows4": m4, "p20_rows2": m2,
                   "delta_normal_wait_4to2": m2["normal"]["mean"] - m4["normal"]["mean"],
                   "delta_pri_wait_4to2": m2["pri"]["mean"] - m4["pri"]["mean"]}
    out["cases"] = [cases[k] for k in cases]
    dem = {p: demand_by_hour(F, p) for p in PS}
    out["pri_rows_wanted_per_car_by_hour"] = {f"p{int(100 * p)}": dem[p] for p in PS}
    out["pri_rows_wanted_per_car_max"] = {f"p{int(100 * p)}": max(dem[p]) for p in PS}
    out["pri_rows_wanted_per_car_mean"] = {f"p{int(100 * p)}": float(np.mean(dem[p])) for p in PS}
    print("main", round(time.time() - t0, 1))

    rep = []
    for k in range(1, 6):
        Fk = make_field(seed=[NO, k])
        row = {"k": k}
        for p, rws in ((0.2, 4), (0.2, 2), (0.4, 4), (0.4, 1)):
            c = run_case(Fk, p, rws)
            row[f"p{int(100 * p)}_r{RATIO[rws]}_normal"] = c["normal"]["mean"]
            row[f"p{int(100 * p)}_r{RATIO[rws]}_pri"] = c["pri"]["mean"]
        rep.append(row)
    out["repeat"] = rep
    out["repeat_range"] = {k: [min(r[k] for r in rep), max(r[k] for r in rep)] for k in rep[0] if k != "k"}
    out["repeat_range"]["p20_delta_normal_4to2"] = [min(r["p20_r50_normal"] - r["p20_r100_normal"] for r in rep),
                                                    max(r["p20_r50_normal"] - r["p20_r100_normal"] for r in rep)]
    out["repeat_range"]["p20_delta_pri_4to2"] = [min(r["p20_r50_pri"] - r["p20_r100_pri"] for r in rep),
                                                 max(r["p20_r50_pri"] - r["p20_r100_pri"] for r in rep)]
    out["repeat_p40_r25_pri_over_normal_all"] = all(r["p40_r25_pri"] > r["p40_r25_normal"] for r in rep)
    print("repeat", round(time.time() - t0, 1))

    est = {(0.2, 4): (36.02206371527778, 1.0804397566828505), (0.2, 2): (35.948688715277775, 1.4089179083654222),
           (0.2, 1): (35.728751215277775, 2.245850772922596), (0.4, 4): (47.87194148136846, 1.283484655132738),
           (0.4, 2): (46.08550489427714, 3.52720340578649), (0.4, 1): (26.907937652873912, 32.0660205853434)}
    out["kbrief_estimate_equal"] = {f"p{int(100 * k[0])}_rows{k[1]}": (abs(cases[k]["normal"]["mean"] - v[0]) < 1e-12 and
                                                                      abs(cases[k]["pri"]["mean"] - v[1]) < 1e-12)
                                    for k, v in est.items()}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rr[0].keys()); f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(str(x[k]) if isinstance(x[k], (int, str)) else f"{x[k]:.6f}" for k in ks) + "\n")
    wcsv(RES / "cases.csv", [{"p_pct": c["p_pct"], "ratio_pct": c["ratio_pct"], "pri_rows": c["pri_rows"],
                              "normal_wait": c["normal"]["mean"], "pri_wait": c["pri"]["mean"],
                              "normal_daymax_mean": c["normal"]["max_mean"], "pri_daymax_mean": c["pri"]["max_mean"],
                              "all_wait": c["all_mean"], "held_cars_pct": c["held_cars_pct"],
                              "pri_rows_used_per_car": c["pri_rows_used_per_car"]} for c in out["cases"]])
    wcsv(RES / "repeat.csv", rep)
    wcsv(DATA / "pri_rows_wanted_by_hour.csv", [{"hour_from": f"{9 + h}:00", "p20": dem[0.2][h], "p40": dem[0.4][h]} for h in range(HOURS)])

    # ---- 図1：割合ごとの待ち（20%と40%） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    xs = [100, 50, 25]
    for ax, p in zip(axes, PS):
        nv = [cases[(p, r)]["normal"]["mean"] for r in ROWSET]
        pv = [cases[(p, r)]["pri"]["mean"] for r in ROWSET]
        ax.plot(range(3), nv, "o-", color=BLUE, label="ふつうの列")
        ax.plot(range(3), pv, "^-", color=ORANGE, label="優先の列")
        for i in range(3):
            up, dn = (pv[i], nv[i]) if pv[i] > nv[i] else (nv[i], pv[i])
            cu, cd = (ORANGE, BLUE) if pv[i] > nv[i] else (BLUE, ORANGE)
            ax.text(i, up + 1.5, f"{up:.1f}", ha="center", va="bottom", fontsize=9, color=cu)
            ax.text(i, dn - 1.5 if dn > 5 else dn + 1.5, f"{dn:.1f}", ha="center", va="top" if dn > 5 else "bottom", fontsize=9, color=cd)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{x}%（{r}列）" for x, r in zip(xs, ROWSET)])
        ax.set_xlabel("優先の列から入れる割合")
        ax.set_title(f"優先の券を{int(100 * p)}%に配った場合", fontsize=11)
        ax.set_ylim(0, 55)
        ax.legend(fontsize=9, frameon=False, loc="center left")
    axes[0].set_ylabel("待ちの平均（分）")
    fig.tight_layout()
    save(fig, f"a{NO}_wait_by_ratio.png", SRC)

    # ---- 図2：優先の組が使いたい列の数（来た時間帯ごと） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(HOURS)
    ax.bar(x - 0.2, dem[0.2], width=0.4, color=BLUE, label="券20%")
    ax.bar(x + 0.2, dem[0.4], width=0.4, color=ORANGE, label="券40%")
    for yv, lab in ((2, "50%の枠（2列）"), (1, "25%の枠（1列）")):
        ax.axhline(yv, color=INK, lw=1, ls="--")
        ax.text(-0.55, yv + 0.04, lab, ha="left", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{9 + h}時台" for h in range(HOURS)], fontsize=9)
    ax.set_xlabel("優先の組が着いた時間帯"); ax.set_ylabel("1台あたりに使いたい列の数（列）")
    ax.set_ylim(0, 2.6); ax.legend(fontsize=9, frameon=False, loc="upper right")
    ax.set_title("券20%では、使いたい列は2列の枠に届かない")
    save(fig, f"a{NO}_pri_demand_by_hour.png", SRC + "。来た優先の組の列の合計÷60日÷30台")

    # ---- 図3：優先の列に組を残したまま出た台 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    w = 0.38
    for j, (p, col) in enumerate(zip(PS, (BLUE, ORANGE))):
        v = [cases[(p, r)]["held_cars_pct"] for r in ROWSET]
        xx = np.arange(3) + (j - 0.5) * w
        ax.bar(xx, v, width=w, color=col, label=f"券{int(100 * p)}%")
        for a, b in zip(xx, v):
            ax.text(a, b + 1, f"{b:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{x}%（{r}列）" for x, r in zip(xs, ROWSET)])
    ax.set_xlabel("優先の列から入れる割合"); ax.set_ylabel("台の割合（%）")
    ax.set_ylim(0, 100); ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("優先の列に組を残したまま出た台（9:02〜19:00）")
    save(fig, f"a{NO}_held_cars.png", SRC)

    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
