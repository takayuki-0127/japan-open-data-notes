"""2356 狭い区間をコースの2km地点に置くのと8km地点に置くのとで、区間の人数の山は何人違うのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
狭い区間を2〜3km（narrow_km=2）・4〜5km（共通の場）・8〜9km（narrow_km=8）に置き、
基本（3組・5分おき・速い組から・人数を均等）で狭い区間の人数の山（10秒ごとの最大）を比べる。一斉（1組）・6組も並べる。
数える量：2km と8km の山の差（1回ごとの差の平均）。区間に入る人の流れの広がり（最初に入った人〜最後に入った人の時間）も添える。
確かめ：組の数1・6、場を作り直す（種235601〜235605）。
この場面は場面の乱数を使わない（場面の種2356は、場を作り直す確かめの種 2356×100＋k にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, simulate, paces, make_groups, line_cross, run_course, narrow_count, field_check_rounded,
                    q_inv, round_half_up, FIELD_EXPECTED, BASE, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2356
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}。企画130の共通の場、乱数 seed 2349、200回）"
PLACES = (2, 4, 8)
SETS = {"base": dict(BASE), "one": dict(groups=1, interval_min=0.0), "g6": dict(BASE, groups=6)}
LABEL = {"base": "基本（3組・5分おき）", "one": "一斉（1組）", "g6": "6組・5分おき"}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def light(z, e, u, w, groups, interval_min, fast_first=True, split="count", narrow_km=4):
    """simulate() と同じ手順で、追い越しの数を数えない軽い版"""
    p, d, pk = paces(z, e, w)
    g = make_groups(d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first)
    T, a, b, delay = run_course(t0, pk, narrow_km)
    tt, c = narrow_count(a, b)
    sa = np.sort(a)
    return {"peak": int(c.max()), "peak_t_min": float(tt[int(np.argmax(c))]) / 60, "delay_min": float(delay.sum() / 60),
            "entry_span_min": float(sa[-1] - sa[0]) / 60, "entry_mid80_min": float(q_inv(sa, 0.9) - q_inv(sa, 0.1)) / 60,
            "count_t": tt, "count": c}


def run(field, kw, km):
    return [light(z, e, u, w, **kw, narrow_km=km) for z, e, u, w in field]


KEYS = ("peak", "peak_t_min", "delay_min", "entry_span_min", "entry_mid80_min")


def pack(rows):
    return {k: summ([r[k] for r in rows]) for k in KEYS}


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    same = True
    for z, e, u, w in field[:3]:
        for km in PLACES:
            s = simulate(z, e, u, w, **BASE, narrow_km=km)
            same &= s["peak"] == light(z, e, u, w, **BASE, narrow_km=km)["peak"]

    rows = {}
    res = {}
    for key, kw in SETS.items():
        res[key] = {}
        for km in PLACES:
            rows[(key, km)] = run(field, kw, km)
            res[key][f"km{km}"] = pack(rows[(key, km)])
        d28 = np.array([a["peak"] - b["peak"] for a, b in zip(rows[(key, 2)], rows[(key, 8)])])
        res[key]["diff_2_minus_8"] = summ(d28)
        res[key]["runs_2_higher_pct"] = float(100 * np.mean(d28 > 0))
        res[key]["ratio_8_over_2_of_means"] = float(res[key]["km8"]["peak"]["mean"] / res[key]["km2"]["peak"]["mean"])
        print(key, round(time.time() - t_start, 1))
    out["main"] = res
    out["light_equals_simulate_ev1_3"] = bool(same)

    rob = []
    for key in SETS:
        r = res[key]
        rob.append({"variant": LABEL[key] + ("（主な比べ）" if key == "base" else ""), "field_seed": 2349,
                    "peak_2km": r["km2"]["peak"]["mean"], "peak_4km": r["km4"]["peak"]["mean"], "peak_8km": r["km8"]["peak"]["mean"],
                    "diff_2_minus_8": r["diff_2_minus_8"]["mean"]})
    for k in range(1, 6):
        sd = NO * 100 + k
        fld = list(iter_field(seed=sd))
        pk = {km: run(fld, SETS["base"], km) for km in PLACES}
        rob.append({"variant": f"基本・場を作り直す（種{sd}）", "field_seed": sd,
                    "peak_2km": float(np.mean([x["peak"] for x in pk[2]])), "peak_4km": float(np.mean([x["peak"] for x in pk[4]])),
                    "peak_8km": float(np.mean([x["peak"] for x in pk[8]])),
                    "diff_2_minus_8": float(np.mean([a["peak"] - b["peak"] for a, b in zip(pk[2], pk[8])]))})
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rws[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rws:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    by_place = []
    for key in SETS:
        for km in PLACES:
            p = res[key][f"km{km}"]
            by_place.append({"setting": LABEL[key], "narrow_km": f"{km}-{km + 1}", "peak_mean": p["peak"]["mean"],
                             "peak_q10": p["peak"]["q10"], "peak_q90": p["peak"]["q90"], "peak_t_min_mean": p["peak_t_min"]["mean"],
                             "entry_span_min_mean": p["entry_span_min"]["mean"], "entry_mid80_min_mean": p["entry_mid80_min"]["mean"],
                             "delay_min_mean": p["delay_min"]["mean"]})
    wcsv(RES / "by_place.csv", by_place)
    with open(DATA / "runs_peak_by_place.csv", "w", encoding="utf-8") as fo:
        fo.write("event," + ",".join(f"{k}_peak_{km}km" for k in SETS for km in PLACES) + "\n")
        for i in range(len(field)):
            fo.write(f"{i + 1}," + ",".join(str(rows[(k, km)][i]["peak"]) for k in SETS for km in PLACES) + "\n")
    with open(DATA / "count_event1_base.csv", "w", encoding="utf-8") as fo:
        fo.write("narrow_km,t_sec,count\n")
        for km in PLACES:
            r = rows[("base", km)][0]
            for t, c in zip(r["count_t"], r["count"]):
                fo.write(f"{km},{int(t)},{int(c)}\n")

    # ---- 図1：場所ごとの山 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(len(SETS)); wd = 0.26
    for j, (km, col) in enumerate(zip(PLACES, (ORANGE, GRAY, BLUE))):
        v = [res[k][f"km{km}"]["peak"]["mean"] for k in SETS]
        ax.bar(x + (j - 1) * wd, v, width=wd, color=col, label=f"{km}〜{km + 1}km" + ("（共通の場）" if km == 4 else ""))
        for xi, vv in zip(x, v):
            ax.text(xi + (j - 1) * wd, vv + 25, f"{round_half_up(vv, 1):,.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[k] for k in SETS])
    ax.set_ylabel("狭い区間の人数の山（人、200回の平均）")
    ax.set_ylim(0, 2200)
    ax.set_title("狭い区間を置く場所と人数の山")
    ax.legend(frameon=False, title="狭い区間の場所", fontsize=9, title_fontsize=9)
    save(fig, f"a{NO}_peak_by_place.png", SRC)

    # ---- 図2：催し1（基本）の、狭い区間にいる人数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    for km, col in zip(PLACES, (ORANGE, GRAY, BLUE)):
        r = rows[("base", km)][0]
        ax.plot(r["count_t"] / 60, r["count"], color=col, lw=1.4, label=f"{km}〜{km + 1}km")
    ax.set_xlabel("最初の合図からの時刻（分）"); ax.set_ylabel("狭い区間にいる人数（人）")
    ax.set_xlim(0, 130); ax.set_ylim(0, None)
    ax.set_title("催し1回目・基本（3組・5分おき）：10秒ごとの人数")
    ax.legend(frameon=False, title="狭い区間の場所", fontsize=9, title_fontsize=9)
    save(fig, f"a{NO}_count_event1.png", SRC + "。催し1回目")

    # ---- 図3：入る人の流れの広がり ----
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    for key, col in (("one", GRAY), ("base", BLUE), ("g6", GREEN)):
        v = [res[key][f"km{km}"]["entry_mid80_min"]["mean"] for km in PLACES]
        ax.plot(PLACES, v, marker="o", color=col, label=LABEL[key])
        for km, vv in zip(PLACES, v):
            ax.text(km, vv + 1.2, f"{round_half_up(vv, 1):.1f}", ha="center", fontsize=8.5, color=col)
    ax.set_xticks(PLACES); ax.set_xticklabels([f"{km}〜{km + 1}km" for km in PLACES])
    ax.set_xlabel("狭い区間の場所"); ax.set_ylabel("入る時刻の10%点〜90%点の幅（分）")
    ax.set_ylim(0, None)
    ax.set_title("先へ進むほど、区間に入る人の流れが広がる（200回の平均）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_entry_spread.png", SRC)
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
