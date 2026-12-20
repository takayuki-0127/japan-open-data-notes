"""2350 3組に分けて5分おきに出すと、狭い区間の人数の山は何割下がるのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
一斉（1組・間隔0分）と基本（3組・5分おき・速い組から・人数を均等）を同じ乱数で比べ、
狭い区間（4〜5km）の人数の山の下がり方＝1−（基本の山÷一斉の山）を数える。
主にするのは200回の平均どうしの比（1−平均の山÷平均の山）。1回ごとの比の平均と分位点も出す。
確かめ：出口の間0・0.25・1.0秒、狭い区間でも追い越せると置いた場合、場を作り直す（seed 235001〜235005）。
場面の種（2350）は、場を作り直す確かめだけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, paces, make_groups, line_cross, run_course, narrow_count, simulate, field_check_rounded,
                    q_inv, round_half_up, FIELD_EXPECTED, BASE, DECL_LSD, NARROW_KM, NARROW_GAP, LINE_RATE, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2350
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画130の共通の場（乱数 seed 2349）、200回"
ONE = dict(groups=1, interval_min=0.0)


def fmt(v, nd=2):
    """図の数字：四捨五入（round half up）して3桁ごとにカンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def narrow_run(z, e, u, w, groups=1, interval_min=0.0, fast_first=True, split="count", decl_lsd=DECL_LSD,
               narrow_km=NARROW_KM, narrow_gap=NARROW_GAP, line_rate=LINE_RATE, no_pass=True):
    """simulate と同じ手順で、狭い区間の人数だけを出す（追い越しの数は数えないので軽い）"""
    p, d, pk = paces(z, e, w, decl_lsd=decl_lsd)
    g = make_groups(d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first, line_rate)
    T, a, b, delay = run_course(t0, pk, narrow_km, narrow_gap, no_pass)
    tt, c = narrow_count(a, b)
    i = int(np.argmax(c))
    return {"peak": int(c[i]), "peak_t": float(tt[i]), "tt": tt, "c": c, "a": a, "b": b, "g": g}


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def pair(field, **kw):
    """一斉と基本を同じ乱数で数え、山・山の時刻・下がり方を返す"""
    r1 = [narrow_run(z, e, u, w, **ONE, **kw) for z, e, u, w in field]
    r3 = [narrow_run(z, e, u, w, **BASE, **kw) for z, e, u, w in field]
    p1 = np.array([x["peak"] for x in r1], dtype=float); p3 = np.array([x["peak"] for x in r3], dtype=float)
    t1 = np.array([x["peak_t"] for x in r1]) / 60; t3 = np.array([x["peak_t"] for x in r3]) / 60
    return p1, p3, t1, t3, r1, r3


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    same = []
    for z, e, u, w in field[:3]:
        for kw in (ONE, BASE):
            s = simulate(z, e, u, w, **kw); r = narrow_run(z, e, u, w, **kw)
            same.append(bool(s["peak"] == r["peak"] and s["peak_t"] == r["peak_t"]))

    p1, p3, t1, t3, r1, r3 = pair(field)
    drop = 1 - p3 / p1
    # 基本の山のとき、狭い区間にいる人の組の内わけ
    comp = []
    for x in r3:
        t = x["peak_t"]; inside = (x["a"] <= t) & (t < x["b"])
        comp.append(np.bincount(x["g"][inside], minlength=3))
    comp = np.array(comp, dtype=float)
    share = comp / comp.sum(axis=1, keepdims=True)
    out["main"] = {
        "light_equals_simulate_ev1_3": same,
        "one_peak": summ(p1), "base_peak": summ(p3), "one_peak_t_min": summ(t1), "base_peak_t_min": summ(t3),
        "drop_ratio_of_means": float(1 - p3.mean() / p1.mean()),
        "drop_mean_of_event": summ(drop),
        "drop_people_mean": float(p1.mean() - p3.mean()),
        "events_base_lower": int((p3 < p1).sum()),
        "base_peak_group_count_mean": comp.mean(axis=0).tolist(),
        "base_peak_group_share_mean": share.mean(axis=0).tolist(),
        "events_peak_two_or_more_groups": int((comp > 0).sum(axis=1).__ge__(2).sum()),
        "ev1": {"one_peak": int(p1[0]), "base_peak": int(p3[0]), "one_peak_t_min": float(t1[0]), "base_peak_t_min": float(t3[0]),
                "drop": float(drop[0]), "base_peak_group_count": comp[0].tolist()},
        "main_measure": "drop_ratio_of_means（200回の平均どうしの比）",
    }
    print("main", round(time.time() - t_start, 1))

    rob = [{"variant": "共通の場（出口の間0.5秒・中で追い越せない）", "one_peak": float(p1.mean()), "base_peak": float(p3.mean()),
            "drop_ratio_of_means": float(1 - p3.mean() / p1.mean()), "drop_mean_of_event": float(drop.mean()),
            "drop_q10": float(q_inv(drop, 0.1)), "drop_q90": float(q_inv(drop, 0.9)), "base_peak_t_min": float(t3.mean())}]
    for name, kw in [("出口の間0秒", dict(narrow_gap=0.0)), ("出口の間0.25秒", dict(narrow_gap=0.25)),
                     ("出口の間1.0秒", dict(narrow_gap=1.0)), ("狭い区間でも追い越せる", dict(no_pass=False))]:
        a1, a3, _, b3, _, _ = pair(field, **kw)
        dr = 1 - a3 / a1
        rob.append({"variant": name, "one_peak": float(a1.mean()), "base_peak": float(a3.mean()),
                    "drop_ratio_of_means": float(1 - a3.mean() / a1.mean()), "drop_mean_of_event": float(dr.mean()),
                    "drop_q10": float(q_inv(dr, 0.1)), "drop_q90": float(q_inv(dr, 0.9)), "base_peak_t_min": float(b3.mean())})
        print(name, round(time.time() - t_start, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        a1, a3, _, b3, _, _ = pair(f2)
        dr = 1 - a3 / a1
        rob.append({"variant": f"場を作り直す（seed {sd}）", "one_peak": float(a1.mean()), "base_peak": float(a3.mean()),
                    "drop_ratio_of_means": float(1 - a3.mean() / a1.mean()), "drop_mean_of_event": float(dr.mean()),
                    "drop_q10": float(q_inv(dr, 0.1)), "drop_q90": float(q_inv(dr, 0.9)), "base_peak_t_min": float(b3.mean())})
        del f2
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "peak_by_event.csv",
         [{"event": i + 1, "peak_one": int(p1[i]), "peak_base": int(p3[i]), "drop": float(drop[i]),
           "peak_t_min_one": float(t1[i]), "peak_t_min_base": float(t3[i]),
           "base_peak_g0": int(comp[i, 0]), "base_peak_g1": int(comp[i, 1]), "base_peak_g2": int(comp[i, 2])} for i in range(len(p1))])
    # 催し1の10秒ごとの人数（一斉・基本、基本は組ごと）
    x1, x3 = r1[0], r3[0]
    n = max(len(x1["tt"]), len(x3["tt"]))
    t_all = np.arange(n) * 10.0
    def cnt(x, mask=None):
        a, b = x["a"], x["b"]
        if mask is not None:
            a, b = a[mask], b[mask]
        return np.searchsorted(np.sort(a), t_all, side="right") - np.searchsorted(np.sort(b), t_all, side="right")
    c1 = cnt(x1); c3 = cnt(x3); cg = [cnt(x3, x3["g"] == j) for j in range(3)]
    wcsv(DATA / "count_event1.csv", [{"t_min": float(t_all[i] / 60), "count_one": int(c1[i]), "count_base": int(c3[i]),
                                      "base_g0": int(cg[0][i]), "base_g1": int(cg[1][i]), "base_g2": int(cg[2][i])} for i in range(n)])

    # ---- 図1：催し1の、狭い区間にいる人数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    m = t_all / 60
    ax.stackplot(m, cg[0], cg[1], cg[2], colors=[LIGHT, "#cfe0f5", "#e8eef7"], labels=["基本：組0（速い組）", "基本：組1", "基本：組2"])
    ax.plot(m, c3, color=BLUE, lw=1.6, label="基本（3組・5分おき）の合計")
    ax.plot(m, c1, color=ORANGE, lw=1.6, label="一斉（1組）")
    ev = out["main"]["ev1"]
    ax.plot([ev["one_peak_t_min"]], [ev["one_peak"]], "o", color=ORANGE, ms=5)
    ax.plot([ev["base_peak_t_min"]], [ev["base_peak"]], "o", color=BLUE, ms=5)
    ax.annotate(f"一斉の山 {ev['one_peak']:,}人", xy=(ev["one_peak_t_min"], ev["one_peak"]), xytext=(58, 1400), color=ORANGE,
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.annotate(f"基本の山 {ev['base_peak']:,}人", xy=(ev["base_peak_t_min"], ev["base_peak"]), xytext=(58, 1100), color=BLUE,
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.set_xlim(0, 80); ax.set_ylim(0, max(c1.max(), c3.max()) * 1.18)
    ax.set_xlabel("最初の合図からの時刻（分）"); ax.set_ylabel("狭い区間（4〜5km）にいる人数")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("一斉と3組5分おき：狭い区間にいる人数（催し1、10秒ごと）")
    save(fig, f"a{NO}_count_event1.png", SRC.replace("、200回", "") + "。催し1")

    # ---- 図2：1回ごとの下がり方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bins = np.arange(np.floor(drop.min() * 200) / 2, np.ceil(drop.max() * 200) / 2 + 0.5, 0.5)
    ax.hist(drop * 100, bins=bins, color=BLUE, alpha=0.9)
    ax.axvline(out["main"]["drop_ratio_of_means"] * 100, color=INK, lw=1.2, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.text(out["main"]["drop_ratio_of_means"] * 100 - 0.15, ax.get_ylim()[1] * 0.95,
            f"平均どうしの比 {fmt(out['main']['drop_ratio_of_means'] * 100)}%", fontsize=9.5, ha="right")
    ax.set_xlabel("山の下がり方（1−基本の山÷一斉の山、%）"); ax.set_ylabel("回の数（200回のうち）")
    ax.set_title("1回ごとの下がり方（200回）")
    save(fig, f"a{NO}_drop_hist.png", SRC)

    # ---- 図3：置き方を変えた下がり方 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rows = rob
    labels = [r["variant"] for r in rows]
    vals = [r["drop_ratio_of_means"] * 100 for r in rows]
    cols = [BLUE] + [LIGHT] * 4 + [GRAY] * 5
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.5, yi, f"{fmt(v)}%", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15); ax.set_xlabel("山の下がり方（200回の平均どうしの比、%）")
    ax.set_title("下がり方は、狭い区間の出口の流れで大きく動く")
    save(fig, f"a{NO}_drop_checks.png", SRC + "。基本＝3組・5分おき・速い組から・人数を均等")
    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
