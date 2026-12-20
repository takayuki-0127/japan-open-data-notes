"""2349 3,000人が一斉に出ると、幅の狭い区間に同時にいる人はいちばん多いとき何人なのか？（時間差スタート）

企画130の共通の場（場の種2349）の200回の乱数（z・e・u・w）を使う。
一斉（1組・間隔0分）で、狭い区間（4〜5km、中では追い越せない、出口は0.5秒に1人まで）に
10秒ごとにいる人数を数え、その最大（山）を200回で平均する。
比べに、狭い区間でも追い越せると置いた場合（no_pass=False）と、追い越せないが出口の間を0秒にした場合を数える。
場面の種（2349）は、場を作り直す確かめ（iter_field(seed=234901〜234905)）だけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, paces, make_groups, line_cross, run_course, narrow_count, simulate, field_check_rounded,
                    q_inv, round_half_up, FIELD_EXPECTED, DECL_LSD, NARROW_KM, NARROW_GAP, LINE_RATE, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2349
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画130の共通の場（乱数 seed 2349）、200回"
ONE = dict(groups=1, interval_min=0.0)


def narrow_run(z, e, u, w, groups=1, interval_min=0.0, fast_first=True, split="count", decl_lsd=DECL_LSD,
               narrow_km=NARROW_KM, narrow_gap=NARROW_GAP, line_rate=LINE_RATE, no_pass=True):
    """simulate と同じ手順で、狭い区間の人数だけを出す（追い越しの数は数えないので軽い）"""
    p, d, pk = paces(z, e, w, decl_lsd=decl_lsd)
    g = make_groups(d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first, line_rate)
    T, a, b, delay = run_course(t0, pk, narrow_km, narrow_gap, no_pass)
    tt, c = narrow_count(a, b)
    i = int(np.argmax(c))
    return {"peak": int(c[i]), "peak_t": float(tt[i]), "tt": tt, "c": c, "t0": t0}


def fmt(v, nd=2):
    """図の数字：四捨五入（round half up）して3桁ごとにカンマ"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def peaks(field, **kw):
    r = [narrow_run(z, e, u, w, **kw) for z, e, u, w in field]
    return np.array([x["peak"] for x in r], dtype=float), np.array([x["peak_t"] for x in r]) / 60, r


def main():
    t_start = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t_start, 1))
    field = list(iter_field())

    # 軽い数え方が simulate と同じ山を出すことの確かめ（催し1〜3）
    same = []
    for z, e, u, w in field[:3]:
        s = simulate(z, e, u, w, **ONE)
        r = narrow_run(z, e, u, w, **ONE)
        same.append(bool(s["peak"] == r["peak"] and s["peak_t"] == r["peak_t"]))

    pk_one, pt_one, r_one = peaks(field, **ONE)
    pk_pass, pt_pass, r_pass = peaks(field, **ONE, no_pass=False)
    pk_gap0, pt_gap0, r_gap0 = peaks(field, **ONE, narrow_gap=0.0)
    line_end = np.array([x["t0"].max() for x in r_one]) / 60
    out["main"] = {
        "light_equals_simulate_ev1_3": same,
        "one_peak": summ(pk_one), "one_peak_t_min": summ(pt_one),
        "passable_peak": summ(pk_pass), "passable_peak_t_min": summ(pt_pass),
        "gap0_peak": summ(pk_gap0), "gap0_peak_t_min": summ(pt_gap0),
        "one_minus_passable": summ(pk_one - pk_pass),
        "part_no_pass": float(pk_gap0.mean() - pk_pass.mean()),
        "part_exit_cap": float(pk_one.mean() - pk_gap0.mean()),
        "share_part_no_pass": float((pk_gap0.mean() - pk_pass.mean()) / (pk_one.mean() - pk_pass.mean())),
        "events_one_gt_passable": int((pk_one > pk_pass).sum()),
        "one_over_passable_ratio_of_means": float(pk_one.mean() / pk_pass.mean()),
        "one_peak_share_of_3000": float(pk_one.mean() / 3000),
        "line_last_cross_min_mean": float(line_end.mean()),
        "ev1": {"one_peak": int(pk_one[0]), "one_peak_t_min": float(pt_one[0]), "passable_peak": int(pk_pass[0]),
                "passable_peak_t_min": float(pt_pass[0]), "gap0_peak": int(pk_gap0[0]), "gap0_peak_t_min": float(pt_gap0[0])},
    }
    print("main", round(time.time() - t_start, 1))

    # ---- 確かめ：出口の間・スタートの線・場を作り直す ----
    rob = [{"variant": "共通の場（出口の間0.5秒・線1秒に4人）", "peak_mean": float(pk_one.mean()),
            "q10": float(q_inv(pk_one, 0.1)), "q90": float(q_inv(pk_one, 0.9)), "peak_t_min_mean": float(pt_one.mean()),
            "diff_vs_base": 0.0}]
    for name, kw in [("出口の間0秒（追い越せないだけ）", dict(narrow_gap=0.0)), ("出口の間0.25秒", dict(narrow_gap=0.25)),
                     ("出口の間1.0秒", dict(narrow_gap=1.0)), ("線1秒に2人", dict(line_rate=2.0)),
                     ("線1秒に8人", dict(line_rate=8.0)), ("狭い区間でも追い越せる", dict(no_pass=False))]:
        if name.startswith("出口の間0秒"):
            pk, pt = pk_gap0, pt_gap0
        elif name.startswith("狭い区間でも"):
            pk, pt = pk_pass, pt_pass
        else:
            pk, pt, _ = peaks(field, **ONE, **kw)
        rob.append({"variant": name, "peak_mean": float(pk.mean()), "q10": float(q_inv(pk, 0.1)), "q90": float(q_inv(pk, 0.9)),
                    "peak_t_min_mean": float(pt.mean()), "diff_vs_base": float(pk.mean() - pk_one.mean())})
        print(name, round(time.time() - t_start, 1))
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        pk, pt, _ = peaks(f2, **ONE)
        pkp, _, _ = peaks(f2, **ONE, no_pass=False)
        seeds.append({"seed": sd, "peak_mean": float(pk.mean()), "q10": float(q_inv(pk, 0.1)), "q90": float(q_inv(pk, 0.9)),
                      "peak_t_min_mean": float(pt.mean()), "passable_peak_mean": float(pkp.mean()),
                      "one_minus_passable": float(pk.mean() - pkp.mean())})
        rob.append({"variant": f"場を作り直す（seed {sd}）", "peak_mean": float(pk.mean()), "q10": float(q_inv(pk, 0.1)),
                    "q90": float(q_inv(pk, 0.9)), "peak_t_min_mean": float(pt.mean()), "diff_vs_base": float(pk.mean() - pk_one.mean())})
        del f2
        print("seed", sd, round(time.time() - t_start, 1))
    out["robust"] = rob
    out["by_seed"] = seeds

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "peak_by_event.csv",
         [{"event": i + 1, "peak_no_pass": int(pk_one[i]), "peak_t_min": float(pt_one[i]), "peak_gap0": int(pk_gap0[i]),
           "peak_passable": int(pk_pass[i]), "peak_t_min_passable": float(pt_pass[i])} for i in range(len(pk_one))])
    tt = r_one[0]["tt"]
    n = max(len(tt), len(r_pass[0]["tt"]), len(r_gap0[0]["tt"]))

    def pad(c):
        return np.concatenate([c, np.zeros(n - len(c), dtype=c.dtype)])
    t_all = np.arange(n) * 10.0
    c1, c2, c3 = pad(r_one[0]["c"]), pad(r_gap0[0]["c"]), pad(r_pass[0]["c"])
    wcsv(DATA / "count_event1.csv", [{"t_min": float(t_all[i] / 60), "count_no_pass": int(c1[i]), "count_gap0": int(c2[i]),
                                      "count_passable": int(c3[i])} for i in range(n)])

    # ---- 図1：催し1の、狭い区間にいる人数（10秒ごと） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    m = t_all / 60
    ax.plot(m, c1, color=BLUE, lw=1.8, label="共通の場（中で追い越せない・出口0.5秒に1人）")
    ax.plot(m, c2, color=GREEN, lw=1.2, ls="--", label="追い越せないが出口の間0秒")
    ax.plot(m, c3, color=ORANGE, lw=1.4, label="狭い区間でも追い越せる")
    ev = out["main"]["ev1"]
    for pkv, ptv, col, ty in [(ev["one_peak"], ev["one_peak_t_min"], BLUE, 1350), (ev["passable_peak"], ev["passable_peak_t_min"], ORANGE, 950)]:
        ax.plot([ptv], [pkv], "o", color=col, ms=5)
        ax.annotate(f"山 {pkv:,}人（{fmt(ptv, 1)}分）", xy=(ptv, pkv), xytext=(54, ty), color=col, fontsize=9.5,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax.set_xlim(0, 75); ax.set_ylim(0, max(c1.max(), c3.max()) * 1.15)
    ax.set_xlabel("最初の合図からの時刻（分）"); ax.set_ylabel("狭い区間（4〜5km）にいる人数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("一斉に出たとき、狭い区間にいる人数（催し1、10秒ごと）")
    save(fig, f"a{NO}_count_event1.png", SRC.replace("、200回", "") + "。催し1")

    # ---- 図2：200回の山の分布 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    lo = min(pk_pass.min(), pk_one.min()); hi = max(pk_pass.max(), pk_one.max())
    bins = np.arange(np.floor(lo / 10) * 10, hi + 20, 10)
    ax.hist(pk_pass, bins=bins, color=ORANGE, alpha=0.85, label=f"狭い区間でも追い越せる（平均{fmt(pk_pass.mean(), 3)}人）")
    ax.hist(pk_gap0, bins=bins, color=GREEN, alpha=0.75, label=f"追い越せないが出口の間0秒（平均{fmt(pk_gap0.mean(), 3)}人）")
    ax.hist(pk_one, bins=bins, color=BLUE, alpha=0.85, label=f"共通の場（平均{fmt(pk_one.mean(), 3)}人）")
    ax.set_xlabel("狭い区間にいる人数の山（人）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("山は200回とも、追い越せると置いたときより大きい")
    save(fig, f"a{NO}_peak_hist.png", SRC)

    # ---- 図3：置き方を変えた山 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rows = [r for r in rob if not r["variant"].startswith("場を作り直す")]
    labels = [r["variant"] for r in rows]
    vals = [r["peak_mean"] for r in rows]
    cols = [BLUE] + [LIGHT] * (len(rows) - 2) + [ORANGE]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=cols, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 15, yi, fmt(v, 3), va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, max(vals) * 1.18); ax.set_xlabel("狭い区間の人数の山（200回の平均、人）")
    ax.set_title("一斉のときの山：出口の流れと線の速さで動く")
    save(fig, f"a{NO}_peak_checks.png", SRC + "。一斉（1組・0分）")
    out_sec = time.time() - t_start
    print("done", round(out_sec, 1))


if __name__ == "__main__":
    main()
