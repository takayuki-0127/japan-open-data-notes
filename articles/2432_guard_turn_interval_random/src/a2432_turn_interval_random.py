"""2432 向きを変える間隔が2〜10秒でばらつくと、決まった5秒ごとより、見つかる割合は何%上がるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、既定の見張り3人（G1〜G3、90度・距離5）を当てる。
決まった5秒ごとに90度回る見張りと、間隔が2〜10秒の一様（平均6秒）でばらつく見張りを比べる。
ばらつく間隔は rng＝np.random.default_rng(2432) から G1・G2・G3 の順に random_switch_times(rng) を1回ずつ（各402個）。
通る人を2通り数える：
 (a) 共通の場のとおり、入口を出る時刻がでたらめ（0〜600秒）
 (b) 決まった5秒（1周20秒）に合わせて出る時刻を選ぶ人：20×floor(t0÷20)＋s（s＝0〜19秒の整数）のうち、
     決まった5秒で見つからない最初の s（どの s でも見つかる人は s＝0）。その同じ出る時刻のまま、ばらつく見張りに当てる
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, detect, random_switch_times, field_check,
                    FIELD_EXPECTED, DEFAULT_GUARDS, TURN_STEP, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2432
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画136の共通の場（乱数 seed 2421）、間隔のばらつき seed 2432"


def rate(pts, gs):
    return float(detect(pts, gs)["found"].mean())


def rand_guards(seed, names=DEFAULT_GUARDS, lo=2.0, hi=10.0):
    rng = np.random.default_rng(seed)
    return [guard(n, switch_times=random_switch_times(rng, lo=lo, hi=hi)) for n in names]


def timed_points(pts, wk, gs_fixed):
    """(b) 決まった見張り gs_fixed のリズム（1周20秒）に合わせて出る時刻を選んだ通る人の点（と s ごとの見つかる人）"""
    mm = np.floor(wk["t0"] / 20.0)
    pp = dict(pts); F = []
    for s in range(20):
        pp["t"] = pts["el"] + (20 * mm + s)[pts["w"]]
        F.append(detect(pp, gs_fixed)["found"])
    F = np.array(F)
    best = np.where(F.all(axis=0), 0, (~F).argmax(axis=0))
    pp = dict(pts)
    pp["t"] = pts["el"] + (20 * mm + best)[pts["w"]]
    return pp, F, best


def main():
    T0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got,
                           "all_equal": all(got[k] == FIELD_EXPECTED[k] for k in FIELD_EXPECTED) and set(got) == set(FIELD_EXPECTED)}}
    print("field", round(time.time() - T0, 1))
    wk = make_walkers()
    pts = walker_points(wk)

    d5 = [guard(n) for n in DEFAULT_GUARDS]
    d6 = [guard(n, turn=6.0) for n in DEFAULT_GUARDS]
    gr = rand_guards(NO)
    iv = np.concatenate([np.diff(np.r_[0.0, g["switch"]]) for g in gr])
    pp, F, best = timed_points(pts, wk, d5)
    safe_n = (~F).sum(axis=0)
    a5, ar, a6 = rate(pts, d5), rate(pts, gr), rate(pts, d6)
    b5, br, b6 = rate(pp, d5), rate(pp, gr), rate(pp, d6)
    m = {"a_fixed5": a5, "a_random": ar, "a_diff_pt": 100 * (ar - a5), "a_ratio_minus1_pct": 100 * (ar / a5 - 1),
         "b_fixed5": b5, "b_random": br, "b_diff_pt": 100 * (br - b5), "b_ratio_minus1_pct": 100 * (br / b5 - 1),
         "a_fixed6": a6, "b_fixed6": b6,
         "interval_mean": float(iv.mean()), "interval_min": float(iv.min()), "interval_max": float(iv.max()),
         "switch_last_min": float(min(g["switch"][-1] for g in gr)),
         "b_rate_by_s_fixed5": F.mean(axis=1).tolist(),
         "b_safe_n_hist": np.bincount(safe_n, minlength=21).tolist(),
         "b_s_hist": np.bincount(best, minlength=20).tolist(),
         "max_t_used_b": float(pp["t"].max()), "max_t_used_a": float(pts["t"].max())}
    out["main"] = m
    print("main", round(time.time() - T0, 1))

    # ---- 確かめ ----
    reps = []
    for k in range(1, 6):
        g = rand_guards(NO * 100 + k)
        reps.append({"seed": NO * 100 + k, "a_random": rate(pts, g), "b_random": rate(pp, g)})
    out["reps"] = reps
    out["reps_range"] = {"a": [min(x["a_random"] for x in reps), max(x["a_random"] for x in reps)],
                         "b": [min(x["b_random"] for x in reps), max(x["b_random"] for x in reps)]}
    print("reps", round(time.time() - T0, 1))
    g28 = rand_guards(NO, lo=2.0, hi=8.0)
    out["u2to8"] = {"a_random": rate(pts, g28), "b_random": rate(pp, g28)}
    # 見張り1人（G1）：(b) は G1 だけの決まった5秒に合わせて選び直す
    g1f = [guard("G1")]
    g1r = [gr[0]]                       # 主な比べの G1 と同じ切りかえ時刻（rng 2432 の最初の402個）
    p1, F1, _ = timed_points(pts, wk, g1f)
    out["one_G1"] = {"a_fixed5": rate(pts, g1f), "a_random": rate(pts, g1r),
                     "b_fixed5": rate(p1, g1f), "b_random": rate(p1, g1r)}
    del p1, F1
    print("one", round(time.time() - T0, 1))

    rows = [("決まった5秒（主な比べの基準）", a5, b5), ("決まった6秒（平均をそろえた比べ）", a6, b6),
            ("2〜10秒でばらつく（主な比べ、seed 2432）", ar, br)]
    rows += [(f"2〜10秒でばらつく（引き直し seed {x['seed']}）", x["a_random"], x["b_random"]) for x in reps]
    rows += [("2〜8秒でばらつく（平均5秒、seed 2432）", out["u2to8"]["a_random"], out["u2to8"]["b_random"]),
             ("G1 だけ・決まった5秒", out["one_G1"]["a_fixed5"], out["one_G1"]["b_fixed5"]),
             ("G1 だけ・2〜10秒でばらつく", out["one_G1"]["a_random"], out["one_G1"]["b_random"])]
    out["robust"] = [{"variant": v, "a_found": a, "b_found": b} for v, a, b in rows]

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,a_found,b_found\n")
        for v, a, b in rows:
            f.write(f"{v},{a:.6f},{b:.6f}\n")
    with open(DATA / "timed_by_s.csv", "w", encoding="utf-8") as f:
        f.write("s,found_rate_fixed5,walkers_choosing_s\n")
        for s in range(20):
            f.write(f"{s},{m['b_rate_by_s_fixed5'][s]:.4f},{m['b_s_hist'][s]}\n")
    with open(DATA / "switch_times_first60s.csv", "w", encoding="utf-8") as f:
        f.write("guard,switch_time_random\n")
        for g in gr:
            for t in g["switch"][g["switch"] <= 60]:
                f.write(f"{g['name']},{t:.4f}\n")

    # ---- 図1：(a)(b) で決まった5秒とばらつく間隔 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = np.arange(2); w = 0.26
    for i, (vals, col, lab) in enumerate([((a5, b5), GRAY, "決まった5秒ごと"), ((a6, b6), LIGHT, "決まった6秒ごと"),
                                          ((ar, br), ORANGE, "2〜10秒でばらつく（seed 2432）")]):
        v = [100 * x for x in vals]
        ax.bar(xs + (i - 1) * w, v, w, color=col, label=lab)
        for xx, vv in zip(xs + (i - 1) * w, v):
            ax.text(xx, vv + 1.2, f"{vv:.2f}", ha="center", fontsize=8)
    lo = [100 * out["reps_range"]["a"][0], 100 * out["reps_range"]["b"][0]]
    hi = [100 * out["reps_range"]["a"][1], 100 * out["reps_range"]["b"][1]]
    ax.errorbar(xs + 1.5 * w + 0.04, [(a + b) / 2 for a, b in zip(lo, hi)], yerr=[[(b - a) / 2 for a, b in zip(lo, hi)]] * 2,
                fmt="none", ecolor=INK, elinewidth=1.6, capsize=4, label="2〜10秒の引き直し5通りの幅")
    ax.set_xticks(xs)
    ax.set_xticklabels(["(a) 出る時刻がでたらめ", "(b) 決まった5秒のリズムに\n合わせて出る時刻を選ぶ"], fontsize=9.5)
    ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）")
    ax.set_title("向きを変える間隔がばらつくと、見つかる割合はどれだけ変わるか")
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(fig, f"a{NO}_fixed_vs_random.png", SRC + "。既定の3人（90度・距離5）")

    # ---- 図2：向きの移り変わり（最初の60秒） ----
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 4.8), sharex=True)
    tt = np.linspace(0, 60, 6001)
    for ax, g5, g in zip(axes, d5, gr):
        f5 = (g5["face0"] + TURN_STEP * np.floor(tt / 5.0 + 1e-12)) % 360
        fr = (g["face0"] + TURN_STEP * np.searchsorted(g["switch"], tt, side="right")) % 360
        ax.step(tt, f5, where="post", color=GRAY, lw=1.6, label="決まった5秒ごと")
        ax.step(tt, fr, where="post", color=ORANGE, lw=1.4, label="2〜10秒でばらつく")
        ax.set_yticks([0, 90, 180, 270]); ax.set_ylim(-20, 290)
        ax.set_ylabel(g["name"], rotation=0, labelpad=14, fontsize=10)
        ax.tick_params(labelsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8.5, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    axes[-1].set_xlabel("時刻（秒）")
    fig.suptitle("見張りの向き（度。0＝右、90＝上）：最初の60秒", y=1.06)
    save(fig, f"a{NO}_facing_timeline.png", SRC)

    # ---- 図3：(b) の人の出る時刻 s ごとの、決まった5秒で見つかる割合 ----
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    v = 100 * np.array(m["b_rate_by_s_fixed5"])
    ax.bar(range(20), v, 0.7, color=BLUE)
    ax.axhline(100 * b5, color=ORANGE, ls="--", lw=1.2)
    ax.text(19.4, 100 * b5 + 2, f"1人ずつ見つからない s を選ぶと {100 * b5:.2f}%", ha="right", fontsize=9, color=ORANGE,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xticks(range(20))
    ax.set_ylim(0, 100); ax.set_xlabel("出る時刻 s（20秒の周期の中の秒、全員が同じ s）")
    ax.set_ylabel("決まった5秒で見つかる割合（%）")
    ax.set_title("決まった5秒のリズムに合わせて出る時刻を選べる人の見つかる割合")
    save(fig, f"a{NO}_timed_by_s.png", SRC + "。出る時刻＝20×floor(t0÷20)＋s")
    print("sec", round(time.time() - T0, 1))


if __name__ == "__main__":
    main()
