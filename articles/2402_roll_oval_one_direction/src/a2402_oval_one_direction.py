"""2402 つぶれて楕円になった巻きを1方向だけで測ると長さは何%ずれ、直角の2方向の平均で測るとどこまで縮むのか？（巻いた長さ）

企画134の共通の場（場の種2397）の決まった巻き（芯76mm・外300mm・厚さ0.1mm・すき間2%）の外側を、
断面の面積を変えずに長い径÷短い径＝1.2 の楕円にする（芯は丸いまま、本当の長さは変わらない）。
測る向き θ は場面の種2402 で rng.uniform(0, π, 10000)。
1方向の測り＝その向きの幅 2√((a cosθ)²＋(b sinθ)²) を1mm で読む。2方向＝θ と θ＋90° の幅の平均を読む。
見込み＝π(読み²−76²)/4÷0.1。「ずれ」＝丸いまま測った見込みからのずれ（本当の長さとのずれも並べる）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, std_roll, read_mm, est_len, field_check, round_half_up, q_inv, FIELD_EXPECTED,
                    STD_CORE, STD_T, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2402
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画134の共通の場（乱数 seed 2397）、測る向きは seed 2402"
N_THETA = 10000


def widths(R, ratio, th):
    """面積を変えずに長い径÷短い径＝ratio の楕円の、向き th の幅"""
    k = np.sqrt(ratio)
    a, b = R * k, R / k
    return 2 * np.sqrt((a * np.cos(th)) ** 2 + (b * np.sin(th)) ** 2), 2 * a, 2 * b


def stats(x):
    x = np.asarray(x, float) * 100
    return {"min": float(x.min()), "q10": float(q_inv(x, 0.1)), "mean": float(x.mean()), "q90": float(q_inv(x, 0.9)),
            "max": float(x.max()), "mean_abs": float(np.abs(x).mean())}


def case(S, th, ratio, core_oval=False):
    """1方向・2方向の見込みのずれ（丸いまま測った見込みに対して、本当の長さに対して）"""
    R = S["D"] / 2
    L = S["L"]
    est_round = est_len(read_mm(S["D"]), STD_CORE, STD_T)
    w1, long_d, short_d = widths(R, ratio, th)
    w1b, _, _ = widths(R, ratio, th + np.pi / 2)
    if core_oval:
        c1, _, _ = widths(STD_CORE / 2, ratio, th)
        c1b, _, _ = widths(STD_CORE / 2, ratio, th + np.pi / 2)
        core1 = read_mm(c1)
        core2 = read_mm((c1 + c1b) / 2)
        _, cl, cs = widths(STD_CORE / 2, ratio, th[:1])
        core_long, core_short = read_mm(cl), read_mm(cs)
    else:
        core1 = core2 = STD_CORE
        core_long = core_short = STD_CORE
    e1 = est_len(read_mm(w1), core1, STD_T)
    e2 = est_len(read_mm((w1 + w1b) / 2), core2, STD_T)
    return {
        "ratio": ratio, "core_oval": core_oval, "long_axis_mm": float(long_d), "short_axis_mm": float(short_d),
        "one_vs_round": stats(e1 / est_round - 1), "two_vs_round": stats(e2 / est_round - 1),
        "one_vs_true": stats(e1 / L - 1), "two_vs_true": stats(e2 / L - 1),
        "two_all_above_round": bool((e2 >= est_round).all()),
        "long_only_vs_round_pct": float(100 * (est_len(read_mm(long_d), core_long, STD_T) / est_round - 1)),
        "short_only_vs_round_pct": float(100 * (est_len(read_mm(short_d), core_short, STD_T) / est_round - 1)),
        "long_only_vs_true_pct": float(100 * (est_len(read_mm(long_d), core_long, STD_T) / L - 1)),
        "short_only_vs_true_pct": float(100 * (est_len(read_mm(short_d), core_short, STD_T) / L - 1)),
    }


def main():
    t0 = time.time()
    f = make_field()
    got = field_check(f)
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    S = std_roll(f)
    rng = np.random.default_rng(NO)
    th = rng.uniform(0, np.pi, N_THETA)

    est_round = float(est_len(read_mm(S["D"]), STD_CORE, STD_T))
    main_case = case(S, th, 1.2)
    # 芯がない円として同じ測り方をした場合（輪でなく円。比べの物差し）：(読み²÷丸いときの読み²)−1
    R = S["D"] / 2
    w1, _, _ = widths(R, 1.2, th)
    w1b, _, _ = widths(R, 1.2, th + np.pi / 2)
    Dr = read_mm(S["D"])
    nocore1 = read_mm(w1) ** 2 / Dr ** 2 - 1
    nocore2 = read_mm((w1 + w1b) / 2) ** 2 / Dr ** 2 - 1
    amp = float(Dr ** 2 / (Dr ** 2 - STD_CORE ** 2))
    mc = main_case
    main_res = {
        "true_m": float(S["L"] / 1000), "est_round_m": est_round / 1000,
        "round_vs_true_pct": 100 * (est_round / S["L"] - 1),
        "ratio": 1.2, **{k: mc[k] for k in ("long_axis_mm", "short_axis_mm")},
        "one_vs_round": mc["one_vs_round"], "two_vs_round": mc["two_vs_round"],
        "one_vs_true": mc["one_vs_true"], "two_vs_true": mc["two_vs_true"],
        "two_all_above_round": mc["two_all_above_round"],
        "shrink_mean_abs_two_over_one": mc["two_vs_round"]["mean_abs"] / mc["one_vs_round"]["mean_abs"],
        "long_only_vs_round_pct": mc["long_only_vs_round_pct"], "short_only_vs_round_pct": mc["short_only_vs_round_pct"],
        "nocore_one": stats(nocore1), "nocore_two": stats(nocore2),
        "amp_formula_D2_over_D2_minus_d2": amp,
        "amp_sim_mean_abs_one_over_nocore": mc["one_vs_round"]["mean_abs"] / stats(nocore1)["mean_abs"],
    }

    robust = []
    for ratio, core_oval, name in [(1.1, False, "比1.1"), (1.2, False, "比1.2（主な置き方）"), (1.4, False, "比1.4"),
                                   (1.2, True, "比1.2・芯も同じ比でつぶれ同じ向きで測る")]:
        c = main_case if (ratio == 1.2 and not core_oval) else case(S, th, ratio, core_oval)
        robust.append({"case": name, "ratio": ratio, "core_oval": core_oval,
                       "long_axis_mm": c["long_axis_mm"], "short_axis_mm": c["short_axis_mm"],
                       "one_min_pct": c["one_vs_round"]["min"], "one_q10_pct": c["one_vs_round"]["q10"],
                       "one_mean_pct": c["one_vs_round"]["mean"], "one_q90_pct": c["one_vs_round"]["q90"],
                       "one_max_pct": c["one_vs_round"]["max"],
                       "two_min_pct": c["two_vs_round"]["min"], "two_mean_pct": c["two_vs_round"]["mean"],
                       "two_max_pct": c["two_vs_round"]["max"],
                       "one_true_min_pct": c["one_vs_true"]["min"], "one_true_max_pct": c["one_vs_true"]["max"],
                       "two_true_min_pct": c["two_vs_true"]["min"], "two_true_max_pct": c["two_vs_true"]["max"],
                       "long_only_pct": c["long_only_vs_round_pct"], "short_only_pct": c["short_only_vs_round_pct"]})

    # 図1のもと：向き0〜179°（1°刻み）
    grid = []
    for deg in range(180):
        t = np.deg2rad(deg)
        a1, _, _ = widths(R, 1.2, np.array([t]))
        a2, _, _ = widths(R, 1.2, np.array([t + np.pi / 2]))
        r1 = est_len(read_mm(a1), STD_CORE, STD_T)[0] / est_round - 1
        r2 = est_len(read_mm((a1 + a2) / 2), STD_CORE, STD_T)[0] / est_round - 1
        grid.append({"deg": deg, "width_mm": float(a1[0]), "width_read_mm": float(read_mm(a1)[0]),
                     "two_mean_width_mm": float((a1[0] + a2[0]) / 2), "one_vs_round_pct": 100 * r1,
                     "two_vs_round_pct": 100 * r2})

    out = {"field_check": fc, "main": main_res, "robust": robust, "n_theta": N_THETA}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        keys = list(rows[0].keys())
        with open(path, "w", newline="", encoding="utf-8") as fo:
            w = csv.writer(fo, lineterminator="\n")
            w.writerow(keys)
            for r in rows:
                w.writerow([repr(r[k]) if isinstance(r[k], float) else r[k] for k in keys])

    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "by_direction_deg.csv", grid)

    # ---------- 図 ----------
    deg = [g["deg"] for g in grid]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(deg, [g["one_vs_round_pct"] for g in grid], color=ORANGE, lw=1.6, label="1方向だけで測る")
    ax.plot(deg, [g["two_vs_round_pct"] for g in grid], color=BLUE, lw=1.6, label="直角の2方向の平均で測る")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(range(0, 181, 30))
    ax.set_xlabel("測る向き（長い径から何度回したか）")
    ax.set_ylabel("丸いまま測った見込みからのずれ（%）")
    ax.set_title("図1　測る向きと見込みのずれ（長い径÷短い径＝1.2）")
    ax.legend(fontsize=9, frameon=False, loc="upper center")
    save(fig, f"a{NO}_by_direction.png", SRC)

    e1 = 100 * (est_len(read_mm(w1), STD_CORE, STD_T) / est_round - 1)
    e2 = 100 * (est_len(read_mm((w1 + w1b) / 2), STD_CORE, STD_T) / est_round - 1)
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    axs[0].hist(e1, bins=np.arange(-19, 23.5, 1.0), color=ORANGE, alpha=0.85)
    axs[0].set_xlabel("1方向：ずれ（%）")
    axs[0].set_ylabel("向きの数（10,000のうち）")
    axs[0].set_title("1方向だけ", fontsize=11)
    axs[1].hist(e2, bins=np.arange(0.6, 2.31, 0.1), color=BLUE, alpha=0.85)
    axs[1].set_xlabel("2方向の平均：ずれ（%）")
    axs[1].set_title("2方向の平均", fontsize=11)
    for a in axs:
        a.axvline(0, color=INK, lw=0.8)
    axs[1].set_xlim(-0.2, 2.4)
    fig.suptitle("図2　10,000の向きでのずれの分かれ方（横軸の幅が違う）", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_hist_one_two.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    names = [r["case"] for r in robust]
    y = np.arange(len(names))[::-1]
    for yy, r in zip(y, robust):
        ax.plot([r["one_min_pct"], r["one_max_pct"]], [yy + 0.15] * 2, color=ORANGE, lw=5, solid_capstyle="butt")
        ax.plot([r["two_min_pct"], r["two_max_pct"]], [yy - 0.15] * 2, color=BLUE, lw=5, solid_capstyle="butt")
        ax.text(r["one_max_pct"] + 0.6, yy + 0.15,
                f"{round_half_up(r['one_min_pct'], 3):+.3f}〜{round_half_up(r['one_max_pct'], 3):+.3f}%",
                va="center", fontsize=8)
        ax.text(r["two_max_pct"] + 0.6, yy - 0.15,
                f"{round_half_up(r['two_min_pct'], 3):+.3f}〜{round_half_up(r['two_max_pct'], 3):+.3f}%",
                va="center", fontsize=8, color=BLUE)
    ax.plot([], [], color=ORANGE, lw=5, label="1方向（最小〜最大）")
    ax.plot([], [], color=BLUE, lw=5, label="2方向の平均（最小〜最大）")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(-40, 72)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.set_xlabel("丸いまま測った見込みからのずれ（%）")
    ax.set_title("図3　つぶれの比と芯の置き方を変えた確かめ")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, f"a{NO}_checks.png", SRC)

    print(json.dumps({"all_equal": fc["all_equal"], "run_sec": round(time.time() - t0, 2)}))


if __name__ == "__main__":
    main()
