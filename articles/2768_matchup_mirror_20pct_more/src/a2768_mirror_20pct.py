"""2768 対戦の相手が使われる割合どおりに選ばれず、同じ型どうしが2割多く当たると、落ち着く割合はどれだけ動くのか？（相性表）

企画164の共通の場（TABLE3_ADJ・選び直す人5%）で、同じ型の相手を1.2倍当たりやすくする（mirror=0.2）。
落ち着く値は3つに分ける：式で出す値（どの型の勝率も50%になる割合）、割合のくり返し（乱数なし、5,000日）、
シミュレーション（10,000人・1,000回、101〜200日の平均、種2768）。
勝率の50%からのずれは、同じ型どうしが (1+μ) 倍当たると 1÷(1+μ×その型の割合) に縮む（式どおり）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, iterate, eq_iter, equilibrium, opp_dist, settle_day, wave_width, field_check, FIELD_EXPECTED,
                    TABLE3_BASE, TABLE3_ADJ, TABLE5, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO, REPS, MU = 2768, 1000, 0.2
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画164の共通の場、乱数 seed {NO}"
R = lambda x, nd=4: round_half_up(x, nd)
P = lambda v: [R(a * 100) for a in np.ravel(v)]


def winrate(x, W, mu):
    """使われる割合が x のときの型ごとの勝率（式）"""
    return (opp_dist(np.asarray(x)[None], mu)[0] * W).sum(1)


def same_share(x, mu):
    """全部の対戦のうち同じ型どうしの割合（人の側から数える）"""
    return float((np.asarray(x) * np.diag(opp_dist(np.asarray(x)[None], mu)[0])).sum())


def sim_stats(W, mu, m=0.05):
    S = simulate(W, reps=REPS, seed=NO, mirror=mu, m=m)
    ww = wave_width(S["X"]) * 100
    s = S["X"][:, 100:]
    return {"mean_runs": s.mean(1), "wave_runs": ww.mean(1), "wave_by_type": ww.mean(0), "daily_sd": s.std(1).mean() * 100,
            "w": S["w"][:, 100:].mean((0, 1)), "path": S["X"].mean(0)}


def pack(a, b):
    """a＝割合どおり、b＝同じ型が多く当たる"""
    d = b["mean_runs"].mean(0) - a["mean_runs"].mean(0)
    se = np.sqrt((a["mean_runs"].var(0, ddof=1) + b["mean_runs"].var(0, ddof=1)) / REPS)
    dw = b["wave_runs"].mean() - a["wave_runs"].mean()
    sw = np.sqrt((a["wave_runs"].var(ddof=1) + b["wave_runs"].var(ddof=1)) / REPS)
    return {"sim0": P(a["mean_runs"].mean(0)), "sim1": P(b["mean_runs"].mean(0)), "diff_pt": P(d), "se_pt": P(se),
            "run_sd_pt": P(a["mean_runs"].std(0, ddof=1)),
            "wave0": R(a["wave_runs"].mean()), "wave1": R(b["wave_runs"].mean()), "wave_diff": R(dw), "wave_se": R(sw)}


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    got = field_check()
    e3 = equilibrium(TABLE3_ADJ); q0, q1 = eq_iter(TABLE3_ADJ), eq_iter(TABLE3_ADJ, mirror=MU)
    a, b = sim_stats(TABLE3_ADJ, 0.0), sim_stats(TABLE3_ADJ, MU)
    I0, I1 = iterate(TABLE3_ADJ)["X"][0], iterate(TABLE3_ADJ, mirror=MU)["X"][0]
    w0, w1 = winrate(q0, TABLE3_ADJ, 0), winrate(q0, TABLE3_ADJ, MU)      # 割合をそろえて当て方だけ変える
    half = 1 + MU * float((q0 ** 2).sum())                               # ずれの縮みを、割合で重みをつけてならした倍率
    qH = eq_iter(TABLE3_ADJ, H=0.01 * half)
    out = {
        "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
        "formula": {"share0": P(e3), "winrate_at_share_mirror0": P(winrate(e3, TABLE3_ADJ, 0)), "winrate_at_share_mirror20": P(winrate(e3, TABLE3_ADJ, MU)),
                    "winrate_at_share_mirror100": P(winrate(e3, TABLE3_ADJ, 1.0)), "share_mirror20": P(e3)},
        "iter": {"mirror0": P(q0), "mirror20": P(q1), "diff_pt": P(q1 - q0), "settle0": settle_day(I0, q0), "settle1": settle_day(I1, q1),
                 "B_peak0": [R(I0[:, 1].max() * 100), int(I0[:, 1].argmax() + 1)], "B_peak1": [R(I1[:, 1].max() * 100), int(I1[:, 1].argmax() + 1)]},
        "sim": pack(a, b),
        "wave_by_type": {"mirror0": [R(v) for v in a["wave_by_type"]], "mirror20": [R(v) for v in b["wave_by_type"]]},
        "sim_winrate": {"mirror0": P(a["w"]), "mirror20": P(b["w"])},
        "why": {"same_type_share0": R(same_share(q0, 0) * 100), "same_type_share20": R(same_share(q0, MU) * 100),
                "same_type_ratio": R(same_share(q0, MU) / same_share(q0, 0)),
                "dev0_pt": P(w0 - .5), "dev20_pt": P(w1 - .5), "shrink": [R(v) for v in 1 / (1 + MU * q0)],
                "blunt_choice_factor": R(half), "blunt_choice_iter": P(qH), "blunt_choice_diff_pt": P(qH - q0)},
    }
    # 多く当たる幅を変える
    rows = []; sims = {0.0: a, MU: b}
    for mu in (-0.2, 0.0, 0.2, 0.5, 1.0):      # −0.2 は同じ型どうしが2割少なく当たる（向きの確かめ）
        s = sims[mu] if mu in sims else sim_stats(TABLE3_ADJ, mu); q = eq_iter(TABLE3_ADJ, mirror=mu); pk = pack(a, s)
        rows.append({"mirror_pct": R(mu * 100, 0), **{f"formula_{t}": v for t, v in zip("ABC", P(e3))},
                     **{f"iter_{t}": v for t, v in zip("ABC", P(q))}, **{f"iter_diff_{t}": v for t, v in zip("ABC", P(q - q0))},
                     **{f"sim_{t}": v for t, v in zip("ABC", pk["sim1"])}, **{f"sim_diff_{t}": v for t, v in zip("ABC", pk["diff_pt"])},
                     "se_A": pk["se_pt"][0] if mu else 0.0, "wave": pk["wave1"]})
    out["by_mirror"] = rows
    # 当たりやすさでなく、実際の対戦の中の同じ型どうしの割合が2割増えるところまで上げる
    lo, hi = 0.0, 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if same_share(q0, mid) < 1.2 * same_share(q0, 0) else (lo, mid)
    qe = eq_iter(TABLE3_ADJ, mirror=hi)
    out["real_20pct_more"] = {"mirror_needed_pct": R(hi * 100), "same_type_share": R(same_share(q0, hi) * 100), "iter": P(qe), "iter_diff_pt": P(qe - q0), **pack(a, sim_stats(TABLE3_ADJ, hi))}
    # 選び直す割合・5つの型・三すくみのままの表
    for nm, m in (("m1", .01), ("m10", .10)):
        out[nm] = {"iter_diff_pt": P(eq_iter(TABLE3_ADJ, m=m, mirror=MU) - eq_iter(TABLE3_ADJ, m=m)), **pack(sim_stats(TABLE3_ADJ, 0, m), sim_stats(TABLE3_ADJ, MU, m))}
    out["base_table"] = {"iter_mirror0": P(eq_iter(TABLE3_BASE)), "iter_mirror20": P(eq_iter(TABLE3_BASE, mirror=MU))}
    z0, z1 = eq_iter(TABLE5), eq_iter(TABLE5, mirror=MU); e5 = equilibrium(TABLE5)
    out["table5"] = {"formula": P(e5), "formula_winrate_mirror20": P(winrate(e5, TABLE5, MU)), "iter0": P(z0), "iter1": P(z1), "iter_diff_pt": P(z1 - z0),
                     **pack(sim_stats(TABLE5, 0), sim_stats(TABLE5, MU))}
    (RES / "a2768_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write(RES / "by_mirror.csv", rows)
    write(DATA / "runs.csv", [{"run": i + 1, **{f"m0_{t}": R(a["mean_runs"][i, k] * 100) for k, t in enumerate("ABC")}, "m0_wave": R(a["wave_runs"][i]),
                               **{f"m20_{t}": R(b["mean_runs"][i, k] * 100) for k, t in enumerate("ABC")}, "m20_wave": R(b["wave_runs"][i])} for i in range(REPS)])
    write(DATA / "daily_path.csv", [{"day": d + 1, **{f"m0_{t}": R(a["path"][d, k] * 100) for k, t in enumerate("ABC")},
                                     **{f"m20_{t}": R(b["path"][d, k] * 100) for k, t in enumerate("ABC")}} for d in range(200)])

    # 図1：3つの落ち着く値を、割合どおりと2割多くで並べる
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(3)
    sets = [("式で出す値", P(e3), P(e3)), ("割合のくり返し", P(q0), P(q1)), ("シミュレーション", out["sim"]["sim0"], out["sim"]["sim1"])]
    for s, (nm, v0, v1) in enumerate(sets):
        for k in range(3):
            xx = k * 7 + s * 2.1
            ax.bar(xx, v0[k], width=.9, color=GRAY, label="割合どおりに当たる" if s == k == 0 else None)
            ax.bar(xx + .92, v1[k], width=.9, color=BLUE, label="同じ型どうしが2割多く当たる" if s == k == 0 else None)
            ax.text(xx + .46, max(v0[k], v1[k]) + .8, f"{round_half_up(v1[k] - v0[k], 2):+.2f}" if s else "0", ha="center", fontsize=9)
            ax.text(xx + .46, -1.2, ("式で\n出す値", "割合の\nくり返し", "シミュレー\nション")[s], ha="center", va="top", fontsize=8)
    for k, t in enumerate("ABC"):
        ax.text(k * 7 + 2.56, -7, f"型{t}", ha="center", va="top", fontsize=11)
    ax.set_xticks([]); ax.set_ylim(0, 54); ax.set_ylabel("落ち着く割合（%）")
    ax.set_title("同じ型どうしが2割多く当たっても、落ち着く割合はほとんど動かない（数字は差）", loc="left", fontsize=12); ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9)
    save(fig, "a2768_three_values.png", SRC, y=-0.06)

    # 図2：多く当たる幅と動き
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); mu = [r["mirror_pct"] for r in rows]
    for t, c in zip("ABC", (BLUE, ORANGE, GREEN)):
        ax.plot(mu, [r[f"iter_diff_{t}"] for r in rows], color=c, lw=1.8)
        ax.plot(mu, [r[f"sim_diff_{t}"] for r in rows], "o", color=c, ms=6)
        ax.text(103, rows[-1][f"iter_diff_{t}"], f"型{t}", va="center", fontsize=10)
    ax.axhline(0, color=GRAY, lw=1, ls="--"); ax.text(58, -.025, "式で出す値はどの幅でも0（破線）", fontsize=9, va="top")
    ax.set_xticks(mu); ax.set_xticklabels(["2割少なく", "割合どおり", "2割多く", "5割多く", "10割多く"], fontsize=9); ax.set_xlim(-24, 112)
    ax.set_ylabel("落ち着く割合の動き（ポイント）"); ax.set_xlabel("同じ型どうしの当たりやすさ（線：割合のくり返し、点：シミュレーション）")
    ax.set_title("幅を広げると、型Aは減り型Cは増える向きが続く", loc="left")
    save(fig, "a2768_by_mirror.png", SRC)

    # 図3：波の幅の散らばり
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); bins = np.arange(2, 8.01, .25)
    ax.hist(a["wave_runs"], bins=bins, color=GRAY, alpha=.75, label=f"割合どおり（平均{round_half_up(out['sim']['wave0'], 2)}）")
    ax.hist(b["wave_runs"], bins=bins, histtype="step", color=BLUE, lw=2, label=f"2割多く（平均{round_half_up(out['sim']['wave1'], 2)}）")
    ax.set_xlabel("波の幅（101〜200日の最大−最小、型の平均、ポイント）"); ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("波の幅の散らばりは、ほぼ重なる", loc="left"); ax.legend(frameon=False)
    save(fig, "a2768_wave_hist.png", SRC)
    print("wave range", a["wave_runs"].min(), a["wave_runs"].max(), b["wave_runs"].min(), b["wave_runs"].max())
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False)); print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
