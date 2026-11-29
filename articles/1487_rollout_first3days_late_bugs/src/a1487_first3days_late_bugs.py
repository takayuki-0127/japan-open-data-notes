"""1487 配った直後の3日の落ちる率だけで見ると、何日か使い続けてからたまって出る不具合は、全員に配ったあとの率のどれだけを見落とすのか？（架空のデータ）

作成者が置いた架空の写真整理のアプリ（利用者100万人）。
・利用者ごとに1日に開く（起動する）回数の平均を置く（全体で3回、人ごとの差は右に長い形の決まった分布、形1.0）。毎日の回数はその平均のまわりでばらつく
・新しい版の落ち方を2種類置く
  すぐ出る不具合：入れた日から、起動1万回あたり2件
  たまって出る不具合：入れてからの起動が人ごとの境目を超えると、超えた分の起動で1万回あたり6件。
  境目は人ごとに違い、中央値30回（対数で散らばり0.8）。よく開く人ほど早く境目に届く
・段階配信：1%（1万人）に1日目、10%に4日目、50%に7日目、残り全員に10日目に配る
・「配った直後の3日の率」：1%の人の1〜3日目の起動1万回あたりの落ちる件数
・「全員に配ったあとの率」：全員に配った10日目から30日間（10〜39日目）の、全員の起動1万回あたりの落ちる件数
・見落とす割合＝1−（直後の3日の率÷全員に配ったあとの率）
確かめ：境目の中央値（10・30・90回）×たまって出る不具合の強さ（1万回あたり3・6・12件）×見る日数（3・7・14日）の27通り。
27通りは20万人で、落ちる件数の乱数を入れない見込みの件数で数えた。
seed 1487
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1487
SRC = "架空の写真整理のアプリ（作成者が置いた使い方と落ち方からの乱数、seed 1487）"
POP = 1000000
GPOP = 200000
IMM = 2.0
ACC = 6.0
TMED = 30.0
TSIG = 0.8
STAGES = [(0.01, 1), (0.09, 4), (0.40, 7), (0.50, 10)]   # 割合と配る日
LAST = 39
REF = (10, 39)
PER = 10000


def r(x, d=2):
    return round(float(x), d) + 0.0


def make_pop(rng, n, tmed):
    lam = rng.gamma(1.0, 3.0, n)
    thr = np.exp(np.log(tmed) + TSIG * rng.normal(0, 1, n))
    u = rng.random(n)
    edges = np.cumsum([s for s, _ in STAGES])
    grp = np.searchsorted(edges, u, side="right").clip(0, 3)
    start = np.array([d for _, d in STAGES])[grp]
    return lam, thr, grp, start


def run(rng, lam, thr, grp, start, imm, acc, noise=True):
    """1日ずつ動かす。日×段のグループごと、入れてからの日数ごとに起動・すぐ出る・たまって出る（見込みと乱数）を集める"""
    n = len(lam)
    cum = np.zeros(n)
    day_grp = np.zeros((LAST + 1, 4, 4))     # 日×グループ×（起動, すぐの見込み, たまるの見込み, 乱数の件数）
    since = np.zeros((LAST + 1, 4))           # 入れてからの日数（1〜）×（起動, すぐ, たまる, 乱数）
    first = np.full(n, np.inf)
    for d in range(1, LAST + 1):
        on = start <= d
        L = np.zeros(n); L[on] = rng.poisson(lam[on])
        beyond = np.clip(cum + L - thr, 0, L)
        cum += L
        e_imm = L * imm / PER
        e_acc = beyond * acc / PER
        c = rng.poisson(e_imm + e_acc) if noise else np.zeros(n)
        hit = on & (beyond > 0) & ~np.isfinite(first)
        first[hit] = d - start[hit] + 1
        for g in range(4):
            m = grp == g
            day_grp[d, g] = [L[m].sum(), e_imm[m].sum(), e_acc[m].sum(), c[m].sum()]
        k = (d - start + 1)
        mk = on
        since[:, 0] += np.bincount(k[mk], weights=L[mk], minlength=LAST + 1)[:LAST + 1]
        since[:, 1] += np.bincount(k[mk], weights=e_imm[mk], minlength=LAST + 1)[:LAST + 1]
        since[:, 2] += np.bincount(k[mk], weights=e_acc[mk], minlength=LAST + 1)[:LAST + 1]
        since[:, 3] += np.bincount(k[mk], weights=c[mk] * 1.0, minlength=LAST + 1)[:LAST + 1]
    return day_grp, since, first


def rates(day_grp, w):
    e = day_grp[1:w + 1, 0].sum(axis=0)
    early = {"launches": e[0], "imm": e[1] / e[0] * PER, "acc": e[2] / e[0] * PER, "obs": e[3] / e[0] * PER, "crashes": e[3]}
    f = day_grp[REF[0]:REF[1] + 1].sum(axis=(0, 1))
    ref = {"launches": f[0], "imm": f[1] / f[0] * PER, "acc": f[2] / f[0] * PER, "obs": f[3] / f[0] * PER, "crashes": f[3]}
    return early, ref


def main():
    rng = np.random.default_rng(SEED)
    lam, thr, grp, start = make_pop(rng, POP, TMED)
    day_grp, since, first = run(rng, lam, thr, grp, start, IMM, ACC)
    pd.DataFrame({"user": np.arange(1, 20001), "launch_mean_per_day": np.round(lam[:20000], 4), "threshold_launches": np.round(thr[:20000], 2),
                  "stage": np.array(["1%", "10%", "50%", "all"])[grp[:20000]], "install_day": start[:20000],
                  "days_to_first_late_launch": np.where(np.isfinite(first[:20000]), first[:20000], -1).astype(int)}).to_csv(DATA / "users_first20000.csv", index=False)

    rows = []
    for d in range(1, LAST + 1):
        for g, nm in enumerate(["1%", "10%", "50%", "all"]):
            L, a, b, c = day_grp[d, g]
            rows.append({"day": d, "stage": nm, "launches": int(L), "expected_imm": r(a, 3), "expected_acc": r(b, 3), "crashes": int(c)})
    pd.DataFrame(rows).to_csv(DATA / "daily_by_stage.csv", index=False)

    curve = pd.DataFrame({"days_since_install": np.arange(1, LAST + 1), "launches": since[1:, 0].astype(int),
                          "imm_per10k": np.round(since[1:, 1] / since[1:, 0] * PER, 4), "acc_per10k": np.round(since[1:, 2] / since[1:, 0] * PER, 4),
                          "observed_per10k": np.round(since[1:, 3] / since[1:, 0] * PER, 4)})
    curve.to_csv(RES / "rate_by_days_since_install.csv", index=False)

    early, ref = rates(day_grp, 3)
    exp_early = early["imm"] + early["acc"]; exp_ref = ref["imm"] + ref["acc"]
    # 落ちる件数の乱数だけを200回（起動は同じ）
    lam_e = day_grp[1:4, 0].sum(axis=0)[0] * exp_early / PER
    sims = rng.poisson(lam_e, 200) / early["launches"] * PER
    win = []
    for w in [1, 2, 3, 5, 7, 10, 14]:
        e_, _ = rates(day_grp, w)
        win.append({"window_days": w, "launches_1pct": int(e_["launches"]), "expected_per10k": r(e_["imm"] + e_["acc"], 4),
                    "acc_per10k": r(e_["acc"], 4), "observed_per10k": r(e_["obs"], 4),
                    "missed_share_pct": r((1 - (e_["imm"] + e_["acc"]) / exp_ref) * 100, 2)})
    win = pd.DataFrame(win)
    win.to_csv(RES / "window_days.csv", index=False)
    # 1%の人が境目に届いた日数（入れてから）
    g1 = grp == 0
    reach = {f"reached_by_day{k}_pct": r((first[g1] <= k).mean() * 100, 2) for k in [3, 7, 14, 30]}

    # 確かめ：27通り（20万人、見込みの件数）
    grid = []
    for tm in [10.0, 30.0, 90.0]:
        for acc in [3.0, 6.0, 12.0]:
            gl, gt, gg, gs = make_pop(rng, GPOP, tm)
            dg, _, _ = run(rng, gl, gt, gg, gs, IMM, acc, noise=False)
            for w in [3, 7, 14]:
                e_, f_ = rates(dg, w)
                ee = e_["imm"] + e_["acc"]; ff = f_["imm"] + f_["acc"]
                grid.append({"threshold_median": tm, "late_bug_per10k": acc, "window_days": w, "early_per10k": r(ee, 4), "after_all_per10k": r(ff, 4),
                             "missed_share_pct": r((1 - ee / ff) * 100, 2), "late_bug_share_after_all_pct": r(f_["acc"] / ff * 100, 2),
                             "late_bug_seen_share_pct": r(e_["acc"] / f_["acc"] * 100, 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    out = {"setup": {"users": POP, "imm_per10k": IMM, "late_per10k": ACC, "threshold_median_launches": TMED, "threshold_log_spread": TSIG,
                     "stages": "1%:1日目, 10%:4日目, 50%:7日目, 全員:10日目", "after_all_window": "10〜39日目", "launch_mean": r(lam.mean(), 3)},
           "early3": {"launches": int(early["launches"]), "crashes": int(early["crashes"]), "observed_per10k": r(early["obs"], 3),
                      "expected_per10k": r(exp_early, 3), "imm_per10k": r(early["imm"], 3), "late_per10k": r(early["acc"], 3),
                      "observed_p5_p95_200": [r(np.percentile(sims, 5), 3), r(np.percentile(sims, 95), 3)]},
           "after_all": {"launches": int(ref["launches"]), "crashes": int(ref["crashes"]), "observed_per10k": r(ref["obs"], 3),
                         "expected_per10k": r(exp_ref, 3), "imm_per10k": r(ref["imm"], 3), "late_per10k": r(ref["acc"], 3),
                         "late_share_pct": r(ref["acc"] / exp_ref * 100, 2)},
           "missed_share_pct": r((1 - exp_early / exp_ref) * 100, 2),
           "missed_share_observed_pct": r((1 - early["obs"] / ref["obs"]) * 100, 2),
           "late_bug_seen_share_pct": r(early["acc"] / ref["acc"] * 100, 2),
           "early_over_after": r(exp_early / exp_ref, 4),
           "reach_threshold_1pct_users": reach,
           "curve": {"day1_per10k": r(curve.imm_per10k[0] + curve.acc_per10k[0], 3), "day3_per10k": r(curve.imm_per10k[2] + curve.acc_per10k[2], 3),
                     "day14_per10k": r(curve.imm_per10k[13] + curve.acc_per10k[13], 3), "day30_per10k": r(curve.imm_per10k[29] + curve.acc_per10k[29], 3)},
           "grid_range": {k: [r(grid[k].min(), 2), r(grid[k].max(), 2)] for k in ["missed_share_pct", "late_bug_share_after_all_pct", "late_bug_seen_share_pct"]},
           "grid_range_window3": {k: [r(grid[grid.window_days == 3][k].min(), 2), r(grid[grid.window_days == 3][k].max(), 2)] for k in ["missed_share_pct"]},
           "grid_range_window14": {k: [r(grid[grid.window_days == 14][k].min(), 2), r(grid[grid.window_days == 14][k].max(), 2)] for k in ["missed_share_pct"]}}
    with open(RES / "a1487_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：入れてからの日数ごとの率
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = curve.days_since_install
    ax.stackplot(x, curve.imm_per10k, curve.acc_per10k, colors=[LIGHT, ORANGE], labels=["すぐ出る不具合", "たまって出る不具合"])
    ax.axvspan(0.5, 3.5, color=GRAY, alpha=0.15); ax.text(2, ax.get_ylim()[1] * 0.02 + 0.2, "直後の\n3日", ha="center", fontsize=9)
    ax.set_xlim(0.5, 30.5); ax.set_ylim(0, (curve.imm_per10k + curve.acc_per10k)[:30].max() * 1.15)
    ax.set_xlabel("新しい版を入れてからの日数"); ax.set_ylabel("起動1万回あたりの落ちる件数（見込み）")
    ax.legend(frameon=True, fontsize=9, loc="upper left", bbox_to_anchor=(0.12, 1.0))
    ax.set_title("入れてから日がたつほど、たまって出る不具合の分が増える", fontsize=11.5)
    save(fig, "a1487_by_days.png", "出典：" + SRC + "。入れてから30日目までを表示。100万人（入れた日は段で違う）")

    # 図2：直後の3日と全員に配ったあと
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    labs = ["1%の人の\n直後の3日", "全員に配ったあと\n（10〜39日目）"]
    a = [early["imm"], ref["imm"]]; b = [early["acc"], ref["acc"]]
    ax.bar(range(2), a, color=LIGHT, width=0.5, label="すぐ出る不具合")
    ax.bar(range(2), b, bottom=a, color=ORANGE, width=0.5, label="たまって出る不具合")
    for i in range(2):
        ax.text(i, a[i] + b[i] + 0.15, f"{a[i] + b[i]:.3f}", ha="center", fontsize=10)
    ax.set_xticks(range(2)); ax.set_xticklabels(labs); ax.set_ylim(0, (ref["imm"] + ref["acc"]) * 1.2)
    ax.set_ylabel("起動1万回あたりの落ちる件数（見込み）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"直後の3日の率は、全員に配ったあとの率より{(1 - exp_early / exp_ref) * 100:.2f}%低い", fontsize=11.5)
    save(fig, "a1487_compare.png", "出典：" + SRC + "。見込みの件数（落ちる件数の乱数を入れない値）")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for tm, c in zip([10.0, 30.0, 90.0], [BLUE, ORANGE, GRAY]):
        for acc, ls, mk in zip([3.0, 6.0, 12.0], [":", "-", "--"], ["o", "s", "^"]):
            g = grid[(grid.threshold_median == tm) & (grid.late_bug_per10k == acc)]
            ax.plot(g.window_days, g.missed_share_pct, ls=ls, marker=mk, color=c, ms=4,
                    label=f"境目{tm:g}回・{acc:g}件" if True else None)
    ax.set_xticks([3, 7, 14]); ax.set_xlabel("1%の人を見る日数"); ax.set_ylabel("見落とす割合（%）"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper right")
    ax.set_title(f"見る日数を延ばすと見落としは減るが、14日でも{out['grid_range_window14']['missed_share_pct'][0]:.2f}〜{out['grid_range_window14']['missed_share_pct'][1]:.2f}%残る", fontsize=11.5)
    save(fig, "a1487_grid.png", "出典：" + SRC + "。20万人、見込みの件数。\n凡例の境目は入れてからの起動回数の中央値、件数はたまって出る不具合の起動1万回あたり")


if __name__ == "__main__":
    main()
