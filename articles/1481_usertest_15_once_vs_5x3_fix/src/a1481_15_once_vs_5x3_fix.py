"""1481 15人を1回で試すのと、5人ずつ3回に分けて、見つかった問題を直してから次の5人で試すのとで、最後に残る問題の数はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の会員サイトの画面（登録した内容の変更・お知らせの受け取りの設定など。個人の情報は架空の値を入れる決まり）。
・課題は5つ。課題ごとに、画面を進む順に使いにくい所（問題）が6つ並ぶ。合わせて30
・問題ごとに、1人が出会う確率 p（右に長い分布から引いた。平均0.17ほど、0.03〜0.7で切る）と、
  出会うと先へ進めなくなる割合 s（平均0.26ほど）を置いた
・人の違いは「1人ずつの出会いやすさの揺れ」u だけ（対数の散らばり0.3、平均1）。出会う確率は p×u（0.95で切る）
・課題は前から順に進む。先へ進めなくなったら、その課題はそこでやめてもらう（助けない）。
  そのため、前の問題で止まった人は、後ろの問題に出会えない（前の問題に後ろの問題が隠れる）
・見つかった問題は直す。直すと、確率 f（基本0.8）でその問題が消える（消えなければ、同じ p・s のまま残る）
比べ方：
 A：15人を1回で試し、見つかった問題を直す
 B：5人で試して直す、を3回くり返す（2回目・3回目は直したあとの画面で試す）
 C：5人で1回だけ試して直す（物差し）
数えるもの：最後に残る問題の数（直しきれなかったものも含む）。20,000回。
物差し：s＝0（止まらない）かつ f＝1 なら、AとBの残りは同じ分布になる（作りどおり）。
確かめ：s の倍率（0・0.5・1・1.5）× f（1.0・0.8・0.6）× p の倍率（0.5・1・1.5）の36通り、各20,000回。
seed 1481
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1481
SRC = "架空の会員サイトの画面（作成者が置いた問題の並び・出会う確率・先へ進めなくなる割合・直り方からの乱数、seed 1481）"
NT, NS = 5, 6
NP = NT * NS
SIG_U = 0.3
TRIALS = 20000
BASE = {"sscale": 1.0, "f": 0.8, "pscale": 1.0}


def r(x, d=3):
    return round(float(x), d) + 0.0


def setup(rng):
    p = np.clip(rng.beta(1.3, 5.0, NP), 0.03, 0.7)
    s = np.clip(rng.beta(1.5, 4.0, NP), 0.02, 0.9)
    return p, s


def run_round(rng, present, npers, p, s):
    T = present.shape[0]
    u = np.exp(rng.normal(0, SIG_U, (T, npers, 1)) - SIG_U ** 2 / 2)
    found = np.zeros((T, NP), bool)
    alive = np.ones((T, npers, NT), bool)
    for j in range(NS):
        idx = np.arange(NT) * NS + j
        q = np.minimum(p[idx] * u, 0.95)
        hit = alive & present[:, None, idx] & (rng.random((T, npers, NT)) < q)
        stop = hit & (rng.random((T, npers, NT)) < s[idx])
        found[:, idx] |= hit.any(axis=1)
        alive &= ~stop
    return found


def fix(rng, present, found, f):
    return present & ~(found & (rng.random(present.shape) < f))


def simulate(rng, p, s, f, trials=TRIALS):
    T = trials
    full = np.ones((T, NP), bool)
    # A：15人を1回
    fa = run_round(rng, full, 15, p, s)
    pa = fix(rng, full, fa, f)
    # C：5人を1回
    fc = run_round(rng, full, 5, p, s)
    pc = fix(rng, full, fc, f)
    # B：5人ずつ3回、毎回直す
    pb = full.copy(); newfound = []; seen = np.zeros((T, NP), bool)
    for k in range(3):
        fb = run_round(rng, pb, 5, p, s)
        newfound.append((fb & ~seen).sum(axis=1).mean()); seen |= fb
        pb = fix(rng, pb, fb, f)
    return {"A": pa, "B": pb, "C": pc, "A_found": fa, "B_seen": seen, "B_new_by_round": newfound}


def main():
    rng = np.random.default_rng(SEED)
    p, s = setup(rng)
    pos = np.tile(np.arange(NS), NT)

    o = simulate(rng, p * BASE["pscale"], np.minimum(s * BASE["sscale"], 0.95), BASE["f"])
    remA, remB, remC = o["A"].sum(1), o["B"].sum(1), o["C"].sum(1)

    # 物差し：止まらない（s=0）、f=1／止まる・f=1（隠れだけ）／止まらない・f=0.8（直しそこねだけ）
    o0 = simulate(rng, p, np.zeros(NP), 1.0)
    o1 = simulate(rng, p, s, 1.0)
    o2 = simulate(rng, p, np.zeros(NP), BASE["f"])

    # 並びの位置ごとの残り（各課題の1番目〜6番目）
    posrows = []
    for j in range(NS):
        m = pos == j
        d = lambda oo: r(oo["A"][:, m].sum(1).mean() - oo["B"][:, m].sum(1).mean(), 3)
        posrows.append({"step": j + 1, "remain_A_mean": r(o["A"][:, m].sum(1).mean(), 3), "remain_B_mean": r(o["B"][:, m].sum(1).mean(), 3),
                        "remain_C_mean": r(o["C"][:, m].sum(1).mean(), 3), "problems": int(m.sum()),
                        "A_minus_B_base": d(o), "A_minus_B_hiding_only": d(o1), "A_minus_B_fixmiss_only": d(o2)})
    posdf = pd.DataFrame(posrows)
    posdf.to_csv(RES / "by_step.csv", index=False)

    # 残りの数の分布
    mx = int(max(remA.max(), remB.max(), remC.max()))
    dist = pd.DataFrame({"remaining": np.arange(mx + 1),
                         "A_pct": [r((remA == k).mean() * 100, 2) for k in range(mx + 1)],
                         "B_pct": [r((remB == k).mean() * 100, 2) for k in range(mx + 1)],
                         "C_pct": [r((remC == k).mean() * 100, 2) for k in range(mx + 1)]})
    dist.to_csv(RES / "remaining_dist.csv", index=False)

    # 確かめ 36通り
    grows = []
    for ss in [0.0, 0.5, 1.0, 1.5]:
        for f in [1.0, 0.8, 0.6]:
            for ps in [0.5, 1.0, 1.5]:
                g = simulate(rng, p * ps, np.minimum(s * ss, 0.95), f)
                a, b, c = g["A"].sum(1), g["B"].sum(1), g["C"].sum(1)
                grows.append({"stop_scale": ss, "fix_success": f, "prob_scale": ps,
                              "remain_A": r(a.mean(), 3), "remain_B": r(b.mean(), 3), "remain_C": r(c.mean(), 3),
                              "A_minus_B": r(a.mean() - b.mean(), 3), "B_fewer_pct": r((b < a).mean() * 100, 2),
                              "B_more_pct": r((b > a).mean() * 100, 2)})
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid.csv", index=False)

    pd.DataFrame({"problem_id": [f"P{i+1:02d}" for i in range(NP)], "task": [f"課題{t+1}" for t in np.repeat(np.arange(NT), NS)],
                  "step": pos + 1, "meet_prob": np.round(p, 4), "stop_share": np.round(s, 4),
                  "found_A_pct": np.round(o["A_found"].mean(0) * 100, 2), "found_B_pct": np.round(o["B_seen"].mean(0) * 100, 2),
                  "remain_A_pct": np.round(o["A"].mean(0) * 100, 2), "remain_B_pct": np.round(o["B"].mean(0) * 100, 2)}).to_csv(DATA / "problems.csv", index=False)

    def summ(oo):
        a, b, c = oo["A"].sum(1), oo["B"].sum(1), oo["C"].sum(1)
        return {"remain_A": r(a.mean(), 3), "remain_B": r(b.mean(), 3), "remain_C": r(c.mean(), 3), "A_minus_B": r(a.mean() - b.mean(), 3),
                "B_fewer_pct": r((b < a).mean() * 100, 2), "B_more_pct": r((b > a).mean() * 100, 2), "same_pct": r((b == a).mean() * 100, 2)}

    g0 = grid[grid.stop_scale == 0.0]
    gs = grid[grid.stop_scale > 0]
    res = {"setup": {"problems": NP, "tasks": NT, "steps_per_task": NS, "mean_meet_prob": r(p.mean(), 4), "mean_stop_share": r(s.mean(), 4),
                     "fix_success": BASE["f"], "person_spread_log_sd": SIG_U, "trials": TRIALS},
           "base": {**summ(o), "found_A": r(o["A_found"].sum(1).mean(), 3), "found_B": r(o["B_seen"].sum(1).mean(), 3),
                    "found_B_minus_A": r(o["B_seen"].sum(1).mean() - o["A_found"].sum(1).mean(), 3),
                    "B_new_found_by_round": [r(x, 3) for x in o["B_new_by_round"]],
                    "remain_A_p10_p90": [int(np.percentile(remA, 10)), int(np.percentile(remA, 90))],
                    "remain_B_p10_p90": [int(np.percentile(remB, 10)), int(np.percentile(remB, 90))]},
           "no_stop_fix1": summ(o0), "stop_fix1": summ(o1), "no_stop_fix08": summ(o2),
           "steps_1_2_vs_5_6": {"hiding_only_steps1_2": r(posdf.A_minus_B_hiding_only[:2].sum(), 3), "hiding_only_steps5_6": r(posdf.A_minus_B_hiding_only[4:].sum(), 3),
                                "fixmiss_only_steps1_2": r(posdf.A_minus_B_fixmiss_only[:2].sum(), 3), "fixmiss_only_steps5_6": r(posdf.A_minus_B_fixmiss_only[4:].sum(), 3)},
           "grid_range": {"A_minus_B_all": [r(grid.A_minus_B.min(), 3), r(grid.A_minus_B.max(), 3)],
                          "A_minus_B_no_stop": [r(g0.A_minus_B.min(), 3), r(g0.A_minus_B.max(), 3)],
                          "A_minus_B_with_stop": [r(gs.A_minus_B.min(), 3), r(gs.A_minus_B.max(), 3)],
                          "A_minus_B_hiding_only": [r(grid[(grid.stop_scale > 0) & (grid.fix_success == 1.0)].A_minus_B.min(), 3), r(grid[(grid.stop_scale > 0) & (grid.fix_success == 1.0)].A_minus_B.max(), 3)],
                          "A_minus_B_fixmiss_only": [r(g0[g0.fix_success < 1.0].A_minus_B.min(), 3), r(g0[g0.fix_success < 1.0].A_minus_B.max(), 3)],
                          "other33_B_fewer": int((grid[~((grid.stop_scale == 0) & (grid.fix_success == 1.0))].A_minus_B > 0).sum()),
                          "other33_A_minus_B": [r(grid[~((grid.stop_scale == 0) & (grid.fix_success == 1.0))].A_minus_B.min(), 3), r(grid[~((grid.stop_scale == 0) & (grid.fix_success == 1.0))].A_minus_B.max(), 3)],
                          "no_stop_fix1_A_minus_B": [r(x, 3) for x in g0[g0.fix_success == 1.0].A_minus_B]}}
    with open(RES / "a1481_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：最後に残る問題の数
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    labs = ["C：5人で1回", "A：15人で1回", "B：5人ずつ3回\n（毎回直す）"]
    cases = [("止まる・直しの成功0.8（基本）", res["base"], BLUE), ("止まる・直しの成功1.0", res["stop_fix1"], GREEN), ("止まらない・直しの成功1.0", res["no_stop_fix1"], GRAY)]
    xx = np.arange(3); w = 0.26
    for k, (lab, d, col) in enumerate(cases):
        vals = [d["remain_C"], d["remain_A"], d["remain_B"]]
        ax.bar(xx + (k - 1) * w, vals, w, color=col, label=lab)
        for i in range(3):
            ax.text(xx[i] + (k - 1) * w, vals[i] + 0.2, f"{vals[i]:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(labs); ax.set_ylim(0, 22)
    ax.set_ylabel("最後に残る問題の数（30のうち、平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("3回に分けて直す方が残りが少ない。差の多くは直しそこねの分", fontsize=12)
    save(fig, "a1481_remaining.png", "出典：" + SRC + "。各20,000回")

    # 図2：並びの位置ごとの差（しくみを1つずつ）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xx = np.arange(NS); w = 0.27
    for k, (col_, lab, colr) in enumerate([("A_minus_B_hiding_only", "止まる・直しは必ず成功（隠れだけ）", GREEN),
                                           ("A_minus_B_fixmiss_only", "止まらない・直しの成功0.8（直しそこねだけ）", GRAY),
                                           ("A_minus_B_base", "止まる・直しの成功0.8（基本）", BLUE)]):
        v = posdf[col_]
        ax.bar(xx + (k - 1) * w, v, w, color=colr, label=lab)
        for i in range(NS):
            ax.text(xx[i] + (k - 1) * w, max(v[i], 0) + 0.02, f"{v[i]:.3f}", ha="center", fontsize=6.3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels([f"{j+1}番目" for j in range(NS)])
    ax.set_xlabel("課題の中の問題の位置（画面を進む順。5課題分の5つずつ）")
    ax.set_ylabel("残りの差（A − B、問題の数）"); ax.set_ylim(min(0, posdf[["A_minus_B_hiding_only"]].values.min() * 1.3), 1.05)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("隠れの分は1・2番目でほぼ0で、後ろの位置で出る", fontsize=12)
    save(fig, "a1481_by_step.png", "出典：" + SRC + "。各20,000回")

    # 図3：36通り
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    labs = [f"止まり×{ss}\n直し{f}" for ss in [0.0, 0.5, 1.0, 1.5] for f in [1.0, 0.8, 0.6]]
    xx = np.arange(12)
    for ps, mk, col in zip([0.5, 1.0, 1.5], ["o", "s", "^"], [GREEN, BLUE, ORANGE]):
        g = grid[grid.prob_scale == ps]
        ax.plot(xx, g.A_minus_B, mk, color=col, ms=6, label=f"出会う確率×{ps}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=7.3)
    ax.set_xlabel("先へ進めなくなる割合の倍率と、直しが成功する確率")
    ax.set_ylabel("残りの差（A − B、問題の数）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"36通り：A − B は{grid.A_minus_B.min():.3f}〜{grid.A_minus_B.max():.3f}（止まらず直しが必ず成功する3通りはほぼ0）", fontsize=11.5)
    save(fig, "a1481_grid.png", "出典：" + SRC + "。各20,000回", y=-0.05)


if __name__ == "__main__":
    main()
