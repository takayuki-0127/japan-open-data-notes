"""1479 似た問題を1つにまとめるか、別々の問題として数えるかで、見つかった問題の数と「5人で見つかった割合」はどれだけ変わるのか？（架空のデータ）

作成者が置いた架空の社内の申請の画面（休みの申請・備品の申請など。名前・住所などの個人の情報の欄はない）。
・使いにくさの「原因」が16個ある。1つの原因は、画面のあちこちに「症状」として出る（同じ分かりにくい言葉が3つの画面に出る、など）
・原因ごとの症状の数は 1〜4（基本：1が6個、2が5個、3が3個、4が2個で、症状は合わせて33個）
・1つの症状に1人が出会う確率 p は、作成者が右に長い分布から引いた（平均0.18ほど、0.03〜0.7で切る）
・人の違いは「1人ずつの出会いやすさの揺れ」u だけ（対数の散らばり0.3、平均1）。出会う確率は p×u（0.95で切る）
・同じ原因の症状どうしは、ある人が1つに出会うとほかにも出会いやすい（そろい方 ρ、基本0.5）。
  症状ごとに、確率 ρ でその人と原因に共通の乱数を使い、残りは症状ごとの乱数を使う
・「出会うと先へ進めなくなる割合」も症状ごとに置いた（data に書く。この記事の数え方には使わない）
数え方：
 ①別々に数える：症状1つを1つの問題とする（分母33）
 ②原因でまとめる：同じ原因の症状を1つの問題とし、どれか1つに誰かが出会えば「見つかった」（分母16）
 ③まとめすぎ：同じ画面の同じ種類（言葉・配置など）の原因2つずつを1つにする（分母8）
 分母はどれも、作成者が置いた本当の問題の一覧を同じ決まりでまとめた数。
 1〜20人で20,000回くり返し、見つかった数と割合の平均を数える。
式：ρ＝0・u の揺れなしなら、①の割合は 1−(1−p)^n の平均、②は 1−Π(1−p)^n の平均。ρ＝1 なら②は 1−(1−いちばん大きい p)^n の平均。
確かめ：原因ごとの症状の数（少ない：1か2、基本、多い：2〜5）× ρ（0・0.5・0.9）× 出会う確率の倍率（0.5・1・1.5）の27通り、各5,000回。
seed 1479
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1479
SRC = "架空の社内の申請の画面（作成者が置いた問題の原因・症状・出会う確率からの乱数、seed 1479）"
R = 16
MAXV = 5
SIG_U = 0.3
NMAX = 20
TRIALS = 20000
PATTERNS = {"few": [1] * 8 + [2] * 8,
            "base": [1] * 6 + [2] * 5 + [3] * 3 + [4] * 2,
            "many": [2] * 6 + [3] * 5 + [4] * 3 + [5] * 2}
PAT_JA = {"few": "少ない（1か2）", "base": "基本（1〜4）", "many": "多い（2〜5）"}
KINDS = ["言葉", "配置", "入力", "手順"]
SCREENS = ["一覧", "入力", "確認", "完了"]


def r(x, d=3):
    return round(float(x), d) + 0.0


def setup(rng):
    P = np.clip(rng.beta(1.3, 5.0, (R, MAXV)), 0.03, 0.7)
    STOP = np.clip(rng.beta(1.5, 4.0, (R, MAXV)), 0.02, 0.9)
    order = rng.permutation(R)
    # 原因2つずつで1つの「同じ画面の同じ種類」
    coarse = np.arange(R) // 2
    return P, STOP, order, coarse


def variants(P, order, pattern):
    m = np.array(PATTERNS[pattern])[order]
    root_of, pv, idx = [], [], []
    for rr in range(R):
        for k in range(m[rr]):
            root_of.append(rr); pv.append(P[rr, k]); idx.append(k)
    return np.array(root_of), np.array(pv), np.array(idx), m


def simulate(rng, pv, root_of, coarse, rho, scale, nmax, trials, sig_u=SIG_U, keep_first=False):
    V = len(pv)
    u = np.exp(rng.normal(0, sig_u, (trials, nmax, 1)) - sig_u ** 2 / 2).astype(np.float32)
    shared = rng.random((trials, nmax, R), dtype=np.float32)[:, :, root_of]
    own = rng.random((trials, nmax, V), dtype=np.float32)
    use_shared = rng.random((trials, nmax, V), dtype=np.float32) < rho
    U = np.where(use_shared, shared, own)
    hit = U < np.minimum(pv[None, None, :] * scale * u, 0.95).astype(np.float32)
    found_v = np.maximum.accumulate(hit, axis=1)            # trials × n × V（1〜n人目までに出会ったか）
    nroot = R; ncoarse = coarse.max() + 1
    found_r = np.zeros((trials, nmax, nroot), bool)
    for rr in range(nroot):
        found_r[:, :, rr] = found_v[:, :, root_of == rr].any(axis=2)
    found_c = np.zeros((trials, nmax, ncoarse), bool)
    for c in range(ncoarse):
        found_c[:, :, c] = found_r[:, :, coarse == c].any(axis=2)
    out = {"v_count": found_v.sum(axis=2).mean(axis=0), "r_count": found_r.sum(axis=2).mean(axis=0),
           "c_count": found_c.sum(axis=2).mean(axis=0), "V": V, "Rn": nroot, "C": ncoarse}
    out["v_share"] = out["v_count"] / V; out["r_share"] = out["r_count"] / nroot; out["c_share"] = out["c_count"] / ncoarse
    if keep_first:
        out["first"] = (hit[0], found_v[0, 4], found_r[0, 4], found_c[0, 4])
    return out


def need80(share):
    w = np.where(share >= 0.8)[0]
    return int(w[0] + 1) if len(w) else None


def main():
    rng = np.random.default_rng(SEED)
    P, STOP, order, coarse = setup(rng)
    root_of, pv, kidx, m = variants(P, order, "base")

    base = simulate(rng, pv, root_of, coarse, 0.5, 1.0, NMAX, TRIALS, keep_first=True)
    rows = []
    for n in range(1, NMAX + 1):
        rows.append({"people": n,
                     "separate_found": r(base["v_count"][n - 1], 2), "separate_share_pct": r(base["v_share"][n - 1] * 100, 2),
                     "by_cause_found": r(base["r_count"][n - 1], 2), "by_cause_share_pct": r(base["r_share"][n - 1] * 100, 2),
                     "too_coarse_found": r(base["c_count"][n - 1], 2), "too_coarse_share_pct": r(base["c_share"][n - 1] * 100, 2)})
    bydf = pd.DataFrame(rows)
    bydf.to_csv(RES / "by_people.csv", index=False)

    # 式との照らし合わせ（ρ＝0・u の揺れなし、ρ＝1・u の揺れなし）
    chk = {}
    for rho in [0.0, 1.0]:
        o = simulate(rng, pv, root_of, coarse, rho, 1.0, 5, TRIALS, sig_u=0.0)
        f_sep = np.mean(1 - (1 - pv) ** 5)
        if rho == 0.0:
            f_root = np.mean([1 - np.prod((1 - pv[root_of == rr]) ** 5) for rr in range(R)])
        else:
            f_root = np.mean([1 - (1 - pv[root_of == rr].max()) ** 5 for rr in range(R)])
        chk[f"rho{int(rho)}"] = {"sim_separate_share_pct": r(o["v_share"][4] * 100, 2), "formula_separate_share_pct": r(f_sep * 100, 2),
                                 "sim_by_cause_share_pct": r(o["r_share"][4] * 100, 2), "formula_by_cause_share_pct": r(f_root * 100, 2)}

    # 確かめ 27通り
    grows = []
    for pat in ["few", "base", "many"]:
        ro, pvv, _, _ = variants(P, order, pat)
        for rho in [0.0, 0.5, 0.9]:
            for sc in [0.5, 1.0, 1.5]:
                o = simulate(rng, pvv, ro, coarse, rho, sc, 15, 5000)
                grows.append({"symptoms_per_cause": pat, "symptoms_total": len(pvv), "rho": rho, "prob_scale": sc,
                              "separate_share5_pct": r(o["v_share"][4] * 100, 2), "by_cause_share5_pct": r(o["r_share"][4] * 100, 2),
                              "too_coarse_share5_pct": r(o["c_share"][4] * 100, 2),
                              "by_cause_minus_separate_pts": r((o["r_share"][4] - o["v_share"][4]) * 100, 2),
                              "separate_found5": r(o["v_count"][4], 2), "by_cause_found5": r(o["r_count"][4], 2),
                              "found_ratio_separate_to_cause": r(o["v_count"][4] / o["r_count"][4], 3),
                              "people_for_80pct_separate": need80(o["v_share"]), "people_for_80pct_by_cause": need80(o["r_share"])})
    grid = pd.DataFrame(grows)
    for c in ["people_for_80pct_separate", "people_for_80pct_by_cause"]:
        grid[c] = grid[c].astype("Int64")
    grid.to_csv(RES / "grid.csv", index=False)

    # データ：置いた問題の一覧
    recs = []
    for i in range(len(pv)):
        rr = root_of[i]
        recs.append({"symptom_id": f"S{i+1:02d}", "cause_id": f"C{rr+1:02d}", "coarse_group": f"G{coarse[rr]+1}",
                     "screen": SCREENS[coarse[rr] % 4], "kind": KINDS[coarse[rr] // 2],
                     "meet_prob": r(pv[i], 4), "stop_share": r(STOP[rr, kidx[i]], 4)})
    pd.DataFrame(recs).to_csv(DATA / "problems.csv", index=False)
    hit0, fv0, fr0, fc0 = base["first"]
    first = pd.DataFrame(hit0[:5].astype(int), columns=[f"S{i+1:02d}" for i in range(len(pv))])
    first.insert(0, "person", np.arange(1, 6))
    first.to_csv(DATA / "first_test_5people.csv", index=False)

    b5 = bydf.iloc[4]
    res = {"setup": {"causes": R, "symptoms": int(len(pv)), "coarse_groups": int(coarse.max() + 1), "rho": 0.5,
                     "person_spread_log_sd": SIG_U, "mean_meet_prob": r(pv.mean(), 4), "trials": TRIALS},
           "people5": b5.to_dict(),
           "people_for_80pct": {"separate": need80(base["v_share"]), "by_cause": need80(base["r_share"]), "too_coarse": need80(base["c_share"])},
           "first_test_5people": {"separate_found": int(fv0.sum()), "by_cause_found": int(fr0.sum()), "too_coarse_found": int(fc0.sum()),
                                  "separate_share_pct": r(fv0.mean() * 100, 2), "by_cause_share_pct": r(fr0.mean() * 100, 2), "too_coarse_share_pct": r(fc0.mean() * 100, 2)},
           "formula_check_5people": chk,
           "grid_range": {"separate_share5_pct": [r(grid.separate_share5_pct.min(), 2), r(grid.separate_share5_pct.max(), 2)],
                          "by_cause_share5_pct": [r(grid.by_cause_share5_pct.min(), 2), r(grid.by_cause_share5_pct.max(), 2)],
                          "by_cause_minus_separate_pts": [r(grid.by_cause_minus_separate_pts.min(), 2), r(grid.by_cause_minus_separate_pts.max(), 2)],
                          "found_ratio_separate_to_cause": [r(grid.found_ratio_separate_to_cause.min(), 3), r(grid.found_ratio_separate_to_cause.max(), 3)],
                          "combos_by_cause_higher": int((grid.by_cause_minus_separate_pts > 0).sum())}}
    with open(RES / "a1479_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：人数と見つかった割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = bydf.people
    ax.plot(x, bydf.separate_share_pct, "o-", color=ORANGE, ms=4, label=f"①別々に数える（分母{len(pv)}）")
    ax.plot(x, bydf.by_cause_share_pct, "s-", color=BLUE, ms=4, label=f"②原因でまとめる（分母{R}）")
    ax.plot(x, bydf.too_coarse_share_pct, "^-", color=GREEN, ms=4, label=f"③まとめすぎ（分母{coarse.max()+1}）")
    ax.axhline(80, color=GRAY, lw=0.9, ls="--"); ax.text(1, 81.5, "8割", ha="left", fontsize=9, color=GRAY)
    ax.axvline(5, color=GRAY, lw=0.8, ls=":")
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_ylim(0, 100)
    ax.set_xlabel("参加した人数"); ax.set_ylabel("見つかった問題の割合（%、平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("同じテストの記録でも、まとめ方で「見つかった割合」が変わる", fontsize=12)
    save(fig, "a1479_share.png", "出典：" + SRC + "。各20,000回")

    # 図2：5人のときの見つかった数と全体の数
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    lab = ["①別々に数える", "②原因でまとめる", "③まとめすぎ"]
    tot = [len(pv), R, coarse.max() + 1]
    fnd = [b5.separate_found, b5.by_cause_found, b5.too_coarse_found]
    xx = np.arange(3); w = 0.38
    ax.bar(xx - w / 2, tot, w, color=GRAY, label="本当の問題の数（同じ決まりでまとめた数）")
    ax.bar(xx + w / 2, fnd, w, color=BLUE, label="5人で見つかった数（平均）")
    for i in range(3):
        ax.text(xx[i] - w / 2, tot[i] + 0.5, f"{tot[i]}", ha="center", fontsize=9)
        ax.text(xx[i] + w / 2, fnd[i] + 0.5, f"{fnd[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylim(0, 38)
    ax.set_ylabel("問題の数"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("まとめると、見つかった数と全体の数がいっしょに減る（5人）", fontsize=12)
    save(fig, "a1479_counts.png", "出典：" + SRC + "。20,000回の平均")

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    labs = [f"症状{PAT_JA[p].split('（')[0]}\nそろい方{rho}" for p in ["few", "base", "many"] for rho in [0.0, 0.5, 0.9]]
    xx = np.arange(9)
    for sc, mk in zip([0.5, 1.0, 1.5], ["o", "s", "^"]):
        g = grid[grid.prob_scale == sc]
        ax.plot(xx, g.separate_share5_pct, mk, color=ORANGE, ms=6, label=f"①別々（確率×{sc}）")
        ax.plot(xx, g.by_cause_share5_pct, mk, color=BLUE, ms=6, label=f"②原因で（確率×{sc}）")
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=8)
    ax.set_xlabel("原因ごとの症状の数と、同じ原因の症状のそろい方")
    ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("5人で見つかった割合（%）")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.set_title(f"27通りすべてで②が①より高い（{grid.by_cause_minus_separate_pts.min():.1f}〜{grid.by_cause_minus_separate_pts.max():.2f}ポイント）", fontsize=11.5)
    save(fig, "a1479_grid.png", "出典：" + SRC + "。各5,000回", y=-0.05)


if __name__ == "__main__":
    main()
