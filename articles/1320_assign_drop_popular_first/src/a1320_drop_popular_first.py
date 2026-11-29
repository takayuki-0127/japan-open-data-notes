"""1320 第1希望の人を先に入れる決まりで、人気の講座をあきらめて第2希望の講座を第1希望に書いた人は、
正直に書いた人より上の希望に入れる割合がどれだけ高いのか？（架空のデータ）

作成者が置いた架空の社内研修：講座A〜Fの6つ、枠は各100（計600）、参加する人600人。
人ごとの本当の好みは「講座の重み＋人ごとのでたらめな好み」で作り（本当の第1希望になる確率が重みに比例する形）、
重みは A .35・B .20・C .15・D .12・E .10・F .08。書ける希望は3つ。
決まり：第1希望の人を先に入れる（1巡目に第1希望の講座へ、枠より多ければ申し込みの番号の順に入れ、
入れなかった人を2巡目に第2希望の空いた枠へ、3巡目に第3希望へ）。申し込みの番号は回ごとにでたらめに振る。
本当の第1希望がAの人のうち3割が「書きかえる人」：本当の第2・第3・第4希望を第1〜第3希望に書く（Aは書かない）。
ほかの人は本当の第1〜第3希望をそのまま書く。2,000回。
物差し：本当の第1希望か第2希望の講座に入れた割合（「上の希望に入れた割合」）。
確かめ：書きかえる人の割合（1割・3割・6割）×Aの重み（.25・.35・.45）×1講座の枠（90・100・110）の27通り（各300回）。
対照：全員の希望を集めてから、番号の順に上の希望から空いた講座へ決める決まり（同じ人・同じ番号）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1320
SRC = "架空の社内研修の講座の割り当て（作成者が置いた人数・枠・好みからの乱数、seed 1320）"
N, L, REPS, GREPS = 600, 3, 2000, 300
NAMES = list("ABCDEF")
W_BASE = np.array([.35, .20, .15, .12, .10, .08])
CAP_BASE, S_BASE = 100, 0.3


def weights(a):
    rest = W_BASE[1:] / W_BASE[1:].sum() * (1 - a)
    return np.r_[a, rest]


def prefs(rng, n, w):
    u = np.log(w)[None, :] - np.log(-np.log(rng.random((n, len(w)))))
    return np.argsort(-u, 1)


def first_round_rule(lists, prio, cap):
    """第1希望の人を先に入れる決まり"""
    n, k_max = lists.shape
    rem = cap.copy(); asg = np.full(n, -1)
    for k in range(k_max):
        un = asg < 0
        for c in range(len(cap)):
            idx = np.nonzero(un & (lists[:, k] == c))[0]
            if len(idx) == 0 or rem[c] == 0:
                continue
            if len(idx) > rem[c]:
                idx = idx[np.argsort(prio[idx])[:rem[c]]]
            asg[idx] = c; rem[c] -= len(idx)
    return asg


def number_order_rule(lists, prio, cap):
    """全員の希望を集めてから、番号の順に上の希望から空いた講座へ決める決まり"""
    rem = cap.copy(); asg = np.full(len(lists), -1)
    for i in np.argsort(prio):
        for c in lists[i]:
            if rem[c] > 0:
                asg[i] = c; rem[c] -= 1
                break
    return asg


def true_rank(rk, asg):
    tr = np.full(len(asg), 9)
    m = asg >= 0
    tr[m] = np.argmax(rk[m] == asg[m, None], 1) + 1
    return tr  # 1〜6、9 はどこにも入れない


def one_run(rng, w, cap_each, s, with_check=False):
    n_c = len(w)
    rk = prefs(rng, N, w)
    a_first = rk[:, 0] == 0
    strat = a_first & (rng.random(N) < s)
    lists = rk[:, :L].copy(); lists[strat] = rk[strat, 1:L + 1]
    prio = rng.permutation(N)
    cap = np.full(n_c, cap_each)
    tr = true_rank(rk, first_round_rule(lists, prio, cap))
    out = {"rk": rk, "a_first": a_first, "strat": strat, "lists": lists, "prio": prio, "tr": tr}
    if with_check:
        honest_lists = rk[:, :L]
        out["tr0"] = true_rank(rk, first_round_rule(honest_lists, prio, cap))  # 全員正直（同じ人・同じ番号）
        out["tr_no"] = true_rank(rk, number_order_rule(lists, prio, cap))
    return out


def dist(tr):
    return {f"rank{k}": float((tr == k).mean() * 100) for k in [1, 2, 3, 4]} | {
        "none": float((tr == 9).mean() * 100), "top2": float((tr <= 2).mean() * 100)}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows, split, others, check = [], [], [], []
    for r in range(REPS):
        o = one_run(rng, W_BASE, CAP_BASE, S_BASE, with_check=True)
        if r == 0:
            first = o
        h = o["a_first"] & ~o["strat"]; s = o["strat"]
        rows.append({"trial": r + 1, "n_a_first": int(o["a_first"].sum()), "n_strat": int(s.sum()),
                     **{f"honest_{k}": v for k, v in dist(o["tr"][h]).items()},
                     **{f"strat_{k}": v for k, v in dist(o["tr"][s]).items()},
                     **{f"allhonest_afirst_{k}": v for k, v in dist(o["tr0"][o["a_first"]]).items()},
                     "none_total": int((o["tr"] == 9).sum()), "none_total_allhonest": int((o["tr0"] == 9).sum())})
        second_b = o["rk"][:, 1] == 1
        for grp, m in [("honest", h), ("strat", s)]:
            for sb, mm in [("second_B", second_b), ("second_other", ~second_b)]:
                sel = m & mm
                split.append({"trial": r + 1, "group": grp, "second": sb, "n": int(sel.sum()),
                              "top2": int((o["tr"][sel] <= 2).sum()), "none": int((o["tr"][sel] == 9).sum())})
        na = ~o["a_first"]
        d = o["tr"][na] - o["tr0"][na]
        others.append({"trial": r + 1, "worse": int((d > 0).sum()), "better": int((d < 0).sum()),
                       "lost_first": int(((o["tr0"][na] == 1) & (o["tr"][na] != 1)).sum()),
                       "worse_B_first": int(((d > 0) & (o["rk"][na, 0] == 1)).sum()),
                       "honest_afirst_got_A": float((o["tr"][h] == 1).mean() * 100),
                       "allhonest_afirst_got_A": float((o["tr0"][o["a_first"]] == 1).mean() * 100)})
        check.append({"trial": r + 1, "honest_top2": float((o["tr_no"][h] <= 2).mean() * 100),
                      "strat_top2": float((o["tr_no"][s] <= 2).mean() * 100),
                      "honest_none": float((o["tr_no"][h] == 9).mean() * 100),
                      "strat_none": float((o["tr_no"][s] == 9).mean() * 100),
                      "n_strat": int(s.sum())})
    tri = pd.DataFrame(rows).round(3); tri.to_csv(RES / "base_trials.csv", index=False)
    sp = pd.DataFrame(split); oth = pd.DataFrame(others); chk = pd.DataFrame(check)

    def grp_dist(prefix):
        return {k: round(float(tri[f"{prefix}_{k}"].mean()), 2) for k in ["rank1", "rank2", "rank3", "rank4", "none", "top2"]}
    base = {"people": N, "cap_each": CAP_BASE, "share_rewrite_among_a_first": S_BASE, "reps": REPS,
            "n_a_first_mean": round(float(tri.n_a_first.mean()), 1), "n_strat_mean": round(float(tri.n_strat.mean()), 1),
            "n_honest_a_first_mean": round(float((tri.n_a_first - tri.n_strat).mean()), 1),
            "announced_ratio": {c: round(float(N * w_ / CAP_BASE), 3) for c, w_ in zip(NAMES, W_BASE)},
            "honest": grp_dist("honest"), "strat": grp_dist("strat"), "allhonest_a_first": grp_dist("allhonest_afirst"),
            "none_total_mean": round(float(tri.none_total.mean()), 2),
            "none_total_allhonest_mean": round(float(tri.none_total_allhonest.mean()), 2)}
    base["top2_gap_pt"] = round(base["strat"]["top2"] - base["honest"]["top2"], 2)
    base["share_trials_strat_top2_higher"] = round(float((tri.strat_top2 > tri.honest_top2).mean() * 100), 2)
    base["top2_gap_p10"] = round(float(np.quantile(tri.strat_top2 - tri.honest_top2, .1)), 2)
    base["top2_gap_p90"] = round(float(np.quantile(tri.strat_top2 - tri.honest_top2, .9)), 2)
    g = sp.groupby(["group", "second"])[["n", "top2", "none"]].sum().reset_index()
    g["top2_pct"] = (g.top2 / g.n * 100).round(2); g["none_pct"] = (g.none / g.n * 100).round(2)
    g["n_per_trial"] = (g.n / REPS).round(2)
    g.to_csv(RES / "by_second_choice.csv", index=False)
    gain_by_second = {sb: round(float(g[(g.group == "strat") & (g.second == sb)].top2_pct.iloc[0]
                                      - g[(g.group == "honest") & (g.second == sb)].top2_pct.iloc[0]), 2)
                      for sb in ["second_B", "second_other"]}
    oth_s = {k: round(float(oth[k].mean()), 2) for k in oth.columns if k != "trial"}
    chk_s = {"honest_top2": round(float(chk.honest_top2.mean()), 2), "strat_top2": round(float(chk.strat_top2.mean()), 2),
             "honest_none": round(float(chk.honest_none.mean()), 2), "strat_none": round(float(chk.strat_none.mean()), 2)}
    chk_s["top2_gap_pt"] = round(chk_s["strat_top2"] - chk_s["honest_top2"], 2)
    pd.DataFrame([{"group": k, **base[k]} for k in ["honest", "strat", "allhonest_a_first"]]).to_csv(
        RES / "by_group.csv", index=False)

    # 確かめ：27通り
    grid = []
    for i, s in enumerate([0.1, 0.3, 0.6]):
        for j, a in enumerate([.25, .35, .45]):
            for k, cap_each in enumerate([90, 100, 110]):
                gr = np.random.default_rng(SEED * 1000 + i * 100 + j * 10 + k)
                w = weights(a)
                hs, ss, hn, sn = [], [], [], []
                for _ in range(GREPS):
                    o = one_run(gr, w, cap_each, s)
                    h = o["a_first"] & ~o["strat"]; st = o["strat"]
                    hs.append((o["tr"][h] <= 2).sum()); ss.append((o["tr"][st] <= 2).sum())
                    hn.append(h.sum()); sn.append(st.sum())
                ht = sum(hs) / sum(hn) * 100; stp = sum(ss) / sum(sn) * 100
                grid.append({"share_rewrite": s, "weight_A": a, "cap_each": cap_each,
                             "honest_top2": round(ht, 2), "strat_top2": round(stp, 2), "gap_pt": round(stp - ht, 2)})
    gd = pd.DataFrame(grid); gd.to_csv(RES / "grid.csv", index=False)
    gs = {"gap_min": float(gd.gap_pt.min()), "gap_max": float(gd.gap_pt.max()),
          "n_positive": int((gd.gap_pt > 0).sum()), "n_total": len(gd),
          "gap_by_share": gd.groupby("share_rewrite").gap_pt.agg(["min", "max", lambda x: int((x > 0).sum())]).round(2)
          .rename(columns={"<lambda_0>": "n_positive"}).reset_index().to_dict("records"),
          "gap_by_weight_A_at_share_0_3": gd[gd.share_rewrite == 0.3].groupby("weight_A").gap_pt.agg(["min", "max"])
          .round(2).reset_index().to_dict("records")}

    out = {"base": base, "by_second_choice": g.to_dict("records"), "top2_gain_by_second_pt": gain_by_second, "others": oth_s,
           "check_number_order_rule": chk_s, "grid_summary": gs}
    json.dump(out, open(RES / "a1320_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # data：1回目の600人
    rk = first["rk"]
    pd.DataFrame({"person": np.arange(1, N + 1),
                  **{f"true{k + 1}": [NAMES[c] for c in rk[:, k]] for k in range(4)},
                  "rewrite": first["strat"].astype(int),
                  **{f"wrote{k + 1}": [NAMES[c] for c in first["lists"][:, k]] for k in range(L)},
                  "number": first["prio"] + 1,
                  "true_rank_assigned": np.where(first["tr"] == 9, 0, first["tr"])}).to_csv(
        DATA / "trial1_people.csv", index=False)

    # 図1：本当の何番目の希望に入れたか
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    cats = ["rank1", "rank2", "rank3", "rank4", "none"]
    lab = ["本当の第1希望", "第2希望", "第3希望", "第4希望", "どこにも入れない"]
    x = np.arange(len(cats)); wdt = 0.38
    hv = [base["honest"][c] for c in cats]; sv = [base["strat"][c] for c in cats]
    ax.bar(x - wdt / 2, hv, wdt, color=BLUE, label="正直に書いた人（本当の第1希望がA）")
    ax.bar(x + wdt / 2, sv, wdt, color=ORANGE, label="Aをあきらめて書きかえた人")
    for xi, v in zip(x - wdt / 2, hv): ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=8)
    for xi, v in zip(x + wdt / 2, sv): ax.text(xi, v + 1, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, 105); ax.set_ylabel("人の割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("本当の第1希望がAの人が、本当の何番目の希望に入れたか（基本、2,000回）")
    save(fig, "a1320_true_rank.png", SRC)

    # 図2：本当の第2希望がBか、それ以外か
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    labs, vals, cols = [], [], []
    for sb, sbl in [("second_B", "本当の第2希望がB"), ("second_other", "本当の第2希望がC〜F")]:
        for grp, gl, col in [("honest", "正直", BLUE), ("strat", "書きかえ", ORANGE)]:
            v = g[(g.group == grp) & (g.second == sb)].top2_pct.iloc[0]
            labs.append(f"{sbl}\n{gl}"); vals.append(v); cols.append(col)
    ax.bar(range(4), vals, color=cols)
    for i, v in enumerate(vals): ax.text(i, v + 1.2, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=9); ax.set_ylim(0, 110)
    ax.set_ylabel("本当の第1・第2希望に入れた割合（%）")
    ax.set_title("書きかえで得をした大きさは、本当の第2希望の講座で違った（基本）")
    save(fig, "a1320_by_second.png", SRC)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    gds = gd.sort_values("gap_pt").reset_index(drop=True)
    colmap = {0.1: LIGHT, 0.3: BLUE, 0.6: ORANGE}
    for s_, lab_ in [(0.1, "書きかえる人 1割"), (0.3, "3割"), (0.6, "6割")]:
        m = gds.share_rewrite == s_
        ax.scatter(np.nonzero(m)[0], gds.gap_pt[m], color=colmap[s_], s=30, label=lab_, zorder=3)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("27通り（差の小さい順）"); ax.set_ylabel("書きかえた人 − 正直な人（ポイント）")
    ax.set_title(f"上の希望に入れた割合の差は、27通りで−{abs(gs['gap_min']):.2f}〜+{gs['gap_max']:.2f}ポイント")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1320_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
