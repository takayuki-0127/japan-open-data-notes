"""2516 1つの特徴に強く出る印と混ざって出る印がまざる決まり（印3種）にすると、子の見た目から親の印の組を言い当てられる割合は何%なのか？（掛け合わせ）

企画143の共通の場（場の種2505）の掛け合わせの決まり（子は親それぞれの2つの印から1つずつを半々で受け取る）を、色の印3種にした場面。
印：黒（0、強く出る）・赤（1）・白（2）。赤と白は混ざって桃色。見た目は 黒（黒を1つでも持つ）・赤（赤赤）・桃（赤白）・白（白白）。
野生の3種の割合は1/3ずつ。2匹の親（それぞれ野生）の子4匹の見た目だけを見て、親2匹の印の組（どちらの親かは問わない）を、
いちばんありそうな組で言い当てる。当たる割合＝全部の組と子の見た目の出方を数え上げた値（式どおりの数え上げ）。
いちばんありそうな組が2つ以上並ぶときは、数え上げの並び順で先の組を選ぶ（当たる割合は選び方によらない）。
確かめ：子1〜8匹、2種で強い・弱い（1/2ずつ）、2種で混ざる（1/2ずつ）、共通の場の2種（弱い印0.25）、親の見た目も見える場合、
シミュレーション20万組（場面の種2516。乱数は 親の印 u0（20万×2匹×4特徴×2）→ 子の受け取る印 uk（20万×4匹×4特徴×2）の順。色だけを使う）。
"""
import csv
import json
import time
import itertools
from math import factorial
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, make_freqs, wild, cross, N_TRAITS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2516）"
SEED = 2516
N_SIM = 200000
NAME3 = ["黒", "赤", "白"]


def look3(a, b):
    """印3種：0 黒・1 赤・2 桃・3 白"""
    a, b = min(a, b), max(a, b)
    if a == 0:
        return 0
    return {(1, 1): 1, (1, 2): 2, (2, 2): 3}[(a, b)]


def look_dom(a, b):
    return 0 if min(a, b) == 0 else 1


def look_blend(a, b):
    return {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}[(a, b)]


RULESETS = {
    "three": dict(types=3, freqs=[1 / 3] * 3, lookf=look3, nlook=4, label="印3種（黒が強く出る、赤と白は混ざる）"),
    "dom_equal": dict(types=2, freqs=[0.5, 0.5], lookf=look_dom, nlook=2, label="2種で強い・弱い（1/2ずつ）"),
    "blend": dict(types=2, freqs=[0.5, 0.5], lookf=look_blend, nlook=3, label="2種で混ざる（1/2ずつ）"),
    "dom_common": dict(types=2, freqs=[0.75, 0.25], lookf=look_dom, nlook=2, label="2種で強い・弱い（共通の場、弱い印0.25）"),
}


def enumerate_guess(types, freqs, lookf, nlook, nk=4, see_parents=False, tie_last=False):
    """数え上げ：当たる割合、組ごとの当たる割合、いちばんありそうな組の表"""
    gts = [(a, b) for a in range(types) for b in range(a, types)]
    pg = {gt: freqs[gt[0]] * freqs[gt[1]] * (1 if gt[0] == gt[1] else 2) for gt in gts}
    pairs = [(x, y) for i, x in enumerate(gts) for y in gts[i:]]
    pp = {pr: pg[pr[0]] * pg[pr[1]] * (1 if pr[0] == pr[1] else 2) for pr in pairs}

    def kid_dist(pr):
        d = [0.0] * nlook
        for a in pr[0]:
            for b in pr[1]:
                d[lookf(a, b)] += 0.25
        return d

    obs_list = list(itertools.combinations_with_replacement(range(nlook), nk))
    table = {}          # key -> list of (pair index, joint, conditional)
    for ip, pr in enumerate(pairs):
        kd = kid_dist(pr)
        for obs in obs_list:
            c = Counter(obs)
            coef = factorial(nk); prob = 1.0
            for lk, cn in c.items():
                coef //= factorial(cn); prob *= kd[lk] ** cn
            prob *= coef
            if prob == 0:
                continue
            key = (obs, tuple(sorted([lookf(*pr[0]), lookf(*pr[1])]))) if see_parents else obs
            table.setdefault(key, []).append((ip, pp[pr] * prob, prob))
    acc = 0.0
    hit_by_pair = np.zeros(len(pairs))
    best = {}
    n_tie = 0
    ties = []
    for key, lst in table.items():
        m = max(v[1] for v in lst)
        cand = [v for v in lst if v[1] >= m * (1 - 1e-12)]
        if len(cand) > 1:
            n_tie += 1
            ties.append(dict(obs=list(key) if not see_parents else [list(key[0]), list(key[1])],
                             pairs=[c[0] for c in cand], chosen=cand[0][0], joint=m))
        b = cand[-1] if tie_last else cand[0]
        best[key] = b[0]
        acc += b[1]
        hit_by_pair[b[0]] += b[2]
    return dict(acc=acc, pairs=pairs, prior=[pp[p] for p in pairs], hit_by_pair=hit_by_pair.tolist(), best=best,
                n_keys=len(table), n_tie_keys=n_tie, ties=ties)


def pair_name(pr):
    return "".join(NAME3[a] for a in pr[0]) + "×" + "".join(NAME3[a] for a in pr[1])


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("field_check", fc["all_equal"], round(time.time() - t0, 1))

    # ---- 数え上げ ----
    E = {}
    curve = []
    for name, rs in RULESETS.items():
        args = (rs["types"], rs["freqs"], rs["lookf"], rs["nlook"])
        E[name] = dict(label=rs["label"],
                       kids4=enumerate_guess(*args, nk=4)["acc"],
                       kids4_see_parents=enumerate_guess(*args, nk=4, see_parents=True)["acc"])
        for nk in range(1, 9):
            curve.append(dict(ruleset=name, kids=nk, acc=enumerate_guess(*args, nk=nk)["acc"],
                              acc_see_parents=enumerate_guess(*args, nk=nk, see_parents=True)["acc"]))
    for name in RULESETS:
        E[name]["by_kids"] = [c["acc"] for c in curve if c["ruleset"] == name]
        E[name]["by_kids_see_parents"] = [c["acc_see_parents"] for c in curve if c["ruleset"] == name]
    r3 = RULESETS["three"]
    T = enumerate_guess(r3["types"], r3["freqs"], r3["lookf"], r3["nlook"], nk=4)
    n_pairs = len(T["pairs"])
    per_pair = [dict(pair=pair_name(p), prior=T["prior"][i], hit=T["hit_by_pair"][i],
                     n_black_parents=int(sum(0 in g for g in p))) for i, p in enumerate(T["pairs"])]
    # 黒を持つ親の数ごとの当たる割合（組の割合で重みづけ）
    by_black = []
    for nb in (0, 1, 2):
        rows = [r for r in per_pair if r["n_black_parents"] == nb]
        w = sum(r["prior"] for r in rows)
        by_black.append(dict(n_black_parents=nb, n_pairs=len(rows), prior_share=w,
                             acc=sum(r["prior"] * r["hit"] for r in rows) / w))
    # 並んだ組の選び方を「数え上げの順で後の組」に変えたとき（レビューで足した確かめ）
    TL = enumerate_guess(r3["types"], r3["freqs"], r3["lookf"], r3["nlook"], nk=4, tie_last=True)
    per_pair_last = [dict(pair=pair_name(p), prior=TL["prior"][i], hit=TL["hit_by_pair"][i],
                          n_black_parents=int(sum(0 in g for g in p))) for i, p in enumerate(TL["pairs"])]
    by_black_last = []
    for nb in (0, 1, 2):
        rows = [r for r in per_pair_last if r["n_black_parents"] == nb]
        w = sum(r["prior"] for r in rows)
        by_black_last.append(dict(n_black_parents=nb, n_pairs=len(rows), prior_share=w,
                                  acc=sum(r["prior"] * r["hit"] for r in rows) / w))
    tie_last_check = dict(acc=TL["acc"], by_black=by_black_last,
                          per_pair_changed=[dict(pair=a["pair"], hit_first=a["hit"], hit_last=b["hit"])
                                            for a, b in zip(per_pair, per_pair_last) if abs(a["hit"] - b["hit"]) > 1e-12])
    print("enumerate", round(time.time() - t0, 1))

    # ---- シミュレーション（確かめ） ----
    rng = np.random.default_rng(SEED)
    fr = make_freqs(k_types={0: 3})
    u0 = rng.random((N_SIM, 2, N_TRAITS, 2))
    par = wild(u0, fr)                                   # (N, 2匹, 4特徴, 2)
    uk = rng.random((N_SIM, 4, N_TRAITS, 2))
    GA = np.broadcast_to(par[:, 0][:, None], (N_SIM, 4, N_TRAITS, 2))
    GB = np.broadcast_to(par[:, 1][:, None], (N_SIM, 4, N_TRAITS, 2))
    kid = cross(GA, GB, uk)[:, :, 0, :]                  # 色だけ (N, 4, 2)
    lk_tab = np.array([[look3(a, b) for b in range(3)] for a in range(3)])
    kl = lk_tab[kid[..., 0], kid[..., 1]]                # (N, 4)
    cnt = np.stack([(kl == v).sum(1) for v in range(4)], 1)
    key_id = cnt[:, 0] * 125 + cnt[:, 1] * 25 + cnt[:, 2] * 5 + cnt[:, 3]
    best_arr = np.full(625, -1)
    for obs, ip in T["best"].items():
        c = Counter(obs)
        best_arr[c[0] * 125 + c[1] * 25 + c[2] * 5 + c[3]] = ip
    gts = [(a, b) for a in range(3) for b in range(a, 3)]
    gidx = np.full((3, 3), -1)
    for i, (a, b) in enumerate(gts):
        gidx[a, b] = i; gidx[b, a] = i
    pidx = np.full((6, 6), -1)
    for i, (x, y) in enumerate(T["pairs"]):
        pidx[gts.index(x), gts.index(y)] = i; pidx[gts.index(y), gts.index(x)] = i
    ga = gidx[par[:, 0, 0, 0], par[:, 0, 0, 1]]; gb = gidx[par[:, 1, 0, 0], par[:, 1, 0, 1]]
    true_pair = pidx[ga, gb]
    guess = best_arr[key_id]
    sim_acc = float((guess == true_pair).mean())
    sim_info = dict(n=N_SIM, acc=sim_acc, acc_minus_enum_point=100 * (sim_acc - T["acc"]),
                    se_point=float(100 * np.sqrt(T["acc"] * (1 - T["acc"]) / N_SIM)),
                    share_black_alleles=float((par[:, :, 0, :] == 0).mean()), unseen_keys=int((guess < 0).sum()))
    print("sim", round(time.time() - t0, 1))

    main_ = dict(three_kids4=E["three"]["kids4"], three_kids4_see_parents=E["three"]["kids4_see_parents"],
                 dom_equal=E["dom_equal"]["kids4"], blend=E["blend"]["kids4"], dom_common=E["dom_common"]["kids4"],
                 three_kids1=E["three"]["by_kids"][0], three_kids8=E["three"]["by_kids"][7],
                 n_pairs_three=n_pairs, n_obs_keys_three=T["n_keys"], n_tie_keys_three=T["n_tie_keys"],
                 tie_groups_three=[dict(kid_looks="・".join("黒赤桃白"[v] for v in t["obs"]),
                                        pairs=[pair_name(T["pairs"][i]) for i in t["pairs"]],
                                        chosen=pair_name(T["pairs"][t["chosen"]]), joint=t["joint"]) for t in T["ties"]],
                 diff_point_dom_equal_minus_three=100 * (E["dom_equal"]["kids4"] - E["three"]["kids4"]),
                 diff_point_blend_minus_three=100 * (E["blend"]["kids4"] - E["three"]["kids4"]))
    out = {"field_check": fc, "main": main_, "rulesets": E, "three_per_pair": per_pair, "three_by_black_parents": by_black,
           "three_tie_last_check": tie_last_check,
           "sim": sim_info}
    with open(RES / "a2516_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            ks = list(rows[0].keys()); w = csv.writer(f, lineterminator="\n"); w.writerow(ks)
            for x in rows:
                w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])
    wcsv(RES / "rulesets.csv", [dict(ruleset=k, label=v["label"], kids4=v["kids4"], kids4_see_parents=v["kids4_see_parents"])
                                for k, v in E.items()])
    wcsv(RES / "by_kids.csv", curve)
    wcsv(DATA / "three_per_pair.csv", per_pair)

    # ---- 図1：決まりごとの当たる割合（子4匹） ----
    order = ["three", "dom_common", "dom_equal", "blend"]
    labs = ["印3種\n（黒が強い、\n赤と白は混ざる）", "2種で強い・弱い\n（弱い印0.25、\n共通の場）", "2種で強い・弱い\n（1/2ずつ）", "2種で混ざる\n（1/2ずつ）"]
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(4); w = 0.36
    a1 = [100 * E[k]["kids4"] for k in order]; a2 = [100 * E[k]["kids4_see_parents"] for k in order]
    ax.bar(x - w / 2, a1, w, color=[ORANGE, BLUE, BLUE, BLUE], label="子4匹の見た目だけ（濃い色）")
    ax.bar(x + w / 2, a2, w, color=LIGHT, label="親2匹の見た目も見える")
    for i in range(4):
        ax.text(x[i] - w / 2, a1[i] + 1.2, f"{a1[i]:.2f}%", ha="center", fontsize=9)
        ax.text(x[i] + w / 2, a2[i] + 1.2, f"{a2[i]:.2f}%", ha="center", fontsize=8.5, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9); ax.set_ylim(0, 112)
    ax.set_ylabel("親2匹の印の組を言い当てる割合（%）")
    ax.set_title("子4匹の見た目から親の印の組を言い当てる割合（数え上げ）", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2516_rulesets.png", SRC + "。濃い色は子の見た目だけ、薄い色は親の見た目も見える場合", y=-0.03)

    # ---- 図2：子の数を変える ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ks = np.arange(1, 9)
    for k, col, mk in [("three", ORANGE, "o"), ("dom_common", BLUE, "s"), ("dom_equal", GREEN, "^"), ("blend", INK, "D")]:
        ax.plot(ks, 100 * np.array(E[k]["by_kids"]), marker=mk, color=col, ms=5, label=RULESETS[k]["label"])
    for i in (0, 3, 7):
        v = 100 * E["three"]["by_kids"][i]
        ax.text(ks[i], v - 6, f"{v:.2f}%", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(ks); ax.set_xlabel("見た子の数"); ax.set_ylabel("言い当てる割合（%）"); ax.set_ylim(0, 100)
    ax.set_title("子を増やすと当たりやすくなる。印3種は子5匹まで、4つの決まりでいちばん低い", fontsize=12)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "a2516_by_kids.png", SRC + "。子の見た目だけから言い当てる（数え上げ）", y=-0.03)

    # ---- 図3：印3種、本当の組ごとの当たる割合 ----
    srt = sorted(range(n_pairs), key=lambda i: (per_pair[i]["n_black_parents"], -per_pair[i]["hit"]))
    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    yy = np.arange(n_pairs)
    colmap = {0: BLUE, 1: GREEN, 2: ORANGE}
    hv = [100 * per_pair[i]["hit"] for i in srt]
    ax.barh(yy, hv, color=[colmap[per_pair[i]["n_black_parents"]] for i in srt])
    for j, i in enumerate(srt):
        ax.text(hv[j] + 1, yy[j], f"{hv[j]:.1f}%（組の割合 {100 * per_pair[i]['prior']:.2f}%）", va="center", fontsize=7.8)
    ax.set_yticks(yy); ax.set_yticklabels([per_pair[i]["pair"] for i in srt], fontsize=8.5); ax.invert_yaxis()
    ax.set_xlim(0, 135); ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("その組だったときに言い当てる割合（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=colmap[0], label="黒を持つ親 0匹"), Patch(color=colmap[1], label="黒を持つ親 1匹"),
                       Patch(color=colmap[2], label="黒を持つ親 2匹")], frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("印3種：本当の組ごとの言い当てる割合（子4匹）", fontsize=12)
    save(fig, "a2516_per_pair.png", SRC + "。組の割合は野生の2匹がその組になる割合。いちばんありそうな組が並ぶときは数え上げの順で先の組を選んだ", y=-0.02)

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
