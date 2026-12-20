"""2297 見直しのない場合と比べて、勝ち負けが入れかわる試合は90試合のうち何試合なのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン）で、既定の見直しの決まり（1試合1チーム2回まで・q≥0.5・
当たっても回数は減る・見直す人1人）を当てた結果と、見直しなし（scores(F)）の結果を、同じ場で比べる。
結果はホームから見た勝ち・引き分け・負けの3つ。本当の判定どおり（scores(F, F["wrong"])）の結果とも比べる。
確かめ：回数3回、当たれば回数が残る、q の線0.7、場の種 229701〜229705（200シーズン）。
この場面は場面の乱数を使わない（場面の種2297は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, scores, field_check, q_inv, FIELD_EXPECTED, N_GAMES,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2297
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（乱数 seed 2289、1,000シーズン）"
LAB = {-1: "負け", 0: "引き分け", 1: "勝ち"}


def outcome(sh, sa):
    return np.sign(sh - sa).astype(np.int64)


def count_field(seed=common.FIELD_SEED, seasons=common.SEASONS, rule=None, keep_season=False):
    """場を作り、見直しなし・あり・本当の判定どおりの結果を比べてシーズンごとに数える"""
    rule = rule or {}
    per = {k: [] for k in ("changed", "flipped", "diff_none", "diff_with", "fixed_res", "broken_res")}
    mat = np.zeros((3, 3), dtype=np.int64)      # 行：見直しなし、列：見直しあり（負け・引き分け・勝ち）
    acc = dict(games=0, chal=0, over=0, home_win_none=0, home_win_with=0, home_win_true=0,
               draw_none=0, draw_with=0, draw_true=0)
    for F in iter_field(seed=seed, seasons=seasons):
        R = review(F, **rule)
        r0 = outcome(*scores(F)); r1 = outcome(*scores(F, R["over"])); rt = outcome(*scores(F, F["wrong"]))
        s = F["season"] - F["season"].min()
        ns = int(s.max()) + 1
        def per_season(mask):
            return np.bincount(s, weights=mask.astype(float), minlength=ns)
        per["changed"].append(per_season(r0 != r1))
        per["flipped"].append(per_season(r0 * r1 == -1))
        per["diff_none"].append(per_season(r0 != rt))
        per["diff_with"].append(per_season(r1 != rt))
        per["fixed_res"].append(per_season((r0 != rt) & (r1 == rt)))
        per["broken_res"].append(per_season((r0 == rt) & (r1 != rt)))
        np.add.at(mat, (r0 + 1, r1 + 1), 1)
        acc["games"] += len(r0); acc["chal"] += int(R["chal"].sum()); acc["over"] += int(R["over"].sum())
        for nm, r in (("none", r0), ("with", r1), ("true", rt)):
            acc[f"home_win_{nm}"] += int((r == 1).sum()); acc[f"draw_{nm}"] += int((r == 0).sum())
    per = {k: np.concatenate(v) for k, v in per.items()}
    n = acc["games"]
    out = {"seasons": len(per["changed"]), "games": n,
           "mean_chal_per_game": acc["chal"] / n, "mean_over_per_game": acc["over"] / n}
    for k, v in per.items():
        out[f"{k}_per_season"] = float(v.mean())
    out["changed_per_season_q10"] = float(q_inv(per["changed"], 0.1))
    out["changed_per_season_q90"] = float(q_inv(per["changed"], 0.9))
    out["flipped_per_season_q10"] = float(q_inv(per["flipped"], 0.1))
    out["flipped_per_season_q90"] = float(q_inv(per["flipped"], 0.9))
    out["changed_share_of_games"] = float(per["changed"].sum() / n)
    out["flipped_share_of_games"] = float(per["flipped"].sum() / n)
    out["seasons_no_change_pct"] = float(100 * np.mean(per["changed"] == 0))
    out["seasons_no_flip_pct"] = float(100 * np.mean(per["flipped"] == 0))
    for nm in ("none", "with", "true"):
        out[f"home_win_{nm}"] = acc[f"home_win_{nm}"] / n
        out[f"draw_{nm}"] = acc[f"draw_{nm}"] / n
    out["transition_none_to_with"] = {f"{LAB[i - 1]}→{LAB[j - 1]}": int(mat[i, j]) for i in range(3) for j in range(3)}
    if keep_season:
        return out, per
    return out


def main():
    t0 = time.time()
    got = field_check()
    res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    main_out, per = count_field(keep_season=True)
    res["main"] = main_out
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [dict(variant="既定（2回まで・q≥0.5、主な比べ）", seed=2289, seasons=1000, **{k: main_out[k] for k in (
        "changed_per_season", "flipped_per_season", "diff_none_per_season", "diff_with_per_season", "mean_chal_per_game")})]
    for name, rule in [("回数3回", dict(limit=3)), ("当たれば回数が残る", dict(keep_on_success=True)),
                       ("q の線0.7", dict(threshold=0.7))]:
        o = count_field(rule=rule)
        rob.append(dict(variant=name, seed=2289, seasons=1000, **{k: o[k] for k in rob[0] if k not in ("variant", "seed", "seasons")}))
        print(name, round(time.time() - t0, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        o = count_field(seed=sd, seasons=200)
        rob.append(dict(variant=f"場の種{sd}（200シーズン）", seed=sd, seasons=200,
                        **{kk: o[kk] for kk in rob[0] if kk not in ("variant", "seed", "seasons")}))
        print(sd, round(time.time() - t0, 1))
    res["robust"] = rob
    seeds = [r for r in rob if r["seasons"] == 200]
    res["robust_seed_range"] = {"changed_min": min(r["changed_per_season"] for r in seeds),
                                "changed_max": max(r["changed_per_season"] for r in seeds),
                                "flipped_min": min(r["flipped_per_season"] for r in seeds),
                                "flipped_max": max(r["flipped_per_season"] for r in seeds)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "season_counts.csv", "w", encoding="utf-8") as f:
        f.write("season,changed,flipped,diff_none,diff_with,fixed_res,broken_res\n")
        for i in range(len(per["changed"])):
            f.write(f"{i + 1}," + ",".join(str(int(per[k][i])) for k in
                                           ("changed", "flipped", "diff_none", "diff_with", "fixed_res", "broken_res")) + "\n")
    tr = main_out["transition_none_to_with"]
    with open(DATA / "transition.csv", "w", encoding="utf-8") as f:
        f.write("none,with,games\n")
        for k, v in tr.items():
            a, b = k.split("→"); f.write(f"{a},{b},{v}\n")

    # ---- 図1：1シーズンで結果が変わる試合の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mx = int(max(per["changed"].max(), per["flipped"].max()))
    xs = np.arange(0, mx + 1)
    hc = np.bincount(per["changed"].astype(int), minlength=mx + 1)
    hf = np.bincount(per["flipped"].astype(int), minlength=mx + 1)
    ax.bar(xs - 0.2, hc, width=0.4, color=BLUE, label=f"結果が変わった（平均{main_out['changed_per_season']:.3f}試合）")
    ax.bar(xs + 0.2, hf, width=0.4, color=ORANGE, label=f"うち勝ちと負けが入れかわった（平均{main_out['flipped_per_season']:.3f}試合）")
    ax.set_xticks(xs); ax.set_xlabel("1シーズン（90試合）のうちの試合の数"); ax.set_ylabel("シーズンの数（1,000シーズン）")
    ax.set_title("見直しあり・なしで結果が変わる試合の数")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_changed_per_season.png", SRC)

    # ---- 図2：本当の判定どおりの結果と違う試合 ----
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    v = [main_out["diff_none_per_season"], main_out["diff_with_per_season"]]
    ax.bar([0, 1], v, color=[GRAY, BLUE], width=0.55)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.15, f"{vv:.3f}試合", ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["見直しなし", "見直しあり（既定）"])
    ax.set_ylim(0, max(v) * 1.28); ax.set_ylabel("1シーズンあたりの試合の数")
    ax.set_title("本当の判定どおりの結果と違う試合（1シーズン90試合）")
    ax.text(0.5, max(v) * 1.2, f"見直しで本当の結果に戻った {main_out['fixed_res_per_season']:.3f}試合、"
            f"本当の結果から外れた {main_out['broken_res_per_season']:.3f}試合", ha="center", fontsize=9, color=INK)
    save(fig, f"a{NO}_diff_from_true.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = [r["variant"].replace("（200シーズン）", "\n（200シーズン）").replace("（2回まで・q≥0.5、主な比べ）", "\n（主な比べ）")
             for r in rob]
    y = np.arange(len(rob))[::-1]
    ax.barh(y + 0.2, [r["changed_per_season"] for r in rob], height=0.4, color=BLUE, label="結果が変わった")
    ax.barh(y - 0.2, [r["flipped_per_season"] for r in rob], height=0.4, color=ORANGE, label="勝ちと負けが入れかわった")
    for yy, r in zip(y, rob):
        ax.text(r["changed_per_season"] + 0.05, yy + 0.2, f"{r['changed_per_season']:.3f}", va="center", fontsize=8)
        ax.text(r["flipped_per_season"] + 0.05, yy - 0.2, f"{r['flipped_per_season']:.3f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("1シーズン（90試合）あたりの試合の数"); ax.set_xlim(0, max(r["changed_per_season"] for r in rob) * 1.18)
    ax.set_title("見直しなしと比べて結果が変わる試合（置き方を変えた確かめ）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, f"a{NO}_checks.png", SRC)
    res_time = round(time.time() - t0, 1)
    print("done", res_time)


if __name__ == "__main__":
    main()
