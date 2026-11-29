"""1574 同じ所属のチームを別の山に分ける決まりで、山ごとの強さの合計の偏りは大きくなるか小さくなるか（勝ち抜き戦）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK
from knockout import play_bracket, true_rank

SEED = 1574
N = 20000
T = 16
TOTAL_SD = 0.6
SRC = "出典：架空の大会（作成者が乱数で作成、seed 1574）"


def make_strength(n, between_sd, rng):
    within_sd = np.sqrt(TOTAL_SD ** 2 - between_sd ** 2)
    m = rng.normal(0.0, between_sd, size=(n, 4)) if between_sd > 0 else np.zeros((n, 4))
    e = rng.normal(0.0, within_sd, size=(n, T))
    return np.repeat(m, 4, axis=1) + e  # チーム 4k〜4k+3 が所属 k


def make_slots(n, method, rng):
    if method == "draw":
        return np.argsort(rng.random((n, T)), axis=1)
    # 所属を分ける：各所属の4チームを4つの山に1チームずつ、山の中の4枠はくじ
    slots = np.empty((n, T), dtype=int)
    rows = np.arange(n)
    sec_of = np.empty((n, T), dtype=int)
    for k in range(4):
        sec_of[:, 4 * k:4 * k + 4] = np.argsort(rng.random((n, 4)), axis=1)
    for q in range(4):
        members = np.argsort(np.where(sec_of == q, 0, 1) + rng.random((n, T)) * 0.5, axis=1)[:, :4]  # 山 q の4チーム（順はくじ）
        slots[:, 4 * q:4 * q + 4] = members
    return slots


def run(between_sd, method, n, rng):
    strength = make_strength(n, between_sd, rng)
    slots = make_slots(n, method, rng)
    rows = np.arange(n)[:, None]
    st = strength[rows, slots]  # 枠の順の強さ
    sec_sum = st.reshape(n, 4, 4).sum(axis=2)
    rank = true_rank(strength)
    rk = rank[rows, slots].reshape(n, 4, 4)
    top4_per_sec = (rk <= 4).sum(axis=2)
    rounds = play_bracket(slots, strength, rng)
    same_aff_early = np.zeros(n)
    for r in range(2):
        a, b, w, played = rounds[r]
        same_aff_early += ((a // 4) == (b // 4)).sum(axis=1)
    champ = rounds[3][2][:, 0]
    sf = rounds[1][2]
    best = np.argmax(strength, axis=1)
    sec_of_best = np.argmax((slots == best[:, None]).reshape(n, 4, 4).any(axis=2), axis=1)
    best_sec_others = sec_sum[np.arange(n), sec_of_best] - strength[np.arange(n), best]
    sd_sec = sec_sum.std(axis=1)
    rng_sec = sec_sum.max(axis=1) - sec_sum.min(axis=1)
    return dict(strength=strength, slots=slots, sec_sum=sec_sum, sd_sec=sd_sec, range_sec=rng_sec,
                top4_2plus=(top4_per_sec.max(axis=1) >= 2), top4_3plus=(top4_per_sec.max(axis=1) >= 3),
                same_aff_early=same_aff_early, champ_best=(champ == best),
                top4_in_sf=(rank[rows, sf] <= 4).sum(axis=1), best_sec_others=best_sec_others,
                sec_sum_raw_sd=sec_sum.ravel().std(), rounds=rounds)


def summary(r):
    return dict(sec_sum_sd_mean=round(float(r["sd_sec"].mean()), 4),
                sec_sum_var_mean=round(float((r["sd_sec"] ** 2).mean()), 4),
                sec_sum_range_mean=round(float(r["range_sec"].mean()), 4),
                sec_range_over_2_pct=round(float((r["range_sec"] > 2.0).mean()) * 100, 2),
                top4_2plus_same_sec_pct=round(float(r["top4_2plus"].mean()) * 100, 2),
                top4_3plus_same_sec_pct=round(float(r["top4_3plus"].mean()) * 100, 2),
                same_aff_matches_before_sf=round(float(r["same_aff_early"].mean()), 4),
                best_wins_pct=round(float(r["champ_best"].mean()) * 100, 2),
                top4_in_sf_mean=round(float(r["top4_in_sf"].mean()), 4),
                best_sec_others_mean=round(float(r["best_sec_others"].mean()), 4))


def main():
    rng = np.random.default_rng(SEED)
    base = {"くじ": run(0.3, "draw", N, rng), "所属を分ける": run(0.3, "split", N, rng)}
    summ = {k: summary(v) for k, v in base.items()}
    tab = pd.DataFrame([dict(method=k, **v) for k, v in summ.items()])
    tab.to_csv(RES / "base_compare.csv", index=False)

    # 確かめ：所属の平均の標準偏差（全体は0.6のまま）
    rob = []
    for b in [0.0, 0.15, 0.3, 0.45]:
        for label, meth in [("くじ", "draw"), ("所属を分ける", "split")]:
            rr = run(b, meth, N, rng)
            rob.append(dict(between_sd=b, within_sd=round(float(np.sqrt(TOTAL_SD ** 2 - b ** 2)), 4), method=label, **summary(rr)))
    rob = pd.DataFrame(rob)
    rob.to_csv(RES / "robust.csv", index=False)

    # data：最初の200大会の枠と強さ
    k = 200
    r = base["所属を分ける"]; d0 = base["くじ"]
    rows = []
    for label, rr in [("くじ", d0), ("所属を分ける", r)]:
        for t in range(k):
            for s in range(T):
                tm = rr["slots"][t, s]
                rows.append(dict(method=label, tournament=t + 1, slot=s + 1, section=s // 4 + 1, team=tm + 1,
                                 affiliation="ABCD"[tm // 4], strength=round(float(rr["strength"][t, tm]), 4)))
    pd.DataFrame(rows).to_csv(DATA / "first200_tournaments.csv", index=False)

    dsd = summ["くじ"]["sec_sum_sd_mean"]; ssd = summ["所属を分ける"]["sec_sum_sd_mean"]
    main_json = dict(seed=SEED, tournaments=N, n_teams=T, total_sd=TOTAL_SD, between_sd=0.3,
                     within_sd=round(float(np.sqrt(0.36 - 0.09)), 4), base=summ,
                     sd_ratio_split_over_draw=round(ssd / dsd, 4),
                     range_ratio_split_over_draw=round(summ["所属を分ける"]["sec_sum_range_mean"] / summ["くじ"]["sec_sum_range_mean"], 4),
                     formula_var_split=round(3 * (0.36 - 0.09), 4), formula_var_no_affiliation=round(3 * 0.36, 4),
                     top4_2plus_formula_pct_draw=round((1 - (12 / 15) * (8 / 14) * (4 / 13)) * 100, 2),
                     sec_sum_sd_all_draw=round(float(d0["sec_sum_raw_sd"]), 4),
                     sec_sum_sd_all_split=round(float(r["sec_sum_raw_sd"]), 4))
    (RES / "a1574_main.json").write_text(json.dumps(main_json, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：大会ごとの「いちばん強い山といちばん弱い山の合計の差」の分布
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bins = np.linspace(0, 6, 61)
    for label, c in [("くじ", GRAY), ("所属を分ける", ORANGE)]:
        h, _ = np.histogram(base[label]["range_sec"], bins=bins)
        ax.step(bins[:-1], h / N * 100, where="post", color=c, lw=2,
                label=f"{label}（平均 {summ[label]['sec_sum_range_mean']}）")
    ax.set_xlabel("いちばん強い山といちばん弱い山の、強さの合計の差"); ax.set_ylabel("大会の割合（%、0.1きざみ）")
    ax.set_ylim(0, None); ax.legend(frameon=False)
    ax.set_title("山ごとの強さの合計の差（所属の平均の標準偏差0.3）")
    save(fig, "a1574_range_hist.png", SRC + "　各2万大会")

    # 図2：主な物差しの比べ
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    items = [("sec_sum_sd_mean", "山ごとの合計の標準偏差（平均）", ""),
             ("top4_2plus_same_sec_pct", "本当の上位4のうち2チーム以上が\n同じ山に入った大会（%）", "%"),
             ("same_aff_matches_before_sf", "準決勝の前に同じ所属どうしが\n当たった試合（1大会あたり）", "")]
    for ax, (col, ttl, u) in zip(axes, items):
        v = [summ["くじ"][col], summ["所属を分ける"][col]]
        ax.bar([0, 1], v, 0.6, color=[GRAY, ORANGE])
        for i, vv in enumerate(v):
            ax.text(i, vv, f"{vv}{u}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["くじ", "所属を分ける"]); ax.set_title(ttl, fontsize=10)
        ax.set_ylim(0, max(v) * 1.2 if max(v) > 0 else 1)
    fig.suptitle("くじと「同じ所属は別の山」の比べ", fontsize=13, y=1.04)
    save(fig, "a1574_compare.png", SRC + "　各2万大会")

    # 図3：確かめ（所属の平均の標準偏差）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    bs = [0.0, 0.15, 0.3, 0.45]
    for ax, col, ttl in zip(axes, ["sec_sum_sd_mean", "top4_2plus_same_sec_pct"],
                            ["山ごとの合計の標準偏差（平均）", "上位4のうち2チーム以上が同じ山（%）"]):
        for j, (label, c) in enumerate([("くじ", GRAY), ("所属を分ける", ORANGE)]):
            s = rob[rob["method"] == label]
            ax.bar(np.arange(4) + (j - 0.5) * 0.36, s[col], 0.36, color=c, label=label)
        ax.set_xticks(range(4)); ax.set_xticklabels([str(b) for b in bs]); ax.set_xlabel("所属の平均の標準偏差（全体は0.6）")
        ax.set_title(ttl, fontsize=11); ax.set_ylim(0, rob[col].max() * 1.3)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("確かめ：所属の中で強さが似る度合いを変えて", fontsize=13, y=1.03)
    save(fig, "a1574_robust.png", SRC + "　各2万大会")

    print(json.dumps(main_json, ensure_ascii=False, indent=1)); print(rob.to_string())


if __name__ == "__main__":
    main()
