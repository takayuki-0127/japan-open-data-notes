"""2513 遊ぶ人1,000人の記録で珍しい特徴が出た割合を数えると、出た人ほど続けて遊ぶ分で、本当の4分の1よりどれだけ高く見えるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の決まり：色が（強・弱）の親どうしの子は、1匹ごとに1/4 で珍しい見た目になる。
1,000人がそれぞれ1回に4匹の掛け合わせを10回まで続ける。その回に珍しい子が1匹でも出たら次も続ける割合0.95、
出なかったら0.80。「記録」＝10回目まで続けた人の40匹の記録。数える量＝記録のうち珍しい子の割合。
1,000人の組を1,000組（場面の種2513。乱数は 珍しいか（1,000×1,000×10×4）→ 続けるか（1,000×1,000×10）の順）。
確かめ：出なかったあとに続ける割合を0.60〜0.95 に変える、全員の全部の記録を合わせた割合、1人ごとの割合の平均。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, KIDS, q_inv, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2513）"
SEED = 2513
SETS, PLAYERS, ROUNDS = 1000, 1000, 10
P_RARE = 0.25
GO_HIT, GO_MISS = 0.95, 0.80
MISS_SWEEP = (0.60, 0.70, 0.80, 0.90, 0.95)
CHUNK = 100


def draw():
    """珍しい子の数（組×人×回、int8）と、続けるかの一様乱数（組×人×回）。引く順番は 珍しいか → 続けるか"""
    rng = np.random.default_rng(SEED)
    cnt = np.empty((SETS, PLAYERS, ROUNDS), np.int8)
    for s in range(0, SETS, CHUNK):
        cnt[s:s + CHUNK] = (rng.random((CHUNK, PLAYERS, ROUNDS, KIDS)) < P_RARE).sum(-1)
    cont = np.empty((SETS, PLAYERS, ROUNDS))
    for s in range(0, SETS, CHUNK):
        cont[s:s + CHUNK] = rng.random((CHUNK, PLAYERS, ROUNDS))
    return cnt, cont


def play(cnt, cont, go_hit, go_miss):
    """回ごとに遊んだか（組×人×回）。k 回目のあと、その回に出たら go_hit、出なかったら go_miss で続ける"""
    go = np.where(cnt > 0, cont < go_hit, cont < go_miss)
    played = np.ones(cnt.shape, bool)
    for k in range(1, ROUNDS):
        played[:, :, k] = played[:, :, k - 1] & go[:, :, k - 1]
    return played


def measure(cnt, played):
    fin = played[:, :, -1]
    n_fin = fin.sum(1)
    rare_fin = (cnt * fin[..., None]).sum((1, 2))
    surv = rare_fin / (KIDS * ROUNDS * np.maximum(n_fin, 1))
    allrec = (cnt * played).sum((1, 2)) / (KIDS * played.sum((1, 2)))
    per = ((cnt * played).sum(2) / (KIDS * played.sum(2))).mean(1)
    return fin, n_fin, surv, allrec, per


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("field_check", fc["all_equal"], round(time.time() - t0, 1))

    cnt, cont = draw()
    played = play(cnt, cont, GO_HIT, GO_MISS)
    fin, n_fin, surv, allrec, per = measure(cnt, played)
    # 10回目まで続けた人の記録を回ごとに分ける（1,000組をまとめて）
    by_round = (cnt * fin[..., None]).sum((0, 1)) / (KIDS * fin.sum())
    # 遊んだ回の数の分かれ方（全組）
    n_rounds = played.sum(2)
    rounds_dist = [float((n_rounds == k).mean()) for k in range(1, ROUNDS + 1)]
    # 遊んだ回の数ごとの、その人の記録の珍しい割合（全組まとめて）
    rare_tot = (cnt * played).sum(2)
    share_by_len = [float(rare_tot[n_rounds == k].sum() / (KIDS * k * (n_rounds == k).sum())) for k in range(1, ROUNDS + 1)]
    kid_share = float(cnt.mean() / KIDS)

    main_ = dict(
        players=PLAYERS, sets=SETS, rounds=ROUNDS, kids=KIDS, p_rare=P_RARE, go_hit=GO_HIT, go_miss=GO_MISS,
        formula_true_share=P_RARE, sim_kid_share_all_draws=kid_share,
        survivors_mean=float(n_fin.mean()), survivors_min=int(n_fin.min()), survivors_max=int(n_fin.max()),
        surv_share_mean=float(surv.mean()), surv_share_set1=float(surv[0]),
        surv_share_q05=float(q_inv(surv, 0.05)), surv_share_q95=float(q_inv(surv, 0.95)),
        surv_share_min=float(surv.min()), surv_share_max=float(surv.max()),
        surv_sets_above_quarter_pct=float(100 * (surv > P_RARE).mean()),
        diff_point=float(100 * (surv.mean() - P_RARE)), ratio=float(surv.mean() / P_RARE),
        all_records_share=float(allrec.mean()), per_player_mean=float(per.mean()),
        per_player_mean_diff_point=float(100 * (per.mean() - P_RARE)),
        surv_by_round=[float(v) for v in by_round],
        surv_rounds_1_9=float((cnt * fin[..., None])[:, :, :9].sum() / (KIDS * 9 * fin.sum())),
        surv_round_10=float(by_round[-1]),
        rounds_played_dist=rounds_dist, share_by_rounds_played=share_by_len,
    )
    print("main", round(time.time() - t0, 1))

    sweep = []
    for gm in MISS_SWEEP:
        if gm == GO_MISS:
            s_, nf, al, pp = surv, n_fin, allrec, per
        else:
            pl = play(cnt, cont, GO_HIT, gm)
            _, nf, s_, al, pp = measure(cnt, pl)
            del pl
        sweep.append(dict(go_hit=GO_HIT, go_miss=gm, survivors_mean=float(nf.mean()), surv_share_mean=float(s_.mean()),
                          diff_point=float(100 * (s_.mean() - P_RARE)), ratio=float(s_.mean() / P_RARE),
                          surv_share_q05=float(q_inv(s_, 0.05)), surv_share_q95=float(q_inv(s_, 0.95)),
                          all_records_share=float(al.mean()), per_player_mean=float(pp.mean())))
    print("sweep", round(time.time() - t0, 1))

    out = {"field_check": fc, "main": main_, "robust_go_miss": sweep}
    with open(RES / "a2513_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            ks = list(rows[0].keys()); w = csv.writer(f, lineterminator="\n"); w.writerow(ks)
            for x in rows:
                w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])
    wcsv(RES / "robust_go_miss.csv", sweep)
    wcsv(RES / "by_round_survivors.csv",
         [dict(round=k + 1, survivors_rare_share=float(by_round[k]), share_players_played_k_rounds=rounds_dist[k],
               rare_share_players_played_k_rounds=share_by_len[k]) for k in range(ROUNDS)])
    wcsv(DATA / "sets_1000.csv",
         [dict(set=i + 1, survivors=int(n_fin[i]), survivors_rare_share=float(surv[i]), all_records_share=float(allrec[i]),
               per_player_mean=float(per[i])) for i in range(SETS)])

    # ---- 図1：数え方ごとの珍しい子の割合 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    lab = ["本当の割合\n（1匹ごとに1/4）", "全員の全部の記録\nを合わせる", "10回目まで続けた人\nの記録だけ", "1人ごとの割合\nの平均"]
    v = [100 * P_RARE, 100 * main_["all_records_share"], 100 * main_["surv_share_mean"], 100 * main_["per_player_mean"]]
    cols = [GRAY, BLUE, ORANGE, GREEN]
    ax.bar(range(4), v, color=cols, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.4, f"{vv:.2f}%", ha="center", fontsize=10)
    ax.axhline(25, color=INK, lw=0.8, ls="--")
    ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5)
    ax.set_ylim(0, 31); ax.set_ylabel("記録のうち珍しい子の割合（%）")
    ax.set_title("同じ1,000人の記録でも、どの記録を数えるかで割合が変わる（1,000組の平均）", fontsize=11.5)
    save(fig, "a2513_ways_to_count.png", SRC + "。出たら0.95・出なかったら0.80で続ける、10回まで", y=-0.03)

    # ---- 図2：1,000組の、続けた人の記録の割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(0.245, 0.2805, 0.0015)
    ax.hist(surv, bins=bins, color=ORANGE, alpha=0.85, edgecolor="white")
    ax.axvline(0.25, color=INK, ls="--", lw=1); ax.text(0.2503, ax.get_ylim()[1] * 0.92, "本当の割合 25%", fontsize=9)
    ax.axvline(surv.mean(), color=BLUE, lw=1.2)
    ax.annotate(f"平均 {100 * surv.mean():.2f}%", xy=(surv.mean(), ax.get_ylim()[1] * 0.78), xytext=(surv.mean() + 0.0045, ax.get_ylim()[1] * 0.78),
                fontsize=9, color=BLUE, va="center", arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.set_xticks(np.arange(0.245, 0.281, 0.005)); ax.set_xticklabels([f"{100 * t:.1f}" for t in np.arange(0.245, 0.281, 0.005)])
    ax.set_xlabel("10回目まで続けた人の記録のうち珍しい子の割合（%）"); ax.set_ylabel("組の数（1,000組）")
    ax.set_title("1,000組のどれでも、続けた人の記録は25%より高く出た", fontsize=12)
    save(fig, "a2513_sets_hist.png", SRC, y=-0.03)

    # ---- 図3：続けた人の記録を回ごとに分ける ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(1, ROUNDS + 1)
    ax.bar(x, 100 * by_round, color=[ORANGE] * 9 + [BLUE], width=0.65)
    for i, vv in enumerate(by_round):
        ax.text(x[i], 100 * vv + 0.3, f"{100 * vv:.2f}", ha="center", fontsize=8.5)
    ax.axhline(25, color=INK, ls="--", lw=0.8)
    ax.set_xticks(x); ax.set_xlabel("何回目の掛け合わせか"); ax.set_ylim(0, 31)
    ax.set_ylabel("珍しい子の割合（%）")
    ax.set_title("続けた人の記録：続けるかを決めた1〜9回目だけが高く、10回目は25%ほど", fontsize=11.5)
    save(fig, "a2513_by_round.png", SRC + "。10回目まで続けた人（1,000組まとめて）", y=-0.03)

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
