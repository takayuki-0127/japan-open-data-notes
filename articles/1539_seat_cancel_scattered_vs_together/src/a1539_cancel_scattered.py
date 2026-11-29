"""1539 取り消しで戻った席が飛び飛びに空くと、2人・4人の組はまとまって空いているときよりどれだけ座れないか
架空のホール（企画62 の共通の場）。seed 1539"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
import a1539_hall as hall

SEED = 1539
R_MAIN = 10000
R_GRID = 1000
SRC = "出典：架空のホール600席・1公演に来る人数は平均660人（作成者が置いた乱数、seed 1539）"
BUCKETS = [(0.0, 0.5, "前半（0〜50%）"), (0.5, 0.8, "50〜80%"), (0.8, 0.95, "80〜95%"),
           (0.95, 1.0, "95%〜最後の組の前"), (1.0, 1.01, "最後の組のあと")]


def run(world, seed=SEED, R=R_MAIN, cancel=0.05, persons=hall.BASE_PERSONS, keep_map=False):
    """world：N＝取り消しなし、S＝取り消した席がその場で戻る（飛び飛び）、
    C＝取り消した席が1か所にまとまって空いていると見なす（比べのための作り）"""
    rng = np.random.default_rng(seed)
    n, G = hall.draw_arrivals(rng, R, persons)
    K = G.shape[1]
    u = rng.random((R, K))
    v = rng.random((R, K))
    ks = np.arange(K)[None, :]
    flag = (u < cancel) & (G > 0)
    # 取り消す時点：買ったあと、売り出しの終わりまでのでたらめな時点（k 番目の組が来る直前。n は最後の組のあと）
    cstep = np.where(flag, ks + 1 + np.floor(v * (n[:, None] - ks)).astype(int), -1)
    fr_, fj_ = np.nonzero(cstep >= 0)
    fk_ = cstep[fr_, fj_]
    o_ = np.argsort(fk_, kind="stable")
    fr_, fj_, fk_ = fr_[o_], fj_[o_], fk_[o_]
    bounds = np.searchsorted(fk_, np.arange(K + 2))
    H = hall.Hall(R)
    ar = np.arange(R)
    bstart = np.full((R, K), -1)
    bpool = np.zeros((R, K), bool)
    pool = np.zeros(R)
    psum = np.zeros(R)
    retb = np.full((R, H.nseat), -1, dtype=np.int8)     # 戻った席の、戻った時期の区分（-1 は戻った席でない、または売れた）
    ret_cnt = np.zeros((R, len(BUCKETS)))
    fail = np.zeros((R, 5))
    fail_enough = np.zeros((R, 5))                        # 戻った空き席の数は人数以上あったのに座れなかった
    came = np.zeros((R, 5))
    ncan = np.zeros(R)
    cseats = np.zeros(R)
    for k in range(K + 1):
        if world != "N" and k > 0:
            rr, jj = fr_[bounds[k]:bounds[k + 1]], fj_[bounds[k]:bounds[k + 1]]
            if len(rr):
                gg = G[rr, jj]
                sold = (bstart[rr, jj] >= 0) | bpool[rr, jj]
                rr, jj, gg = rr[sold], jj[sold], gg[sold]
                np.add.at(ncan, rr, 1)
                np.add.at(cseats, rr, gg)
                frac = np.where(k >= n[rr], 1.0, k / np.maximum(n[rr], 1))
                bk = np.zeros(len(rr), dtype=np.int8)
                for i, (a, b, _) in enumerate(BUCKETS):
                    bk[(frac >= a) & (frac < b)] = i
                for g in range(1, 5):
                    m = gg == g
                    r_, j_, b_ = rr[m], jj[m], bk[m]
                    if world == "S":
                        st = bstart[r_, j_]
                        H.give_back(r_, st, g)
                        idx = st[:, None] + np.arange(g)
                        retb[r_[:, None], idx] = b_[:, None]
                        np.add.at(ret_cnt, (r_, b_), g)
                    else:
                        realm = bstart[r_, j_] >= 0
                        rr2 = r_[realm]
                        st = bstart[rr2, j_[realm]]
                        sc = H.score[st[:, None] + np.arange(g)].sum(1)
                        np.add.at(pool, rr2, g)
                        np.add.at(psum, rr2, sc)
                        rp = r_[~realm]
                        pm = psum[rp] / np.maximum(pool[rp], 1)
                        np.add.at(psum, rp, g * pm)
                        np.add.at(pool, rp, g)
        if k == K:
            break
        for g in range(1, 5):
            reps = ar[G[:, k] == g]
            if len(reps) == 0:
                continue
            has, st, mn = H.best(reps, g)
            came[reps, g] += 1
            if world == "C":
                pmean = psum[reps] / np.maximum(pool[reps], 1)
                usep = (pool[reps] >= g) & ((~has) | (pmean > mn))
                rp = reps[usep]
                pv = psum[rp] / pool[rp]
                psum[rp] -= g * pv
                pool[rp] -= g
                bpool[rp, k] = True
                h2 = has & ~usep
                H.take(reps[h2], st[h2], g)
                bstart[reps[h2], k] = st[h2]
                fm = ~(has | usep)
            else:
                H.take(reps[has], st[has], g)
                bstart[reps[has], k] = st[has]
                if world == "S":
                    idx = st[has][:, None] + np.arange(g)
                    retb[reps[has][:, None], idx] = -1
                    rf = reps[~has]
                    avail = ((retb[rf] >= 0) & (H.free[rf] == 1)).sum(1)
                    fail_enough[rf[avail >= g], g] += 1
                fm = ~has
            fail[reps[fm], g] += 1
    sold_seats = (H.free == 0).sum(1) - pool
    left_by_b = np.stack([((retb == i) & (H.free == 1)).sum(1) for i in range(len(BUCKETS))], 1)
    out = dict(sold=sold_seats, fail=fail, fail_enough=fail_enough, came=came, ncan=ncan, cseats=cseats,
               pool_left=pool, ret_cnt=ret_cnt, left_by_b=left_by_b)
    if keep_map:
        left = ((retb >= 0) & (H.free == 1)).sum(1)
        i0 = int(np.argmax(left >= 2))              # 戻った席が2席以上売れ残った公演のうち、いちばん番号の小さいもの
        out["map_i"] = i0
        out["map_free"] = H.free[i0].copy()
        out["map_ret"] = retb[i0].copy()
        out["share_left2"] = float((left >= 2).mean())
    return out


def r4(x):
    return float(round(float(x), 4))


def main():
    t0 = time.time()
    res = {w: run(w, keep_map=(w == "S")) for w in "NSC"}
    names = {"N": "取り消しなし", "S": "取り消した席がその場で戻る（飛び飛び）", "C": "戻った席がまとまって空いていると見なす"}
    rows = []
    for w in "NSC":
        o = res[w]
        f = o["fail"].mean(0)
        rows.append(dict(world=w, name=names[w], fill_rate_pct=r4(o["sold"].mean() / 6), sold_seats=r4(o["sold"].mean()),
                         unsold_seats=r4(600 - o["sold"].mean()), cancels=r4(o["ncan"].mean()), cancelled_seats=r4(o["cseats"].mean()),
                         fail_1=r4(f[1]), fail_2=r4(f[2]), fail_3=r4(f[3]), fail_4=r4(f[4]),
                         fail_2_4=r4(f[2] + f[4]), fail_persons=r4((o["fail"] * np.arange(5)).sum(1).mean()),
                         fail2_enough_returned=r4(o["fail_enough"].mean(0)[2]), fail4_enough_returned=r4(o["fail_enough"].mean(0)[4])))
    base = pd.DataFrame(rows)
    base.to_csv(RES / "worlds_base.csv", index=False)

    S = res["S"]
    tim = []
    for i, (_, _, lab) in enumerate(BUCKETS):
        c = S["ret_cnt"][:, i].sum()
        l = S["left_by_b"][:, i].sum()
        tim.append(dict(bucket=lab, returned_seats_per_perf=r4(c / R_MAIN), left_unsold_per_perf=r4(l / R_MAIN),
                        resold_pct=r4(100 * (1 - l / c)) if c > 0 else None))
    tim = pd.DataFrame(tim)
    tim.to_csv(RES / "return_timing.csv", index=False)

    grid = []
    gi = 0
    for cancel in [0.02, 0.05, 0.10, 0.20]:
        for mult in [0.9, 1.1, 1.3]:
            gi += 1
            rr = {w: run(w, seed=SEED + 100 * gi, R=R_GRID, cancel=cancel, persons=600 * mult) for w in "SC"}
            fs, fc = rr["S"]["fail"].mean(0), rr["C"]["fail"].mean(0)
            grid.append(dict(cancel_pct=int(cancel * 100), demand_x_seats=mult, cancelled_seats=r4(rr["S"]["cseats"].mean()),
                             sold_S=r4(rr["S"]["sold"].mean()), sold_C=r4(rr["C"]["sold"].mean()),
                             sold_C_minus_S=r4(rr["C"]["sold"].mean() - rr["S"]["sold"].mean()),
                             fail2_S=r4(fs[2]), fail2_C=r4(fc[2]), fail4_S=r4(fs[4]), fail4_C=r4(fc[4]),
                             fail2_4_S_minus_C=r4(fs[2] + fs[4] - fc[2] - fc[4])))
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 1公演目の座席の様子（取り消しがその場で戻る置き方の、売り出しの終わり）
    fr, rt, i0 = S["map_free"], S["map_ret"], S["map_i"]
    sec = np.tile(np.array(["左"] * 8 + ["中"] * 14 + ["右"] * 8), 20)
    pd.DataFrame(dict(row=np.repeat(np.arange(1, 21), 30), seat=np.tile(np.arange(1, 31), 20), section=sec,
                      sold=(fr == 0).astype(int), returned_left_empty=((rt >= 0) & (fr == 1)).astype(int))).to_csv(DATA / "example_perf_seats_end.csv", index=False)

    b = base.set_index("world")
    main = dict(
        setting=dict(seats=600, rows=20, seats_per_row=30, sections=[8, 14, 8], group_share={"1": 0.25, "2": 0.45, "3": 0.10, "4": 0.20},
                     mean_persons=660, mean_groups=r4(660 / 2.25), cancel_share_of_sold_groups=0.05, repeats=R_MAIN, grid_repeats=R_GRID, seed=SEED),
        base=base.to_dict(orient="records"),
        compare=dict(
            sold_C_minus_S=r4(b.loc["C", "sold_seats"] - b.loc["S", "sold_seats"]),
            fail2_S_minus_C=r4(b.loc["S", "fail_2"] - b.loc["C", "fail_2"]),
            fail4_S_minus_C=r4(b.loc["S", "fail_4"] - b.loc["C", "fail_4"]),
            fail2_4_S_minus_C=r4(b.loc["S", "fail_2_4"] - b.loc["C", "fail_2_4"]),
            fail2_4_S_over_C=r4(b.loc["S", "fail_2_4"] / b.loc["C", "fail_2_4"]),
            sold_N_minus_S=r4(b.loc["N", "sold_seats"] - b.loc["S", "sold_seats"]),
            share_of_drop_from_scatter_pct=r4(100 * (b.loc["C", "sold_seats"] - b.loc["S", "sold_seats"]) / (b.loc["N", "sold_seats"] - b.loc["S", "sold_seats"])),
            fail2_enough_share_pct=r4(100 * b.loc["S", "fail2_enough_returned"] / b.loc["S", "fail_2"]),
            fail4_enough_share_pct=r4(100 * b.loc["S", "fail4_enough_returned"] / b.loc["S", "fail_4"]),
            returned_resold_pct_S=r4(100 * (1 - S["left_by_b"].sum() / S["ret_cnt"].sum())),
            pool_left_C=r4(res["C"]["pool_left"].mean()),
            share_perf_returned_left_ge2_pct=r4(100 * S["share_left2"]),
            example_perf_index=S["map_i"] + 1,
            example_perf_cancels=int(S["ncan"][S["map_i"]]), example_perf_cancelled_seats=int(S["cseats"][S["map_i"]]),
            example_perf_sold=int(S["sold"][S["map_i"]]),
        ),
        return_timing=tim.to_dict(orient="records"),
        grid_summary=dict(
            sold_C_minus_S_min=r4(grid.sold_C_minus_S.min()), sold_C_minus_S_max=r4(grid.sold_C_minus_S.max()),
            fail2_4_S_minus_C_min=r4(grid.fail2_4_S_minus_C.min()), fail2_4_S_minus_C_max=r4(grid.fail2_4_S_minus_C.max()),
            cancel20_demand13=grid[(grid.cancel_pct == 20) & (grid.demand_x_seats == 1.3)].to_dict(orient="records")[0],
        ),
    )
    (RES / "a1539_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：座席の様子
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for i in range(600):
        r, s = divmod(i, 30)
        x = s + (1 if s >= 8 else 0) + (1 if s >= 22 else 0)
        if fr[i] == 0:
            c, ec = LIGHT, "white"
        elif rt[i] >= 0:
            c, ec = ORANGE, INK
        else:
            c, ec = "white", GRAY
        ax.add_patch(plt.Rectangle((x, -r), 0.9, 0.9, facecolor=c, edgecolor=ec, lw=0.6))
    ax.set_xlim(-0.5, 32.5); ax.set_ylim(-20.3, 3.0); ax.axis("off")
    ax.text(16, 1.05, "（舞台の側）", ha="center", fontsize=9, color=INK)
    for x0, lab in [(4, "左（8席）"), (16, "中（14席）"), (28, "右（8席）")]:
        ax.text(x0, -20.15, lab, ha="center", va="top", fontsize=9, color=INK)
    ax.add_patch(plt.Rectangle((0.3, 2.0), 0.8, 0.6, facecolor=LIGHT, edgecolor="white", clip_on=False))
    ax.text(1.3, 2.3, "売れた席", va="center", fontsize=9)
    ax.add_patch(plt.Rectangle((6.3, 2.0), 0.8, 0.6, facecolor=ORANGE, edgecolor=INK, lw=0.6, clip_on=False))
    ax.text(7.3, 2.3, "取り消しで戻り、売れ残った席", va="center", fontsize=9)
    ax.add_patch(plt.Rectangle((19.3, 2.0), 0.8, 0.6, facecolor="white", edgecolor=GRAY, lw=0.6, clip_on=False))
    ax.text(20.3, 2.3, "一度も売れなかった席", va="center", fontsize=9)
    ax.set_title(f"戻った席が2席以上売れ残った公演の例（{i0 + 1}回目、取り消し{int(S['ncan'][i0])}組・{int(S['cseats'][i0])}席、売れた席{int(S['sold'][i0])}席）", pad=8, fontsize=11.5)
    save(fig, "a1539_seat_map.png", SRC)

    # 図2：座れずに帰った2人・4人の組
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["取り消しなし", "戻った席が\nその場で空く（飛び飛び）", "戻った席が\nまとまって空くと見なす"]
    x = np.arange(3)
    v2 = [b.loc[w, "fail_2"] for w in "NSC"]
    v4 = [b.loc[w, "fail_4"] for w in "NSC"]
    ax.bar(x - 0.18, v2, 0.34, color=BLUE, label="2人の組")
    ax.bar(x + 0.18, v4, 0.34, color=ORANGE, label="4人の組")
    for i in range(3):
        ax.text(x[i] - 0.18, v2[i] + 0.15, f"{v2[i]:.2f}", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, v4[i] + 0.15, f"{v4[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, max(v2) * 1.18); ax.set_ylabel("座れずに帰った組（1公演の平均）")
    ax.legend(frameon=False)
    ax.set_title("飛び飛びでも、まとまっていても、座れずに帰る組の数はほぼ同じ")
    save(fig, "a1539_fail_groups.png", SRC + "。1万回の平均")

    # 図3：戻った時期ごとの、売れ直した割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    tt = tim.dropna()
    ax.bar(np.arange(len(tt)), tt.resold_pct, color=BLUE, width=0.6)
    for i, vv in enumerate(tt.resold_pct):
        ax.text(i, vv + 1.5, f"{vv:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(tt))); ax.set_xticklabels([b_ if "あと" not in b_ else b_ + "\n（作りどおり0%）" for b_ in tt.bucket], fontsize=8.5)
    ax.set_ylim(0, 110); ax.set_ylabel("戻った席のうち、売れ直した割合（%）")
    ax.set_xlabel("席が戻った時期（その公演に来た組のうち、何%が来たあとか）")
    ax.set_title("戻った席が売れ残るのは、戻るのが遅いとき")
    save(fig, "a1539_resold_by_timing.png", SRC + "。取り消した席がその場で戻る置き方、1万回", y=-0.05)
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
