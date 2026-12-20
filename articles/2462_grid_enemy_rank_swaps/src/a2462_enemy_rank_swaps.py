"""2462 歩数で近い順に並べた20の敵の順位は、まっすぐの距離で並べた順位と何組入れかわるのか？（マス目の距離）

企画139の共通の場（場の種2457）の敵の組1,000組（自分のマス(0,0)からまっすぐの距離15以内の708マスから20マス）を使う。
入れかわる組：20の敵の190組のうち、歩数の大小とまっすぐの距離の大小が逆の組（どちらかが同じ値の組は入れない）。
歩数だけ同じ組（まっすぐの距離は違う）は別に数える。主は r8（斜めも1歩）、r4・r8h も並べる。
確かめ（場面の種2462。引く順番は下の robust() のとおり）：
  候補をまっすぐの距離10・20以内にする、20の敵を10・40にする、ふさいだ盤（共通の場の p＝0.2、すり抜けない）で近い順に広げた歩数で並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, enemy_positions, enemy_candidates, euclid, steps_open, discordant_pairs, square_offsets,
                    free_cells, pick_starts, grid_steps, field_check, q_inv, FIELD_EXPECTED, BOARD, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SCENE_SEED = 2462
SRC = "出典：作成者が置いた架空のデータ（記事2462、企画139の共通の場）"
RULES = ("r8", "r4", "r8h")
NAME = {"r4": "縦横4方向（r4）", "r8": "斜めも1歩（r8）", "r8h": "斜めを1.5歩（r8h）"}


def summ(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def count_rule(ex, ey, rule):
    e = euclid(ex, ey)
    disc, tie = discordant_pairs(steps_open(ex, ey, rule), e)
    k = ex.shape[1]
    npair = k * (k - 1) // 2
    # どちらも同じ（歩数もまっすぐの距離も同じ）組
    i, j = np.triu_indices(k, 1)
    s = steps_open(ex, ey, rule)
    both = ((s[:, i] == s[:, j]) & (np.abs(e[:, i] - e[:, j]) <= 1e-9)).sum(axis=1)
    return {"n_pairs_per_set": npair, "disc": summ(disc), "tie_steps_only": summ(tie), "tie_both": summ(both),
            "disc_share_pct": float(100 * disc.mean() / npair), "sets_disc0_pct": float(100 * np.mean(disc == 0))}, disc, tie


def candidates(R):
    dx, dy = square_offsets(R)
    e = euclid(dx, dy)
    keep = (e <= R + 1e-9) & (e > 0)
    return dx[keep], dy[keep]


def draw_sets(rng, R, k, n=1000):
    cx, cy = candidates(R)
    idx = np.stack([rng.choice(len(cx), k, replace=False) for _ in range(n)])
    return cx[idx], cy[idx], len(cx)


def blocked_rank(rng, u, perm, k=20, R=15, rules=("r8", "r4")):
    """ふさいだ盤（共通の場、p＝0.2、すり抜けない）：1,000か所の出発のマスごとに、
    まっすぐの距離 R 以内で出発のマスから届く通れるマス（出発のマスを除く。並びは y の小さい順、同じ y では x の小さい順）から
    k マスを重なりなしで選ぶ（rng.choice。出発のマスの順＝盤1の1か所目から）。近い順に広げた歩数とまっすぐの距離の順を比べる。
    届くマスが k に足りない出発のマスは外す（そのときは乱数を引かない）"""
    free = free_cells(u)
    st = pick_starts(free, perm)
    B, K = st.shape
    W = BOARD
    yy, xx = np.mgrid[0:W, 0:W]
    dists = {r: grid_steps(free, st, r, "none") for r in rules}
    picks = []
    ncand = []
    used = []
    for b in range(B):
        for kk in range(K):
            sy, sx = st[b, kk] // W, st[b, kk] % W
            e = np.hypot(xx - sx, yy - sy)
            ok = (e <= R + 1e-9) & (e > 0) & np.isfinite(dists[rules[0]][b, kk])
            fl = np.flatnonzero(ok.ravel())
            ncand.append(len(fl))
            if len(fl) < k:                       # 届くマスが k に足りない出発のマスは外す（乱数も引かない）
                continue
            picks.append(fl[rng.choice(len(fl), k, replace=False)])
            used.append(b * K + kk)
    picks = np.array(picks)                       # (使った出発のマスの数, k) 平らな番号
    st_flat = st.ravel()[used]
    ex = (picks % W) - (st_flat % W)[:, None]
    ey = (picks // W) - (st_flat // W)[:, None]
    e = euclid(ex, ey)
    out = {"n_candidates": summ(ncand), "n_starts": B * K, "n_used": len(used),
           "n_excluded": B * K - len(used), "excluded_n_candidates": [int(c) for c in ncand if c < k]}
    for r in rules:
        d = dists[r].reshape(B * K, -1)[used]
        sb = np.take_along_axis(d, picks, axis=1)
        disc_b, tie_b = discordant_pairs(sb, e)
        disc_o, tie_o = discordant_pairs(steps_open(ex, ey, r), e)
        npair = k * (k - 1) // 2
        out[r] = {"blocked": {"disc": summ(disc_b), "tie_steps_only": summ(tie_b),
                              "disc_share_pct": float(100 * disc_b.mean() / npair)},
                  "open_same_enemies": {"disc": summ(disc_o), "tie_steps_only": summ(tie_o)}}
    del dists
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    u, perm, eidx = make_field()
    ex, ey = enemy_positions(eidx)
    main_res = {}
    per_set = {}
    for r in RULES:
        main_res[r], disc, tie = count_rule(ex, ey, r)
        per_set[r] = (disc, tie)
    main_res["n_sets"] = int(ex.shape[0]); main_res["n_enemies"] = int(ex.shape[1])
    main_res["n_candidates"] = int(len(enemy_candidates()[0]))
    # 組1の20の敵（E01〜E20 は組の中の選んだ順）
    e1 = euclid(ex[0], ey[0])
    main_res["set1"] = [{"id": f"E{k + 1:02d}", "dx": int(ex[0, k]), "dy": int(ey[0, k]), "euclid": float(e1[k]),
                         "r8": float(steps_open(ex[0, k], ey[0, k], "r8")), "r4": float(steps_open(ex[0, k], ey[0, k], "r4")),
                         "r8h": float(steps_open(ex[0, k], ey[0, k], "r8h"))} for k in range(ex.shape[1])]
    main_res["set1_disc"] = {r: int(per_set[r][0][0]) for r in RULES}
    main_res["set1_tie"] = {r: int(per_set[r][1][0]) for r in RULES}
    out["main"] = main_res
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ（場面の種2462：候補10以内1,000組→候補20以内1,000組→10の敵1,000組→40の敵1,000組→ふさいだ盤の敵） ----
    rng = np.random.default_rng(SCENE_SEED)
    rob = []
    for name, R, k in (("候補をまっすぐの距離10以内", 10, 20), ("候補をまっすぐの距離20以内", 20, 20),
                       ("敵を10", 15, 10), ("敵を40", 15, 40)):
        x, y, nc = draw_sets(rng, R, k)
        row = {"variant": name, "R": R, "k": k, "n_candidates": nc, "n_pairs_per_set": k * (k - 1) // 2}
        for r in RULES:
            res, _, _ = count_rule(x, y, r)
            row[r] = res
        rob.append(row)
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))
    out["blocked"] = blocked_rank(rng, u, perm)
    print("blocked", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2462_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,R,k,n_candidates,n_pairs_per_set,rule,disc_mean,disc_q10,disc_q90,disc_share_pct,tie_steps_only_mean\n")
        rows = [{"variant": "共通の場（主）", "R": 15, "k": 20, "n_candidates": main_res["n_candidates"], "n_pairs_per_set": 190,
                 **{r: main_res[r] for r in RULES}}] + rob
        for row in rows:
            for r in RULES:
                m = row[r]
                f.write(f"{row['variant']},{row['R']},{row['k']},{row['n_candidates']},{row['n_pairs_per_set']},{r},"
                        f"{m['disc']['mean']:.6f},{m['disc']['q10']:.0f},{m['disc']['q90']:.0f},{m['disc_share_pct']:.6f},"
                        f"{m['tie_steps_only']['mean']:.6f}\n")
    with open(DATA / "disc_per_set.csv", "w", encoding="utf-8") as f:
        f.write("set,disc_r8,tie_r8,disc_r4,tie_r4,disc_r8h,tie_r8h\n")
        for s in range(ex.shape[0]):
            f.write(f"{s + 1}," + ",".join(f"{int(per_set[r][0][s])},{int(per_set[r][1][s])}" for r in RULES) + "\n")
    with open(DATA / "set1_enemies.csv", "w", encoding="utf-8") as f:
        f.write("id,dx,dy,euclid,r8,r4,r8h\n")
        for e in main_res["set1"]:
            f.write(f"{e['id']},{e['dx']},{e['dy']},{e['euclid']:.6f},{e['r8']:.1f},{e['r4']:.1f},{e['r8h']:.1f}\n")

    # ---- 図1：1組ごとの入れかわる組の数（1,000組） ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    bins = np.arange(-0.5, 41.5, 1)
    for ax, r, c in zip(axes, RULES, (ORANGE, BLUE, GREEN)):
        d = per_set[r][0]
        ax.hist(d, bins=bins, color=c)
        ax.axvline(d.mean(), color=INK, lw=1, ls="--")
        ax.text(d.mean() + 0.8, ax.get_ylim()[1] * 0.9 if ax.get_ylim()[1] > 1 else 1, f"平均{d.mean():.3f}組", fontsize=9, color=INK)
        ax.set_title(NAME[r], fontsize=11)
        ax.set_xlabel("190組のうち順が逆の組の数")
        ax.set_xlim(-1, 41)
    axes[0].set_ylabel("組の数（1,000組のうち）")
    fig.suptitle("歩数とまっすぐの距離で、20の敵の順が逆になる組の数（敵の組1,000組）", fontsize=12)
    fig.tight_layout()
    save(fig, "a2462_disc_hist.png", SRC, y=-0.01)

    # ---- 図2：組1の20の敵（まっすぐの距離と r8 の歩数） ----
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    xs = np.array([e["euclid"] for e in main_res["set1"]]); ys = np.array([e["r8"] for e in main_res["set1"]])
    ax.scatter(xs, ys, color=ORANGE, zorder=3)
    seen = {}
    for k in np.lexsort((xs, ys)):               # 同じ歩数の敵は、まっすぐの距離の順に上・右と交互に名前を置く
        n = seen.get(ys[k], 0); seen[ys[k]] = n + 1
        name = main_res["set1"][k]["id"]
        if name == "E19":                         # すぐ右に E12 があるので下に置く（組1だけの置き方）
            off, ha = (0, -13), "center"
        else:
            off, ha = ((0, 7), "center") if n % 2 == 0 else ((6, -3), "left")
        ax.annotate(name, (xs[k], ys[k]), textcoords="offset points", xytext=off, ha=ha, fontsize=7.5, color=INK)
    lo = 0
    ax.plot([lo, 16], [lo, 16], color=GRAY, lw=0.8, ls=":")
    ax.text(12.2, 12.9, "歩数＝まっすぐの距離", fontsize=8, color=GRAY, rotation=33)
    ax.set_xlim(0, 16); ax.set_ylim(0, 16)
    ax.set_xlabel("まっすぐの距離（マス）")
    ax.set_ylabel("斜めも1歩（r8）の歩数")
    ax.set_title(f"敵の組1：順が逆の組 {main_res['set1_disc']['r8']}、歩数だけ同じ組 {main_res['set1_tie']['r8']}（190組のうち）",
                 fontsize=11)
    save(fig, "a2462_set1_scatter.png", SRC, y=-0.02)

    # ---- 図3：置き方を変えた確かめ（r8 の190組あたりの割合） ----
    labels = ["共通の場\n（候補15以内・20の敵）", "候補10以内", "候補20以内", "敵10", "敵40", "ふさいだ盤\n（近い順に広げた歩数）"]
    vals_r8 = [main_res["r8"]["disc_share_pct"]] + [row["r8"]["disc_share_pct"] for row in rob] + \
              [out["blocked"]["r8"]["blocked"]["disc_share_pct"]]
    vals_r4 = [main_res["r4"]["disc_share_pct"]] + [row["r4"]["disc_share_pct"] for row in rob] + \
              [out["blocked"]["r4"]["blocked"]["disc_share_pct"]]
    vals_r8h = [main_res["r8h"]["disc_share_pct"]] + [row["r8h"]["disc_share_pct"] for row in rob] + [np.nan]
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    x = np.arange(len(labels)); w = 0.27
    for off, vals, c, r in ((-w, vals_r8, ORANGE, "r8"), (0, vals_r4, BLUE, "r4"), (w, vals_r8h, GREEN, "r8h")):
        ax.bar(x + off, vals, w, color=c, label=NAME[r])
        for xi, v in zip(x + off, vals):
            if np.isfinite(v):
                ax.text(xi, v + 0.15, f"{v:.1f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("順が逆の組の割合（%、1組の平均）")
    ax.set_ylim(0, max(np.nanmax(vals_r8), np.nanmax(vals_r4)) * 1.3)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    ax.set_title("置き方を変えた確かめ：順が逆の組の割合（r8h はふさいだ盤では数えていない）", fontsize=11.5)
    ax.text(x[-1] + w, 0.3, "数えて\nいない", ha="center", fontsize=7, color=GRAY)
    save(fig, "a2462_robust.png", SRC, y=-0.02)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
