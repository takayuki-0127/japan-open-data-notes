"""1364 直列につないだ2台のラインの効率を、1台ずつの効率の掛け算で見込むと、間の置き場の大きさしだいで、実際に作れる数からどれだけずれるのか？（架空のデータ）

作成者が置いた架空の工場の直列のライン（成形機→置き場→包装機）。
1分を1刻みとし、どの台も動いていれば1分に1個作る（速さの率と良品の率は100%に置くので、効率は稼働の率と同じ）。
台ごとの停止：止まる確率 f（1分ごと）と、止まっている1分ごとに直る確率 1/m（m＝1回の停止の平均の分）。
  基本：成形機 1台の効率0.90・停止の平均10分、包装機 0.85・20分。（確かめの96通りも、ラインと1台ずつは同じ乱数の列）
止まり方は2通り：(1) 動いている間だけ止まる（材料待ち・置き場待ちの間は止まらない）(2) 待っている間も止まる（時間で止まる）。
置き場の大きさ C：1・2・5・10・20・50・100・200・500・1,000個（1分に1個なので何分ぶんかと同じ）。始めは半分入っている。
  止まり方が同じなら、置き場の大きさが違っても同じ乱数の列を使う。
1台ずつの効率：同じ乱数で、置き場がいくらでもあり材料も切れない（待ちがない）ときに、その台が動いた割合。
見込み：1台ずつの効率の掛け算。実際：ラインの作った個数÷（計画した時間×1分1個）。
1通りを 8時間×600日＝288,000分 続けて動かす。
確かめ：台の数 2・3 × 1台の効率（どの台も同じ）0.8・0.9・0.95 × 停止の平均 5・30分 × 置き場 1・10・50・200個 × 止まり方2通り の96通り（各300日）。seed 1364
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1364
SRC = "架空の工場の直列のライン（作成者が置いた停止の起き方からの乱数、seed 1364）"
DAY = 480
BUFS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
A_BASE = [0.90, 0.85]
M_BASE = [10, 20]
DAYS_BASE, DAYS_GRID = 600, 300
NAMES = ["成形機", "包装機"]


def r(x, d=4):
    return round(float(x), d)


def fr(a, m):
    return (1 - a) / (a * m)


def simulate(f, rep, cap, tb, T, rng, reps=1, free=False):
    """f, rep: (B, K)。cap, tb: (B,)。free=True なら待ちのない1台ずつの動き"""
    B, K = f.shape
    down = np.zeros((B, K), bool)
    buf = np.repeat((cap // 2)[:, None], max(K - 1, 1), axis=1).astype(np.int64)[:, :K - 1]
    worked = np.zeros((B, K), np.int64)
    starved = np.zeros((B, K), np.int64)
    blocked = np.zeros((B, K), np.int64)
    ones = np.ones(B, bool)
    daily = np.zeros((B, T // DAY), np.int64)
    CH = 480
    for t0 in range(0, T, CH):
        U = rng.random((CH, B // reps, K, 2))
        if reps > 1:
            U = np.concatenate([U] * reps, axis=1)
        for t in range(CH):
            u = U[t]
            up = ~down
            if free:
                work = up
            else:
                work = np.zeros((B, K), bool)
                for i in range(K - 1, -1, -1):
                    has_in = ones if i == 0 else buf[:, i - 1] > 0
                    has_sp = ones if i == K - 1 else buf[:, i] < cap
                    w = up[:, i] & has_in & has_sp
                    if i > 0:
                        buf[:, i - 1] -= w
                    if i < K - 1:
                        buf[:, i] += w
                    starved[:, i] += up[:, i] & ~has_in
                    blocked[:, i] += up[:, i] & has_in & ~has_sp
                    work[:, i] = w
            worked += work
            daily[:, (t0 + t) // DAY] += work[:, K - 1]
            base = np.where(tb[:, None], up, work)
            fails = base & (u[..., 0] < f)
            repairs = down & (u[..., 1] < rep)
            down = (down & ~repairs) | fails
    return worked, starved, blocked, daily


def main():
    t0 = time.time()
    T = DAYS_BASE * DAY
    rows = []
    days_cols = {"day": np.arange(1, DAYS_BASE + 1)}
    for bi, tbv in enumerate([False, True]):
        rng = np.random.default_rng(SEED + bi)
        nb = len(BUFS)
        f = np.tile([fr(a, m) for a, m in zip(A_BASE, M_BASE)], (nb, 1))
        rep = np.tile([1 / m for m in M_BASE], (nb, 1))
        cap = np.array(BUFS)
        tb = np.full(nb, tbv)
        wk, st, bl, dl = simulate(f, rep, cap, tb, T, rng, reps=nb)
        for i, c in enumerate(BUFS):
            days_cols[f"{'time' if tbv else 'run'}_buf{c}"] = dl[i]
        rng = np.random.default_rng(SEED + bi)
        wf, _, _, _ = simulate(f[:1], rep[:1], cap[:1], tb[:1], T, rng, free=True)  # 同じ乱数の列で待ちのない1台ずつ
        alone = wf[0] / T
        for i, c in enumerate(BUFS):
            actual = wk[i, 1] / T
            own = wk[i] / (T - st[i] - bl[i])
            allw = wk[i] / T
            rows.append({"stops_while_waiting": int(tbv), "buffer": c,
                         "alone_eff_molding": r(alone[0]), "alone_eff_packing": r(alone[1]),
                         "product_alone_pct": r(100 * alone.prod(), 2), "min_alone_pct": r(100 * alone.min(), 2),
                         "actual_pct": r(100 * actual, 2),
                         "actual_minus_product_pts": r(100 * (actual - alone.prod()), 2),
                         "actual_over_product": r(actual / alone.prod()),
                         "product_own_only_inline_pct": r(100 * own.prod(), 2),
                         "product_all_waits_inline_pct": r(100 * allw.prod(), 2),
                         "starved_packing_pct": r(100 * st[i, 1] / T, 2), "blocked_molding_pct": r(100 * bl[i, 0] / T, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "base_buffers.csv", index=False)
    pd.DataFrame(days_cols).to_csv(DATA / "base_daily_line_output.csv", index=False)

    def pick(tbv, c, col):
        return df[(df.stops_while_waiting == tbv) & (df.buffer == c)][col].iloc[0]

    base = {}
    for tbv, key in [(0, "stops_while_running"), (1, "stops_while_waiting")]:
        sub = df[df.stops_while_waiting == tbv]
        base[key] = {"alone_eff": [pick(tbv, 1, "alone_eff_molding"), pick(tbv, 1, "alone_eff_packing")],
                     "product_alone_pct": pick(tbv, 1, "product_alone_pct"), "min_alone_pct": pick(tbv, 1, "min_alone_pct"),
                     "actual_pct": {str(c): pick(tbv, c, "actual_pct") for c in BUFS},
                     "actual_minus_product_pts": {str(c): pick(tbv, c, "actual_minus_product_pts") for c in BUFS},
                     "gap_closed_share_pct": {str(c): r(100 * (pick(tbv, c, "actual_pct") - pick(tbv, c, "product_alone_pct"))
                                                       / (pick(tbv, c, "min_alone_pct") - pick(tbv, c, "product_alone_pct")), 1) for c in BUFS},
                     "product_all_waits_inline_pct": {str(c): pick(tbv, c, "product_all_waits_inline_pct") for c in BUFS},
                     "product_own_only_inline_pct": {str(c): pick(tbv, c, "product_own_only_inline_pct") for c in BUFS},
                     "diff_range_pts": [r(sub.actual_minus_product_pts.min(), 2), r(sub.actual_minus_product_pts.max(), 2)]}

    # 確かめ：96通り
    grid = []
    for K in [2, 3]:
        rng = np.random.default_rng(SEED + 10 + K)
        cfg = [(a, m, c, tbv) for tbv in [False, True] for a in [0.8, 0.9, 0.95] for m in [5, 30] for c in [1, 10, 50, 200]]
        f = np.array([[fr(a, m)] * K for a, m, c, tbv in cfg])
        rep = np.array([[1 / m] * K for a, m, c, tbv in cfg])
        cap = np.array([c for a, m, c, tbv in cfg])
        tb = np.array([tbv for a, m, c, tbv in cfg])
        T2 = DAYS_GRID * DAY
        wk, st, bl, _ = simulate(f, rep, cap, tb, T2, rng)
        rng = np.random.default_rng(SEED + 10 + K)  # 同じ乱数の列
        wf, _, _, _ = simulate(f, rep, cap, tb, T2, rng, free=True)
        for i, (a, m, c, tbv) in enumerate(cfg):
            alone = wf[i] / T2
            actual = wk[i, K - 1] / T2
            grid.append({"machines": K, "own_eff_set": a, "stop_len_min": m, "buffer": c, "stops_while_waiting": int(tbv),
                         "product_alone_pct": r(100 * alone.prod(), 2), "min_alone_pct": r(100 * alone.min(), 2),
                         "actual_pct": r(100 * actual, 2), "actual_minus_product_pts": r(100 * (actual - alone.prod()), 2)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)
    gsum = {"diff_range_pts": [r(grid.actual_minus_product_pts.min(), 2), r(grid.actual_minus_product_pts.max(), 2)]}
    for K in [2, 3]:
        for c in [1, 10, 50, 200]:
            for tbv in [0, 1]:
                s = grid[(grid.machines == K) & (grid.buffer == c) & (grid.stops_while_waiting == tbv)].actual_minus_product_pts
                gsum[f"K{K}_buf{c}_tb{tbv}"] = [r(s.min(), 2), r(s.max(), 2)]
    gsum["n_actual_below_product_minus_1pt"] = int((grid.actual_minus_product_pts < -1).sum())
    gsum["n"] = len(grid)

    out = {"settings": {"machines": NAMES, "own_eff_set": A_BASE, "stop_len_min": M_BASE, "buffers": BUFS,
                        "days_base": DAYS_BASE, "days_grid": DAYS_GRID, "seed": SEED},
           "base": base, "grid_summary": gsum}
    with open(RES / "a1364_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    # 図1：置き場の大きさと、実際・掛け算・小さい方
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    xs = np.arange(len(BUFS))
    b0 = base["stops_while_running"]; b1 = base["stops_while_waiting"]
    ax.plot(xs, [b0["actual_pct"][str(c)] for c in BUFS], marker="o", color=BLUE, label="実際（動いている間だけ止まる）")
    ax.plot(xs, [b1["actual_pct"][str(c)] for c in BUFS], marker="s", color=ORANGE, label="実際（待っている間も止まる）")
    ax.axhline(b0["product_alone_pct"], color=INK, lw=0.9, ls="--")
    ax.axhline(b0["min_alone_pct"], color=GRAY, lw=0.9, ls=":")
    ax.text(len(BUFS) - 1, b0["product_alone_pct"] - 0.25, f"1台ずつの効率の掛け算 {b0['product_alone_pct']:g}%（同）", ha="right", va="top", fontsize=8)
    ax.text(3.5, b0["min_alone_pct"] + 0.25, f"低い方の台の効率 {b0['min_alone_pct']:g}%（動いている間だけ止まる）", ha="center", va="bottom", fontsize=8, color=GRAY)
    for c in [1, 10, 100]:
        x0 = BUFS.index(c)
        ax.text(x0, b0["actual_pct"][str(c)] + 0.35, f"{b0['actual_pct'][str(c)]:g}", ha="center", fontsize=7.5, color=BLUE)
        ax.text(x0, b1["actual_pct"][str(c)] - 0.6, f"{b1['actual_pct'][str(c)]:g}", ha="center", fontsize=7.5, color=ORANGE)
    ax.set_xticks(xs, [f"{c:,}" for c in BUFS]); ax.set_xlabel("置き場の大きさ（個。1分に1個なので何分ぶんかと同じ）")
    ax.set_ylim(74, 87); ax.set_ylabel("ラインの効率（%）")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    ax.set_title("掛け算の見込みは、置き場が小さいときの値。置き場が大きいほど実際は上に離れる", fontsize=10.5)
    save(fig, "a1364_by_buffer.png", SRC + f"。成形機0.90・停止10分、包装機0.85・停止20分、8時間×{DAYS_BASE}日。縦軸は74%から", y=-0.05)

    # 図2：ずれ（実際−掛け算）のポイント（棒、0から）
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    w = 0.38
    v0 = [b0["actual_minus_product_pts"][str(c)] for c in BUFS]
    v1 = [b1["actual_minus_product_pts"][str(c)] for c in BUFS]
    ax.bar(xs - w / 2, v0, w, color=BLUE, label="動いている間だけ止まる")
    ax.bar(xs + w / 2, v1, w, color=ORANGE, label="待っている間も止まる")
    for x0, a1, a2 in zip(xs, v0, v1):
        ax.text(x0 - w / 2, max(a1, 0) + 0.12, f"{a1:g}", ha="center", fontsize=6.8, color=BLUE)
        ax.text(x0 + w / 2, max(a2, 0) + 0.12, f"{a2:g}", ha="center", fontsize=6.8, color=ORANGE)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axhline(b0["min_alone_pct"] - b0["product_alone_pct"], color=GRAY, lw=0.8, ls=":")
    ax.text(-0.4, b0["min_alone_pct"] - b0["product_alone_pct"] + 0.12, f"上限の目安（低い方の台−掛け算）{r(b0['min_alone_pct'] - b0['product_alone_pct'], 2):g}", fontsize=7.5, color=GRAY)
    ax.set_xticks(xs, [f"{c:,}" for c in BUFS]); ax.set_xlabel("置き場の大きさ（個）")
    ax.set_ylim(min(0, min(v1) - 0.5), 10); ax.set_ylabel("実際 − 掛け算の見込み（ポイント）")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.55))
    ax.set_title("置き場1個でも、止まり方しだいで実際は掛け算より多く作れる", fontsize=11)
    save(fig, "a1364_gap.png", SRC + "。実際と見込みの差", y=-0.05)

    # 図3：確かめ96通り（掛け算の見込みと実際）
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    cc = {1: LIGHT, 10: GREEN, 50: BLUE, 200: INK}
    for c in [1, 10, 50, 200]:
        for tbv, mk in [(0, "o"), (1, "x")]:
            s = grid[(grid.buffer == c) & (grid.stops_while_waiting == tbv)]
            ax.scatter(s.product_alone_pct, s.actual_pct, color=cc[c], marker=mk, s=26,
                       label=f"置き場{c}個・{'待つ間も止まる' if tbv else '動く間だけ止まる'}")
    ax.plot([45, 100], [45, 100], color=GRAY, lw=0.8, ls="--")
    ax.text(58, 55, "実際＝掛け算", fontsize=8, color=GRAY, rotation=45, ha="center")
    ax.set_xlim(45, 100); ax.set_ylim(45, 100)
    ax.set_xlabel("1台ずつの効率の掛け算（%）"); ax.set_ylabel("実際のラインの効率（%）")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title(f"96通りで、実際−掛け算は{gsum['diff_range_pts'][0]:g}〜{gsum['diff_range_pts'][1]:g}ポイント", fontsize=11)
    save(fig, "a1364_grid.png", SRC + f"。台の数2・3、効率0.8〜0.95、停止5・30分、各{DAYS_GRID}日", y=-0.03)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
