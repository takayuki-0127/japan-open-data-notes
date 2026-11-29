"""1363 停止の合計の時間が同じでも、短い停止がたびたび起きる台と、長い停止がたまに起きる台とでは、置き場をはさんだ直列のラインの作れる数はどれだけ違うのか？（架空のデータ）

作成者が置いた架空の工場の直列のライン（印刷機→置き場→包装機）。
1分を1刻みとし、どちらの台も動いていれば1分に1個作る（速さの率と良品の率は100%に置く）。
台ごとの停止：動いている1分ごとに確率 f で止まり、止まっている1分ごとに確率 1/m で直る（m＝1回の停止の平均の分）。
  1台だけで動かしたときの効率 a＝動く長さの平均÷（動く長さの平均＋m）。基本は2台とも a＝0.9（停止の合計は同じ）。
  短い停止がたびたび：m＝2分（動く長さの平均18分）。長い停止がたまに：m＝60分（同540分）。
組み合わせ：短・短／長・長／短（印刷機）・長（包装機）／長・短 の4通り。
置き場の大きさ C：1・5・10・20・50・100・200・500個（1分に1個なので、何分ぶんかと同じ）。始めは半分入っている。
  組み合わせが同じなら、置き場の大きさが違っても同じ乱数の列を使う（置き場の違いだけを比べるため）。
前の置き場が空なら包装機は材料待ち、置き場がいっぱいなら印刷機は置き場待ち。
1通りを 8時間×1,000日＝480,000分 続けて動かす（置き場の中身は日をまたいで持ち越す）。
確かめ：a 0.8・0.9・0.95 × 長い停止の長さ 30・60・120分 × 置き場 5・20・100個 の27通り（短い停止は2分、各400日、短・短と長・長）。seed 1363
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1363
SRC = "架空の工場の直列のライン（作成者が置いた停止の起き方からの乱数、seed 1363）"
K = 2
DAY = 480
SHORT, LONG = 2, 60
A0 = 0.9
BUFS = [1, 5, 10, 20, 50, 100, 200, 500]
PATS = [("SS", "短・短"), ("LL", "長・長"), ("SL", "短・長"), ("LS", "長・短")]
DAYS_BASE, DAYS_GRID = 1000, 400
MAIN_C = 20


def r(x, d=4):
    return round(float(x), d)


def simulate(f, rep, cap, T, rng, trace=None, reps=1):
    B = f.shape[0]
    down = np.zeros((B, K), bool)
    buf = (cap // 2).astype(np.int64).copy()
    worked = np.zeros((B, K), np.int64)
    downm = np.zeros((B, K), np.int64)
    starved = np.zeros(B, np.int64)
    blocked = np.zeros(B, np.int64)
    nstop = np.zeros((B, K), np.int64)
    daily = np.zeros((B, T // DAY), np.int64)
    tr = [] if trace is not None else None
    CH = 480
    for t0 in range(0, T, CH):
        U = rng.random((CH, B // reps, K, 2))
        if reps > 1:
            U = np.concatenate([U] * reps, axis=1)
        for t in range(CH):
            u = U[t]
            up = ~down
            downm += down
            has_in = buf > 0
            w2 = up[:, 1] & has_in
            buf -= w2
            has_sp = buf < cap
            w1 = up[:, 0] & has_sp
            buf += w1
            starved += up[:, 1] & ~has_in
            blocked += up[:, 0] & ~has_sp
            work = np.stack([w1, w2], axis=1)
            worked += work
            daily[:, (t0 + t) // DAY] += w2
            fails = work & (u[..., 0] < f)
            nstop += fails
            repairs = down & (u[..., 1] < rep)
            down = (down & ~repairs) | fails
            if tr is not None and t0 + t < trace[1]:
                tr.append(np.concatenate([buf[trace[0]], down[trace[0]].ravel(), w2[trace[0]]]))
    return dict(worked=worked, down=downm, starved=starved, blocked=blocked, nstop=nstop, daily=daily,
                trace=None if tr is None else np.array(tr))


def fr(a, m):
    return (1 - a) / (a * m)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    T = DAYS_BASE * DAY
    rows, f, rep, cap = [], [], [], []
    for c in BUFS:
        for code, lab in PATS:
            ms = [SHORT if ch == "S" else LONG for ch in code]
            f.append([fr(A0, m) for m in ms]); rep.append([1 / m for m in ms]); cap.append(c)
            rows.append({"buffer": c, "pattern": code, "pattern_ja": lab, "stop_len_print": ms[0], "stop_len_pack": ms[1]})
    f, rep, cap = np.array(f), np.array(rep), np.array(cap)
    idx_tr = [i for i, rw in enumerate(rows) if rw["buffer"] == MAIN_C and rw["pattern"] in ("SS", "LL")]
    S = simulate(f, rep, cap, T, rng, trace=(np.array(idx_tr), DAY * 20), reps=len(BUFS))
    for i, rw in enumerate(rows):
        out = S["worked"][i, 1]
        rw["line_out_per_day"] = r(out / DAYS_BASE, 2)
        rw["line_out_pct"] = r(100 * out / T, 2)
        rw["day_p10"] = r(np.percentile(S["daily"][i], 10), 1)
        rw["day_min"] = int(S["daily"][i].min())
        blk = S["daily"][i].reshape(20, -1).sum(axis=1) / (T / 20) * 100
        rw["line_out_pct_se"] = r(blk.std(ddof=1) / np.sqrt(20), 2)
        for j, nm in enumerate(["print", "pack"]):
            wait = S["blocked"][i] if j == 0 else S["starved"][i]
            rw[f"own_eff_{nm}_pct"] = r(100 * S["worked"][i, j] / (T - wait), 2)
            rw[f"stops_per_day_{nm}"] = r(S["nstop"][i, j] / DAYS_BASE, 2)
        rw["starved_pct"] = r(100 * S["starved"][i] / T, 2)
        rw["blocked_pct"] = r(100 * S["blocked"][i] / T, 2)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "base_patterns.csv", index=False)

    # 例の3日（置き場20個）の置き場の中身
    tr20 = S["trace"]
    # 最初の20日のうち、長・長の2台の止まっていた時間の合計がいちばん長い続きの3日を例にする
    dsum = (tr20[:, 4] + tr20[:, 5]).reshape(20, DAY).sum(axis=1)
    w3 = [dsum[d:d + 3].sum() for d in range(18)]
    d0 = int(np.argmax(w3))
    tr = tr20[d0 * DAY:(d0 + 3) * DAY]
    trdf = pd.DataFrame({"day": np.repeat(np.arange(d0 + 1, d0 + 4), DAY), "minute": np.arange(1, len(tr) + 1),
                         "buffer_SS": tr[:, 0], "buffer_LL": tr[:, 1],
                         "down_print_SS": tr[:, 2].astype(int), "down_pack_SS": tr[:, 3].astype(int),
                         "down_print_LL": tr[:, 4].astype(int), "down_pack_LL": tr[:, 5].astype(int),
                         "out_SS": tr[:, 6].astype(int), "out_LL": tr[:, 7].astype(int)})
    trdf.to_csv(DATA / "example_3days_buffer20.csv", index=False)

    def get(c, p, col):
        return df[(df.buffer == c) & (df.pattern == p)][col].iloc[0]

    main_tab = {}
    for c in BUFS:
        main_tab[str(c)] = {p: get(c, p, "line_out_pct") for p, _ in PATS}
        main_tab[str(c)]["SS_minus_LL_pts"] = r(get(c, "SS", "line_out_pct") - get(c, "LL", "line_out_pct"), 2)
        main_tab[str(c)]["SS_minus_LL_per_day"] = r(get(c, "SS", "line_out_per_day") - get(c, "LL", "line_out_per_day"), 2)
    own = df[["own_eff_print_pct", "own_eff_pack_pct"]].to_numpy()
    base = {"by_buffer_line_out_pct": main_tab,
            "main_buffer": MAIN_C,
            "main": {p: {"line_out_per_day": get(MAIN_C, p, "line_out_per_day"), "line_out_pct": get(MAIN_C, p, "line_out_pct"),
                         "day_p10": get(MAIN_C, p, "day_p10"), "line_out_pct_se": get(MAIN_C, p, "line_out_pct_se"), "own_eff_print_pct": get(MAIN_C, p, "own_eff_print_pct"),
                         "own_eff_pack_pct": get(MAIN_C, p, "own_eff_pack_pct"),
                         "stops_per_day_print": get(MAIN_C, p, "stops_per_day_print"),
                         "stops_per_day_pack": get(MAIN_C, p, "stops_per_day_pack")} for p, _ in PATS},
            "own_eff_range_all_pct": [r(own.min(), 2), r(own.max(), 2)],
            "product_pct": r(100 * A0 * A0, 2), "single_pct": r(100 * A0, 2),
            "example_days": [d0 + 1, d0 + 3],
            "example_days_line_out": {p: int(np.sum(trdf[f"out_{p}"])) for p in ["SS", "LL"]}}

    # 確かめ：27通り
    rng2 = np.random.default_rng(SEED + 1)
    T2 = DAYS_GRID * DAY
    gr, f2, rep2, cap2 = [], [], [], []
    for a in [0.8, 0.9, 0.95]:
        for ml in [30, 60, 120]:
            for c in [5, 20, 100]:
                for code in ["SS", "LL"]:
                    m = SHORT if code == "SS" else ml
                    f2.append([fr(a, m)] * 2); rep2.append([1 / m] * 2); cap2.append(c)
                    gr.append({"own_eff_set": a, "long_len": ml, "buffer": c, "pattern": code})
    S2 = simulate(np.array(f2), np.array(rep2), np.array(cap2), T2, rng2)
    for i, g in enumerate(gr):
        g["line_out_pct"] = r(100 * S2["worked"][i, 1] / T2, 2)
    g2 = pd.DataFrame(gr)
    piv = g2.pivot_table(index=["own_eff_set", "long_len", "buffer"], columns="pattern", values="line_out_pct").reset_index()
    piv["SS_minus_LL_pts"] = (piv.SS - piv.LL).round(2)
    piv["product_pct"] = (100 * piv.own_eff_set ** 2).round(2)
    piv["single_pct"] = (100 * piv.own_eff_set).round(2)
    piv.columns.name = None
    piv = piv.rename(columns={"SS": "line_out_pct_SS", "LL": "line_out_pct_LL"})
    piv.to_csv(RES / "grid.csv", index=False)
    gsum = {"SS_minus_LL_pts_range": [r(piv.SS_minus_LL_pts.min(), 2), r(piv.SS_minus_LL_pts.max(), 2)],
            "by_buffer": {str(c): [r(piv[piv.buffer == c].SS_minus_LL_pts.min(), 2), r(piv[piv.buffer == c].SS_minus_LL_pts.max(), 2)] for c in [5, 20, 100]},
            "by_eff": {str(a): [r(piv[piv.own_eff_set == a].SS_minus_LL_pts.min(), 2), r(piv[piv.own_eff_set == a].SS_minus_LL_pts.max(), 2)] for a in [0.8, 0.9, 0.95]},
            "n_positive": int((piv.SS_minus_LL_pts > 0).sum()), "n": len(piv)}

    out = {"settings": {"own_eff": A0, "short_len_min": SHORT, "long_len_min": LONG, "days_base": DAYS_BASE,
                        "days_grid": DAYS_GRID, "buffers": BUFS, "seed": SEED},
           "base": base, "grid_summary": gsum}
    with open(RES / "a1363_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    # 図1：置き場の大きさと作れる数
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    cols = {"SS": BLUE, "LL": ORANGE, "SL": GREEN, "LS": GRAY}
    mk = {"SS": "o", "LL": "s", "SL": "^", "LS": "v"}
    lab = {"SS": "短・短（2台とも短い停止がたびたび）", "LL": "長・長（2台とも長い停止がたまに）",
           "SL": "短・長（印刷機が短い、包装機が長い）", "LS": "長・短（印刷機が長い、包装機が短い）"}
    xs = np.arange(len(BUFS))
    for p, _ in PATS:
        v = [main_tab[str(c)][p] for c in BUFS]
        ax.plot(xs, v, marker=mk[p], color=cols[p], label=lab[p])
    for p in ["SS", "LL"]:
        for x0, c in zip(xs, BUFS):
            if c not in (5, 20, 100):
                continue
            v0 = main_tab[str(c)][p]
            ax.text(x0, v0 + (0.6 if (p == "SS" or c != 100) else -2.0), f"{v0:g}", ha="center", fontsize=7.5, color=cols[p])
    ax.axhline(base["single_pct"], color=INK, lw=0.7, ls=":")
    ax.axhline(base["product_pct"], color=INK, lw=0.7, ls=":")
    ax.text(-0.2, base["single_pct"] + 0.3, f"1台の効率 {base['single_pct']:g}%", ha="left", va="bottom", fontsize=7.5)
    ax.text(len(BUFS) - 1, base["product_pct"] - 0.3, f"2台の掛け算 {base['product_pct']:g}%", ha="right", va="top", fontsize=7.5)
    ax.set_xticks(xs, [str(c) for c in BUFS]); ax.set_xlabel("置き場の大きさ（個。1分に1個なので何分ぶんかと同じ）")
    ax.set_ylim(70, 92); ax.set_ylabel("ラインの作れる数（計画した時間に1分1個作った数に対する%）", fontsize=8.5)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    ax.set_title("停止の合計が同じ90%の2台でも、止まり方と置き場でラインの作れる数が変わる", fontsize=10.5)
    save(fig, "a1363_by_buffer.png", SRC + f"。2台とも1台の効率0.9、短い停止2分・長い停止60分、8時間×{DAYS_BASE:,}日。縦軸は70%から", y=-0.05)

    # 図2：例の3日の置き場の中身
    fig, axs = plt.subplots(2, 1, figsize=(7.6, 4.6), sharex=True)
    for ax, p, ttl in zip(axs, ["SS", "LL"], ["短・短", "長・長"]):
        y = trdf[f"buffer_{p}"]
        ax.fill_between(trdf.minute / 60, 0, y, color=cols[p], alpha=0.6, step="post", lw=0)
        dp = trdf[f"down_print_{p}"].to_numpy(); dk = trdf[f"down_pack_{p}"].to_numpy()
        ax.fill_between(trdf.minute / 60, MAIN_C + 1.5, MAIN_C + 3, where=dp == 1, color=INK, step="post", lw=0)
        ax.fill_between(trdf.minute / 60, MAIN_C + 4, MAIN_C + 5.5, where=dk == 1, color=GRAY, step="post", lw=0)
        ax.set_ylim(0, MAIN_C + 6)
        ax.set_yticks([0, 10, 20, MAIN_C + 2.25, MAIN_C + 4.75], ["0", "10", "20", "印刷機の停止", "包装機の停止"], fontsize=7.5)
        ax.set_ylabel("置き場の中身（個）", fontsize=8)
        ax.set_title(f"{ttl}：この3日に作った数 {base['example_days_line_out'][p]:,}個（{DAYS_BASE:,}日の平均 {base['main'][p]['line_out_pct']:g}%）", fontsize=9.5, loc="left")
    for d in [8, 16]:
        for ax in axs:
            ax.axvline(d, color=GRAY, lw=0.6, ls="--")
    axs[1].set_xlabel(f"動かした時間（時間。8時間で1日、{d0 + 1}〜{d0 + 3}日目）")
    fig.suptitle("置き場20個：短い停止は置き場の中で収まり、長い停止は相手の台まで止める", fontsize=11)
    save(fig, "a1363_trace.png", SRC + "。最初の20日のうち、長・長の2台が止まっていた時間がいちばん長い続きの3日", y=-0.03)

    # 図3：確かめ27通りの差
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    piv2 = piv.sort_values(["buffer", "own_eff_set", "long_len"]).reset_index(drop=True)
    cc = {5: LIGHT, 20: BLUE, 100: INK}
    for i, rw in piv2.iterrows():
        ax.bar(i, rw.SS_minus_LL_pts, color=cc[int(rw.buffer)], width=0.75)
    ax.set_xticks(range(len(piv2)), [f"{rw.own_eff_set:g}・{int(rw.long_len)}" for _, rw in piv2.iterrows()], rotation=90, fontsize=6.5)
    from matplotlib.patches import Patch
    hs = [Patch(color=cc[c], label=f"置き場{c}個") for c in [5, 20, 100]]
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel("短・短 − 長・長（ポイント）")
    ax.set_xlabel("1台の効率・長い停止の長さ（分）")
    ax.legend(handles=hs, frameon=False, fontsize=8, loc="upper right")
    ax.set_title(f"27通りで、短・短が長・長より {gsum['SS_minus_LL_pts_range'][0]:g}〜{gsum['SS_minus_LL_pts_range'][1]:g} ポイント多く作れた", fontsize=11)
    save(fig, "a1363_grid.png", SRC + f"。短い停止2分、各{DAYS_GRID}日", y=-0.14)
    print(round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
