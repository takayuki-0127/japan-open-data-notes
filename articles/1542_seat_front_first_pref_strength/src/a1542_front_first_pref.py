"""1542 前の列から先に売れていく様子から後ろの列の嫌われ方を読むと、小さな好みの差がどれだけ強く見えるか（架空のデータ）

共通の場（企画62）のホール・組・来る組の数はそのまま。
共通の場から変えた所：席の選び方に「人ごとのばらつき」を足した。
  並びの値＝好みの強さ s ×並びの点（共通の場の点）＋ばらつき（平均0・標準偏差1のでたらめな数）
  を組ごとに作り、値のいちばん高い並びを選ぶ。s が限りなく大きいときが共通の場の基本（全員が同じ順に並べる）。
  ばらつきは「並びごとに別」（基本）と「列ごとに1つ（同じ列の並びは同じ）」の2通り。
置いた好みの差：前の5列（1〜5列）と後ろの5列（16〜20列）の同じ位置の席の2つだけを見せたとき、前を選ぶ組の割合
  ＝ 15×s÷√2 を、平均0・標準偏差1のでたらめな数の累積の割合に当てた値。式どおりの値。
読み：売り出しの初めに来た3割の組が買った席のうち、前の5列と後ろの5列に入った席の数を比べる。
"""
import json, math, time
import numpy as np
import pandas as pd
from numba import njit
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from seatsim import (ROWS, COLS, BLOCKS, DPRE, CENTER_W, PEOPLE, make_groups, best_run, place, run_score)

SEED = 1542
N_REP = 10000          # ばらつきなし（基本）は共通の場どおり1万回
N_REP_NOISY = 2000     # ばらつきありは計算の時間のため2,000回（共通の場から変えた所）
S_LIST = [0.0, 0.01, 0.02, 0.05, 0.1, -1.0]   # −1 は「ばらつきなし」（共通の場の基本）
WINDOWS = [0.1, 0.3, 0.5]
SRC = "出典：架空のホールの指定席（作成者が置いた組・席の点・好みのばらつきからの乱数、seed 1542）"


@njit(cache=False)
def best_run_noisy(occ, k, s, mode, rownoise, blocks, dpre, cw):
    R, C = occ.shape
    best = -1e18
    bpos = -1
    for r in range(R):
        for b in range(blocks.shape[0]):
            lo, hi = blocks[b, 0], blocks[b, 1]
            run = 0
            for c in range(lo, hi):
                if occ[r, c] == 0:
                    run += 1
                else:
                    run = 0
                if run >= k:
                    st = c - k + 1
                    v = s * run_score(r, st, k, dpre, cw)
                    if mode == 1:
                        v += np.random.standard_normal()
                    else:
                        v += rownoise[r]
                    if v > best:
                        best = v
                        bpos = r * C + st
    return bpos


@njit(cache=False)
def simulate(g, off, us, s, mode, seed, windows, blocks, dpre, cw, scale):
    np.random.seed(seed)
    n_rep = off.shape[0] - 1
    nw = windows.shape[0]
    front = np.zeros((n_rep, nw))
    back = np.zeros((n_rep, nw))
    row_sold30 = np.zeros(ROWS)          # 初めの3割の組が買った席（列ごと、全公演の合計）
    first_zone = np.zeros(3)             # 最初の1組：前5列・後ろ5列・その間
    rownoise = np.zeros(ROWS)
    occ = np.zeros((ROWS, COLS), dtype=np.int64)
    for i in range(n_rep):
        occ[:, :] = 0
        a, z = off[i], off[i + 1]
        n = z - a
        for j in range(a, z):
            if (j - a) / n >= windows[nw - 1]:
                break
            k = g[j]
            if s < 0:
                pos = best_run(occ, k, us[j], blocks, dpre, cw * scale)
            else:
                if mode == 2:
                    for r in range(ROWS):
                        rownoise[r] = np.random.standard_normal()
                pos = best_run_noisy(occ, k, s, mode, rownoise, blocks, dpre, cw)
            if pos < 0:
                continue
            place(occ, pos, k, 1)
            r = pos // COLS
            frac = (j - a) / n
            if j == a:
                if r < 5:
                    first_zone[0] += 1
                elif r >= 15:
                    first_zone[1] += 1
                else:
                    first_zone[2] += 1
            for w in range(nw):
                if frac < windows[w]:
                    if r < 5:
                        front[i, w] += k
                    elif r >= 15:
                        back[i, w] += k
            if frac < 0.3:
                row_sold30[r] += k
    return front, back, row_sold30, first_zone


@njit(cache=False)
def simulate_scaled(g, off, us, blocks, dpre, cw, scale):
    """ばらつきなしで、点をまるごと scale 倍にしたとき（売れ方が同じかの確かめ）。席の並びをすべて返す"""
    n_rep = off.shape[0] - 1
    out = np.full(g.shape[0], -1, dtype=np.int64)
    occ = np.zeros((ROWS, COLS), dtype=np.int64)
    R, C = occ.shape
    for i in range(n_rep):
        occ[:, :] = 0
        for j in range(off[i], off[i + 1]):
            k = g[j]
            # 点を scale 倍：同点の幅も scale 倍に合わせるため、点を直接比べる
            best = -1e18
            nt = 0
            for r in range(R):
                for b in range(blocks.shape[0]):
                    lo, hi = blocks[b, 0], blocks[b, 1]
                    run = 0
                    for c in range(lo, hi):
                        run = run + 1 if occ[r, c] == 0 else 0
                        if run >= k:
                            sc = scale * run_score(r, c - k + 1, k, dpre, cw)
                            if sc > best + 1e-9 * scale:
                                best = sc
                                nt = 1
                            elif sc > best - 1e-9 * scale:
                                nt += 1
            if nt == 0:
                continue
            pick = min(int(us[j] * nt), nt - 1)
            jj = 0
            done = False
            for r in range(R):
                if done:
                    break
                for b in range(blocks.shape[0]):
                    if done:
                        break
                    lo, hi = blocks[b, 0], blocks[b, 1]
                    run = 0
                    for c in range(lo, hi):
                        run = run + 1 if occ[r, c] == 0 else 0
                        if run >= k:
                            sc = scale * run_score(r, c - k + 1, k, dpre, cw)
                            if sc > best - 1e-9 * scale:
                                if jj == pick:
                                    pos = r * C + c - k + 1
                                    place(occ, pos, k, 1)
                                    out[j] = pos
                                    done = True
                                    break
                                jj += 1
    return out


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def placed_share(s):
    if s < 0:
        return 100.0
    return 100 * phi(15 * s / math.sqrt(2))


def label(s):
    return "ばらつきなし（基本）" if s < 0 else f"s={s:g}"


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    g, off = make_groups(rng, N_REP)
    us = rng.random(g.shape[0])
    win = np.array(WINDOWS)
    rows, rowfig = [], {}
    for mode in (1, 2):
        for si, s in enumerate(S_LIST):
            if mode == 2 and s < 0:
                continue
            nr = N_REP if s < 0 else N_REP_NOISY
            fr, bk, rs30, fz = simulate(g, off[:nr + 1], us, s, mode, SEED + 100 * mode + si, win, BLOCKS, DPRE, CENTER_W, 1.0)
            for w, wv in enumerate(WINDOWS):
                F, B = fr[:, w].sum(), bk[:, w].sum()
                share = 100 * F / (F + B)
                per = fr[:, w] / np.maximum(fr[:, w] + bk[:, w], 1)
                rows.append({"noise": "per_run" if mode == 1 else "per_row", "s": s, "label": label(s),
                             "placed_front_share_pct": round(placed_share(s), 2),
                             "window_pct": int(round(wv * 100)),
                             "first_group_front_pct": round(100 * fz[0] / fz.sum(), 2),
                             "first_group_back_pct": round(100 * fz[1] / fz.sum(), 2),
                             "first_group_front_share_pct": round(100 * fz[0] / (fz[0] + fz[1]), 2),
                             "front_seats": round(F / nr, 2), "back_seats": round(B / nr, 2),
                             "read_front_share_pct": round(share, 2),
                             "read_front_share_p10_pct": round(100 * np.quantile(per, 0.1), 2),
                             "read_front_share_p90_pct": round(100 * np.quantile(per, 0.9), 2),
                             "read_ratio_front_over_back": (round(F / B, 3) if B > 0 else None),
                             "placed_ratio_front_over_back": (round(placed_share(s) / (100 - placed_share(s)), 3) if s >= 0 else None),
                             "n_rep": nr})
            if mode == 1:
                rowfig[label(s)] = list(np.round(100 * rs30 / (nr * COLS), 2))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_strength.csv", index=False)

    # 列ごとの「初めの3割の組が買った席の割合」
    rf = pd.DataFrame({"row": np.arange(1, ROWS + 1), **{k: v for k, v in rowfig.items()}})
    rf.to_csv(RES / "row_sold_first30.csv", index=False)

    # 確かめ：ばらつきなしで点を100分の1にしても、売れ方はまったく同じか（作りどおり）
    n_chk = 1000
    o1 = simulate_scaled(g[:off[n_chk]], off[:n_chk + 1], us, BLOCKS, DPRE, CENTER_W, 1.0)
    o2 = simulate_scaled(g[:off[n_chk]], off[:n_chk + 1], us, BLOCKS, DPRE, CENTER_W, 0.01)
    same = int((o1 == o2).sum()); total = int(o1.shape[0])

    base = df[(df.noise == "per_run") & (df.window_pct == 30)].set_index("s")
    main_json = {
        "seed": SEED, "n_rep_base": N_REP, "n_rep_noisy": N_REP_NOISY, "people_mean": PEOPLE,
        "groups_mean": round(float(np.diff(off).mean()), 2),
        "window_main_pct": 30,
        "per_run_window30": {label(s): {"placed_front_share_pct": float(base.loc[s, "placed_front_share_pct"]),
                                         "first_group_front_pct": float(base.loc[s, "first_group_front_pct"]),
                                         "first_group_back_pct": float(base.loc[s, "first_group_back_pct"]),
                                         "first_group_front_share_pct": float(base.loc[s, "first_group_front_share_pct"]),
                                         "read_front_share_pct": float(base.loc[s, "read_front_share_pct"]),
                                         "read_ratio_front_over_back": (None if pd.isna(base.loc[s, "read_ratio_front_over_back"]) else float(base.loc[s, "read_ratio_front_over_back"])),
                                         "placed_ratio_front_over_back": (None if pd.isna(base.loc[s, "placed_ratio_front_over_back"]) else float(base.loc[s, "placed_ratio_front_over_back"])),
                                         "n_rep": int(base.loc[s, "n_rep"])} for s in S_LIST},
        "scale_check": {"groups_checked": total, "same_seat": same, "performances": n_chk},
    }
    sec = round(time.time() - t0, 1)
    with open(RES / "a1542_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # データ：1公演目の組（基本＝ばらつきなし）
    o = simulate_scaled(g[:off[1]], off[:2], us, BLOCKS, DPRE, CENTER_W, 1.0)
    d = pd.DataFrame({"order": np.arange(1, off[1] + 1), "size": g[:off[1]],
                      "row": np.where(o >= 0, o // COLS + 1, 0), "first_seat": np.where(o >= 0, o % COLS + 1, 0)})
    d.to_csv(DATA / "groups_perf1.csv", index=False)

    figures(df, rf)
    print("done", sec, "sec")
    return sec


def figures(df, rf):
    # 図1：列ごとに、初めの3割の組で売れた席の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    show = [("s=0", GRAY, "s=0（好みなし）"), ("s=0.01", LIGHT, f"s=0.01（置いた好み{placed_share(0.01):.2f}%）"),
            ("s=0.05", BLUE, f"s=0.05（置いた好み{placed_share(0.05):.2f}%）"), ("ばらつきなし（基本）", ORANGE, "ばらつきなし（基本）")]
    for col, c, lab in show:
        ax.plot(rf["row"], rf[col], marker="o", ms=3.5, color=c, label=lab, lw=1.8)
    ax.set_xlabel("列（1が前）")
    ax.set_ylabel("初めの3割の組で売れた席の割合（%）")
    ax.set_ylim(0, 100)
    ax.set_xticks(range(1, 21))
    ax.set_title("初めの3割の組が買った席の、列ごとの割合")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1542_rows.png", SRC)

    # 図2：置いた好み・最初の1組・読み（前の5列の割合）
    b = df[(df.noise == "per_run") & (df.window_pct == 30)].reset_index(drop=True)
    x = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    w = 0.27
    ax.bar(x - w, b["placed_front_share_pct"], w, color=GRAY, label="置いた好み（2つの席だけ見せたとき）")
    ax.bar(x, b["first_group_front_share_pct"], w, color=LIGHT,
           label="空いたホールの最初の1組")
    ax.bar(x + w, b["read_front_share_pct"], w, color=ORANGE, label="読み（初めの3割の組）")
    for i in range(len(b)):
        ax.text(x[i] + w, b["read_front_share_pct"][i] + 1.2, f"{b['read_front_share_pct'][i]:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([("なし\n（基本）" if s < 0 else f"{s:g}") for s in b["s"]], fontsize=9)
    ax.set_xlabel("好みの強さ s（並びごとのばらつき 標準偏差1に対して）")
    ax.set_ylabel("前の5列の割合（前＋後ろの5列のうち、%）")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title("前の5列を選ぶ割合：置いた好みと、売れ方からの読み")
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=1)
    save(fig, "a1542_read_vs_placed.png", SRC, y=-0.05)

    # 図3：確かめ（読む範囲・ばらつきの置き方）
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    sv = [s for s in S_LIST if s >= 0]
    for noise, ls in (("per_run", "-"), ("per_row", "--")):
        for wv, c in ((10, LIGHT), (30, BLUE), (50, INK)):
            q = df[(df.noise == noise) & (df.window_pct == wv) & (df.s >= 0)]
            ax.plot(range(len(sv)), q["read_front_share_pct"], ls, marker="o", ms=3, color=c,
                    label=f"{'並びごと' if noise == 'per_run' else '列ごと'}のばらつき・初めの{wv}%")
    ax.plot(range(len(sv)), [placed_share(s) for s in sv], ":", color=GRAY, lw=2, label="置いた好み（式どおり）")
    ax.set_xticks(range(len(sv)))
    ax.set_xticklabels([f"{s:g}" for s in sv])
    ax.set_xlabel("好みの強さ s")
    ax.set_ylabel("前の5列の割合（%）")
    ax.set_ylim(0, 105)
    ax.set_title("読む範囲とばらつきの置き方を変えた確かめ")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    save(fig, "a1542_robust.png", SRC)


if __name__ == "__main__":
    main()
