"""2825 深さ3で選んだ手と深さ6で選んだ手が同じになる局面は何%で、違う局面では局面の良さがどれだけ違うのか？（先読みの深さ）

盤1,000枚（種2825）を深さ3の相手どうしで20手進め、その局面で深さ1〜6の選ぶ手を比べる。
違いの大きさは、深さ6で読んだ値で「いちばん良い手−深さ d の手」。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (Boards, read_moves, positions, field_check, FIELD_EXPECTED, SIGMA, PLIES, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, LIGHT, INK)

NO, N = 2825, 1000
SRC = "出典：作成者が置いた架空の盤のゲーム（乱数の種 2825）"
G = np.arange(N)
SAME = 1e-3                    # これ以内の差は同じ値とみなす（順の違う足し算の端数を除く）


def read_all(bd, tk, d, t, sg, step=125):
    return np.concatenate([read_moves(bd, tk[s:s + step], d, t % 2, sg, PLIES - t, sel=np.arange(s, min(s + step, N)))
                           for s in range(0, N, step)])


def se_pct(p):
    return 100 * float(np.sqrt(p * (1 - p) / N))


def compare(q, d, base=6):
    a, b = q[d].argmax(1), q[base].argmax(1)
    loss = (q[base].max(1) - q[base][G, a]).astype(float)
    df = a != b
    x = loss[df]
    return {"depth": d, "same_pct": float(100 * (~df).mean()), "same_se": se_pct((~df).mean()), "n_diff": int(df.sum()),
            "diff_mean": float(x.mean()), "diff_se": float(x.std(ddof=1) / np.sqrt(len(x))), "diff_q50": float(q_inv(x, 0.5)),
            "diff_q90": float(q_inv(x, 0.9)), "diff_max": float(x.max()), "all_mean": float(loss.mean()),
            "real_loss_pct": float(100 * (loss > SAME).mean()), "n_diff_same_value": int((x <= SAME).sum()),
            "ge2_pct_of_diff": float(100 * (x >= 2).mean()), "ge4_pct_of_diff": float(100 * (x >= 4).mean())}, a, b, loss


def tie_rules(bd, tk, q3, q6):
    """確かめ：同じ値の手が並んだときの選び方を、深さ3と6の両方でそろえて変える"""
    h = bd.pt[G[:, None], np.arange(bd.b)[None], tk]
    T = {d: q >= q.max(1, keepdims=True) - SAME for d, q in ((3, q3), (6, q6))}
    pick = {"番号の小さい方（主）": lambda t: t.argmax(1), "先頭の点の大きい方": lambda t: (t * (h + 1)).argmax(1), "先頭の点の小さい方": lambda t: (t * (20 - h)).argmax(1)}
    r = {"tied_depth3_pct": float(100 * (T[3].sum(1) > 1).mean()), "tied_depth6_pct": float(100 * (T[6].sum(1) > 1).mean()),
         "share_a_best_move_pct": float(100 * (T[3] & T[6]).any(1).mean()), "rules": []}
    for name, f in pick.items():
        a, b = f(T[3]), f(T[6]); loss = (q6.max(1) - q6[G, a]).astype(float); df = a != b
        r["rules"].append({"rule": name, "same_pct": float(100 * (~df).mean()), "diff_mean": float(loss[df].mean()), "real_loss_pct": float(100 * (loss > SAME).mean())})
    return r


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    bd = Boards(NO, N)
    rows, rob = [], []
    for sg in (SIGMA, 0.0):
        for t in (20, 10, 30):
            tk = positions(bd, t, 3, sg)
            ds = range(1, 7) if t == 20 else (3, 6)
            q = {d: read_all(bd, tk, d, t, sg) for d in ds}
            for d in ds:
                if d == 6:
                    continue
                r, a, b, loss = compare(q, d)
                r = {"sigma": sg, "moves_done": t, **r}
                if t == 20:
                    rows.append(r)
                if d == 3:
                    rob.append(r)
                if d == 3 and t == 20 and sg == SIGMA:
                    rank = (q[6] > q[6][G, a][:, None] + SAME).sum(1) + 1
                    out["rank_in_depth6"] = {str(k): int((rank == k).sum()) for k in range(1, 11)}
                    main_loss, main_a, main_b, main_rank = loss, a, b, rank
            if t == 20:
                out[f"tie_rule_sigma{sg:g}"] = tie_rules(bd, tk, q[3], q[6])
            if t == 30:                      # 残り10手：終わりまで読んだ値（誤差なし）で深さ3と6の手を見る
                e = read_all(bd, tk, 10, t, sg, step=25)
                best = e.max(1)
                out[f"to_end_sigma{sg:g}"] = {
                    f"depth{d}": {"best_value_pct": float(100 * (e[G, q[d].argmax(1)] >= best - SAME).mean()),
                                  "mean_loss": float((best - e[G, q[d].argmax(1)]).mean())} for d in (3, 6)}
            print(sg, t, round(time.time() - t0, 1), flush=True)
    out["by_depth"], out["by_moves_done"] = rows, rob
    with open(RES / "a2825_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "by_depth.csv", rows)
    wcsv(RES / "by_moves_done.csv", rob)
    with open(DATA / "positions_3v6.csv", "w", encoding="utf-8") as f:
        f.write("board,column_depth3,column_depth6,loss_by_depth6,rank_in_depth6\n")
        for i in range(N):
            f.write(f"{i + 1},{main_a[i] + 1},{main_b[i] + 1},{main_loss[i]:.4f},{main_rank[i]}\n")

    m = [r for r in rows if r["sigma"] == SIGMA]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = [r["same_pct"] for r in m]
    ax.bar(x, v, color=[LIGHT, LIGHT, BLUE, LIGHT, LIGHT], width=0.6, yerr=[1.96 * r["same_se"] for r in m], ecolor=INK, capsize=3)
    for i, r in enumerate(m):
        ax.text(i, r["same_pct"] + 1.96 * r["same_se"] + 1.5, f"{r['same_pct']:.1f}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"深さ{r['depth']}" for r in m]); ax.set_ylim(0, 100)
    ax.set_ylabel("深さ6と同じ手を選んだ局面（%）"); ax.set_title("深さ3の手は、深さ6の手と6割近くで同じ")
    save(fig, "a2825_same_by_depth.png", SRC + "。20手進めた1,000局面。縦線は標準誤差の1.96倍")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = main_loss[main_a != main_b]
    ax.hist(y, bins=np.arange(0, np.ceil(y.max()) + 0.5, 0.5), color=ORANGE, edgecolor="white")
    ax.axvline(y.mean(), color=INK, lw=1.2, ls="--")
    ax.text(y.mean() + 0.1, ax.get_ylim()[1] * 0.95, f"平均 {y.mean():.3f}点", fontsize=9.5, va="top")
    ax.set_xlim(0, None); ax.set_xlabel("深さ6で読んだ値の差（点）：深さ6の手−深さ3の手"); ax.set_ylabel("局面の数")
    ax.set_title(f"手が違った{len(y)}局面の、値の差の散らばり")
    save(fig, "a2825_loss_hist.png", SRC + "。0.5点刻み")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ts = (10, 20, 30)
    for k, (sg, col, lab) in enumerate(((SIGMA, BLUE, "見込みの誤差2点"), (0.0, GRAY, "見込みの誤差0点"))):
        rr = [next(r for r in rob if r["sigma"] == sg and r["moves_done"] == t) for t in ts]
        xx = np.arange(3) + (k - 0.5) * 0.36
        ax.bar(xx, [r["same_pct"] for r in rr], width=0.34, color=col, label=lab)
        for xi, r in zip(xx, rr):
            ax.text(xi, r["same_pct"] + 1.2, f"{r['same_pct']:.1f}%\n差{r['diff_mean']:.2f}点", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}手進めた局面" for t in ts]); ax.set_ylim(0, 100)
    ax.set_ylabel("深さ3と6が同じ手の局面（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("局面の進み具合と誤差を変えたとき")
    save(fig, "a2825_by_stage.png", SRC + "。「差」は手が違った局面での平均")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
