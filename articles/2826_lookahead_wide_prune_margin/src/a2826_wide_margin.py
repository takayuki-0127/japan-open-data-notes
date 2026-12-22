"""2826 見込みのない枝を捨てる差を広めに取ると、調べる局面の数は何割減り、選ぶ手が全部読むときと違ってしまう割合は何%なのか？（先読みの深さ）

b＝10 の盤200枚（種2826）を深さ3の相手どうしで20手進めた局面を、深さ5・点の大きい順で読む。
捨てる差0点と、1〜8点を比べる。違う手＝全部読んだ値で、いちばん良い手より0.001点を超えて低い手。
"""
import copy
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (Boards, read_moves, positions, prune_read, full_count, field_check, FIELD_EXPECTED, SIGMA, B_DEF, q_inv,
                    RES, DATA, save, BLUE, ORANGE, LIGHT, INK)

NO = 2826
SRC = "出典：作成者が置いた架空の盤のゲーム（乱数の種 2826）"
MARGINS = (0, 1, 2, 3, 4, 6, 8)


def scene(seed, n, b, depth, margins, sigma=SIGMA):
    bd = Boards(seed, n, b)
    tk = positions(bd, 20, 3 if b == B_DEF else 2, sigma)
    q = np.concatenate([read_moves(bd, tk[s:s + 25], depth, 0, sigma, 20, sel=np.arange(s, min(s + 25, n))) for s in range(0, n, 25)])
    rows, cnts, losses = [], {}, {}
    for m in margins:
        r = [prune_read(bd, i, tk[i], depth, sigma=sigma, margin=m) for i in range(n)]
        c = np.array([x[2] for x in r], float)
        l = (q.max(1) - q[np.arange(n), [x[0] for x in r]]).astype(float)
        cnts[m], losses[m] = c, l
        w = l > 1e-3
        p = w.mean()
        rows.append({"b": b, "depth": depth, "sigma": float(sigma), "seed": seed, "n": n, "margin": m, "mean_count": float(c.mean()),
                     "cut_wari_vs_margin0": float(10 * (1 - c.mean() / cnts[0].mean())),
                     "cut_wari_vs_full": float(10 * (1 - c.mean() / full_count(b, depth))),
                     "fewer_pct": float(100 * (c < cnts[0]).mean()),
                     "wrong_n": int(w.sum()), "wrong_pct": float(100 * p), "wrong_se": float(100 * np.sqrt(p * (1 - p) / n)),
                     "loss_all_mean": float(l.mean()), "loss_wrong_mean": float(l[w].mean()) if w.any() else 0.0,
                     "loss_max": float(l.max())})
    return rows, cnts, losses


def tie_order(margins):
    """確かめ：先頭のコマの点が同じ手を、列の番号の大きい方から読む（列の並びを左右逆にした同じ盤で読む）"""
    bd = Boards(NO, 200, B_DEF); tk = positions(bd, 20, 3)
    q = np.concatenate([read_moves(bd, tk[s:s + 25], 5, 0, SIGMA, 20, sel=np.arange(s, s + 25)) for s in range(0, 200, 25)])
    f = copy.copy(bd); f.pt = bd.pt[:, ::-1].copy(); f.key = bd.key[:, :, ::-1].copy()
    top = np.sort(q, 1); rows, c0 = [], None
    for m in margins:
        r = [prune_read(f, i, tk[i, ::-1], 5, margin=m) for i in range(200)]
        c = np.mean([x[2] for x in r]); c0 = c if c0 is None else c0
        l = (q.max(1) - q[np.arange(200), [B_DEF - 1 - x[0] for x in r]]).astype(float)
        rows.append({"margin": m, "mean_count": float(c), "cut_wari_vs_margin0": float(10 * (1 - c / c0)),
                     "wrong_pct": float(100 * (l > 1e-3).mean()), "loss_all_mean": float(l.mean())})
    return {"positions_with_tied_best": int((top[:, -1] - top[:, -2] < 1e-3).sum()), "rows": rows}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got, _ = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED},
           "full_count_10_5": full_count(10, 5)}
    rows, cnts, losses = scene(NO, 200, B_DEF, 5, MARGINS)
    out["main"] = rows
    print("main", round(time.time() - t0, 1), flush=True)
    rob = []
    for name, a in (("深さ4", (NO, 200, B_DEF, 4, (0, 2, 4))), ("見込みの誤差0点", (NO, 200, B_DEF, 5, (0, 2, 4), 0.0)),
                    ("1手で選べる手20（40局面）", (NO, 40, 20, 5, (0, 2, 4))),
                    ("盤を作り直す（種282601）", (282601, 200, B_DEF, 5, (0, 2, 4))), ("盤を作り直す（種282602）", (282602, 200, B_DEF, 5, (0, 2, 4)))):
        rob += [{"name": name, **r} for r in scene(*a)[0]]
        print(name, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    out["tie_order_large_first"] = tie_order((0, 2, 4))
    print("tie", out["tie_order_large_first"], round(time.time() - t0, 1), flush=True)
    with open(RES / "a2826_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "main.csv", rows)
    wcsv(RES / "robust.csv", rob)
    with open(DATA / "positions_margin.csv", "w", encoding="utf-8") as f:
        f.write("board," + ",".join(f"count_m{m}" for m in MARGINS) + "," + ",".join(f"loss_m{m}" for m in MARGINS) + "\n")
        for i in range(200):
            f.write(f"{i + 1}," + ",".join(str(int(cnts[m][i])) for m in MARGINS) + "," + ",".join(f"{losses[m][i]:.4f}" for m in MARGINS) + "\n")

    x = np.arange(len(MARGINS))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    col = [LIGHT if m != 2 else BLUE for m in MARGINS]
    v = [r["mean_count"] for r in rows]
    axes[0].bar(x, v, color=col, width=0.65)
    for i, r in enumerate(rows):
        axes[0].text(i, v[i] + 30, f"{v[i]:,.0f}" + ("" if i == 0 else f"\n−{r['cut_wari_vs_margin0']:.2f}割"), ha="center", fontsize=8.5)
    axes[0].set_ylim(0, max(v) * 1.15); axes[0].set_ylabel("調べる局面の数（1局面の平均）"); axes[0].set_title("減りは3割弱までで頭打ち")
    col = [LIGHT if m != 2 else ORANGE for m in MARGINS]
    w = [r["wrong_pct"] for r in rows]
    axes[1].bar(x, w, color=col, width=0.65, yerr=[1.96 * r["wrong_se"] for r in rows], ecolor=INK, capsize=3)
    for i, r in enumerate(rows):
        axes[1].text(i, w[i] + 1.96 * r["wrong_se"] + 1, f"{w[i]:.1f}%", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 60); axes[1].set_ylabel("全部読むときと違う手になった局面（%）"); axes[1].set_title("手が違う割合は4割を超える")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{m}" for m in MARGINS]); ax.set_xlabel("捨てる差（点）")
    fig.tight_layout()
    save(fig, "a2826_count_and_wrong.png", SRC + "。200局面・深さ5。右の縦線は標準誤差の1.96倍")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = losses[2][losses[2] > 1e-3]
    ax.hist(y, bins=np.arange(0, np.ceil(y.max()) + 0.25, 0.25), color=ORANGE, edgecolor="white")
    ax.axvline(y.mean(), color=INK, ls="--", lw=1.2)
    ax.text(y.mean() + 0.04, ax.get_ylim()[1] * 0.97, f"平均 {y.mean():.3f}点", va="top", fontsize=9.5)
    ax.set_xlim(0, None); ax.set_xlabel("全部読んだ値での、いちばん良い手との差（点）"); ax.set_ylabel("局面の数")
    ax.set_title(f"捨てる差2点で手が違った{len(y)}局面の、値の差")
    save(fig, "a2826_loss_hist.png", SRC + "。0.25点刻み")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    X = [r["cut_wari_vs_margin0"] for r in rows]; Y = [r["loss_all_mean"] for r in rows]
    ax.plot(X, Y, "-o", color=BLUE)
    for m, a, b in zip(MARGINS, X, Y):
        right = m in (0, 8)
        ax.annotate(f"{m}点", (a, b), textcoords="offset points", xytext=((6, 8) if m == 0 else (8, -12)) if right else (-6, 7), ha="left" if right else "right", fontsize=9)
    ax.set_xlim(-0.15, 3.1); ax.set_ylim(-0.03, 1.0)
    ax.set_xlabel("捨てる差0点と比べた、調べる局面の減り（割）"); ax.set_ylabel("選んだ手の損（点、200局面の平均）")
    ax.set_title("差を広げるほど、減りの伸びは小さく、損は大きい")
    save(fig, "a2826_cut_vs_loss.png", SRC + "。点の横の数字は捨てる差")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
