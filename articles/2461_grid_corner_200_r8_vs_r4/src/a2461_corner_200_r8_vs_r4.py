"""2461 200×200の盤の角から反対の角まで、斜めも1歩の決まりでは、縦横だけの決まりより何歩少なく着くのか？（マス目の距離）

企画139の共通の場（場の種2457）の決まり r4・r8・r8h を使う。
主な値：ふさいでいない200×200の盤（x・y は0〜199）で (0,0) から (199,199) までの歩数（式どおり）。
確かめ：盤の大きさ20・50・100（式どおり）、ふさいだ200×200の盤10枚（場面の種2461、u＜0.2 をふさぐ、角の2マスは通れる、
斜めはすり抜けない決まり、近い順に広げた最短の歩数）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (steps_open, euclid, grid_steps, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK)

SCENE_SEED = 2461
SIDE = 200
N_BLOCKED = 10
P = 0.2
SRC = "出典：作成者が置いた架空のデータ（記事2461、企画139の共通の場）"
RULES = ("r4", "r8", "r8h")
NAME = {"r4": "縦横4方向（r4）", "r8": "斜めも1歩（r8）", "r8h": "斜めを1.5歩（r8h）"}


def corner_open(side):
    d = side - 1
    out = {r: float(steps_open(d, d, r)) for r in RULES}
    out["euclid"] = float(euclid(d, d))
    out["r4_minus_r8"] = out["r4"] - out["r8"]
    return out


def blocked_corner():
    """ふさいだ200×200の盤10枚：盤ごとに rng.random((200,200))（行が y、列が x）を引き、u＜0.2 をふさぐ。
    (0,0) と (199,199) は通れるようにする。斜めはすり抜けない（cut="none"）"""
    rng = np.random.default_rng(SCENE_SEED)
    u = np.stack([rng.random((SIDE, SIDE)) for _ in range(N_BLOCKED)])
    free = u >= P
    free[:, 0, 0] = True
    free[:, SIDE - 1, SIDE - 1] = True
    starts = np.zeros((N_BLOCKED, 1), dtype=np.int64)       # (0,0) の平らな番号は0
    rows = []
    res = {}
    for r in RULES:
        d = grid_steps(free, starts, r, "none")
        res[r] = d[:, 0, SIDE - 1, SIDE - 1]
        del d
    for b in range(N_BLOCKED):
        row = {"board": b + 1, "blocked_share": float((~free[b]).mean()),
               # 角のマスの縦横のとなり2マスのうち通れる数（0なら、すり抜けない決まりではそこから出られない・入れない）
               "start_orth_free": int(free[b, 0, 1]) + int(free[b, 1, 0]),
               "goal_orth_free": int(free[b, SIDE - 1, SIDE - 2]) + int(free[b, SIDE - 2, SIDE - 1])}
        for r in RULES:
            v = res[r][b]
            row[r] = float(v) if np.isfinite(v) else None
        row["reached"] = row["r4"] is not None
        row["r4_minus_r8"] = (row["r4"] - row["r8"]) if row["reached"] else None
        row["r8_over_open"] = (row["r8"] / (SIDE - 1)) if row["reached"] else None
        rows.append(row)
    return rows, free


def summ(vals):
    v = np.asarray(vals, float)
    return {"n": int(len(v)), "min": float(v.min()), "max": float(v.max()), "mean": float(v.mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    main_open = corner_open(SIDE)
    main_open["r8_share_of_r4"] = main_open["r8"] / main_open["r4"]
    main_open["r4_minus_r8_share_pct"] = 100 * (1 - main_open["r8"] / main_open["r4"])
    main_open["r8h_minus_r8"] = main_open["r8h"] - main_open["r8"]
    main_open["r4_minus_r8h"] = main_open["r4"] - main_open["r8h"]
    out["main_open_200"] = main_open

    by_size = []
    for s in (20, 50, 100, 200):
        o = corner_open(s)
        o["side"] = s
        o["side_minus_1"] = s - 1
        by_size.append(o)
    out["by_size_open"] = by_size

    rows, free = blocked_corner()
    ok = [r for r in rows if r["reached"]]
    out["blocked_200"] = {
        "seed": SCENE_SEED, "n_boards": N_BLOCKED, "p": P, "cut": "none",
        "n_reached": len(ok), "n_not_reached": N_BLOCKED - len(ok),
        "boards": rows,
        "r4": summ([r["r4"] for r in ok]), "r8": summ([r["r8"] for r in ok]), "r8h": summ([r["r8h"] for r in ok]),
        "r4_minus_r8": summ([r["r4_minus_r8"] for r in ok]),
        "blocked_share_mean": float(np.mean([r["blocked_share"] for r in rows])),
    }
    print("blocked", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2461_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_size_open.csv", "w", encoding="utf-8") as f:
        f.write("side,r4,r8,r8h,euclid,r4_minus_r8\n")
        for o in by_size:
            f.write(f"{o['side']},{o['r4']:.1f},{o['r8']:.1f},{o['r8h']:.1f},{o['euclid']:.6f},{o['r4_minus_r8']:.1f}\n")
    with open(DATA / "blocked_corner_steps.csv", "w", encoding="utf-8") as f:
        f.write("board,blocked_share,reached,r4,r8,r8h,r4_minus_r8\n")
        for r in rows:
            def fm(v):
                return "" if v is None else f"{v:.1f}"
            f.write(f"{r['board']},{r['blocked_share']:.6f},{int(r['reached'])},{fm(r['r4'])},{fm(r['r8'])},{fm(r['r8h'])},{fm(r['r4_minus_r8'])}\n")

    # ---- 図1：ふさいでいない200×200の盤の角から角まで ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels = [NAME["r4"], NAME["r8h"], "まっすぐの距離", NAME["r8"]]
    vals = [main_open["r4"], main_open["r8h"], main_open["euclid"], main_open["r8"]]
    cols = [BLUE, GREEN, GRAY, ORANGE]
    ax.barh(range(4), vals, color=cols)
    for i, v in enumerate(vals):
        txt = f"{v:,.3f}" if i == 2 else (f"{v:,.1f}歩" if v % 1 else f"{v:,.0f}歩")
        ax.text(v + 5, i, txt, va="center", fontsize=10, color=INK)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 460)
    ax.set_xlabel("(0,0) から (199,199) までの歩数・距離（マス）")
    ax.set_title("ふさいでいない200×200の盤：角から反対の角まで（式どおり）")
    save(fig, "a2461_corner_open.png", SRC, y=-0.03)

    # ---- 図2：盤の大きさと差 ----
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    sides = [o["side"] for o in by_size]
    for r, c in (("r4", BLUE), ("r8h", GREEN), ("r8", ORANGE)):
        ax.plot(sides, [o[r] for o in by_size], marker="o", color=c, label=NAME[r])
    ax.plot(sides, [o["euclid"] for o in by_size], marker="o", color=GRAY, ls="--", label="まっすぐの距離")
    txt = "r4−r8：" + "、".join(f"一辺{o['side']}で{o['r4_minus_r8']:.0f}歩" for o in by_size)
    ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("盤の一辺（マス）")
    ax.set_ylabel("角から反対の角までの歩数")
    ax.set_xticks(sides)
    ax.set_ylim(0, 420)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("盤の大きさを変えても r4 と r8 の差は「一辺−1」歩（式どおり）")
    save(fig, "a2461_by_size.png", SRC, y=-0.03)

    # ---- 図3：ふさいだ200×200の盤10枚 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = np.arange(1, N_BLOCKED + 1)
    for r, c, mk in (("r4", BLUE, "o"), ("r8h", GREEN, "s"), ("r8", ORANGE, "D")):
        y = [rw[r] if rw["reached"] else np.nan for rw in rows]
        ax.scatter(xs, y, color=c, marker=mk, label=NAME[r] + "（ふさいだ盤）", zorder=3)
    for r, c in (("r4", BLUE), ("r8h", GREEN), ("r8", ORANGE)):
        ax.axhline(main_open[r], color=c, lw=0.8, ls=":")
    for rw in rows:
        if not rw["reached"] and rw["start_orth_free"] == 0:
            ax.text(rw["board"], 210, "出発の角の縦横の\nとなりが2つとも\nふさがれて届かない", ha="center", fontsize=7.5, color=GRAY)
    ax.text(N_BLOCKED + 0.5, main_open["r4"] + 4, "ふさいでいない盤\n398歩", fontsize=8, color=BLUE, va="bottom")
    ax.text(N_BLOCKED + 0.5, main_open["r8h"] + 4, "ふさいでいない盤\n298.5歩", fontsize=8, color=GREEN, va="bottom")
    ax.text(N_BLOCKED + 0.5, main_open["r8"] + 4, "ふさいでいない盤\n199歩", fontsize=8, color=ORANGE, va="bottom")
    ax.set_xticks(xs)
    ax.set_xlim(0.4, N_BLOCKED + 2.2)
    ax.set_ylim(0, 450)
    ax.set_xlabel("盤（2割をふさいだ200×200、場面の種2461）")
    ax.set_ylabel("(0,0) から (199,199) までの最短の歩数")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("ふさいだ盤では r8 が延び、r4 との差は縮む（すり抜けない決まり）")
    save(fig, "a2461_blocked_boards.png", SRC, y=-0.03)

    out_t = round(time.time() - t0, 1)
    print("done", out_t)


if __name__ == "__main__":
    main()
