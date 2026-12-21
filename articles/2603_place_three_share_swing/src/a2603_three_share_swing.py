"""2603 売り場が3つになると、交互に動かしても位置が落ち着かず、100回動かすあいだに取り分は何%から何%まで揺れるのか？
（置く場所の取り合い）

企画151の共通の場（場の種2601）の一様の客 x をそのまま使う。始め167・500・833m から100回交互に動かし
（dynamics(x, init_positions(3), moves=100)）、各回のあとの3つの取り分の最小と最大を、売り場ごとと全体で数える。
確かめ：後半50回だけ、始めの位置を変える、400回まで、場を作り直す（make_field(seed=260301〜260305)）。
この場面は場面の乱数を使わない（場の作り直しの確かめだけ seed=2603×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dynamics, init_positions, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2603
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のまっすぐな通り1,000m・客10,000人（共通の場、乱数 seed 2601）"


def swing(x, init, moves, label):
    d = dynamics(x, init, moves=moves)
    sh = d["share"][1:]                     # 各回のあと
    half = d["share"][1 + moves // 2:]       # 後半（moves=100 なら51〜100回目のあと）
    pos = d["pos"]
    return {"label": label, "init": [float(v) for v in init], "moves": int(d["moves"]), "settled": bool(d["settled"]),
            "min_by_store": [float(v) for v in sh.min(axis=0)], "max_by_store": [float(v) for v in sh.max(axis=0)],
            "min_all": float(sh.min()), "max_all": float(sh.max()),
            "half_min_all": float(half.min()), "half_max_all": float(half.max()),
            "final_pos": [float(v) for v in pos[-1]], "final_share": [float(v) for v in d["share"][-1]],
            "pos_range_second_half": [float(pos[1 + moves // 2:].min()), float(pos[1 + moves // 2:].max())],
            "pos_after_moves_1to3": [[float(v) for v in row] for row in pos[1:4]]}, d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    x = F["x"]

    # ---- 主な比べ：167・500・833m から100回 ----
    init = init_positions(3)
    main, d = swing(x, init, 100, "共通の場（始め167・500・833m、100回）")
    sh = d["share"]
    # 外側へ飛び越した回（動いた売り場が、ほかの2つの外側へ移った回）
    pos = d["pos"]
    jumps = 0; moved = 0
    for t in range(1, len(pos)):
        i = (t - 1) % 3
        if pos[t][i] != pos[t - 1][i]:
            moved += 1
            others = np.delete(pos[t], i)
            if pos[t][i] < others.min() or pos[t][i] > others.max():
                jumps += 1
    main["moved_n"] = moved; main["jump_outside_n"] = jumps
    main["min_share_per_move_mean"] = float(sh[1:].min(axis=1).mean())
    main["max_share_per_move_mean"] = float(sh[1:].max(axis=1).mean())
    out["main"] = main
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    robust = [main]
    for ini, lab in (([100, 500, 900], "始め100・500・900m"), ([250, 500, 750], "始め250・500・750m"), ([0, 1, 2], "始め0・1・2m")):
        r, dr = swing(x, ini, 100, lab + "、100回")
        # 主な比べと同じ位置になった最初の回（そこから100回目まで同じなら記録。レビューで足した）
        same = [t for t in range(len(pos)) if np.array_equal(dr["pos"][t], pos[t])]
        r["same_as_main_from_move"] = (int(same[0]) if same and all(np.array_equal(dr["pos"][t], pos[t]) for t in range(same[0], len(pos))) else None)
        robust.append(r)
    r400, d400 = swing(x, init, 400, "始め167・500・833m、400回")
    robust.append(r400)
    for k in range(1, 6):
        seed = NO * 100 + k
        r, _ = swing(make_field(seed=seed)["x"], init, 100, f"場の種{seed}、100回")
        robust.append(r)
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write("variant,moves,settled,min_all_pct,max_all_pct,half_min_pct,half_max_pct,final_a,final_b,final_c\n")
        for r in robust:
            f.write(f"{r['label'].replace('、', ' ')},{r['moves']},{r['settled']},{r['min_all']*100:.4f},{r['max_all']*100:.4f},"
                    f"{r['half_min_all']*100:.4f},{r['half_max_all']*100:.4f},{r['final_pos'][0]:.0f},{r['final_pos'][1]:.0f},{r['final_pos'][2]:.0f}\n")
    with open(DATA / "positions_shares_by_move.csv", "w", encoding="utf-8") as f:
        f.write("move,pos_1,pos_2,pos_3,share_1_pct,share_2_pct,share_3_pct\n")
        for t in range(len(pos)):
            f.write(f"{t},{pos[t][0]:.0f},{pos[t][1]:.0f},{pos[t][2]:.0f},{sh[t][0]*100:.2f},{sh[t][1]*100:.2f},{sh[t][2]*100:.2f}\n")

    cols = [BLUE, ORANGE, GREEN]
    t = np.arange(len(pos))
    # ---- 図1：位置の動き（上：全体、下：拡大） ----
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    for i in range(3):
        ax.step(t, pos[:, i], where="post", color=cols[i], lw=1.2, label=f"売り場{i+1}（始め{init[i]:.0f}m）")
        ax2.step(t, pos[:, i], where="post", color=cols[i], lw=1.2)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1000)
    ax.set_ylabel("売り場の位置（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("3つは3回で真ん中へ集まり、そのあとも1つずつ外側へ飛び越し続ける", fontsize=12)
    ax2.set_ylim(495, 510)
    ax2.set_xlabel("動かした回数（1回に1つずつ）"); ax2.set_ylabel("位置（m、495〜510m を拡大）")
    save(fig, f"a{NO}_positions.png", SRC)

    # ---- 図2：取り分の揺れ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, mk in zip(range(3), ("o", "s", "^")):
        ax.plot(t[1:], sh[1:, i] * 100, mk, color=cols[i], ms=3.2, label=f"売り場{i+1}")
    ax.axhline(100 / 3, color=GRAY, lw=0.8, ls="--")
    ax.text(1, 100 / 3 + 1, "等分 33.3%", ha="left", va="bottom", fontsize=9, color=GRAY)
    ax.set_xlim(0, 101); ax.set_ylim(-2, 62)
    ax.set_xlabel("動かした回数（1回に1つずつ）"); ax.set_ylabel("各回のあとの取り分（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.set_title(f"100回のあいだ、取り分は{main['min_all']*100:.2f}% から{main['max_all']*100:.2f}% まで揺れた（挟まれた1つは0% 近く）", fontsize=11.5, pad=8)
    save(fig, f"a{NO}_shares.png", SRC)

    # ---- 図3：確かめの揺れの幅 ----
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yy = np.arange(len(robust))[::-1]
    for y, r in zip(yy, robust):
        c = BLUE if r is main else LIGHT
        ax.plot([r["min_all"] * 100, r["max_all"] * 100], [y, y], color=c, lw=6, solid_capstyle="butt")
        ax.text(r["max_all"] * 100 + 1, y, f"{r['min_all']*100:.2f}〜{r['max_all']*100:.2f}%", va="center", fontsize=8.5)
    ax.set_yticks(yy); ax.set_yticklabels([r["label"] for r in robust], fontsize=8.5)
    ax.set_xlim(0, 118); ax.set_xlabel("各回のあとの取り分の、最小〜最大（%）")
    ax.set_title("始めの位置・回数・客を変えても、どれも落ち着かなかった")
    save(fig, f"a{NO}_checks.png", SRC + "。場を作り直した5通りは make_field(seed=260301〜260305)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
