"""3239 同じ16枚を、人の多く通る角から順に置くのと、でたらめな角に置くのとで、平均の歩数は何歩違うか（案内板の置き場所）

置き方が決まれば歩数の平均は式で決まる。でたらめな置き方の散らばりと、記録を取り直したときの違いを数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_net, know_with, turn, mean_steps, mean_passes, walk, busy_order, make_field, mean_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, KNOW, BOARD, BOARDS, START, DATA, RES, BLUE, ORANGE, INK)

NO = 3239
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
COUNT_LIST = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48)
MANY = 20000                                            # 照らし合わせに歩かせる人数
NONE = np.empty((1, 0), int)                            # 板なし
NET = make_net()


def show(v, nd=2):
    """図の数字（四捨五入。割合の計算で出る小数の端の誤差は、先に9桁で丸めて消す）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}".replace("-", "−")


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3237）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_at(corners, net=NET, start=START, base=KNOW, board=BOARD):
    """板を corners［置き方×枚数］に置いたときの、入口から着くまでの歩数の平均［置き方］（式で解く）"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def one_by_one(m=BOARDS):
    """1枚ずつ、足すといちばん歩数の縮む角を式で選んで足した順"""
    c = []
    for _ in range(m):
        rest = [k for k in range(63) if k not in c]; c.append(rest[int(steps_at([c + [k] for k in rest]).argmin())])
    return c


def compare(order, top, m):
    """m 枚での、人の多い角・でたらめ・差（人の多い角−でたらめ）"""
    r = steps_at(order[:, :m]); b = float(steps_at(top[:m])[0]); a = mean_band(r)
    return {"boards": m, "busy": b, "random": a, "diff": [b - a[0], b - a[2], b - a[1]], "random_10_90": [float(q_inv(r, q)) for q in (.1, .9)],
            "random_best": float(r.min()), "random_better_pct": [100 * v for v in mean_band(r < b)], "random_better": int((r < b).sum())}, r


def main():
    out = {"field_check": check_field()}; F = make_field(); o = F["order"]; seen = F["seen"][0]; top = busy_order(seen)[0]; e0 = float(steps_at(NONE)[0]); out["steps0"] = e0
    out["by_boards"] = []
    for m in COUNT_LIST:
        r, v = compare(o, top, m); out["by_boards"].append(r)
        if m == BOARDS:
            out["main"], all16 = r, v
    c = one_by_one(); out["one_by_one"] = {"corners": c, "steps": float(steps_at(c)[0]), "minus_busy": float(steps_at(c)[0] - out["main"]["busy"]), "same_corners_as_busy": int(np.isin(c, top[:BOARDS]).sum())}
    out["busy_corners"] = top[:BOARDS].tolist(); out["busy_passes"] = seen[top[:BOARDS]].tolist()
    out["remake"] = []
    for s in REMAKE:
        G = make_field(s); t = busy_order(G["seen"][0])[0]; a, b = compare(G["order"], t, BOARDS)[0], compare(G["order"], t, 4)[0]
        out["remake"].append({"seed": s, "busy16": a["busy"], "random16": a["random"][0], "diff16": a["diff"][0], "random_better16": a["random_better"], "random_best16": a["random_best"], "diff4": b["diff"][0], "random_better4_pct": b["random_better_pct"][0], "corners4": "・".join(map(str, t[:4]))})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k not in ("seed", "corners4")}
    out["know"] = []                                    # 道が分かる割合を変える（人の多さは、式で解いた通る回数の平均の順）
    for kn in (.4, .5, .6, .7, .8):
        t = busy_order(np.round(mean_passes(NET, turn(NET, know_with(NONE, base=kn))), 9))[0, :BOARDS]; b, r = float(steps_at(t, base=kn)[0]), float(steps_at(o[:, :BOARDS], base=kn).mean())
        out["know"].append({"know_pct": round(100 * kn), "busy": b, "random": r, "diff": b - r})
    x = walk(NET, turn(NET, know_with(top[:BOARDS])), MANY, np.random.default_rng([NO]))[0]; out["walk_busy16"] = mean_band(x)
    P = turn(NET, know_with(o[:, :BOARDS]))             # でたらめな置き方1つにつき1人ずつ（10,000人）を10回
    xs = [walk(NET, P, len(o), np.random.default_rng([NO, k]))[0] for k in range(1, 11)]
    out["walk_random16"] = {"first10000": mean_band(xs[0]), "all100000": mean_band(np.mean(xs, 0))}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_boards.csv", [{"boards": r["boards"], "busy": r["busy"], "random": r["random"][0], "random_lo": r["random"][1], "random_hi": r["random"][2], "diff": r["diff"][0], "diff_lo": r["diff"][1], "diff_hi": r["diff"][2], "random_q10": r["random_10_90"][0], "random_q90": r["random_10_90"][1], "random_better_pct": r["random_better_pct"][0]} for r in out["by_boards"]])
    rank = {int(k): i + 1 for i, k in enumerate(top)}
    write_csv(DATA / "corners.csv", [{"corner": k, "x": k % 8, "y": k // 8, "passes": int(seen[k]), "busy_rank": rank[k], "one_by_one_rank": c.index(k) + 1 if k in c else ""} for k in range(63)])
    edges = np.arange(18.2, 22.01, .1); h = np.histogram(all16, edges)[0] / 100
    write_csv(DATA / "random16_steps.csv", [{"from": float(a), "to": float(b), "pct": float(p)} for a, b, p in zip(edges[:-1], edges[1:], h)])

    # 図1：でたらめな10,000通りの中での位置
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); ax.bar(edges[:-1], h, width=.092, align="edge", color=BLUE, label="でたらめな角に置く（10,000通り）"); t = h.max() * 1.25; ax.set_ylim(0, t); ax.set_xlim(17.7, 22.6)
    b, g, r = out["main"]["busy"], out["one_by_one"]["steps"], out["main"]["random"][0]
    ax.axvline(b, color=ORANGE, lw=2.4, label="人の多い角から置く"); ax.axvline(g, color=INK, lw=1.4, ls="--", label="1枚ずつ、いちばん縮む角を選ぶ"); ax.axvline(r, color=INK, lw=1, ls=":")
    ax.text(b + .04, t * .62, show(b, 4) + "歩", fontsize=9.5); ax.text(g - .04, t * .62, show(g, 4) + "歩", ha="right", fontsize=9.5); ax.text(r + .04, t * .99, f"平均\n{show(r, 4)}歩", va="top", fontsize=9.5)
    ax.set_xlabel("着くまでの歩数の平均（16枚。左ほど少ない）"); ax.set_ylabel("置き方の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("16枚では、人の多い角に届くでたらめな置き方は10,000通りの中になかった", fontsize=12); save(fig, f"a{NO}_among_random.png", SRC + "場を作り直した5通りのうち1つでは、10,000通りに1通りだけ届いた")

    # 図2：枚数ごとの差
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); X = np.arange(len(COUNT_LIST))
    for i, r in enumerate(out["by_boards"]):
        v, lo, hi = r["diff"]; ax.bar(i, v, width=.62, color="white", edgecolor=INK, lw=1.2, label="人の多い角 − でたらめの平均" if i == 0 else None); ax.plot([i, i], [lo, hi], color=INK, lw=1.2); ax.text(i, v + (.05 if v > 0 else -.06), show(v), ha="center", va="bottom" if v > 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(X); ax.set_xticklabels([f"{m}枚" for m in COUNT_LIST], fontsize=9); ax.set_ylim(-1.85, .55); ax.set_ylabel("平均の歩数の差（歩）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.text(X[-1] + .45, .42, "0より上：人の多い角の方が多く歩く", ha="right", fontsize=9); ax.set_title("4枚までは、人の多い角から置く方が多く歩き、5枚から逆になる", fontsize=12); save(fig, f"a{NO}_by_boards.png", SRC + "でたらめは10,000通りの平均。記録は2,000人")

    # 図3：角の見取り図
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.7)); sets = (("人の多い角から4枚", top[:4], ORANGE), ("人の多い角から16枚", top[:BOARDS], ORANGE), ("1枚ずつ、いちばん縮む角を16枚", c, INK))
    for ax, (ttl, cs, col) in zip(axs, sets):
        for k in range(8):
            ax.plot([0, 7], [k, k], color=INK, lw=.4, alpha=.35, zorder=1); ax.plot([k, k], [0, 7], color=INK, lw=.4, alpha=.35, zorder=1)
        for k in range(63):
            on = k in list(cs); ax.scatter(k % 8, k // 8, s=30 + seen[k] / 6, color=col if on else "white", edgecolor=INK, lw=.8, zorder=2)
        ax.scatter(7, 7, s=60, marker="s", color="white", edgecolor=INK, zorder=2); ax.text(0, -.62, "入口", ha="center", va="top", fontsize=9); ax.text(7, 7.45, "目的の所", ha="center", fontsize=9)
        ax.set_xlim(-.8, 7.9); ax.set_ylim(-1.2, 8); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{ttl}\n平均{show(steps_at(cs)[0], 4)}歩", fontsize=11)
    save(fig, f"a{NO}_maps.png", SRC + "塗った丸が板のある角。丸の大きさは板のない会場で2,000人が通った回数", y=.12)


if __name__ == "__main__":
    main()
