"""3285 10×10の会場で片方がでたらめに歩くとき、もう片方は待つのと同じように歩くのとで、会うまでの平均の歩数は何倍違うのか？（はぐれた相手探し）

待つ場合と2人とも歩く場合の平均を、2人の位置の割合を1歩ずつ送って解く。2万組を歩かせた値と照らし、
歩き方の決まり・始めの距離・待つ場所・会場の広さ・見える距離を変えて、何倍かがどう動くかを見る。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, pair_left, pair_mean, mean_steps, make_starts, walk_pairs, mean_band, ratio_band, field_check,
                    rounded, round_half_up, save, FIELD_EXPECTED, FIELD_SEED, PAIRS, WAITS, RES, DATA, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の会場（記事3285。乱数の種 3285）"
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]

def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, np.integer) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def walked(seed, name, hall):
    """作り直しにも使う、2万組の歩かせた歩数"""
    a, b, way = make_starts(seed, PAIRS, hall["side"]); k = list(WAITS).index(name)
    return walk_pairs(hall, a, b, way, WAITS[name], np.random.default_rng([seed, 2, k]))


def show(v, nd=2):
    return f"{round_half_up(v, nd):.{nd}f}"


def hit_means(hall):
    """待つ相手のマス b ごとに、マス a からでたらめに歩いて着くまでの平均の歩数［a×b］（連立の式）"""
    n = hall["n"]; M = np.zeros((n, n))
    for b in range(n):
        k = np.arange(n) != b
        M[k, b] = np.linalg.solve(np.eye(n - 1) - hall["P"][np.ix_(k, k)], np.ones(n - 1))
    return M


def two(hall, M, use):
    """use の組をどれも同じ割合で始めたときの、待つ・2人とも歩く・何倍か"""
    s = use / use.sum(); w = float((M * s).sum()); r = mean_steps(pair_left(hall, start=s))
    return {"wait": w, "both": r, "ratio": w / r}


def no_turn_back(seed, both, hall):
    """会場の外への向きは選ばず、来たマスへすぐには戻らない歩き方。2万組を歩かせた歩数"""
    a, b, _ = make_starts(seed); g = np.random.default_rng([seed, 8])
    p = [a.copy(), b.copy()]; last = [np.full(PAIRS, -1), np.full(PAIRS, -1)]
    go = np.arange(PAIRS); out = np.zeros(PAIRS); t = 0
    while len(go):
        t += 1; old = [q.copy() for q in p]
        for i in range(1 + both):
            c = p[i]; to, dg = hall["to"][c], hall["deg"][c]
            back = (to == last[i][:, None]) & (np.arange(4) < dg[:, None]); hb = back.any(1)
            k = (g.random(len(c)) * (dg - hb)).astype(int); k = np.where(hb & (k >= back.argmax(1)), k + 1, k)
            p[i] = to[np.arange(len(c)), k]; last[i] = c
        hit = (p[0] == p[1]) | ((p[0] == old[1]) & (p[1] == old[0]))
        out[go[hit]] = t; go = go[~hit]; p = [q[~hit] for q in p]; last = [q[~hit] for q in last]
    return out


def resting(hall, q):
    """片方がでたらめに歩き、もう片方は1歩ごとに q の割合で休みながら歩くときの平均の歩数"""
    n = hall["n"]; P = hall["P"]; PB = P * (1 - q) + q * np.eye(n); D = (1 - np.eye(n)) / (n * (n - 1)); S, tot = 1.0, 0.0
    while S > 1e-10:
        tot += S; E = P.T @ D @ PB - D.T * P * PB.T; E[np.arange(n), np.arange(n)] = 0; D = E; S = D.sum()
    return float(tot)


def main():
    out = {"field_check": check_field()}
    H, HI = make_hall(), make_hall(edge="inside"); M, MI = hit_means(H), hit_means(HI); d = H["dist"]
    Lw, Lr = pair_left(H, "wait"), pair_left(H); w, r = mean_steps(Lw), mean_steps(Lr)
    out["main"] = {"wait": w, "both": r, "ratio": w / r, "wait_by_equations": float(M.sum() / 9900),
                   "median_wait": int(np.argmax(Lw <= .5)), "median_both": int(np.argmax(Lr <= .5))}
    a, b = walked(FIELD_SEED, "random_wait", H), walked(FIELD_SEED, "random_random", H)
    out["walked"] = {"wait": mean_band(a), "both": mean_band(b), "ratio": ratio_band(a, b)}
    out["inside"] = two(HI, MI, d > 0)
    x, y = no_turn_back(FIELD_SEED, 0, HI), no_turn_back(FIELD_SEED, 1, HI)
    out["no_turn_back"] = {"wait": mean_band(x), "both": mean_band(y), "ratio": ratio_band(x, y)}
    rows = []
    for s in REMAKE:
        q = [walked(s, "random_wait", H).mean(), walked(s, "random_random", H).mean(), no_turn_back(s, 0, HI).mean(), no_turn_back(s, 1, HI).mean()]
        rows.append({"seed": s, "wait": q[0], "both": q[1], "ratio": q[0] / q[1], "no_turn_back_wait": q[2], "no_turn_back_both": q[3], "no_turn_back_ratio": q[2] / q[3]})
    write_csv(RES / "remake.csv", rows)
    out["remake"] = {k: [min(z[k] for z in rows), max(z[k] for z in rows)] for k in rows[0] if k != "seed"}
    out["parity"] = {nm: {"even": two(h, m, (d > 0) & (d % 2 == 0)), "odd": two(h, m, d % 2 == 1)} for nm, h, m in (("base", H, M), ("inside", HI, MI))}
    dist = [{"distance": k, "pairs": int((d == k).sum()), **two(H, M, d == k)} for k in range(1, 19)]
    write_csv(RES / "by_distance.csv", dist); out["by_distance"] = {z["distance"]: z for z in dist}
    spot = M.sum(0) / 99
    write_csv(DATA / "waiting_place.csv", [{"x": int(H["x"][c]), "y": int(H["y"][c]), "mean_steps": spot[c]} for c in range(100)])
    out["waiting_place"] = {"center_4_4": spot[44], "corner_0_0": spot[0], "edge_4_0": spot[4], "smallest": spot.min(), "largest": spot.max(), "cells_not_longer_than_both": int((spot <= r).sum())}
    side = []
    for sd in (5, 10, 15, 20):
        h = make_hall(sd); q = pair_mean(h, "wait"), pair_mean(h); side.append({"side": sd, "wait": q[0], "both": q[1], "ratio": q[0] / q[1]})
    write_csv(RES / "by_side.csv", side); out["by_side"] = {z["side"]: z for z in side}
    sight = []
    for s in (0, 1, 2, 3):
        q = mean_steps(pair_left(H, "wait", s)), mean_steps(pair_left(H, sight=s)); sight.append({"sight": s, "wait": q[0], "both": q[1], "ratio": q[0] / q[1]})
    write_csv(RES / "by_sight.csv", sight); out["by_sight"] = {z["sight"]: z for z in sight}
    out["resting"] = {"quarter": resting(H, .25), "half": resting(H, .5)}
    write_json("a3285_main.json", out)

    # 図1：歩き方の決まりごとの、待つ・2人とも歩く
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); g = [out["main"], out["inside"], {k: v[0] for k, v in out["no_turn_back"].items()}]
    write_csv(DATA / "walking_rules.csv", [{"rule": n, **{k: z[k] for k in ("wait", "both", "ratio")}} for n, z in zip(("外への向きなら動かない（基本）", "外への向きは選ばない", "さらに来たマスへすぐ戻らない（歩かせた値）"), g)])
    p = np.arange(3); v1, v2 = [z["wait"] for z in g], [z["both"] for z in g]
    ax.bar(p - .19, v1, .36, facecolor="white", edgecolor=ORANGE, lw=1.8, label="片方は待つ"); ax.bar(p + .19, v2, .36, color=ORANGE, edgecolor=ORANGE, lw=1.8, label="2人とも歩く")
    for off, key in ((-.19, "wait"), (.19, "both")):
        m, lo, hi = out["no_turn_back"][key]; ax.errorbar(2 + off, m, [[m - lo], [hi - m]], color=INK, capsize=4, lw=1.1)
    for i in range(3):
        for off, v in ((-.19, v1[i]), (.19, v2[i])): ax.text(i + off, v + 6, show(v, 1), ha="center", fontsize=9.5)
        ax.text(i, max(v1[i], v2[i]) + 26, show(g[i]["ratio"], 4) + "倍", ha="center", fontsize=12)
    ax.set_xticks(p); ax.set_xticklabels(["外への向きなら\nその1歩は動かない（基本）", "外への向きは選ばない", "外への向きは選ばず、\n来たマスへすぐ戻らない"], fontsize=10)
    ax.set_ylim(0, 330); ax.set_ylabel("会うまでの平均の歩数"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("待つと何歩か、2人とも歩くと何歩か：歩き方の決まりで倍率が動く")
    save(fig, "a3285_walking_rules.png", SRC + "。左の2組は式で解いた値、右の1組は2万組を歩かせた値（細い線は平均の幅）", y=-0.04)

    # 図2：始めの距離ごとの倍率
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); k = [z["distance"] for z in dist]; v = [z["ratio"] for z in dist]
    ax.bar(k, v, .7, facecolor="white", edgecolor=INK, lw=1.2, label="待つ÷2人とも歩く")
    ax.axhline(1, color=INK, ls=":", lw=1.2, label="1倍（同じ）"); ax.axhline(2, color=GRAY, ls="--", lw=1.4, label="2倍（2人とも動けば半分、という見込み）")
    for i, z in zip(k, v): ax.text(i, z + .05, show(z), ha="center", fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
    ax.set_xticks(k); ax.set_xlabel("始めの2人の間の歩数"); ax.set_ylabel("何倍か"); ax.set_ylim(0, 3.4); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("隣からの組は1倍、遠くからの組ほど倍率が大きくなりやすい（主な場）")
    save(fig, "a3285_by_distance.png", SRC + "。式で解いた値", y=-0.03)

    # 図3：待つ場所ごとの平均
    fig, ax = plt.subplots(figsize=(6.6, 6.4)); Z = spot.reshape(10, 10)
    ax.imshow(Z, cmap="Greys", vmin=100, vmax=1100, origin="lower")
    for c in range(100): ax.text(H["x"][c], H["y"][c], show(spot[c], 0), ha="center", va="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.set_xlabel("横のマス"); ax.set_ylabel("縦のマス")
    ax.set_xticks(np.arange(-.5, 10), minor=True); ax.set_yticks(np.arange(-.5, 10), minor=True); ax.grid(which="minor", color=INK, lw=.4); ax.tick_params(which="minor", length=0)
    ax.set_title(f"待つマスごとの、見つけてもらうまでの平均の歩数\n（2人とも歩くと{show(r, 1)}歩。濃いほど長い）", fontsize=12)
    save(fig, "a3285_waiting_place.png", SRC + "。式で解いた値。歩く人は別のマスのどれかから始まる", y=0.0)


if __name__ == "__main__":
    main()
