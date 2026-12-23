"""3237 板が1枚もない8×8の角の会場で、最短14歩の所へ着くまでに、平均で最短の何倍歩くか（案内板の置き場所）

歩数の平均と人ごとの散らばりは、置いた割合から式で決まる。2,000人・20,000人を歩かせて照らし、迷い方の置き方を変えて並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_net, know_with, turn, mean_steps, mean_passes, still_walking, slow_mean, walk, mean_band, q_inv, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, KNOW, BOARD, START, PEOPLE, FIELD_SEED, DATA, RES, GRAY, INK)

NO = 3237
REMAKE = (323701, 323702, 323703, 323704, 323705)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"
SHORT, MANY = 14, 20000                                 # 最短の歩数、照らし合わせに歩かせる人数
BACK = np.array([1, 0, 3, 2])                           # 右・左・上・下の、来た道へ戻る向き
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
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else f'"{r[k]}"' if "," in str(r[k]) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3237）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def steps_at(corners, net=NET, start=START, base=KNOW, board=BOARD):
    """板を corners［置き方×枚数］に置いたときの、入口から着くまでの歩数の平均［置き方］（式で解く）"""
    return mean_steps(net, turn(net, know_with(corners, board, base, len(net["far"]))))[:, start]


def always_away():
    """道が分からない人が必ず遠ざかる向きへ進む置き方（遠ざかる向きのない入口の角だけは近づく向き）"""
    a = NET["away"]; other = np.where((a.sum(1) == 0)[:, None], NET["near"], a)
    return (KNOW * NET["near"] + (1 - KNOW) * other)[None]


def no_turn_back():
    """道が分からない人が来た道へは戻らない置き方。［角×来た向き（4＝入口から出る）×4つの向き］へ進む割合"""
    ok = NET["any"] > 0; P = np.zeros((64, 5, 4))
    for d in range(5):
        o = ok.copy()
        if d < 4:
            o[:, BACK[d]] = False
        P[:, d] = KNOW * NET["near"] + (1 - KNOW) * o / o.sum(1, keepdims=True)
    return P


def solve_no_back(P):
    """no_turn_back の歩数の平均（角と来た向きの組ごとに連立の式を解く）"""
    S = 64 * 5; Q = np.zeros((S, S))
    for c in range(63):
        for d in range(5):
            for j in range(4):
                if P[c, d, j] > 0 and NET["to"][c, j] != 63:
                    Q[c * 5 + d, NET["to"][c, j] * 5 + j] += P[c, d, j]
    return float(np.linalg.solve(np.eye(S) - Q, np.ones(S))[START * 5 + 4])


def walk_no_back(P, people, rng):
    """no_turn_back の会場を people 人が歩いた歩数"""
    cum = np.cumsum(P, 2); cum[:, :, 3] = 1; at = np.full(people, START); came = np.full(people, 4); n = np.zeros(people, int); who = np.arange(people)
    while len(who):
        u = rng.random(people)[who]; j = (u[:, None] >= cum[at[who], came[who]]).sum(1)
        at[who] = NET["to"][at[who], j]; came[who] = j; n[who] += 1; who = who[at[who] != 63]
    return n


def people_look(x):
    """人ごとの歩数の散らばり"""
    x = np.asarray(x)
    return {"mean": mean_band(x), "times": [v / SHORT for v in mean_band(x)], "q10_50_90": [int(q_inv(x, q)) for q in (.1, .5, .9)],
            "exact14_pct": float(100 * (x == SHORT).mean()), "over28_pct": float(100 * (x > 2 * SHORT).mean()), "over42_pct": float(100 * (x > 3 * SHORT).mean()),
            "slowest": int(x.max())}


def main():
    out = {"field_check": check_field()}; P0 = turn(NET, know_with(NONE)); e0 = float(steps_at(NONE)[0])
    v = mean_passes(NET, P0)[0]; go = (P0[0] * (NET["near"] > 0)).sum(1); near = float((v * go).sum() / v.sum())
    left = still_walking(NET, P0)[0]; n10, n50, n90 = (int((left > 1 - q).sum()) for q in (.1, .5, .9))
    out["formula"] = {"steps": e0, "times": e0 / SHORT, "near_step_pct": 100 * near, "steps_from_near_step": SHORT / (2 * near - 1),
                      "exact14_pct": float(100 * (1 - left[14])), "over28_pct": float(100 * left[28]), "over42_pct": float(100 * left[42]),
                      "q10_50_90": [n10, n50, n90], "slow_tenth_mean": float(slow_mean(left[None])[0])}
    # 人を歩かせる：共通の場の2,000人、作り直し5通り、20,000人
    x = walk(NET, P0, PEOPLE, np.random.default_rng([FIELD_SEED, 1]))[0]; out["walk2000"] = people_look(x)
    out["remake"] = [{"seed": s, **people_look(walk(NET, P0, PEOPLE, np.random.default_rng([s, 1]))[0])} for s in REMAKE]
    pick = {"mean": lambda r: r["mean"][0], "times": lambda r: r["times"][0], "over28_pct": lambda r: r["over28_pct"], "exact14_pct": lambda r: r["exact14_pct"], "slowest": lambda r: r["slowest"]}
    out["remake_range"] = {k: [min(map(f, out["remake"])), max(map(f, out["remake"]))] for k, f in pick.items()}
    # 迷い方の置き方（式の値と、20,000人を歩かせた値）
    Pa, Pn = always_away(), no_turn_back(); g = lambda k: np.random.default_rng([NO, 100 + k])
    xs = [walk(NET, P0, MANY, g(0))[0], walk(NET, Pa, MANY, g(1))[0], walk_no_back(Pn, MANY, g(2))]
    fs = [e0, float(mean_steps(NET, Pa)[0, START]), solve_no_back(Pn)]
    out["ways"] = [{"way": n, "steps": f, "times": f / SHORT, "walk20000": people_look(y)} for n, f, y in zip(("どの向きもでたらめ（主な置き方）", "必ず遠ざかる向き", "来た道へは戻らない"), fs, xs)]
    out["know"] = [{"know_pct": round(100 * k), "steps": float(steps_at(NONE, base=k)[0]), "times": float(steps_at(NONE, base=k)[0] / SHORT)} for k in (0., .4, .5, .6, .7, .8, .9, 1.)]
    out["size"] = []
    for n in (5, 8, 10, 16):
        N = make_net(n * n - 1, n); e = float(steps_at(NONE, N)[0]); out["size"].append({"corners": f"{n}×{n}", "short": 2 * (n - 1), "steps": e, "times": e / (2 * (n - 1))})
    out["goal"] = []
    for t in (27, 7, 36, 31, 63):
        N = make_net(t); e = float(steps_at(NONE, N)[0]); d = int(N["far"][0]); out["goal"].append({"goal": f"({t % 8},{t // 8})", "short": d, "steps": e, "times": e / d})
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "settings.csv", [{"kind": k, "setting": str(r[f]), "short": r.get("short", SHORT), "steps": r["steps"], "times": r["times"]} for k, f in (("ways", "way"), ("know", "know_pct"), ("size", "corners"), ("goal", "goal")) for r in out[k]])
    ts = np.arange(14, 101, 2); share = [float(100 * (left[t - 1] - left[t])) for t in ts]; got = [float(100 * (x == t).mean()) for t in ts]
    write_csv(DATA / "steps_share.csv", [{"steps": int(t), "formula_pct": a, "walk2000_pct": b} for t, a, b in zip(ts, share, got)])

    # 図1：人ごとの歩数の散らばり
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); m = ts <= 60
    ax.bar(ts[m], np.array(share)[m], width=1.5, color=GRAY, label="式の値"); ax.plot(ts[m], np.array(got)[m], "o", ms=5, mfc="white", mec=INK, lw=0, label="2,000人を歩かせた値")
    top = 15.5; ax.set_ylim(0, top)
    for t, lab in ((14, "最短\n14歩"), (e0, f"平均\n{show(e0)}歩"), (28, "最短の2倍\n28歩")):
        ax.axvline(t, color=INK, lw=1, ls=":" if t != e0 else "-"); ax.text(t + .3, top, lab, va="top", fontsize=9)
    ax.set_xlabel("着くまでの歩数（2歩おきにしか出ない。60歩まで）"); ax.set_ylabel("人の割合（%）"); ax.set_xticks(range(14, 61, 4)); ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("板のない会場で着くまでの歩数は、人ごとに大きく散らばる", fontsize=12)
    save(fig, f"a{NO}_steps_spread.png", SRC + "最短14歩、道が分かる割合60%")

    # 図2：迷い方の置き方と、道が分かる割合
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True, gridspec_kw={"width_ratios": [3, 6]}); ks = [r for r in out["know"] if 40 <= r["know_pct"] <= 90]
    for ax, names, rows, ttl in ((axs[0], ["どの向きも\nでたらめ", "必ず\n遠ざかる", "来た道へは\n戻らない"], out["ways"], "分からない人の動き方（分かる60%）"), (axs[1], [f"{r['know_pct']}%" for r in ks], ks, "道が分かる割合（分からない人はでたらめ）")):
        for i, r in enumerate(rows):
            ax.bar(i, r["times"], width=.6, color=GRAY); ax.text(i, r["times"] + .06, show(r["times"], 4) + "倍", ha="center", fontsize=9)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(names, fontsize=9); ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_title(ttl, fontsize=11)
    axs[0].set_ylabel("平均の歩数は最短の何倍か（式の値）"); axs[0].set_ylim(0, 4.6); axs[1].text(5.45, 4.4, "棒：板なし　点線：最短", ha="right", fontsize=9, color=INK)
    fig.tight_layout(); save(fig, f"a{NO}_ways.png", SRC + "8×8の角、最短14歩")

    # 図3：目的の所の位置と会場の広さ
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, rows, f, ttl in ((axs[0], out["goal"], "goal", "目的の所の角（横, 縦）を変える"), (axs[1], out["size"], "corners", "会場の広さを変える（端から端へ）")):
        for i, r in enumerate(rows):
            ax.bar(i, r["times"], width=.6, color=GRAY); ax.text(i, r["times"] + .03, show(r["times"], 4) + "倍", ha="center", fontsize=9)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([f"{r[f]}\n最短{r['short']}歩" for r in rows], fontsize=9); ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_title(ttl, fontsize=11)
    axs[0].set_ylabel("平均の歩数は最短の何倍か（式の値）"); axs[0].set_ylim(0, 2.25); axs[1].text(3.45, 2.15, "棒：板なし　点線：最短", ha="right", fontsize=9)
    fig.tight_layout(); save(fig, f"a{NO}_goal_and_size.png", SRC + "道が分かる割合60%")


if __name__ == "__main__":
    main()
