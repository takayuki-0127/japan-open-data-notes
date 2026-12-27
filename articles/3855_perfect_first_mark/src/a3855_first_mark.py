"""3855 最後まで読んで打つ先の人が、勝てる手と止める手だけを見る後の人に勝つ割合は、始めの1手が真ん中・角・辺で、何%ずつなのか？（三つ並べの遊び）

割合は全部、「全部の道の掛け算」で出す（その選び方で何度も遊んだときの、回の割合）。
確かめだけ、乱数の種 [3855, 1] で、始めの1手ごとに200,000回ずつ回す。
"""
import csv, json
from fractions import Fraction
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の三つ並べの遊び（乱数の種 3849。図は全部数え上げた値{}）"
GAMES = 200_000
SPOT = (("真ん中", CENTER), ("角", CORNER), ("辺", SIDE))
G = Game()
V = G.best()


class Lure(Game):
    """最善の結果を守れる手の中から、相手がでたらめなら勝つ割合のいちばん高い手だけを選ぶ（選び方の名前は lure）"""
    def choice(self, how, t):
        if how != "lure":
            return super().choice(how, t)
        if not hasattr(self, "_c"):
            self._c = (Game.chances(self, "best", "random"), Game.chances(self, "random", "best"))
        x = np.where(self.keep_best(t), self._c[t % 2][:, t % 2][self.after(t) % 3 ** self.n], -1)
        p = self.keep_best(t) & (x >= x.max(axis=1)[:, None] - 1e-12)
        return p / np.maximum(p.sum(axis=1), 1)[:, None]


def knows(foe):
    """相手の選び方を知っていて、勝つ割合をいちばん高くする先の人の、盤ごとの勝つ割合"""
    W = np.zeros(3 ** 9)
    for t in range(9, 0, -1):
        c, e = G.codes[t], G.end[G.codes[t]]; W[c[e == 1]] = 1
        if t < 9:
            g = e == 0; A = G.after(t)[g] % 3 ** 9
            W[c[g]] = np.where(G.free(t)[g], W[A], -1).max(axis=1) if t % 2 == 0 else (G.choice(foe, t)[g] * W[A]).sum(axis=1)
    return W


def decided(foe, start):
    """後の人の何手目の番で、引き分けの盤から先の人の勝ちの盤へ移ったか（回の割合）"""
    P, _ = G.flow("best", foe, start=start); out = {}
    for t in (1, 3, 5, 7):
        g = G.going(t); c = G.codes[t][g]
        w = np.where(G.free(t)[g] & (V[G.after(t)[g] % len(V)] == 1), G.choice(foe, t)[g], 0).sum(axis=1)
        out[t + 1] = 100 * float((P[c] * w)[V[c] == 0].sum())
    return out


def other_build(start):
    """別の作り：1マスずつの組と分数で、最後まで読む先の人が見落とさない後の人に勝つ割合を出す"""
    lines = make_lines(3, 3, 3)
    made = lambda b, p: any(all(b[j] == p for j in l) for l in lines)
    put_ = lambda b, i, p: b[:i] + (p,) + b[i + 1:]

    @lru_cache(None)
    def value(b, p):
        return max(1 if made(c, p) else 0 if 0 not in c else -value(c, 3 - p) for c in (put_(b, i, p) for i in range(9) if b[i] == 0))

    @lru_cache(None)
    def chance(b, p):
        free = [i for i in range(9) if b[i] == 0]
        if p == 1:
            s = {i: 1 if made(put_(b, i, 1), 1) else 0 if 0 not in put_(b, i, 1) else -value(put_(b, i, 1), 2) for i in free}
            pick = [i for i in free if s[i] == max(s.values())]
        else:
            pick = [i for i in free if made(put_(b, i, 2), 2)] or [i for i in free if made(put_(b, i, 1), 1)] or free
        total = Fraction(0)
        for i in pick:
            c = put_(b, i, p)
            total += int(p == 1) if made(c, p) else 0 if 0 not in c else chance(c, 3 - p)
        return total / len(pick)
    return chance(tuple(int(i == start) for i in range(9)), 2)


def order(v):
    """割合の高い順。差が計算の丸めより小さいものは＝でつなぐ"""
    k = sorted(v, key=lambda s: -round(v[s], 9)); out = k[0]
    for a, b in zip(k, k[1:]):
        out += ("＝" if abs(v[a] - v[b]) < 1e-9 else "＞") + b
    return out


def tidy(v):
    """入れ子の値を四捨五入で小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x) for x in v]
    return v if v is None or isinstance(v, str) else rounded(v)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    at = lambda C: {n: [100 * float(x) for x in C[put(i)]] for n, i in SPOT}
    cases = [("主な場", "最後まで読む", "見落とさない", at(G.chances("best", "both"))),
             ("後の人が止める手だけ見る", "最後まで読む", "止める手だけ見る", at(G.chances("best", "block"))),
             ("後の人が勝てる手だけ見る", "最後まで読む", "勝てる手だけ見る", at(G.chances("best", "win"))),
             ("後の人がでたらめ", "最後まで読む", "でたらめ", at(G.chances("best", "random"))),
             ("先の人がさそう手を選ぶ", "最後まで読み、でたらめな相手に勝ちやすい手だけ", "見落とさない", at(Lure().chances("lure", "both"))),
             ("先の人も見落とさないだけ", "見落とさない", "見落とさない", at(G.chances("both", "both"))),
             ("先の人だけがでたらめ", "でたらめ", "見落とさない", at(G.chances("random", "both"))),
             ("2人ともでたらめ", "でたらめ", "でたらめ", at(G.chances()))]
    W = knows("both")
    rows = [{"case": n, "first": a, "second": b, "opening": s, "first_wins": v[0], "second_wins": v[1], "draws": v[2]}
            for n, a, b, c in cases for s, v in c.items()]
    rows += [{"case": "先の人が相手の選び方を知っている", "first": "勝つ割合をいちばん高くする", "second": "見落とさない", "opening": s,
              "first_wins": 100 * W[put(i)], "second_wins": None, "draws": None} for s, i in SPOT]
    out["cases"] = rows
    win = {n: {s: v[0] for s, v in c.items()} for n, _, _, c in cases}
    win["先の人が相手の選び方を知っている"] = {s: 100 * W[put(i)] for s, i in SPOT}
    m = win["主な場"]
    out["gap"] = {n: {"corner_minus_center": v["角"] - v["真ん中"], "center_minus_side": round(v["真ん中"] - v["辺"], 9) + 0.0,
                      "largest_minus_smallest": max(v.values()) - min(v.values()), "order": order(v)} for n, v in win.items()}
    out["opening_any_of_9"] = 100 * float(G.chances("best", "both")[0][0])
    out["opening_mean_of_3"] = sum(m.values()) / 3

    sim = []
    for n, i in SPOT:
        r = G.run("best", "both", GAMES, np.random.default_rng([3855, 1]), put(i))[0]; p = float((r == 0).mean()); a, b = share_band(p, GAMES)
        sim.append({"opening": n, "first_wins": 100 * p, "low": 100 * a, "high": 100 * b, "second_wins_games": int((r == 1).sum())})
    out["played"] = sim
    more = []                # 別の種で20回ずつ回し直す
    for n, i in SPOT:
        p = [float((G.run("best", "both", GAMES, np.random.default_rng([3855, s]), put(i))[0] == 0).mean()) for s in range(2, 22)]
        a, b = share_band(float(np.mean(p)), len(p) * GAMES)
        more.append({"opening": n, "lowest": 100 * min(p), "highest": 100 * max(p), "mean": 100 * float(np.mean(p)), "low": 100 * a, "high": 100 * b})
    out["played_again"] = more
    out["other_build"] = [{"opening": n, "first_wins": str(v := other_build(i)), "pct": 100 * float(v), "equal": abs(float(v) - m[n] / 100) < 1e-12} for n, i in SPOT]

    # 後の人の1つ目の印で、もう先の人の勝ちの盤になる所
    reply = []
    for n, i in SPOT:
        k = np.nonzero(G.codes[1] == put(i))[0][0]; to = [int(V[a]) if f else None for a, f in zip(G.after(1)[k] % len(V), G.free(1)[k])]
        d, r = decided("both", put(i)), decided("random", put(i))
        C = G.chances("best", "both")
        reply.append({"opening": n, "after_reply": to, "losing_replies": sum(x == 1 for x in to), "replies": 8, "first_wins_after_reply": [100 * float(C[a][0]) if f else None for a, f in zip(G.after(1)[k] % len(V), G.free(1)[k])],
                      "decided_at_careful": d, "decided_at_random": r, "sum_careful": sum(d.values()), "sum_random": sum(r.values())})
    out["reply"] = reply

    # 後の人の番に「置けば後の人が並ぶ」盤があるか（最後まで読む先の人が相手のとき）
    P, _ = G.flow("best", "random"); see = 0
    for t in (1, 3, 5, 7):
        g = G.going(t); c = G.codes[t][g]
        see += int((line_spots(G.cells[t][g], 2, G.lines, 3).any(axis=1) & (P[c] > 0)).sum())
    out["boards_where_second_could_line_up"] = see

    with open(RES / "a3855_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    decide = [{"opening": q["opening"], "second": w, "move": t, "decided_pct": v} for q in reply for w, key in (("見落とさない", "decided_at_careful"), ("でたらめ", "decided_at_random")) for t, v in q[key].items()]
    for path, r in ((RES / "cases.csv", rows), (DATA / "decided_at.csv", decide)):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(r[0])); w.writeheader(); w.writerows(tidy(r))

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(7.6, 4.3)); names = [n for n, _ in SPOT]; v = np.array([m[n] for n in names])
    ax.bar(range(3), v, .55, color=BLUE, label="先の人の勝ち"); ax.bar(range(3), 100 - v, .55, bottom=v, color=GRAY, label="引き分け")
    ax.plot(range(3), [s["first_wins"] for s in sim], "o", color=BROWN, ms=6, label="200,000回ずつ回した値")
    for i, y in enumerate(v):
        ax.text(i, y / 2, f"{round_half_up(y, 1)}%", ha="center", va="center", color="white", fontsize=14, weight="bold")
    ax.set_xticks(range(3), names); ax.set_xlim(-.5, 2.5); ax.set_ylim(0, 100); ax.set_xlabel("先の人の始めの1手"); ax.set_ylabel("遊んだ回で割った%")
    ax.set_title("最後まで読む先の人と、勝てる手・止める手だけを見る後の人"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, "a3855_main.png", SRC.format("、点は種 3855 で回した値"))

    # ---- 図2 ----
    panel = [("主な場", "主な場"), ("先の人がさそう手を選ぶ", "先の人が\nさそう手だけを選ぶ"), ("先の人が相手の選び方を知っている", "先の人が相手の\n選び方を知っている"),
             ("先の人も見落とさないだけ", "先の人も\n見落とさないだけ"), ("後の人がでたらめ", "後の人が\nでたらめ"), ("2人ともでたらめ", "2人とも\nでたらめ")]
    fig, axes = plt.subplots(1, 6, figsize=(13, 3.7), sharey=True)
    for ax, (k, lab) in zip(axes, panel):
        y = [win[k][n] for n in names]; ax.bar(range(3), y, .68, color=BLUE)
        for i, a in enumerate(y):
            ax.text(i, a + 1.5, f"{round_half_up(a, 1)}", ha="center", fontsize=10)
        ax.set_xticks(range(3), names, fontsize=10); ax.set_ylim(0, 110); ax.set_yticks(range(0, 101, 20)); ax.set_title(lab, fontsize=11)
    axes[0].set_ylabel("先の人が勝つ割合\n（遊んだ回で割った%）", linespacing=1.5)
    fig.suptitle("手の選び方を変えると、差の大きさも順も動く", y=1.09, fontsize=13)
    save(fig, "a3855_cases.png", SRC.format(""))

    # ---- 図3 ----
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
    for ax, q, (n, start) in zip(axes, reply, SPOT):
        for i in range(9):
            x, y = i % 3, 2 - i // 3
            if i == start:
                ax.add_patch(plt.Circle((x + .5, y + .5), .3, fill=False, ec=BLUE, lw=4)); continue
            w = q["after_reply"][i] == 1
            ax.add_patch(plt.Rectangle((x, y), 1, 1, fc=BLUE if w else GRAY, alpha=.3, lw=0))
            ax.text(x + .5, y + .5, "先の勝ち" if w else "引き分け", ha="center", va="center", fontsize=10)
        for i in range(4):
            ax.plot([0, 3], [i, i], color=INK, lw=1); ax.plot([i, i], [0, 3], color=INK, lw=1)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"始めが{n}：8か所中{q['losing_replies']}か所", fontsize=12)
    fig.suptitle("後の人が1つ目を置いたとき、もう先の人の勝ちに決まる所", y=.97, fontsize=13)
    save(fig, "a3855_first_reply.png", SRC.format("") + "\n丸＝先の人の印。字は、後の人がそこに置いたあと、2人とも最後まで読んだときの結果", y=.13)


if __name__ == "__main__":
    main()
