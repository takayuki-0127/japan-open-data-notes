"""3853 1手ごとに5%・10%・20%の割合ででたらめに置いてしまう人は、まちがえない人に何%ずつ負け、
先に始めるのと後に始めるのとで何倍違うのか？（三つ並べの遊び）

割合は全部、「全部の道の掛け算」で出す（2人をその選び方で何度も遊ばせたときの、回の割合）。
確かめだけ、乱数の種 [3853, 1] で200,000回ずつ回す。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の三つ並べの遊び（乱数の種 3849。図は全部数え上げた値{}）"
RATES = (.01, .05, .10, .20, .40, 1.0)
MAIN = (.05, .10, .20)
GAMES = 200_000
SPOT = (("真ん中", CENTER), ("角", CORNER), ("辺", SIDE))
G = Game()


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


def pair(e, foe, g=G):
    """割合 e でまちがえる人が、先に始めて負ける割合・後に始めて負ける割合・何倍か（%）"""
    a, b = g.chances(("slip", e), foe)[0], g.chances(foe, ("slip", e))[0]
    return {"rate_pct": 100 * e, "first_loses": 100 * a[1], "second_loses": 100 * b[0], "ratio": b[0] / a[1],
            "gap_pt": 100 * (b[0] - a[1]), "first_wins": 100 * a[0], "second_wins": 100 * b[1],
            "first_draws": 100 * a[2], "second_draws": 100 * b[2]}


def when_lost(first, second, loser):
    """引き分けの盤から、loser（0＝先の人、1＝後の人）の負けの盤へ移った手番ごとの、回の割合"""
    P, _ = G.flow(first, second); V, bad = G.best(), -1 if loser == 0 else 1
    who = first if loser == 0 else second
    out = []
    for t in range(loser, 9, 2):
        g = G.going(t); c = G.codes[t][g]; still = V[c] == 0
        to = V[G.after(t)[g] % len(V)] == bad
        def miss(how):
            w = np.where(G.free(t)[g] & to, G.choice(how, t)[g], 0).sum(axis=1)
            return float((P[c] * w)[still].sum())
        here = float(P[c][still].sum())
        out.append({"move": t + 1, "still_draw": 100 * here, "lost_here": 100 * miss(who),
                    "random_mark_loses": 100 * miss("random") / here if here else 0.0,
                    "boards_mean": 100 * float(np.mean((to & G.free(t)[g]).sum(axis=1)[still] / G.free(t)[g].sum(axis=1)[still]))})
    return out


def tidy(v):
    """入れ子の値を四捨五入で小数4桁にそろえる（文字はそのまま）"""
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x) for x in v]
    return v if isinstance(v, str) else rounded(v)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(tidy(rows))


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    main_rows = [pair(e, "best") for e in RATES]
    out["main"] = main_rows

    # 回して確かめる
    sim = []
    for e in MAIN:
        a = G.run(("slip", e), "best", GAMES, np.random.default_rng([3853, 1]))[0]
        b = G.run("best", ("slip", e), GAMES, np.random.default_rng([3853, 1]))[0]
        p, q = float((a == 1).mean()), float((b == 0).mean())
        sim.append({"rate_pct": 100 * e, "first_loses": 100 * p, "first_low": 100 * share_band(p, GAMES)[0], "first_high": 100 * share_band(p, GAMES)[1],
                    "second_loses": 100 * q, "second_low": 100 * share_band(q, GAMES)[0], "second_high": 100 * share_band(q, GAMES)[1],
                    "wins": int((a == 0).sum() + (b == 1).sum())})
    out["played"] = sim

    # 何手目で負けの盤に入ったか
    lost = []
    for e in MAIN:
        for loser, name in ((0, "先に始めた"), (1, "後に始めた")):
            r = when_lost(*((("slip", e), "best") if loser == 0 else ("best", ("slip", e))), loser)
            s = sum(x["lost_here"] for x in r)
            lost += [{"rate_pct": 100 * e, "who": name, **x, "share_of_losses": 100 * x["lost_here"] / s} for x in r]
            out[f"lost_sum_{round(100 * e)}_{'first' if loser == 0 else 'second'}"] = s
    out["when_lost"] = lost

    # 相手を変える
    lure = Lure()
    foes = []
    for name, foe, g in (("まちがえない人（主な場）", "best", G), ("見落とさないだけの人", "both", G),
                         ("さそう手を選ぶ、まちがえない人", "lure", lure)):
        foes += [{"foe": name, **pair(e, foe, g)} for e in MAIN]
    for e in MAIN:       # 2人とも同じ割合でまちがえる
        c = G.chances(("slip", e), ("slip", e))[0]
        foes.append({"foe": "同じ割合でまちがえる人", "rate_pct": 100 * e, "first_loses": 100 * c[1], "second_loses": 100 * c[0],
                     "ratio": c[0] / c[1], "gap_pt": 100 * (c[0] - c[1]), "first_wins": 100 * c[0], "second_wins": 100 * c[1],
                     "first_draws": 100 * c[2], "second_draws": 100 * c[2]})
    out["foes"] = foes

    # まちがえない人の1手目の所を決めると
    opening = []
    for e in MAIN:
        c = G.chances("best", ("slip", e)); base = pair(e, "best")["first_loses"]
        for name, i in SPOT:
            k = G.codes[1] == put(i); m = G.free(1)[k][0]
            bad = int(((G.best()[G.after(1)[k][0] % 3 ** 9] == 1) & m).sum())
            opening.append({"rate_pct": 100 * e, "opening": name, "second_loses": 100 * c[put(i)][0], "ratio_to_first": 100 * c[put(i)][0] / base,
                            "bad_replies": bad, "replies": int(m.sum())})
    out["opening"] = opening

    with open(RES / "a3853_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    write(RES / "loses_by_rate.csv", main_rows)
    write(RES / "foes.csv", foes)
    write(DATA / "when_lost.csv", lost)

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3); rows = [main_rows[i] for i in (1, 2, 3)]
    for d, key, col, lab in ((-.19, "first_loses", ORANGE, "先に始めて負ける（後の人の勝ち）"), (.19, "second_loses", BLUE, "後に始めて負ける（先の人の勝ち）")):
        v = [r[key] for r in rows]; ax.bar(x + d, v, .36, color=col, label=lab)
        ax.plot(x + d, [s[key] for s in sim], "o", color=BROWN, ms=5, label="200,000回ずつ回した値" if d > 0 else None)
        for i, y in enumerate(v):
            ax.text(i + d, y + 1, f"{round_half_up(y, 1)}%", ha="center", fontsize=10)
    ax.set_xticks(x, [f"1手ごとに{round(r['rate_pct'])}%\n（後÷先＝{round_half_up(r['ratio'], 2):.2f}倍）" for r in rows])
    ax.set_ylim(0, 45); ax.set_ylabel("負ける割合（遊んだ回で割った%）"); ax.set_xlabel("でたらめに置いてしまう割合")
    ax.set_title("相手がまちがえないこの場で、負ける割合"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    save(fig, "a3853_loses.png", SRC.format("、点は種 3853 で回した値"), y=-.08)

    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for who, col in (("先に始めた", ORANGE), ("後に始めた", BLUE)):
        r = [q for q in lost if q["who"] == who and abs(q["rate_pct"] - 10) < 1e-9]
        ax.bar([q["move"] for q in r], [q["lost_here"] for q in r], .7, color=col, label=f"{who}人（合わせて{round_half_up(sum(q['lost_here'] for q in r), 1)}%）")
        for q in r:
            ax.text(q["move"], q["lost_here"] + .15, f"{round_half_up(q['lost_here'], 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(1, 10), [f"{i}手目" for i in range(1, 10)]); ax.set_ylim(0, 8)
    ax.set_ylabel("その手で負けの盤に入った回\n（遊んだ回で割った%）", linespacing=1.5); ax.set_title("1手ごとに10%でたらめに置く人が、負けの盤に入った手")
    ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3853_when_lost.png", SRC.format(""), y=-.02)

    # ---- 図3 ----
    names = ["まちがえない人（主な場）", "見落とさないだけの人", "さそう手を選ぶ、まちがえない人", "同じ割合でまちがえる人"]
    show = ["まちがえない人\n（主な場）", "見落とさない\nだけの人", "さそう手を選ぶ、\nまちがえない人", "同じ割合で\nまちがえる人"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); r = [next(q for q in foes if q["foe"] == n and abs(q["rate_pct"] - 10) < 1e-9) for n in names]
    for d, key, col, lab in ((-.19, "first_loses", ORANGE, "先に始めて負ける"), (.19, "second_loses", BLUE, "後に始めて負ける")):
        ax.bar(np.arange(4) + d, [q[key] for q in r], .36, color=col, label=lab)
        for i, q in enumerate(r):
            ax.text(i + d, q[key] + .4, f"{round_half_up(q[key], 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(4), [f"{s}\n{round_half_up(q['ratio'], 2):.2f}倍" for s, q in zip(show, r)]); ax.set_ylim(0, 28)
    ax.set_ylabel("負ける割合（遊んだ回で割った%）"); ax.set_title("相手を変えたとき（1手ごとに10%でたらめに置く人）"); ax.legend(frameon=False, fontsize=9.5)
    save(fig, "a3853_foes.png", SRC.format("。倍は 後÷先"), y=-.06)


if __name__ == "__main__":
    main()
