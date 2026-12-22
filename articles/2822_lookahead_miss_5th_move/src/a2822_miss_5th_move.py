"""2822 読みを深さ4で止めると、5手目に大きく損をする手を見落とす局は1,000局のうち何%なのか？（先読みの深さ）

深さ4どうしの1,000局（Boards(2822, 1000)、誤差0）で、先に動く側の1〜35手目の手を深さ5で読み直し、
「深さ5のいちばん良い手の値−選んだ手の値」が線（主は4点）以上の手が1回でもあった局を数える。
確かめ：線1〜8点、誤差2点、深さ3で止めて4手目、盤を作り直す（種 282201・282202）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(float(x), n)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got, _ = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2822）"
N, LINES, MAIN = 1000, tuple(range(1, 9)), 4
EPS = 1e-4
READ = c.read_moves


def by_head_point(sign, depths=None):
    """同じ値の手が並んだとき、先頭のコマの点の大きい方（sign＝1）・小さい方（−1）を選ばせる read_moves。
    手の値に 先頭の点×0.0001（多くて0.0009点）を足すだけなので、値の違う手の順は変わらない。depths を渡すと、その深さの読みだけに使う"""
    def f(bd, taken, depth, seat=0, sigma=c.SIGMA, remain=c.PLIES, opp_h=None, sel=None):
        q = READ(bd, taken, depth, seat, sigma, remain, opp_h, sel)
        if depths is not None and depth not in depths:
            return q
        s = np.arange(len(taken)) if sel is None else sel
        return q + np.float32(sign * 1e-4) * bd.pt[s[:, None], np.arange(bd.b)[None], taken]
    return f


def read(bd, taken, d, sg, remain):
    return np.concatenate([READ(bd, taken[s:s + 125], d, 0, sg, remain, sel=np.arange(s, min(s + 125, bd.n))) for s in range(0, bd.n, 125)])


def losses(seed, stop=4, sg=0.0):
    """手ごとの損（番×盤）。読み直しは stop+1 手目まで・誤差0。
    alt＝深さ stop で同じ値だった手のうち、読み直しでいちばん良い手を選べたときの損（誤差0のときだけ）"""
    bd = c.Boards(seed, N); g = np.arange(N); loss, alt, ties = [], [], []

    def hook(t, taken, a):
        if t % 2 == 0 and t <= c.PLIES - (stop + 1):
            q = read(bd, taken, stop + 1, 0.0, c.PLIES - t); top = q.max(1)
            loss.append(top - q[g, a])
            if sg == 0:
                p = read(bd, taken, stop, 0.0, c.PLIES - t); tie = p > p.max(1)[:, None] - EPS
                ties.append(tie.sum(1)); alt.append(top - np.where(tie, q, -1e9).max(1))
    p = dict(depth=stop, sigma=sg)
    d, _ = c.play(bd, p, p, hook=hook)
    return np.array(loss), (np.array(alt) if alt else None), d, (np.array(ties) if ties else None)


def table(name, x):
    w = x.max(0); r = []
    for L in LINES:
        k = (w >= L - EPS); p = k.mean()
        r.append({"variant": name, "line": L, "games": int(k.sum()), "game_pct": R(p * 100, 2), "se_point": R(100 * np.sqrt(p * (1 - p) / N), 2),
                  "moves": int((x >= L - EPS).sum()), "move_pct": R((x >= L - EPS).mean() * 100, 3)})
    return r


def main():
    t0 = time.time(); out = start()
    x, alt, diff, ties = losses(2822); print("main", round(time.time() - t0, 1), flush=True)
    rows = table("主（深さ4・誤差0）", x); out["n_moves"] = int(x.size); out["turns"] = int(x.shape[0]); out["main"] = rows
    out["alt_tie_pick"] = table("同じ値の手から選び直せたとき", alt)
    w = x.max(0); hit = x >= MAIN - EPS; times = hit.sum(0)
    out["worst_loss_games"] = {str(k): int((np.rint(w) == k).sum()) for k in range(0, 9)}
    out["loss_is_integer_max_gap"] = float(R(np.abs(x - np.rint(x)).max(), 6))
    out["times_per_game"] = {str(k): int((times == k).sum()) for k in range(0, int(times.max()) + 1)}
    out["move_loss_mean"] = R(x.mean()); out["zero_loss_move_pct"] = R((x < EPS).mean() * 100, 2)
    out["ties"] = {"moves_with_tie_pct": R((ties > 1).mean() * 100, 2), "mean_tied_moves": R(ties.mean(), 3), "missed_moves": int(hit.sum()),
                   "missed_moves_with_tie": int((hit & (ties > 1)).sum()), "missed_moves_avoidable_by_tie": int((hit & (alt < MAIN - EPS)).sum())}
    turns = [{"move": 2 * i + 1, **{f"line{L}": int((x[i] >= L - EPS).sum()) for L in (3, 4, 5)}, "mean_loss": R(x[i].mean())} for i in range(len(x))]
    out["by_turn"] = turns
    rob = list(rows)
    for name, seed, stop, sg in (("誤差2点で選ぶ", 2822, 4, c.SIGMA), ("深さ3で止めて4手目", 2822, 3, 0.0),
                                 ("盤を作り直す（種282201）", 282201, 4, 0.0), ("盤を作り直す（種282202）", 282202, 4, 0.0)):
        y = losses(seed, stop, sg)[0]; rob += table(name, y); print(name, y.shape, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    # 同じ値の手が並んだときの選び方を変える（両方の相手。読み直しの値には足さない）
    tie = []
    for name, sign in (("先頭の点の大きい方", 1), ("先頭の点の小さい方", -1)):
        c.read_moves = by_head_point(sign, (4,))
        y = losses(2822)[0]; c.read_moves = READ
        tie += table(name, y); print(name, round(time.time() - t0, 1), flush=True)
    out["tie_rule"] = tie
    dump(out, "a2822_main.json"); wcsv(c.RES / "main.csv", rows); wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "by_turn.csv", turns)
    wcsv(c.DATA / "games.csv", [{"game": i + 1, "worst_loss": int(np.rint(w[i])), "times_line4": int(times[i]), "end_diff": int(diff[i])} for i in range(N)])

    # 図1：線ごとの割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); v = [r["game_pct"] for r in rows]
    ax.bar(LINES, v, color=[c.ORANGE if L == MAIN else c.LIGHT for L in LINES], width=0.68)
    for L, a in zip(LINES, v):
        ax.text(L, a + 1.5, f"{a:.1f}%", ha="center", fontsize=10, fontweight="bold" if L == MAIN else None)
    ax.set_ylim(0, 105); ax.set_xticks(LINES); ax.set_xticklabels([f"{L}点以上" for L in LINES], fontsize=9.5)
    ax.set_xlabel("「大きく損」とみなす線"); ax.set_ylabel("見落としが1回でもあった局（%）")
    ax.set_title("見落とした局の割合は、線を1点動かすだけで大きく変わる")
    c.save(fig, "a2822_by_line.png", SRC + "。深さ4どうしの1,000局、誤差0。濃い色が主な線")

    # 図2：いつ起きるか
    fig, ax = plt.subplots(figsize=(8, 4.2)); mx = [r["move"] for r in turns]
    ax.plot(mx, [r["line3"] / 10 for r in turns], "o-", color=c.LIGHT, label="3点以上"); ax.plot(mx, [r["line4"] / 10 for r in turns], "o-", color=c.ORANGE, label="4点以上（主な線）")
    ax.plot(mx, [r["line5"] / 10 for r in turns], "o-", color=c.GRAY, label="5点以上")
    ax.set_xticks(mx[::2]); ax.set_ylim(0, None); ax.set_xlabel("何手目の手か（先に動く側の番だけ）"); ax.set_ylabel("その番で見落とした局（%）")
    ax.legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0)); ax.set_ylim(0, max(r["line3"] for r in turns) / 10 * 1.3)
    ax.set_title("1回の番ごとの見落としは少なく、18回の番で積み上がる")
    c.save(fig, "a2822_by_turn.png", SRC + "。深さ4どうしの1,000局、誤差0")

    # 図3：条件を変える
    fig, ax = plt.subplots(figsize=(8, 4.6)); names = []
    for r in rob:
        if r["variant"] not in names: names.append(r["variant"])
    st = [(c.ORANGE, "-", 2.4), (c.INK, "--", 1.5), (c.GREEN, "--", 1.5), (c.LIGHT, "-", 1.5), (c.BLUE, "-", 1.0)]
    for nme, (col, ls, lw) in zip(names, st):
        ax.plot(LINES, [r["game_pct"] for r in rob if r["variant"] == nme], ls, marker="o", ms=4.5, color=col, lw=lw, label=nme)
    ax.axvline(MAIN, color=c.GRAY, lw=0.8, ls=":"); ax.set_ylim(0, 105); ax.set_xticks(LINES); ax.set_xticklabels([f"{L}点" for L in LINES])
    ax.set_xlabel("「大きく損」とみなす線（この点以上）"); ax.set_ylabel("見落としが1回でもあった局（%）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("誤差をまぜると割合は大きく上がる")
    c.save(fig, "a2822_conditions.png", SRC + "。盤の作り直しは乱数の種 282201・282202")
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
