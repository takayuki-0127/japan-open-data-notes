"""3857 1人の印を3個までにして、4個目を置くといちばん古い印が消える決まりにすると、終わるまでの手数と先の人の勝つ割合は、
ふつうの決まりとどれだけ違うのか？（三つ並べの遊び）

全部の道の割合を足し合わせて出す（くり返しの乱数は、確かめの200,000回だけに使う）。
いつまでも終わらない回は、手数の打ち切りでなく「そこから勝ちに行ける道があるか」で決める。
"""
import csv
import json
from common import *

NO = 3857
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）"
N = np.arange
RULES = [  # 名前、印の数、並びを見る時
    ("3個まで・消えたあとに見る", 3, "after"), ("3個まで・消える前に見る", 3, "before"),
    ("3個まで・先に消して、そのマスにも置ける", 3, "lift"), ("4個まで・消えたあとに見る", 4, "after")]
WHO = [("でたらめどうし", "random"), ("見落とさない2人", "both")]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summary(first, second, draw, by_move):
    """first・second・draw＝全部の回で割った割合。by_move＝手数ごとの終わる割合"""
    n = N(len(by_move)); done = by_move.sum(); cum = np.cumsum(by_move)
    end = done > 1e-9
    return {"never_pct": 100 * max(0.0, 1 - done) if 1 - done > 1e-9 else 0.0,
            "mean_moves_of_ended": float((by_move * n).sum() / done) if end else None,
            "median_moves_of_ended": int(np.searchsorted(cum / done, 0.5 - 1e-12)) if end else None,
            "q90_moves_of_ended": int(np.searchsorted(cum / done, 0.9 - 1e-12)) if end else None,
            "first_pct": 100 * first, "second_pct": 100 * second, "draw_pct": 100 * draw,
            "first_of_decided_pct": 100 * first / (first + second) if end else None,
            "first_minus_second": 100 * (first - second),
            "over_9_moves_pct": 100 * (1 - cum[min(9, len(cum) - 1)]), "over_50_moves_pct": 100 * (1 - cum[min(50, len(cum) - 1)])}


# ---------------- 別の作り：始めの盤から着ける並びだけを1つずつたどる ----------------
LINES = [frozenset(l) for l in make_lines(3, 3, 3)]


def has_line(cells):
    s = set(cells)
    return any(l <= s for l in LINES)


def graph(keep, check, how):
    """並び＝（次に置く人の印、相手の印）。どちらも古い順。返り値：並びの一覧、勝ちの割合、行き先"""
    def finish(me, c):
        """c に置いたあと残る印と、並んだか"""
        kept = (me + (c,))[-keep:]
        return kept, has_line(me + (c,) if check == "before" else kept)
    start = ((), ()); index = {start: 0}; order = [start]; win, edges = [], []
    k = 0
    while k < len(order):
        me, ot = order[k]
        used = set(ot) | set(me[1:] if check == "lift" and len(me) == keep else me)
        free = [i for i in range(9) if i not in used]
        pick = free
        if how == "both":
            pick = [i for i in free if finish(me, i)[1]] or [i for i in free if finish(ot, i)[1]] or free
        w, out = 0.0, []
        for c in pick:
            kept, made = finish(me, c)
            if made:
                w += 1 / len(pick)
                continue
            nx = (ot, kept)
            if nx not in index:
                index[nx] = len(order); order.append(nx)
            out.append((index[nx], 1 / len(pick)))
        win.append(w); edges.append(out); k += 1
    return order, np.array(win), edges


def look_graph(keep, check, how, steps):
    order, win, edges = graph(keep, check, how)
    row = np.array([k for k, e in enumerate(edges) for _ in e]); to = np.array([j for e in edges for j, _ in e])
    w = np.array([p for e in edges for _, p in e])
    # 勝ちに行ける道がある並び（終わりから逆にたどる）
    can = win > 0
    while True:
        new = can.copy(); np.logical_or.at(new, row, can[to])
        if (new == can).all():
            break
        can = new
    mass = np.zeros(len(order)); mass[0] = 1; ended = [0.0]
    for t in range(steps):
        ended.append(float((mass * win).sum()))
        mass = np.bincount(to, weights=mass[row] * w, minlength=len(order))
    out = {"arrangements": len(order), "arrangements_without_way_to_win": int((~can).sum()),
           "never_pct": 100 * float(mass[~can].sum()), "can_still_end_pct": 100 * float(mass[can].sum())}
    # 終わらない並びが、置いた人まで同じ並びに何手で戻るか（次に置くマスが1つしかないときだけ）
    dead = [k for k in np.nonzero(~can)[0] if len(edges[k]) == 1 and len(order[k][0]) == keep and len(order[k][1]) == keep]
    if keep == 4:
        period, period_board = {}, {}
        for k in dead:
            j, n, nb = k, 0, 0
            cells = tuple(map(frozenset, order[k]))
            while True:
                j = edges[j][0][0]; n += 1
                a = tuple(map(frozenset, order[j]))
                if not nb and n % 2 == 0 and a == cells:
                    nb = n
                if j == k and n % 2 == 0:   # 置いた人も同じ並び（奇数手なら先の人と後の人が入れかわった形）
                    break
            period[n] = period.get(n, 0) + 1; period_board[nb] = period_board.get(nb, 0) + 1
        out["repeat_after_moves"] = {str(a): b for a, b in sorted(period.items())}
        out["repeat_same_cells_after_moves"] = {str(a): b for a, b in sorted(period_board.items())}
        k = min(dead); path = [order[k]]
        for _ in range(18):
            k = edges[k][0][0]; path.append(order[k])
        out["example"] = [[list(a), list(b)] for a, b in path]
    return out, np.array(ended)


def play(games, rng):
    """3個まで・消えたあとに見る・でたらめどうしを1回ずつ遊ぶ。1手ごとに random((回数, 9)) を引き、空きの中でいちばん大きいマスに置く"""
    q = np.full((2, games, 3), -1); live = N(games); count, total = np.zeros(2, int), 0
    L = np.zeros(512, bool)
    for l in make_lines(3, 3, 3):
        m = sum(1 << i for i in l); L |= (N(512) & m) == m
    t = 0
    while len(live):
        u = rng.random((games, 9))[live]; p = t % 2; a = q[0, live]; b = q[1, live]
        for x in (a, b):
            for j in range(3):
                ok = x[:, j] >= 0; u[N(len(live))[ok], x[ok, j]] = -1
        c = u.argmax(1); mine = np.concatenate([q[p, live][:, 1:], c[:, None]], 1); q[p, live] = mine
        bits = np.where(mine >= 0, 1 << np.maximum(mine, 0), 0).sum(1); made = L[bits]; t += 1
        count[p] += made.sum(); total += t * made.sum(); live = live[~made]
    return count, total


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    assert got == FIELD_EXPECTED
    rows, curves, moves = [], {}, {}
    g = Game()
    for wn, how in WHO:
        _, d = g.flow(how, how); s = d.sum(0)
        rows.append({"rule": "ふつうの決まり", "players": wn, **summary(s[0], s[1], s[2], d.sum(1))})
        moves["ふつうの決まり", wn] = d.sum(1)
        won = d[:, :2].sum(1); rows[-1]["mean_moves_of_decided"] = float((won * N(10)).sum() / won.sum())
    checks = []
    for rn, keep, ck in RULES:
        for wn, how in WHO:
            steps = 400 if keep == 4 or (ck == "lift" and how == "both") else 5000
            o, left = vanish(keep, how, ck, max_steps=steps); e = o.sum(1)
            rows.append({"rule": rn, "players": wn, **summary(o[:, 0].sum(), o[:, 1].sum(), 0.0, e)})
            rows[-1]["mean_moves_of_decided"] = rows[-1]["mean_moves_of_ended"]
            moves[rn, wn] = e
            r, e2 = look_graph(keep, ck, how, len(e) - 1)
            r = {"rule": rn, "players": wn, "steps": len(e) - 1, "left_pct": 100 * left, **r,
                 "max_diff_by_move_pct": float(100 * np.abs(e - e2).max()),
                 "last_move_that_ends": int(np.nonzero(e > 1e-15)[0].max()) if e.sum() else None}
            checks.append(r); print({k: (v if v is None or isinstance(v, (str, int)) else round_half_up(v)) for k, v in rows[-1].items()}, {k: v for k, v in r.items() if k != "example"}, flush=True)
    rows = [{k: (v if v is None or isinstance(v, (str, int)) else round_half_up(v)) for k, v in r.items()} for r in rows]
    out["rules"] = rows
    out["never_end_check"] = [{k: (float(f"{v:.3g}") if k == "max_diff_by_move_pct" else round_half_up(v) if isinstance(v, float) else v) for k, v in r.items()} for r in checks]
    # 止めた所までの平均（止めた回をその手数と数える）は、止める所で動く
    out["if_stopped"] = []
    for wn, _ in WHO:
        e = moves[RULES[3][0], wn]
        out["if_stopped"].append({"players": wn, **{f"mean_if_stopped_at_{m}": round_half_up((e[:m + 1] * N(len(e[:m + 1]))).sum() + m * (1 - e[:m + 1].sum())) for m in (50, 100, 400)}})
    c, total = play(200_000, np.random.default_rng([NO, 1]))
    lo, hi = share_band(c[0] / 200_000, 200_000)
    out["played"] = rounded({"games": 200_000, "first_pct": 100 * c[0] / 200_000, "second_pct": 100 * c[1] / 200_000, "first_band_pct": [100 * lo, 100 * hi], "mean_moves": total / 200_000})
    print(out["if_stopped"], out["played"])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "rules.csv", rows)
    by = []
    for m in range(0, 61):
        by.append({"moves": m, **{f"ended_pct_{r}_{w}": round_half_up(100 * (moves[rn, wn][m] if m < len(moves[rn, wn]) else 0))
                   for r, rn in (("ordinary", "ふつうの決まり"), ("keep3", RULES[0][0]), ("keep4", RULES[3][0])) for w, wn in (("random", WHO[0][0]), ("both", WHO[1][0]))}})
    write_csv(DATA / "ended_by_move.csv", by)

    R = {(r["rule"], r["players"]): r for r in rows}
    # ---- 図1：手数ごとの終わる割合 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); a, b = moves["ふつうの決まり", WHO[0][0]], moves[RULES[0][0], WHO[0][0]]
    x = N(5, 41)
    ax.bar(x[:5] - 0.2, 100 * a[5:10], 0.4, color=LIGHT, label="ふつうの決まり（9手目の12.6984%は引き分け）")
    ax.bar(x + 0.2, 100 * b[5:41], 0.4, color=PURPLE, label="3個まで（4個目を置くといちばん古い印が消える）")
    ax.set_xlabel("終わった手数"); ax.set_ylabel("終わる割合（%、遊んだ回で割る）"); ax.set_xticks(range(5, 41, 5)); ax.legend(frameon=False, fontsize=9.5)
    ax.text(40.5, 6, f"41手目以後に終わる回：{round_half_up(100 * (1 - b[:41].sum()), 2)}%", ha="right", fontsize=9.5)
    ax.set_title("印が3個までになると、終わる手数が長く尾を引く（でたらめどうし）")
    save(fig, f"a{NO}_moves.png", SRC + "。全部の道の割合を足した値")
    # ---- 図2：勝ち負けと、いつまでも終わらない回 ----
    names = ["ふつうの決まり"] + [r[0] for r in RULES]
    short = ["ふつうの決まり", "3個まで\n消えたあとに見る", "3個まで\n消える前に見る", "3個まで\n先に消す", "4個まで\n消えたあとに見る"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    for ax, (wn, _) in zip(axes, WHO):
        base = np.zeros(5)
        for key, col, lab in (("first_pct", BLUE, "先の人の勝ち"), ("second_pct", ORANGE, "後の人の勝ち"), ("draw_pct", GRAY, "引き分け"), ("never_pct", "white", "いつまでも終わらない")):
            v = np.array([R[n, wn][key] for n in names])
            ax.barh(N(5), v, left=base, color=col, label=lab, height=0.62, edgecolor=INK if col == "white" else col, hatch="///" if col == "white" else None, lw=0.6)
            for i in range(5):
                if v[i] > 7:
                    ax.text(base[i] + v[i] / 2, i, f"{round_half_up(v[i], 1)}", ha="center", va="center", fontsize=9.5, color=INK if col in ("white", GRAY) else "white",
                            bbox=dict(fc="white", ec="none", pad=1.5) if col == "white" else None)
            base += v
        ax.set_yticks(N(5)); ax.set_yticklabels(short, fontsize=9.5); ax.set_xlim(0, 100); ax.set_xlabel("割合（%、遊んだ全部の回で割る）"); ax.set_title(wn)
    axes[0].set_ylim(4.75, -0.5)
    axes[0].text(100, 4.53, "終わらない 1.3", ha="right", va="center", fontsize=9)
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=9.5)
    save(fig, f"a{NO}_results.png", SRC + "。全部の道の割合を足した値", y=-0.07)
    # ---- 図3：4個までで終わらない並びの例 ----
    ex = next(r["example"] for r in checks if "example" in r)
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.2))
    for ax, k in zip(axes, (0, 1, 2, 9, 18)):
        me, ot = ex[k]; own = (me, ot) if k % 2 == 0 else (ot, me)
        for i in range(4):
            ax.plot([i, i], [0, 3], color=INK, lw=1); ax.plot([0, 3], [i, i], color=INK, lw=1)
        for cells, col, mk in ((own[0], BLUE, "o"), (own[1], ORANGE, "s")):
            for age, c in enumerate(cells):
                ax.plot(c % 3 + .5, 2.5 - c // 3, mk, ms=27, color=col); ax.text(c % 3 + .5, 2.5 - c // 3, str(age + 1), color="white", ha="center", va="center", fontsize=12)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(f"{8 + k}手のあと", fontsize=11.5)
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=9), plt.Line2D([], [], marker="s", ls="", color=ORANGE, ms=9)]
    fig.legend(h, ["先の人の印", "後の人の印（印の中の数字は、その人の印の古い順。1がいちばん古い）"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.07), fontsize=10)
    fig.suptitle("4個までの決まりで、いつまでも終わらない並びの例：9手で2人の印が入れかわった形、18手で同じ並び", y=1.04, fontsize=13)
    save(fig, f"a{NO}_never_ends.png", SRC + "。4個ずつ置くと空きは1か所だけになる", y=-0.09)


if __name__ == "__main__":
    main()
