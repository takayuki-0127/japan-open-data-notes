"""3869：同じ駒の続け跳びを1手と数えたときの、1個だけ残す解き方の手数（全部の道をたどる）"""
import csv, json
from collections import Counter
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3869）。15の穴の三角の盤、全部の解き方を数え上げた値"
COL = {"角": BLUE, "角のとなり": ORANGE, "辺の真ん中": GREEN, "真ん中の内側": PURPLE}
CHECK_PLAYS = 200_000


def rh(x, n=4):
    return round_half_up(x, n)


def dump(d, name):
    f = lambda v: {str(k): f(i) for k, i in v.items()} if isinstance(v, dict) else [f(i) for i in v] if isinstance(v, (list, tuple, np.ndarray)) else bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), 10) if isinstance(v, (float, np.floating)) else v
    (RES / name).write_text(json.dumps(f(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def wcsv(path, rows):
    """csv モジュールで書き、読み直して列の数がそろうかを確かめる"""
    g = lambda v: rh(v, 6) if isinstance(v, (float, np.floating)) else v
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0]); w.writerows([g(v) for v in r.values()] for r in rows)
    with open(path, newline="", encoding="utf-8") as h:
        assert {len(r) for r in csv.reader(h)} == {len(rows[0])}


def checked():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def walk(bd, start, can):
    """1個だけ残す道を1本ずつ全部たどる。1本ごとに（手数、いちばん長い続け跳びの回数、最後の穴、使った跳び方の集まり、
    でたらめに動かしてその道を通る割合、手の多い手を選ぶ人がその道を通る割合）を返す。跳び方の並びは、手数が最少の最初の1本だけ残す"""
    mv = [(int(a), int(c), int(l), int(n)) for a, c, l, n in zip(bd.a, bd.c, bd.look, bd.need)]; memo, out, best = {}, [], [99, None]

    def options(s):
        if s not in memo:
            ok = can_jump(bd, [s]); m = weights(bd, np.array([s]), ok, "most")[0]; j = np.flatnonzero(ok[0])
            memo[s] = [(int(i), 1 / len(j), float(m[i] / m.sum())) for i in j if can[s ^ mv[i][2]]]
        return memo[s]

    def go(s, last, hands, run, longest, used, pe, pm, path):
        if s.bit_count() == 1:
            out.append((hands, longest, s.bit_length() - 1, used, pe, pm))
            if hands < best[0]:
                best[:] = hands, path
            return
        for j, e, m in options(s):
            a, c, look, _ = mv[j]; r = run + 1 if a == last else 1
            go(s ^ look, c, hands + (a != last), r, max(longest, r), used + (1 << 4 * j), pe * e, pm * m, path + (j,))
    go(start, -1, 0, 0, 0, 0, 1.0, 1.0, ()); return out, best[1]


def share(h, w=None):
    """手数ごとの割合（%）と平均"""
    c = np.bincount(h, w, minlength=14).astype(float); k = np.flatnonzero(c)
    return {"pct": {int(i): c[i] / c.sum() * 100 for i in k}, "mean": float(c @ np.arange(len(c)) / c.sum())}


def scene(bd, h0, can, ways):
    s = bd.start(h0); t, path = walk(bd, s, can); hands, longest, last = (np.array([x[i] for x in t]) for i in range(3)); pe, pm = (np.array([x[i] for x in t]) for i in (4, 5)); lo = int(hands.min()); k = hands == lo
    a, b = hand_counts(bd, s), hand_counts(bd, s, True); n = np.bincount(hands, minlength=15)
    assert len(t) == ways[s] and (n == a[:15]).all() and np.allclose(np.bincount(hands, pe, minlength=15), b[:15], rtol=1e-9)
    low = {}
    for x in t:
        low[x[3]] = min(low.get(x[3], 99), x[0])
    r = {"routes": len(t), "count": {int(i): int(n[i]) for i in np.flatnonzero(n)}, **share(hands), "fewest": lo, "most": int(hands.max()), "fewest_routes": int(k.sum()), "fewest_pct": k.mean() * 100,
         "longest_run": dict(sorted(Counter(longest.tolist()).items())), "fewest_longest_run": dict(sorted(Counter(longest[k].tolist()).items())),
         "last_all": dict(sorted(Counter(last.tolist()).items())), "last_fewest": dict(sorted(Counter(last[k].tolist()).items())), "back_all_pct": (last == h0).mean() * 100, "back_fewest": int((last[k] == h0).sum()), "back_fewest_pct": (last[k] == h0).mean() * 100,
         "sets": len(low), "sets_fewest_hands": dict(sorted(Counter(low.values()).items())), "sets_with_fewest_pct": np.mean([v == lo for v in low.values()]) * 100,
         "even": {**share(hands, pe), "solved_pct": pe.sum() * 100}, "most_solved_pct": pm.sum() * 100}
    if pm.sum() > 0:
        r["most_rule"] = share(hands, pm)
    return r, path


def play_hands(bd, start, plays, seed, size=2_000):
    """でたらめに遊び、1個だけ残った回の手数を返す（乱数の引き方は共通の場の play と同じ）"""
    rng = np.random.default_rng(seed); out = []
    for _ in range(0, plays, size):
        s = np.full(size, start, dtype=np.int64); last = np.full(size, -1); h = np.zeros(size, np.int64)
        while True:
            ok = can_jump(bd, s); live = np.flatnonzero(ok.any(1))
            if not len(live):
                break
            u = rng.random(size)[live]; w = np.cumsum(ok[live].astype(float), 1); j = (w <= (u * w[:, -1])[:, None]).sum(1)
            h[live] += bd.a[j] != last[live]; last[live] = bd.c[j]; s[live] ^= bd.look[j]
        out.append(h[pegs(s) == 1])
    return np.concatenate(out)


def main():
    out = {"field_check": checked()}; bd = triangle(); ways = route_table(bd)[:, 1]; res = {}
    for n, h in STARTS.items():
        res[n], path = scene(bd, h, ways > 0, ways)
        if n == "角":
            example = path
    out["starts"] = res; hs = play_hands(bd, bd.start(0), CHECK_PLAYS, [3869, 0]); out["play_check"] = {"plays": CHECK_PLAYS, "solved": len(hs), "mean_hands": mean_band(hs), "count": np.bincount(hs)[9:].tolist(), "count_from_hands": 9}
    hand, last = [], -1
    for j in example:
        a, b, c = int(bd.a[j]), int(bd.b[j]), int(bd.c[j])
        if a == last:
            hand[-1].append(c)
        else:
            hand.append([a, c])
        last = c
    out["example_corner"] = hand; dump(out, "a3869_main.json")
    wcsv(RES / "hands.csv", [{"start": n, "hands": k, "routes": r["count"][k], "routes_pct": r["pct"][k], "random_solved_pct": r["even"]["pct"][k]} for n, r in res.items() for k in r["count"]])
    wcsv(DATA / "last_hole.csv", [{"start": n, "hole": k, "routes": v, "routes_fewest_hands": r["last_fewest"].get(k, 0)} for n, r in res.items() for k, v in r["last_all"].items()])
    figures(bd, res, hand)


def figures(bd, res, hand):
    # ---- 図1：角の手数の分かれ方 ----
    r = res["角"]; fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.9]}); draw_board(a0, bd, bd.start(0), number=True, size=430); a0.set_title("角（穴0）を空けた始めの盤と穴の番号", fontsize=11)
    x = np.array(list(r["count"])); p, e = [r["pct"][i] for i in x], [r["even"]["pct"][i] for i in x]
    a1.bar(x - .2, p, .38, color=BLUE, label="解き方29,760通りを1本ずつ同じ重みで"); a1.bar(x + .2, e, .38, color="white", edgecolor=BLUE, lw=1.6, label="でたらめに動かして解けた回のうち")
    for i, u, v in zip(x, p, e):
        a1.text(i - .2, u + .8, f"{rh(u, 1):.1f}%", ha="center", fontsize=10); a1.text(i + .2, v + .8, f"{rh(v, 1):.1f}%", ha="center", fontsize=10)
        a1.text(i - .2, 1.2 if u > 10 else .8, f"{r['count'][i]:,}通り", ha="center", fontsize=8, color="white")
    a1.set_xticks(x); a1.set_xticklabels([f"{i}手" for i in x]); a1.set_ylim(0, 58); a1.set_ylabel("割合（%）"); a1.legend(frameon=False, loc="upper left", fontsize=9.5); a1.set_title("10手で済む解き方は、割り方で割合が変わる", fontsize=12); fig.tight_layout(); save(fig, "a3869_corner_hands.png", SRC)
    # ---- 図2：10手の例 ----
    fig, ax = plt.subplots(2, 6, figsize=(13, 5)); ax = ax.ravel(); s = bd.start(0); at = lambda h: (bd.holes[h][1] - bd.holes[h][0] / 2, -bd.holes[h][0] * np.sqrt(3) / 2)
    for i, m in enumerate(hand):
        draw_board(ax[i], bd, s, number=True, size=150); ax[i].set_title(f"{i + 1}手目：{'→'.join(map(str, m))}", fontsize=11 if len(m) < 5 else 9.5)
        for u, v in zip(m, m[1:]):
            ax[i].annotate("", at(v), at(u), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.4, shrinkA=6, shrinkB=6), zorder=2.5)
            j = int(np.flatnonzero((bd.a == u) & (bd.c == v))[0]); s ^= int(bd.look[j])
    draw_board(ax[10], bd, s, number=True, size=150); ax[10].set_title("終わり（1個）", fontsize=11); ax[11].axis("off")
    fig.suptitle("角を空けた盤の、10手で済む解き方の例（跳ぶのは13回）", fontsize=13); fig.tight_layout(); save(fig, "a3869_ten_hands_example.png", SRC + "。跳び方の番号の順にたどって最初に見つかった10手の道", y=0.0)
    # ---- 図3：始めの空き ----
    fig, axs = plt.subplots(1, 4, figsize=(13, 4), sharey=True)
    for a, (n, r) in zip(axs, res.items()):
        k = range(9, 14); v = [r["pct"].get(i, 0) for i in k]; a.bar(k, v, color=COL[n], width=.7, label="解き方1本ずつ同じ重み"); a.plot(list(k), [r["even"]["pct"].get(i, 0) for i in k], "o", ms=7, mfc="white", mec=INK, label="でたらめで解けた回"); a.set_title(f"{n}（{r['routes']:,}通り）", fontsize=11.5)
        for i, u in zip(k, v):
            a.text(i, 1.5 if u > 12 else max(u, r["even"]["pct"].get(i, 0)) + 2.2, f"{rh(u, 1):.1f}" if u else "なし", ha="center", fontsize=9.5, color="white" if u > 12 else INK)
        a.set_xticks(list(k)); a.set_xticklabels([f"{i}手" for i in k]); a.set_ylim(0, 75); a.legend(frameon=False, fontsize=8.5, loc="upper left")
    axs[0].set_ylabel("割合（%。数字は棒の値）"); fig.tight_layout(); save(fig, "a3869_four_starts.png", SRC)


if __name__ == "__main__":
    main()
