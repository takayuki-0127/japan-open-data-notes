"""記事3927：上下をでたらめに決めた糸の重なりのうち、引っぱっても消えずに残る割合"""
import csv, json
from common import *
SRC = "作成者が置いた架空の組みひも（記事3927。乱数の種 3927、作り直しは 392701〜392705）"
NS = (3, 5, 7, 9)
r4 = lambda v: round_half_up(float(v), 4)
R = lambda *k: np.random.default_rng(list(k))


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def band(x, k=1.0):
    """平均と、平均±1.96×標準誤差"""
    x = np.asarray(x, float) * k; e = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [r4(x.mean()), r4(x.mean() - e), r4(x.mean() + e)]


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return dict(expected=FIELD_EXPECTED, got=got, all_equal=got == FIELD_EXPECTED)


def draw(n, m, seed, runs, same=.5, no_repeat=False):
    rng = R(*seed); s = draw_spots(rng, n, runs, m, no_repeat); return s.tolist(), (rng.random((runs, m)) < same).tolist()


def left(n, m, seed, runs=4000, same=.5, no_repeat=False):
    """1本ごとの、残る重なりの割合（%）"""
    return np.array([left_after_pull(a, b) for a, b in zip(*draw(n, m, seed, runs, same, no_repeat))]) / m * 100


def left_by_hand(spots, over):
    """別の作り：消せる2つを始めから探して消す、を、消せる組がなくなるまでくり返す"""
    w = list(zip(spots, over)); go = True
    while go:
        go = False
        for i in range(len(w)):
            for j in range(i + 1, len(w)):
                if w[j][0] == w[i][0]:
                    if w[j][1] != w[i][1]: del w[j], w[i]; go = True
                    break
                if abs(w[j][0] - w[i][0]) == 1: break
            if go: break
    return len(w)


def pulled(w):
    out = []
    for i, s in w:
        k = len(out) - 1
        while k >= 0 and abs(out[k][0] - i) > 1: k -= 1
        if k >= 0 and out[k][0] == i and out[k][1] != s: out.pop(k)
        else: out.append((i, s))
    return out


def shifted(spots, over, rng, stops):
    """消える決まりを広げる：となり合う3つの重なり（場所 i・j・i）を（j・i・j）に直しながら消す。直す所はでたらめに選んで試す。
    stops の回数だけ試したところで残っている数を順に返す"""
    w = pulled(zip(spots, over)); out = []
    for t in range(1, max(stops) + 1):
        if len(w) >= 3:
            k = int(rng.integers(0, len(w) - 1)); a, b = w[k], w[k + 1]
            if abs(a[0] - b[0]) > 1: w[k], w[k + 1] = b, a
            elif k + 2 < len(w):
                c = w[k + 2]
                if a[0] == c[0] and abs(a[0] - b[0]) == 1 and (a[1] == b[1] or b[1] == c[1]):
                    w[k:k + 3] = [(b[0], c[1]), (a[0], b[1]), (b[0], a[1])]; v = pulled(w)
                    if len(v) < len(w): w = v
        if t in stops: out.append(len(w))
    return out


def rule_spots(n, moves):
    """決まりどおりの組み方を、越す場所の並びに直す（1手で n//2 回）"""
    out = []
    for t in range(moves):
        side, to = goal(n, t); out += list(range(0, to)) if side == 0 else list(range(n - 2, to - 1, -1))
    return out


def three_exact(m):
    """3本だけの式：残る重なりは、0なら必ず1つ増え、そうでなければ1/4で1つ減り3/4で1つ増える"""
    p = np.zeros(m + 2); p[0] = 1
    for _ in range(m):
        q = np.zeros_like(p); q[1] += p[0]; q[2:] += .75 * p[1:-1]; q[:-1] += np.r_[.25 * p[1:]]; p = q
    return r4(100 * float(p @ np.arange(m + 2)) / m)


def main():
    fc = check(); rows, moves, tries = [], [], []
    for no in (False, True):
        for n in NS:
            tail = (9,) if no else ()
            v = band(left(n, 60, (3927, n) + tail, no_repeat=no)); redo = [r4(left(n, 60, (392700 + s, n) + tail, no_repeat=no).mean()) for s in range(1, 6)]
            rows.append(dict(way="続けない" if no else "続けてよい", strands=n, left_pct=v[0], low=v[1], high=v[2], redraw_min=min(redo), redraw_max=max(redo)))
            for m in (20, 120, 240):
                moves.append(dict(way=rows[-1]["way"], strands=n, crossings=m, left_pct=r4(left(n, m, (3927, n) + tail + (m,), 1500, no_repeat=no).mean())))
            print(rows[-1], flush=True)
    moves += [dict(way=r["way"], strands=r["strands"], crossings=60, left_pct=r["left_pct"]) for r in rows]
    moves.sort(key=lambda r: (r["way"] == "続けない", r["strands"], r["crossings"]))
    get = lambda way: [r for r in rows if r["way"] == way]
    more9 = band(left(9, 60, (3927, 9, 99), 20000, no_repeat=True))     # 作り直しの範囲を外れた3つの値だけ、別の種で本数を増やす
    more5 = dict(allow=band(left(5, 60, (3927, 5, 99), 20000)), no_repeat=band(left(5, 60, (3927, 5, 98), 20000, no_repeat=True)))
    lean = {n: dict(allow=r4(left(n, 60, (3927, n, 8), 1500, .8).mean()), no_repeat=r4(left(n, 60, (3927, n, 10), 1500, .8, True).mean())) for n in NS}
    rule = {}
    for n in NS:
        s = rule_spots(n, 60)[:60]; rng = R(3927, n, 5); rule[n] = r4(100 * np.mean([left_after_pull(s, (rng.random(60) < .5).tolist()) for _ in range(2000)]) / 60)
    # 別の作りとの照らし合わせ
    hand = 0
    for n in NS:
        for no in (False, True): hand += sum(left_after_pull(a, b) != left_by_hand(a, b) for a, b in zip(*draw(n, 60, (3927, n, 77, int(no)), 250, no_repeat=no)))
    assert hand == 0
    # 消える決まりを広げる
    T = (1000, 5000, 20000)
    for no, key in ((False, 6), (True, 7)):
        for n in NS:
            s, o = draw(n, 60, (3927, n, key), 200, no_repeat=no); v = np.array([shifted(a, b, R(1, k), T) for k, (a, b) in enumerate(zip(s, o))]) / 60 * 100
            base = r4(np.mean([left_after_pull(a, b) for a, b in zip(s, o)]) / 60 * 100)
            for t, c in zip((0,) + T, [None] + list(v.T)):
                b = band(c) if t else [base, None, None]
                tries.append(dict(way="続けない" if no else "続けてよい", strands=n, tries=t, left_pct=b[0], low=b[1], high=b[2]))
            print(tries[-1], flush=True)

    out = dict(field_check=fc, main=rows, no_repeat_9_20000=more9, strands_5_20000=more5, three_strands_formula={m: three_exact(m) for m in (20, 60, 120, 240)}, lean_80=lean, rule_spots_random_over=rule, by_hand=dict(strands_checked=2000, different=hand), widened=tries)
    json.dump(out, open(RES / "a3927_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, d in (("by_strands", rows), ("by_crossings", moves), ("widened_rule", tries)): write(RES / f"{name}.csv", list(d[0]), [["" if x is None else x for x in r.values()] for r in d])
    s, o = draw(7, 60, (3927, 7), 4000); cnt = np.bincount([left_after_pull(a, b) for a, b in zip(s, o)], minlength=61)
    write(DATA / "left_counts_7.csv", ["left_of_60", "braids"], list(enumerate(cnt.tolist())))

    # 図1：消える決まり
    fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.7))
    eg = (("2つとも消える", [(2, 1), (2, 0)], 0), ("間が離れた場所なら消える", [(2, 1), (5, 1), (2, 0)], 1), ("となりがはさまると消えない", [(2, 1), (3, 1), (2, 0)], 3))
    for ax, (name, w, q) in zip(axs, eg):
        assert left_after_pull([i for i, _ in w], [s for _, s in w]) == q
        line = list(range(7)); paths = {k: [k] for k in range(7)}
        for i, _ in w:
            line[i], line[i + 1] = line[i + 1], line[i]
            for p, k in enumerate(line): paths[k].append(p)
        hit = {k for k in (2, 3)}
        for t, (i, s) in enumerate(w):
            for k in range(7):
                a, b = paths[k][t], paths[k][t + 1]; top = a == b or (a == i) == bool(s); x = np.linspace(t, t + 1, 60); y = a + (b - a) * (1 - np.cos(np.pi * (x - t))) / 2
                if a != b and top: ax.plot(x[14:-14], y[14:-14], color="white", lw=8, zorder=3)
                ax.plot(x, y, color=INK if k in hit else LIGHT, lw=2.6, zorder=4 if top else 2)
            ax.text(t + .5, 6.75, f"場所{i}\n{'上' if s else '下'}", ha="center", va="top", fontsize=10)
        ax.set_ylim(8, -.4); ax.set_xlim(-.3, 3.1); ax.axis("off"); ax.set_title(f"{name}\n（残り{q}つ）", fontsize=12)
        for i in range(7): ax.text(-.12, i, str(i), ha="right", va="center", fontsize=9)
    fig.suptitle("置いた決まり：同じ場所の上下が逆の重なりは、間にじゃまがなければ消える", fontsize=12.5, y=1.1); save(fig, "a3927_rule.png", "作成者が置いた消える決まりの図（記事3927。上は左の糸が上、下は左の糸が下）")

    # 図2：本数ごと
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True); x = np.array(NS)
    wide = lambda way: [next(r for r in tries if r["way"] == way and r["strands"] == n and r["tries"] == T[-1]) for n in NS]
    for way, col, up in (("続けてよい", BLUE, -1), ("続けない", GREEN, 1)):
        for ax, g in zip(axs, (get(way), wide(way))):
            y = [r["left_pct"] for r in g]; ax.plot(x, y, color=col, marker="o" if up < 0 else "s", label=f"同じ場所を続けて越して{'よい' if up < 0 else 'はいけない'}場")
            ax.vlines(x, [r["low"] for r in g], [r["high"] for r in g], color=INK, lw=1.4, zorder=4)
            for p, q in zip(x, y): ax.text(p, q + (3 if up > 0 else -7), f"{round_half_up(q, 1):.1f}", ha="center", color=col, fontsize=9.5)
    for ax, t in zip(axs, ("主な決まり（4,000本ずつ）", "消える決まりを広げる（200本ずつ、2万回試す）")):
        ax.set_ylim(0, 112); ax.set_xlim(2.4, 9.6); ax.set_xticks(NS, [f"{n}本" for n in NS]); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="lower center")
    axs[0].set_ylabel("消えずに残る重なりの割合（%）"); fig.suptitle("60回越したひも。続けない場が減るか増えるかは、消える決まりで変わる", fontsize=12.5, y=1.0); save(fig, "a3927_by_strands.png", SRC)

    # 図3：試す回数
    fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True)
    for ax, way, col in zip(axs, ("続けてよい", "続けない"), (BLUE, GREEN)):
        for n, mk, ls in zip(NS, "osD^", ("-", "--", "-.", ":")):
            g = [r for r in tries if r["way"] == way and r["strands"] == n]; ax.plot(range(4), [r["left_pct"] for r in g], color=col, marker=mk, ls=ls, label=f"{n}本")
        ax.set_xticks(range(4), ["0回\n（主な決まり）", "1,000回", "5,000回", "20,000回"]); ax.set_ylim(0, 105); ax.set_title(f"同じ場所を続けて越して{'よい' if way == '続けてよい' else 'はいけない'}場", fontsize=12); ax.set_xlabel("3つの重なりを直して試す回数"); ax.legend(frameon=False, ncol=4, fontsize=9, loc="lower center")
    axs[0].set_ylabel("消えずに残る重なりの割合（%）"); fig.suptitle("消える決まりを広げると、残る重なりは減る（200本ずつ）", fontsize=12.5, y=1.0); save(fig, "a3927_widened.png", SRC, y=-0.08)


if __name__ == "__main__":
    main()
