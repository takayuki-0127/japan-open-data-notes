"""4078 8切れを、前の線から45度ずつ順に切っていくのと、半分ずつに分けていくのとでは、最大÷最小はどちらが大きく、順に切った最後の1切れはほかの切れの何倍ばらつくのか？（丸い生地の切り分け）

どちらも中心からふちへ1本ずつ切る。順は、前の線から45度をねらって7回切り、残りが最後の1切れ。半分ずつは、180度・90度・45度と7回で分ける。
ぶれが分ける角の大きさで変わる置き方も数え、どちらの方が開くかが入れかわる所を見る。
"""
import csv, json, time
from common import *

NO = 4078
SRC = f"出典：作成者が置いた架空の丸い生地（記事{NO}。乱数の種 {NO}）"
BIG = 200000


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、別の種の大きな数え直しは [記事番号, 9]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def mid(v):
    """真ん中の値と95%の幅"""
    m, lo, hi = middle(v)
    return {"middle": m, "low": lo, "high": hi}


def share(hit):
    return {"pct": 100 * np.mean(hit), "half_width": 100 * half_width(hit)}


def avg(v):
    return {"mean": np.mean(v), "half_width": half_width(v)}


def low_high(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return {"smallest": a.min(0), "largest": a.max(0)}


def draw_dough(ax, ways, x, y, fills, texts=None, pale=1.0):
    """丸い生地を1枚描く。ways は点 (x, y) からふちへ向かう向き（小さい順）、fills は切れごとの色"""
    c, s = np.cos(ways), np.sin(ways)
    b = x * c + y * s
    r = -b + np.sqrt(b * b + R * R - x * x - y * y)
    e = np.arctan2(y + r * s, x + r * c)
    n = len(ways)
    for i in range(n):
        t = np.linspace(0, (e[(i + 1) % n] - e[i]) % (2 * math.pi), 60) + e[i]
        px, py = np.r_[x, R * np.cos(t)], np.r_[y, R * np.sin(t)]
        ax.fill(px, py, facecolor=fills[i] or "white", edgecolor=INK, lw=1.1, alpha=pale if fills[i] else 1)
        ax.fill(px, py, facecolor="none", edgecolor=INK, lw=1.1)
        if texts:
            m = t[30]
            ax.text(x + .66 * (R * math.cos(m) - x), y + .66 * (R * math.sin(m) - y), texts[i], ha="center", va="center", fontsize=9, color=INK)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-R - .6, R + .6); ax.set_ylim(-R - .6, R + .6)

POWERS = (0, .25, .5, .75, 1)


def both(z, blur=BLUR, power=0.0, n=8):
    """順に切った角と、半分ずつの角。power は、ぶれが分けた後の角の何乗に比例するか（45度で blur 度）"""
    e = blur * DEG * z[:, :n - 1]
    x, used = np.full((len(z), 1), 2 * math.pi), 0
    while used < n - 1:
        m = x.shape[1]
        g = e[:, used:used + m] * (x / 2 / (math.pi / 4)) ** power
        y = np.empty((len(z), 2 * m)); y[:, ::2], y[:, 1::2] = x / 2 + g, x / 2 - g
        x, used = y, used + m
    return in_turn(e * (8 / n) ** power), x


def fix_half_way(z, blur=BLUR):
    """順に切るが、5本目の線だけは、前の線でなく1本目の真向かいをねらう"""
    e = blur * DEG * z[:, :7]; q = math.pi / 4
    a = np.concatenate([q + e[:, :3], np.zeros((len(z), 1)), q + e[:, 4:7], np.zeros((len(z), 1))], 1)
    a[:, 3] = math.pi + e[:, 3] - a[:, :3].sum(1)
    a[:, 7] = math.pi - e[:, 3] - a[:, 4:7].sum(1)
    return a


def open_ratio(a):
    """最大÷最小。残りが無くなった枚（最後の線が1本目を追いこした枚）は、いちばん開いた枚として限りなく大きい値にする"""
    lo = a.min(1)
    return np.where(lo > 0, a.max(1) / np.where(lo > 0, lo, 1), np.inf)


def compare(t, h):
    a, b = open_ratio(t), open_ratio(h)
    return {"in_turn": mid(a), "by_halves": mid(b), "in_turn_wider": share(a > b), "nothing_left_turn": int(np.isinf(a).sum()), "nothing_left_halves": int(np.isinf(b).sum())}


def spread(t, h):
    q = math.pi / 4 / 100
    end = (t.argmax(1) == 7) | (t.argmin(1) == 7)
    return {"first7": t[:, :7].std() / q, "last": t[:, 7].std() / q, "times": t[:, 7].std() / t[:, :7].std(), "halves": h.std() / q, "last_is_extreme": share(end)}


def by_hand(z, runs=500):
    """別の作り：1枚ずつ、線の場所を1本ずつ決めてから角を測る。2つの切り方の角の、最大の差（度）"""
    t, h = both(z[:runs]); worst = 0.0
    for i in range(runs):
        e = [5 * float(v) for v in z[i, :7]]
        line = [0.0]
        for v in e:
            line.append(line[-1] + 45 + v)
        a = [q - p for p, q in zip(line, line[1:] + [360.0])]
        p4 = 180 + e[0]; p2 = p4 / 2 + e[1]; p6 = (p4 + 360) / 2 + e[2]
        s = [0.0, p2 / 2 + e[3], p2, (p2 + p4) / 2 + e[4], p4, (p4 + p6) / 2 + e[5], p6, (p6 + 360) / 2 + e[6], 360.0]
        b = [q - p for p, q in zip(s, s[1:])]
        worst = max(worst, max(abs(x - y / DEG) for x, y in zip(a + b, list(t[i]) + list(h[i]))))
    return worst


def main():
    t0 = time.time()
    out = {"field_check": check_field(), "formula_sqrt7": 7 ** .5}
    z = gen().standard_normal((RUNS, 15))
    out["main"] = {}
    for b in (2, 3, 5, 7):
        t, h = both(z, b); out["main"][f"{b}度"] = {**compare(t, h), **spread(t, h)}
    rows = []
    for q in range(1, 6):
        t, h = both(gen(1, q).standard_normal((RUNS, 15))); c, s = compare(t, h), spread(t, h)
        rows.append([c["in_turn"]["middle"], c["by_halves"]["middle"], c["in_turn_wider"]["pct"], s["times"], s["last_is_extreme"]["pct"]])
    out["remake"] = {"order": ["順", "半分ずつ", "順の方が開く枚", "最後の1切れのばらつきの比", "最後の1切れが最大か最小の枚"], **low_high(rows)}
    big = gen(9).standard_normal((BIG, 7))
    out["power"] = {f"{p}乗": compare(*both(z, power=p)) for p in POWERS}
    out["power_big"] = {f"{p}乗": compare(*both(big, power=p)) for p in POWERS}
    out["big_spread"] = spread(*both(big))
    diff = {}
    for p in (0, .25, .5, 1):
        d = [np.median(open_ratio(t)) - np.median(open_ratio(h)) for t, h in (both(gen(1, q).standard_normal((RUNS, 7)), power=p) for q in range(1, 11))]
        diff[f"{p}乗"] = {"smallest": min(d), "largest": max(d), "plus": sum(x > 0 for x in d)}
    out["ten_seeds_turn_minus_halves"] = diff
    f = fix_half_way(z); g = f.std(0) / (math.pi / 4) * 100
    out["fix_half_way"] = {"ratio": mid(open_ratio(f)), "spread_by_slice": g, "narrower_than_halves": share(open_ratio(f) < open_ratio(both(z)[1])), "big": mid(open_ratio(fix_half_way(big)))}
    out["other_counts"] = {"4切れ（1切れ90度、ぶれ10度）": compare(*both(z, 10, 0, 4)), "4切れ（ぶれ5度）": compare(*both(z, 5, 0, 4)),
                           "16切れ（1切れ22.5度、ぶれ2.5度）": compare(*both(z, 2.5, 0, 16))}
    lean = in_turn((5 * z[:, :7] + 1) * DEG)
    out["one_degree_wide"] = {"ratio": mid(open_ratio(lean)), "last_mean_degree": lean[:, 7].mean() / DEG, "nothing_left": int(np.isinf(open_ratio(lean)).sum())}
    t, h = both(z)
    sp = np.stack([t.std(0), h.std(0)]) / (math.pi / 4) * 100
    out["spread_by_slice"] = {"in_turn": sp[0], "by_halves": sp[1]}
    big_t, big_h = t.argmax(1), h.argmax(1)
    out["largest_place_pct"] = {"in_turn": np.bincount(big_t, minlength=8) / RUNS * 100, "by_halves": np.bincount(big_h, minlength=8) / RUNS * 100}
    out["by_hand_worst_gap_below_1e9_degree"] = by_hand(z) < 1e-9
    a, b = open_ratio(t), open_ratio(h); m = out["main"]["5度"]
    near = (np.abs(a - m["in_turn"]["middle"]) < .03) & (np.abs(b - m["by_halves"]["middle"]) < .03) & (a > b)
    k = int(np.flatnonzero(near)[0]); out["drawn_run"] = {"run": k + 1, "in_turn": a[k], "by_halves": b[k], "last_degree": t[k, 7] / DEG}
    dump(out)

    wcsv(RES / "blur_power.csv", ["ぶれが角の何乗に比例するか", "順", "半分ずつ", "順の方が開く枚_%", "順_20万枚", "半分ずつ_20万枚", "順の方が開く枚_20万枚_%"],
         [[p, x["in_turn"]["middle"], x["by_halves"]["middle"], x["in_turn_wider"]["pct"], y["in_turn"]["middle"], y["by_halves"]["middle"], y["in_turn_wider"]["pct"]]
          for p in POWERS for x, y in [(out["power"][f"{p}乗"], out["power_big"][f"{p}乗"])]])
    wcsv(RES / "spread_by_slice.csv", ["何番目の切れか", "順_標準偏差_平均に対する%", "半分ずつ_標準偏差_平均に対する%", "順で最大になる枚_%", "半分ずつで最大になる枚_%"],
         [[i + 1, sp[0, i], sp[1, i], out["largest_place_pct"]["in_turn"][i], out["largest_place_pct"]["by_halves"][i]] for i in range(8)])
    wcsv(DATA / "slices_per_dough.csv", ["枚"] + [f"順_{i}切れ目_度" for i in range(1, 9)] + [f"半分ずつ_{i}切れ目_度" for i in range(1, 9)],
         [[i + 1] + list(np.r_[t[i], h[i]] / DEG) for i in range(1000)])

    fig, axs = plt.subplots(1, 2, figsize=(8, 4.4))
    for ax, d, c, name in ((axs[0], t[k], BLUE, "前の線から順に"), (axs[1], h[k], ORANGE, "半分ずつ")):
        col = [BROWN if c == BLUE and i == 7 else c if i % 2 == 0 else None for i in range(8)]
        draw_dough(ax, np.r_[0, np.cumsum(d)[:-1]] + math.pi / 2, 0, 0, col, [f"{round_half_up(v / DEG, 0):.0f}度" for v in d], .5)
        ax.set_title(f"{name}：最大÷最小 {round_half_up(d.max() / d.min(), 2):.2f}倍", fontsize=12)
    save(fig, "a4078_two_ways.png", SRC + f"。同じぶれを当てた1枚（{k + 1}枚目。2つの比がどちらも真ん中の値に近く、\n順の方が大きい最初の枚）。左の茶色は、順に切った最後の1切れ", y=.09)

    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(1, 9)
    ax.bar(x - .2, sp[0], .38, color=[BLUE] * 7 + [BROWN]); ax.bar(x + .2, sp[1], .38, color=ORANGE)
    ax.axhline(5 / 45 * 100 * 7 ** .5, color=INK, ls=":", lw=1.4)
    ax.text(.55, 5 / 45 * 100 * 7 ** .5 + .5, "式：1回のぶれの√7倍", fontsize=9.5)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, BROWN, ORANGE)]
    ax.legend(hs, ["順の1〜7切れ目", "順の最後の1切れ", "半分ずつ"], frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, .85))
    ax.set_xticks(x); ax.set_xlabel("何番目の切れか"); ax.set_ylabel("切れの大きさの標準偏差（平均に対する%）"); ax.set_ylim(0, 34)
    ax.set_title("順に切ると、最後の1切れだけが大きくばらつく（ぶれ5度）")
    save(fig, "a4078_spread_by_slice.png", SRC + "。20,000枚")

    fig, ax = plt.subplots(figsize=(8, 4.6)); g = out["power_big"]
    ax.plot(POWERS, [g[f"{p}乗"]["in_turn"]["middle"] for p in POWERS], "o-", color=BLUE, lw=2, label="前の線から順に")
    ax.plot(POWERS, [g[f"{p}乗"]["by_halves"]["middle"] for p in POWERS], "s-", color=ORANGE, lw=2, label="半分ずつ")
    for p in POWERS:
        ax.text(p, 1.27, f"{round_half_up(g[f'{p}乗']['in_turn_wider']['pct'], 0):.0f}%", ha="center", fontsize=10)
    ax.text(.5, 1.2, "順の方が開いた枚の割合", ha="center", fontsize=9.5)
    ax.set_xticks(POWERS); ax.set_xticklabels(["0乗\n（いつも5度）", "0.25乗", "0.5乗", "0.75乗", "1乗\n（角に比例）"]); ax.set_xlim(-.1, 1.1); ax.set_ylim(1, 2)
    ax.set_xlabel("ぶれが、分ける角の大きさの何乗に比例するか（45度を切るときは5度）"); ax.set_ylabel("最大÷最小（真ん中の値、倍）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("大きく分けるほどぶれも大きいと、半分ずつの方が開く")
    save(fig, "a4078_blur_with_angle.png", SRC + "。別の種の20万枚。縦の軸は1倍から", y=-.04)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
