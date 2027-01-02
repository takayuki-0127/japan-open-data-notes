"""4082 8切れに切ったあとで人が増え、大きい切れから半分にするときの、最大の切れ÷最小の切れを数える（丸い生地の切り分け）"""
import csv, json, random
from common import *
SRC = "出典：作成者が置いた架空のデータ（記事4082）"
gen = lambda *s: np.random.default_rng(list(s))
r4 = lambda v: bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)
show = lambda v, d=2: f"{round_half_up(v, d):.{d}f}"


def tidy(o):
    if isinstance(o, dict): return {str(k): tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [tidy(v) for v in o]
    return o if o is None or isinstance(o, str) else r4(o)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(tidy(rows))
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)} and len(set(head)) == len(head)


def checked():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


NO, B = 4082, 200000
PEOPLE = (10, 12, 14, 16)


def cuts(z, n, blur): return round_slices(both_ways(line_angles(z, n, blur)))[0]


def spokes(z, n, blur):
    """中心からふちへ1本ずつ切る"""
    return round_slices(np.sort(np.arange(n) * 2 * math.pi / n + blur * DEG * z[:, :n], 1))[0]


def halved(a, e, n, h=.1, turn=None):
    """8切れ a のうち大きい方から n−8 切れを2つに分ける。h は半分の大きさに対するぶれの割合。turn（度）を渡すと、分ける線の向きがその度数ぶれる"""
    a = np.sort(a, 1)[:, ::-1]; k = n - 8; x = a[:, :k] / 2
    d = x * h * e[:, :k] if turn is None else turn / 360 * DOUGH * e[:, :k]
    return np.concatenate([a[:, k:], x + d, x - d], 1)


def one_by_one(blur, runs=20000):
    """別の作り：1枚ずつ、角度の足し引きだけで切る"""
    rd = random.Random(4082 + blur); got = {n: [[], []] for n in PEOPLE}
    def cut(n):
        a = sorted((i * 360 / n + rd.gauss(0, blur)) % 180 for i in range(n // 2)); d = [q - p for p, q in zip(a, a[1:])]
        return (d + [180 - a[-1] + a[0]]) * 2
    for _ in range(runs):
        for n in PEOPLE:
            d = sorted(cut(8), reverse=True); y = d[n - 8:]
            for p in d[:n - 8]: q = p / 2 * (1 + rd.gauss(0, .1)); y += [q, p - q]
            got[n][0].append(max(y) / min(y)); w = cut(n); got[n][1].append(max(w) / min(w))
    return {n: [float(np.median(v)) for v in p] for n, p in got.items()}


def main():
    res = {"field_check": checked(), "main": {}}
    z, e = gen(NO, 1).standard_normal((RUNS, 20))[:, :14], gen(NO, 2).standard_normal((RUNS, 8))
    r = gen(NO, 9); Z, E = r.standard_normal((B, 14)), r.standard_normal((B, 8)); again = []
    for j in range(1, 6): g = gen(NO * 100 + j, 1); again.append((g.standard_normal((RUNS, 14)), g.standard_normal((RUNS, 8))))
    pair = lambda z, e, n, b: (ratio(halved(cuts(z, 8, b), e, n)), ratio(cuts(z[:, 6:], n, b)))
    rows = []
    for b in (3, 5):
        for n in PEOPLE:
            x, y = pair(z, e, n, b); X, Y = pair(Z, E, n, b)
            k = np.array([[np.median(v) for v in pair(p, q, n, b)] for p, q in again]); t = k[:, 0] / k[:, 1]
            h, s = halved(cuts(Z, 8, b), E, n), cuts(Z[:, 6:], n, b); one = DOUGH / n
            m = dict(halve_20000=middle(x), start_20000=middle(y), quotient_20000=np.median(x) / np.median(y), halve_wider_pct_20000=[100 * (x > y).mean(), 100 * half_width(x > y)],
                     halve_remakes=[k[:, 0].min(), k[:, 0].max()], start_remakes=[k[:, 1].min(), k[:, 1].max()], quotient_remakes=[t.min(), t.max()],
                     halve_200000=middle(X), start_200000=middle(Y), quotient_200000=np.median(X) / np.median(Y), halve_wider_pct_200000=[100 * (X > Y).mean(), 100 * half_width(X > Y)],
                     smallest_pct_of_mean=[100 * np.median(h.min(1)) / one, 100 * np.median(s.min(1)) / one], biggest_pct_of_mean=[100 * np.median(h.max(1)) / one, 100 * np.median(s.max(1)) / one],
                     p10_p90=[np.percentile(X, [10, 90]), np.percentile(Y, [10, 90])])
            res["main"][f"blur{b}_people{n}"] = m; rows.append([b, n, m["halve_200000"][0], m["start_200000"][0], m["quotient_200000"], *m["quotient_remakes"], m["halve_wider_pct_200000"][0]])
    write(RES / "by_people.csv", ["ぶれ_度", "人数", "8切れから半分に_倍", "始めから切る_倍", "割った値", "割った値_作り直しの小さい端", "割った値_作り直しの大きい端", "半分にした方が開く枚_%"], rows)
    # ぶれを1度ずつ変える（20,000枚）
    grid = {b: {n: [float(np.median(v)) for v in pair(z, e, n, b)] for n in PEOPLE} for b in range(0, 9)}
    write(DATA / "by_blur.csv", ["ぶれ_度", "人数", "8切れから半分に_倍", "始めから切る_倍", "割った値"], [[b, n, *v, v[0] / v[1]] for b, g in grid.items() for n, v in g.items()])
    res["by_blur_quotient"] = {b: {n: v[0] / v[1] for n, v in g.items()} for b, g in grid.items()}; res["blur0_halve"] = {n: v[0] for n, v in grid[0].items()}
    # 決まりを変える（20,000枚）
    pick = np.argsort(gen(NO, 3).random((RUNS, 8)), 1); s8 = gen(NO, 4).standard_normal((RUNS, 24)); vary = []
    for b in (3, 5):
        a = cuts(z, 8, b)
        for name in ("主（半分にするとき1割ぶれる）", "ぶれずに半分にする", "半分にするとき0.5割ぶれる", "半分にするとき2割ぶれる", "半分にする線も、始めの線と同じ度数ぶれる", "大きさを見ずに、でたらめに選んで半分にする", "どちらも、中心から1本ずつ切る"):
            row = [name, b]
            for n in PEOPLE:
                y = ratio(cuts(z[:, 6:], n, b))
                if name.startswith("主"): v = halved(a, e, n)
                elif name.startswith("ぶれず"): v = halved(a, e, n, 0)
                elif "0.5割" in name: v = halved(a, e, n, .05)
                elif "2割" in name: v = halved(a, e, n, .2)
                elif "度数" in name: v = halved(a, e, n, turn=b)
                elif "でたらめ" in name:
                    w, k = np.take_along_axis(a, pick, 1), n - 8; u = w[:, :k] / 2; v = np.concatenate([w[:, k:], u * (1 + .1 * e[:, :k]), u * (1 - .1 * e[:, :k])], 1)
                else: v, y = halved(spokes(s8, 8, b), e, n), ratio(spokes(s8[:, 8:], n, b))
                gone = v.min(1) <= 0; v = np.where(gone, np.inf, ratio(v))      # 分ける線が切れの外へ出た枚は、いちばん開いた枚とみる
                if gone.any(): res.setdefault("line_left_the_slice", {})[f"{name}・{b}度・{n}人"] = int(gone.sum())
                row += [np.median(v), np.median(v) / np.median(y)]
            vary.append(row)
    write(RES / "variants.csv", ["変えた決まり", "ぶれ_度"] + [f"{n}人_{t}" for n in PEOPLE for t in ("半分に_倍", "割った値")], vary)
    res["variants"] = {f"{v[0]}・{v[1]}度": v[2:] for v in vary}
    res["variants_200000"] = {}
    for b in (3, 5):
        for n in PEOPLE:
            y = np.median(ratio(cuts(Z[:, 6:], n, b))); a = cuts(Z, 8, b); v = halved(a, E, n, turn=b)
            res["variants_200000"][f"{b}度・{n}人"] = dict(same_degrees=np.median(np.where(v.min(1) <= 0, np.inf, ratio(v))) / y, no_blur=np.median(ratio(halved(a, E, n, 0))) / y)
    res["one_by_one_20000"] = {b: one_by_one(b) for b in (3, 5)}

    # 図1：12人の1枚。どちらの値も真ん中に近い始めの1枚
    from matplotlib.patches import Wedge
    x, y = pair(z, e, 12, 5); run = int(np.flatnonzero((abs(x / np.median(x) - 1) < .02) & (abs(y / np.median(y) - 1) < .02))[0]); res["example_run"] = run
    th = both_ways(line_angles(z[run:run + 1], 8, 5)); a = round_slices(th)[0][0]; th = th[0] / DEG; order = np.argsort(-a, kind="stable"); mid = {}
    for q, i in enumerate(order[:4]): mid[int(i)] = a[i] / 2 * (1 + .1 * e[run, q])
    left = []
    for i in range(8):
        if i in mid: left += [(th[i], mid[i], True), (th[i] + mid[i] / DOUGH * 360, a[i] - mid[i], True)]
        else: left.append((th[i], a[i], False))
    t2 = both_ways(line_angles(z[run:run + 1, 6:], 12, 5)); right = [(p / DEG, q, False) for p, q in zip(t2[0], round_slices(t2)[0][0])]
    write(DATA / "one_dough.csv", ["切り方", "始まる向き_度", "広さ_平方cm", "半分にした切れ"], [[t, p, q, int(k)] for t, g in (("8切れから半分に", left), ("始めから12切れ", right)) for p, q, k in g])
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.6))
    for x_, g, c, t in ((ax[0], left, BLUE, "8切れから、大きい4切れを半分に"), (ax[1], right, ORANGE, "始めから12切れ")):
        size = [q for _, q, _ in g]
        for p, q, k in g:
            w = q / DOUGH * 360; x_.add_patch(Wedge((0, 0), R, p, p + w, facecolor=c, alpha=.45 if min(max(size) - q, q - min(size)) < 1e-6 else .15, edgecolor=INK, lw=1))
            h = (p + w / 2) * DEG; x_.text(8.6 * math.cos(h), 8.6 * math.sin(h), show(q, 0), ha="center", va="center", fontsize=10.5)
        x_.set_xlim(-12.5, 12.5); x_.set_ylim(-12.5, 12.5); x_.set_aspect("equal"); x_.axis("off"); x_.set_title(f"{t}\n最大÷最小 {show(max(size) / min(size))}倍", fontsize=12)
    fig.suptitle("12人に1切れずつ（ぶれ5度。数字は切れの広さ、平方cm。濃い所がいちばん大きい切れと小さい切れ）", fontsize=12)
    save(fig, "a4082_one_dough.png", SRC + "。2つの値がどちらも真ん中の値から2%以内の、始めの1枚")
    # 図2：人数ごと
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.6), sharey=True)
    for x_, b in zip(ax, (3, 5)):
        for i, c, t, dy in ((0, BLUE, "8切れに切ったあと、大きい方から半分に", 10), (1, ORANGE, "始めからその人数に切る", -17)):
            v = [res["main"][f"blur{b}_people{n}"][("halve", "start")[i] + "_200000"][0] for n in PEOPLE]; o = [res["main"][f"blur{b}_people{n}"][("start", "halve")[i] + "_200000"][0] for n in PEOPLE]
            x_.plot(PEOPLE, v, "o-", color=c, lw=2, label=t)
            for n, q, w in zip(PEOPLE, v, o): x_.annotate(show(q), (n, q), xytext=(0, 9 if q > w else -17), textcoords="offset points", ha="center", color=c, fontsize=10.5)
        x_.set_title(f"ぶれ{b}度"); x_.set_xticks(PEOPLE, [f"{n}人" for n in PEOPLE]); x_.set_ylim(0, 3); x_.set_xlim(9.3, 16.7)
    ax[0].set_ylabel("最大の切れ÷最小の切れ（倍、真ん中の値）"); ax[0].legend(frameon=False, loc="lower left"); fig.tight_layout()
    save(fig, "a4082_by_people.png", SRC + "。20万枚の真ん中の値")
    # 図3：ぶれごとに割った値
    fig, a_ = plt.subplots(figsize=(8.8, 4.9))
    for b, c, s, lw in ((2, GRAY, ":", 1.5), (3, LIGHT, "-", 2.6), (4, GRAY, "--", 1.5), (5, BLUE, "-", 2.6), (7, GRAY, "-.", 1.5)):
        v = [res["by_blur_quotient"][b][n] for n in PEOPLE]; a_.plot(PEOPLE, v, s, marker="o", color=c, lw=lw); a_.annotate(f"ぶれ{b}度", (10, v[0]), xytext=(-10, -11 if b == 7 else 0), textcoords="offset points", ha="right", va="center", fontsize=10.5)
    a_.axhline(1, color=INK, lw=1); a_.text(18.3, 1.03, "↑半分にする方が開く", ha="right", fontsize=9.5); a_.text(18.3, .97, "↓始めから切る方が開く", ha="right", va="top", fontsize=9.5)
    a_.set_xticks(PEOPLE, [f"{n}人" for n in PEOPLE]); a_.set_xlim(9, 18.4); a_.set_ylim(0, 2.1); a_.set_ylabel("半分にするとき÷始めから切るとき（倍）"); a_.set_title("ぶれ2〜7度では、人数が多いほど、ぶれが大きいほど下がる")
    save(fig, "a4082_quotient.png", SRC + "。20,000枚の真ん中の値どうしの割り算")
    (RES / "a4082_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
