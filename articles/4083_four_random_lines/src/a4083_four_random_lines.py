"""4083 端から端までの線を4本でたらめに引き、分かれる枚数を、3通りの引き方で数える（丸い生地の切り分け）"""
import csv, json, random
from common import *
SRC = "出典：作成者が置いた架空のデータ（記事4083）"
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


from fractions import Fraction
NO, N = 4083, 40000
RIM, AWAY, SPOT = "①ふちの2点", "②向きと中心からの離れ", "③中の1点と向き"
WAYS = {RIM: BLUE, AWAY: ORANGE, SPOT: GREEN}


def lines(g, how, n, k=4):
    """でたらめな線の向きと、中心からの外れ（回数×本数）"""
    if how == RIM:
        u = g.random((n, k, 2)) * 2 * math.pi
        return (u[..., 0] + u[..., 1]) / 2 + math.pi / 2, -R * np.cos((u[..., 0] - u[..., 1]) / 2)
    a = g.random((n, k)) * math.pi
    if how == AWAY: return a, g.uniform(-R, R, (n, k))
    r = R * np.sqrt(g.random((n, k))); w = g.random((n, k)) * 2 * math.pi
    return a, through(a, r * np.cos(w), r * np.sin(w))


def big_blocks():
    """40万回の線。40,000回ずつ10回に分けて、3通りをこの順に引く（②と③は同じ向きを使う）"""
    g = gen(NO, 9); got = {h: [] for h in WAYS}
    for _ in range(10):
        got[RIM].append(lines(g, RIM, N)); a = g.random((N, 4)) * math.pi; got[AWAY].append((a, g.uniform(-R, R, (N, 4))))
        r, w = R * np.sqrt(g.random((N, 4))), g.random((N, 4)) * 2 * math.pi; got[SPOT].append((a, through(a, r * np.cos(w), r * np.sin(w))))
    return got


def aimed(g, sd, blur, n, k=4):
    """中心をねらう線。外れの標準偏差 sd（cm）。blur は45度おきの向きのぶれ（度）、None なら向きもでたらめ"""
    a = g.random((n, k)) * math.pi if blur is None else np.arange(k) * math.pi / k + blur * DEG * g.standard_normal((n, k))
    return a, np.clip(g.normal(0, sd, (n, k)), -R * .999, R * .999)


def pieces(a, o):
    """枚数と、いちばん大きい切れ・小さい切れ（平方cm）"""
    s = cut_by_lines(a, o)[0]; return (s > 0).sum(1), s.max(1), np.where(s > 0, s, 1e9).min(1)


def crossed(a, o):
    """別の数え方：2本ずつの組の、生地の中での交わりを数える。枚数＝1＋線の数＋交わりの数"""
    k = a.shape[1]; c = np.zeros(len(a), int)
    for i in range(k):
        for j in range(i):
            d = a[:, i] - a[:, j]; s = np.sin(d); c += (o[:, i] ** 2 + o[:, j] ** 2 - 2 * o[:, i] * o[:, j] * np.cos(d)) < R * R * s * s
    return 1 + k + c


def all_pairings(k):
    """ふちの 2k 個の点を2つずつ結ぶ結び方を全部並べ、枚数ごとに数える（引き方①の式）"""
    got = {}
    def go(left, done):
        if not left:
            c = sum(a < p < b < q or p < a < q < b for i, (a, b) in enumerate(done) for p, q in done[:i]); got[1 + k + c] = got.get(1 + k + c, 0) + 1; return
        for q in left[1:]: go([v for v in left[1:] if v != q], done + [(left[0], q)])
    go(list(range(2 * k)), []); return dict(sorted(got.items()))


def main():
    res = {"field_check": checked(), "main": {}}; T = 10 * N; most = lambda k: 1 + k + k * (k - 1) // 2
    P = {k: all_pairings(k) for k in (3, 4, 5)}
    res["formula_rim"] = {k: dict(pairings=sum(p.values()), by_pieces=p, mean=float(sum(Fraction(q * c, sum(p.values())) for q, c in p.items())), most_pieces=most(k), most_pct=100 * p[most(k)] / sum(p.values())) for k, p in P.items()}
    res["formula_away_mean"] = {k: 1 + k + k * (k - 1) / 4 for k in (3, 4, 5)}
    rows, many = [], big_blocks()
    for how in WAYS:
        n0, b0, _ = pieces(*lines(gen(NO, 1), how, N)); again = []
        for j in range(1, 6): n, _, _ = pieces(*lines(gen(NO * 100 + j, 1), how, N)); again.append([n.mean(), 100 * (n == 11).mean()])
        parts = [pieces(a, o) for a, o in many[how]]; other = np.concatenate([crossed(a, o) for a, o in many[how]])
        n, big, small = (np.concatenate([p[i] for p in parts]) for i in range(3)); again = np.array(again); hit = n == 11
        d = 100 * np.bincount(n, minlength=12)[5:12] / T
        res["main"][how] = dict(mean_40000=[n0.mean(), half_width(n0)], eleven_pct_40000=[100 * (n0 == 11).mean(), 100 * half_width(n0 == 11)], mean_remakes=[again[:, 0].min(), again[:, 0].max()], eleven_pct_remakes=[again[:, 1].min(), again[:, 1].max()],
            mean_400000=[n.mean(), half_width(n)], eleven_pct_400000=[100 * hit.mean(), 100 * half_width(hit)], eleven_count_400000=int(hit.sum()), eight_or_more_pct=100 * (n >= 8).mean(), by_pieces_pct=dict(zip(range(5, 12), d)),
            biggest_pct_of_dough=100 * np.median(big) / DOUGH, smallest_cm2=np.median(small), eleven_biggest_pct_of_dough=100 * np.median(big[hit]) / DOUGH, eleven_smallest_cm2=np.median(small[hit]), eleven_smallest_under_1cm2_pct=100 * (small[hit] < 1).mean(), by_crossings=dict(mean=other.mean(), eleven_pct=100 * (other == 11).mean(), runs_that_differ=int((other != n).sum()), runs_area_count_is_larger=int((n > other).sum())))
        rows += [[how, q, v, 100 * P[4][q] / 105 if how == RIM else ""] for q, v in zip(range(5, 12), d)]
    write(DATA / "by_pieces.csv", ["引き方", "枚数", "割合_%（40万回）", "式_%（引き方①だけ）"], rows)
    m = res["main"]; res["eleven_times_of_rim"] = {h: m[h]["eleven_pct_400000"][0] / res["formula_rim"][4]["most_pct"] for h in (AWAY, SPOT)}
    # 線の数
    res["by_lines"], rows = {}, []
    for k in (3, 4, 5):
        for w, how in enumerate(WAYS):
            g = gen(NO, 10 + k, w); n = np.concatenate([crossed(*lines(g, how, N, k)) for _ in range(10)]); v = [n.mean(), 100 * (n == most(k)).mean(), 100 * half_width(n == most(k))]
            res["by_lines"][f"{k}本・{how}"] = v; rows.append([k, how, most(k), *v])
    write(RES / "by_lines.csv", ["線の数", "引き方", "最多の枚数", "平均の枚数", "最多になる割合_%", "同±"], rows)
    # 中心をねらう
    sds, rows, aim = (.5, 1, 2, 3, 4, 5, 6), [], {}
    for name, blur in (("向きもでたらめ", None), ("45度おき・ぶれ5度", 5), ("45度おき・ぶれ3度", 3)):
        for sd in sds:
            n = np.concatenate([crossed(*aimed(g, sd, blur, N)) for g in [gen(NO, 3)] for _ in range(5)]); v = [n.mean(), 100 * (n == 11).mean(), 100 * half_width(n == 11)]; aim[name, sd] = v[1]; rows.append([name, sd, *v])
    write(RES / "aimed.csv", ["向き", "中心からの外れの標準偏差_cm", "平均の枚数", "11枚の割合_%", "同±"], rows); res["aimed_eleven_pct"] = {n: {s: aim[n, s] for s in sds} for n in dict.fromkeys(k[0] for k in aim)}

    # 図1：引き方ごとの1回
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.9)); rows = []; res["example_run"] = {}
    for x, (how, c) in zip(ax, WAYS.items()):
        a, o = lines(gen(NO, 1), how, N); n = pieces(a[:200], o[:200])[0]; t = {RIM: 7, AWAY: 8, SPOT: 9}[how]; q = int(np.flatnonzero(n == t)[0]); res["example_run"][how] = q
        x.add_patch(Circle((0, 0), R, facecolor="#f6f2ea", edgecolor=INK, lw=1.4))
        for i, (p, d) in enumerate(zip(a[q], o[q])):
            h = math.sqrt(R * R - d * d); e = [(-d * math.sin(p) + s * h * math.cos(p), d * math.cos(p) + s * h * math.sin(p)) for s in (-1, 1)]
            x.plot(*zip(*e), color=c, lw=2); x.plot(*zip(*e), "o", ms=5, color=c); rows.append([how, i + 1, *e[0], *e[1]])
        x.set_xlim(-12.8, 12.8); x.set_ylim(-12.8, 12.8); x.set_aspect("equal"); x.axis("off"); x.set_title(f"{how}\nこの回は{t}枚（平均 {show(m[how]['mean_400000'][0], 1)}枚）", fontsize=12)
    write(DATA / "one_run.csv", ["引き方", "線", "端1_右へ_cm", "端1_上へ_cm", "端2_右へ_cm", "端2_上へ_cm"], rows)
    fig.suptitle("「でたらめに4本」の3通りの引き方", fontsize=13); fig.subplots_adjust(top=.8)
    save(fig, "a4083_three_ways.png", SRC + "。その引き方で出やすい枚数（7枚・8枚・9枚）になった始めの回", y=.03)
    # 図2：枚数の分布
    fig, a_ = plt.subplots(figsize=(9.8, 4.9)); x = np.arange(5, 12)
    for i, (how, c) in enumerate(WAYS.items()):
        v = list(m[how]["by_pieces_pct"].values()); a_.bar(x + (i - 1) * .27, v, .26, color=c, label=how); a_.text(11 + (i - 1) * .27, v[-1] + .5, show(v[-1]), ha="center", fontsize=8.5, color=c)
    a_.plot(x - .27, [100 * P[4][q] / 105 for q in x], "_", ms=13, mew=2, color=INK, label="①の式の値"); a_.set_xticks(x, [f"{q}枚" for q in x]); a_.set_ylim(0, 31); a_.set_ylabel("その枚数になる割合（%）"); a_.set_title("最多の11枚になる割合は、引き方で数倍違う"); a_.legend(frameon=False)
    save(fig, "a4083_by_pieces.png", SRC + "。線4本、引き方ごとに40万回")
    # 図3：中心をねらう
    fig, a_ = plt.subplots(figsize=(9, 4.9))
    for name, c, s, dy in (("45度おき・ぶれ5度", BLUE, "-", 10), ("45度おき・ぶれ3度", LIGHT, "-", 0), ("向きもでたらめ", GRAY, "--", 10)):
        v = [aim[name, q] for q in sds]; a_.plot(sds, v, s, marker="o", color=c, lw=2.2, label=name)
        if dy:
            for q, w in zip(sds, v): a_.annotate(show(w, 1), (q, w), xytext=(-4, -16), textcoords="offset points", ha="center", fontsize=9.5)
    a_.axhline(res["formula_rim"][4]["most_pct"], color=INK, ls=":", lw=1.2); a_.text(.3, 2.6, "①ふちの2点をでたらめに（式 約0.95%）", fontsize=9.5)
    a_.set_ylim(0, 108); a_.set_xlim(.2, 6.4); a_.set_xlabel("線の、中心からの外れの標準偏差（cm）"); a_.set_ylabel("11枚になる割合（%）"); a_.set_title("中心をねらって引くと、11枚はふつうになる"); a_.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, .93))
    save(fig, "a4083_aimed.png", SRC + "。線4本、点ごとに20万回", y=-.02)
    (RES / "a4083_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
