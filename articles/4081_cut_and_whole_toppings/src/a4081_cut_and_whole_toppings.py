"""4081 線で切られる具の数と、丸ごとの具が1つも乗らない切れの数を数える（丸い生地の切り分け）"""
import csv, json, random
from common import *
NO, N, BIG = 4081, 4000, 40000
SRC = "出典：作成者が置いた架空のデータ（記事4081）"
CUTS = (6, 8, 10, 12)
gen = lambda *s: np.random.default_rng(list(s))
r4 = lambda v: bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round_half_up(v, 4)
show = lambda v, d=1: f"{round_half_up(v, d):.{d}f}"


def tidy(o):
    if isinstance(o, dict): return {str(k): tidy(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)): return [tidy(v) for v in o]
    return o if o is None or isinstance(o, str) else r4(o)


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(tidy(rows))
    assert {len(r) for r in csv.reader(open(path, encoding="utf-8"))} == {len(head)} and len(set(head)) == len(head)


def lines(n, runs, blur=0.0, z=None):
    return line_angles(np.zeros((runs, 6)) if z is None else z, n, blur)


def which(p, ways):
    """点 p（回数×個数×2）が、向き ways（昇順、回数×切れの数）のどの切れにあるか"""
    a = np.arctan2(p[..., 1], p[..., 0]) % (2 * math.pi)
    return ((a[..., None] >= ways[:, None, :]).sum(2) - 1) % ways.shape[1]


def count(p, th, size=1.5):
    """1枚ごとの、切られた具の数と、丸ごとの具が1つも乗らない切れの数"""
    d = np.abs(-np.sin(th)[:, None, :] * p[..., :1] + np.cos(th)[:, None, :] * p[..., 1:])
    cut = (d < size).any(2); n = 2 * th.shape[1]; w = which(p, both_ways(th)); c = np.zeros((len(p), n), int)
    np.add.at(c, (np.nonzero(~cut)[0], w[~cut]), 1)
    return cut.sum(1), (c == 0).sum(1), cut


def one_cut(n, size=1.5, m=4000):
    """具を1個だけ置くとき、線にかかる割合（中心からの離れで細かく足す）"""
    r = (np.arange(m) + .5) / m * (R - size); g = math.pi / n
    half = np.where(r <= size, g, np.arcsin(np.minimum(size / np.maximum(r, 1e-9), 1)))
    return float((np.minimum(half / g, 1) * r).sum() / r.sum())


def alone(n, count_=15, size=1.5):
    """具を互いに関係なく置くときの式：切られる具の数と、丸ごとの具のない切れの数"""
    q = one_cut(n, size); return [count_ * q, n * (1 - (1 - q) / n) ** count_]


def ring(g, lo, hi, runs, count_=15, size=1.5):
    """中心から lo〜hi cm の輪の中だけに置く"""
    p = np.empty((runs, count_, 2))
    for j in range(count_):
        todo = np.arange(runs)
        while len(todo):
            r, w = np.sqrt(g.uniform(lo ** 2, hi ** 2, len(todo))), g.random(len(todo)) * 2 * math.pi
            q = np.stack([r * np.cos(w), r * np.sin(w)], 1)
            ok = ((p[todo, :j] - q[:, None]) ** 2).sum(2).min(1) >= (2 * size) ** 2 if j else np.ones(len(todo), bool)
            p[todo[ok], j] = q[ok]; todo = todo[~ok]
    return p


def shares(p, n, fine, size=1.5):
    """具1個を細かい点に分け、切れごとの分け前を出す（回数×個数×切れの数）"""
    q = (np.arange(fine) + .5) / fine * 2 - 1; X, Y = np.meshgrid(q, q); m = X * X + Y * Y < 1; X, Y = X[m] * size, Y[m] * size
    out = np.zeros((*p.shape[:2], n), np.float32); rows, cols = np.indices(p.shape[:2])
    for x, y in zip(X, Y):
        w = (np.arctan2(p[..., 1] + y, p[..., 0] + x) % (2 * math.pi) / (2 * math.pi / n)).astype(int) % n
        out[rows, cols, w] += 1
    return out / len(X)


def on_slices(p, n, fine):
    s = shares(p, n, fine).astype(float); cut = count(p, lines(n, len(p)))[2]; big = s.max(2)[cut]; each = s.sum(1)
    return dict(cut_biggest_piece_middle_pct=100 * np.median(big), cut_biggest_piece_under_60pct=100 * (big < .6).mean(), cut_biggest_piece_over_90pct=100 * (big > .9).mean(),
                most_slice_toppings_middle=np.median(each.max(1)), least_slice_toppings_middle=np.median(each.min(1)), mean_slice_toppings=15 / n,
                slices_without_any_topping_mean=(each == 0).sum(1).mean())


def one_by_one(runs=1500):
    """別の作り：1枚ずつ、縦横の数で具を置き、切れの2本のふちとの離れで丸ごとかを見る"""
    rd = random.Random(4081); got = {n: [[], []] for n in (8, 12)}
    for _ in range(runs):
        p = []
        while len(p) < 15:
            x, y = rd.uniform(-R, R), rd.uniform(-R, R)
            if math.hypot(x, y) <= R - 1.5 and all(math.hypot(x - u, y - v) >= 3 for u, v in p): p.append((x, y))
        for n in got:
            whole = [0] * n
            for x, y in p:
                for i in range(n):
                    a, b = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
                    if math.cos(a) * y - math.sin(a) * x >= 1.5 and -(math.cos(b) * y - math.sin(b) * x) >= 1.5: whole[i] += 1
            got[n][0].append(15 - sum(whole)); got[n][1].append(whole.count(0))
    return {n: {"cut": [np.mean(v[0]), half_width(v[0])], "none": [np.mean(v[1]), half_width(v[1])]} for n, v in got.items()}


def main():
    got = rounded(field_check()); res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    base = put_toppings(gen(NO, 1), N); big = put_toppings(gen(NO, 9), BIG); again = [put_toppings(gen(NO * 100 + j, 1), N) for j in range(1, 6)]
    free = gen(NO, 5); far, way = (R - 1.5) * np.sqrt(free.random((BIG, 15))), 2 * math.pi * free.random((BIG, 15)); loose = np.stack([far * np.cos(way), far * np.sin(way)], 2)
    res["main"], rows, dist = {}, [], []
    for n in CUTS:
        a, b, _ = count(base, lines(n, N)); A, B, _ = count(big, lines(n, BIG)); L = count(loose, lines(n, BIG))
        k = np.array([[v.mean() for v in count(p, lines(n, N))[:2]] for p in again]); f = alone(n)
        res["main"][n] = dict(cut_4000=[a.mean(), half_width(a)], cut_remakes=[k[:, 0].min(), k[:, 0].max()], cut_40000=[A.mean(), half_width(A)], cut_formula_alone=f[0], cut_overlap_allowed_40000=[L[0].mean(), half_width(L[0])],
            none_4000=[b.mean(), half_width(b)], none_remakes=[k[:, 1].min(), k[:, 1].max()], none_40000=[B.mean(), half_width(B)], none_share_pct=100 * B.mean() / n, none_formula_alone=f[1], none_overlap_allowed_40000=[L[1].mean(), half_width(L[1])],
            cut_p10_p90=np.percentile(A, [10, 90]), none_p10_p90=np.percentile(B, [10, 90]), every_slice_has_whole_pct=100 * (B == 0).mean())
        m = res["main"][n]; rows.append([n, m["cut_40000"][0], f[0], m["none_40000"][0], f[1], m["none_share_pct"]])
        dist += [[n, q, int((A == q).sum()), int((B == q).sum())] for q in range(16)]
    write(RES / "by_slices.csv", ["切れの数", "切られる具_4万枚の平均", "切られる具_1個ずつ別々の式", "丸ごとの具のない切れ_4万枚の平均", "丸ごとの具のない切れ_1個ずつ別々の式", "丸ごとの具のない切れの割合_%"], rows)
    write(DATA / "counts.csv", ["切れの数", "数", "切られる具がこの数の枚", "丸ごとの具のない切れがこの数の枚"], dist)
    a, b = count(big, lines(8, BIG))[:2], count(big, lines(12, BIG))[:2]
    res["8_to_12"] = dict(more_cut_pct=[100 * (b[0] > a[0]).mean(), 100 * half_width(b[0] > a[0])], same_cut_pct=100 * (b[0] == a[0]).mean(), fewer_cut_pct=100 * (b[0] < a[0]).mean(), cut_ratio_of_means=b[0].mean() / a[0].mean(), none_ratio_of_means=b[1].mean() / a[1].mean())
    # 線の向きのぶれ
    z = gen(NO, 2).standard_normal((BIG, 6)); res["blur"] = {}; vary = []
    for blur in (0, 3, 5, 7):
        v = [count(big, lines(n, BIG, blur, z)) for n in (8, 12)]; res["blur"][blur] = {n: dict(cut=[x[0].mean(), half_width(x[0])], none=[x[1].mean(), half_width(x[1])]) for n, x in zip((8, 12), v)}
    # 具の大きさ・数・場所
    cases = [("主（半径1.5cm・15個）", base, 1.5, 15)]
    for size, m in ((1.0, 15), (1.5, 8), (1.5, 20), (2.0, 8)): cases.append((f"半径{size:g}cm・{m}個", put_toppings(gen(NO, 3), N, m, size), size, m))
    cases += [("ふち寄り（中心から5〜10.5cm）", ring(gen(NO, 4), 5, 10.5, N), 1.5, 15), ("真ん中寄り（中心から9cmまで）", ring(gen(NO, 4), 0, 9.0, N), 1.5, 15)]
    for name, p, size, m in cases:
        v = [count(p, lines(n, N), size) for n in (8, 12)]
        vary.append([name, m, v[0][0].mean(), v[1][0].mean(), 100 * v[0][0].mean() / m, 100 * v[1][0].mean() / m, v[0][1].mean(), v[1][1].mean(), half_width(v[0][1]), half_width(v[1][1])])
    head = ["置き方", "具の数", "切られる具_8切れ", "切られる具_12切れ", "切られる割合_8切れ_%", "切られる割合_12切れ_%", "丸ごとの具のない切れ_8切れ", "丸ごとの具のない切れ_12切れ", "同8切れの±", "同12切れの±"]
    write(RES / "placements.csv", head, vary); res["placements"] = {v[0]: dict(cut=v[2:4], cut_pct=v[4:6], none=v[6:8], none_half_width=v[8:10]) for v in vary}
    res["on_slices"] = {n: dict(fine40=on_slices(base, n, 40), fine80_first1000=on_slices(base[:1000], n, 80), fine40_first1000=on_slices(base[:1000], n, 40)) for n in (8, 12)}
    res["one_by_one_1500"] = one_by_one()

    # 図1：1枚の例
    v = [count(base, lines(n, N)) for n in (8, 12)]
    run = int(np.flatnonzero((v[0][0] == 9) & (v[0][1] == 3) & (v[1][0] == 12) & (v[1][1] == 9))[0]); res["example_run"] = run
    write(DATA / "one_dough.csv", ["具", "右へ_cm", "上へ_cm", "8切れで切られる", "12切れで切られる"], [[i + 1, *base[run, i], int(v[0][2][run, i]), int(v[1][2][run, i])] for i in range(15)])
    from matplotlib.patches import Circle, Wedge
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.7))
    for x, n, c in zip(ax, (8, 12), v):
        w = which(base[run:run + 1], both_ways(lines(n, 1)))[0]; full = {int(q) for q, k in zip(w, c[2][run]) if not k}
        for i in range(n):
            if i not in full: x.add_patch(Wedge((0, 0), R, 360 * i / n, 360 * (i + 1) / n, color=BROWN, alpha=.28, lw=0))
        for q, k in zip(base[run], c[2][run]): x.add_patch(Circle(q, 1.5, facecolor="white" if k else GREEN, edgecolor=GREEN, lw=1.6, alpha=.95))
        for i in range(n // 2):
            t = math.pi * 2 * i / n; x.plot([-R * math.cos(t), R * math.cos(t)], [-R * math.sin(t), R * math.sin(t)], color=INK, lw=1)
        x.add_patch(Circle((0, 0), R, fill=False, edgecolor=INK, lw=1.4)); x.set_xlim(-12.6, 12.6); x.set_ylim(-12.6, 12.6); x.set_aspect("equal"); x.axis("off")
        x.set_title(f"{n}切れ：切られる具 {c[0][run]}個\n丸ごとの具が1つも乗らない切れ {c[1][run]}切れ", fontsize=12)
    fig.legend(handles=[Circle((0, 0), 1, facecolor=GREEN, edgecolor=GREEN), Circle((0, 0), 1, facecolor="white", edgecolor=GREEN), Circle((0, 0), 1, color=BROWN, alpha=.28)], labels=["丸ごとの具", "線で切られる具", "丸ごとの具が1つも乗らない切れ"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, 0))
    fig.suptitle("同じ具の置き方を、8切れと12切れに切る", fontsize=13)
    save(fig, "a4081_one_dough.png", SRC + "。4つの数がどれも平均を四捨五入した値になる、始めの1枚")
    # 図2：切れの数ごと
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.6)); M = res["main"]; x = np.arange(4)
    for a, key, c, t, top in ((ax[0], "cut", GREEN, "線で切られる具（個）", 15), (ax[1], "none", BROWN, "丸ごとの具が1つも乗らない切れ（切れ）", 12)):
        y = [M[n][key + "_40000"][0] for n in CUTS]; a.bar(x, y, .58, color=c, label="数えた値（重ならない置き方、4万枚の平均）")
        a.plot(x, [M[n][key + "_formula_alone"] for n in CUTS], "D", ms=6, mfc="white", mec=INK, label="1個ずつ別々に置く式")
        for p, v in zip(x, y): a.text(p, v / 2, show(v), ha="center", va="center", color="white", fontsize=12)
        a.set_xticks(x, [f"{n}切れ" for n in CUTS]); a.set_ylim(0, top); a.set_title(t); a.legend(frameon=False, fontsize=9, loc="upper left")
    ax[0].set_ylabel("1枚あたりの平均"); fig.tight_layout(); save(fig, "a4081_by_slices.png", SRC + "。半径1.5cmの具を15個")
    # 図3：置き方を変える
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True); y = np.arange(len(vary))[::-1]
    for a, i, c, t, top in ((ax[0], 4, GREEN, "切られる具の割合（全部の具の%）", 100), (ax[1], 6, BROWN, "丸ごとの具が1つも乗らない切れ（切れ）", 12)):
        for d, off, al in ((0, .19, .5), (1, -.19, 1)):
            w = [v[i + d] for v in vary]; a.barh(y + off, w, .36, color=c, alpha=al, label=f"{(8, 12)[d]}切れ")
            for p, q in zip(y + off, w): a.text(q + top * .012, p, show(q), va="center", fontsize=9)
        a.set_xlim(0, top); a.set_title(t, fontsize=12); a.set_yticks(y, [v[0] for v in vary]); a.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2)
    fig.tight_layout(); save(fig, "a4081_placements.png", SRC + "。置き方ごとに4,000枚の平均")
    (RES / "a4081_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
