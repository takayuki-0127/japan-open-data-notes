"""4084 2通りの人数のどちらでも同じ量に配れる切り方の、最少の切れの数と、手がぶれたときの1人分の開き（丸い生地の切り分け）"""
import csv, json, random
from common import *
SRC = "出典：作成者が置いた架空のデータ（記事4084）"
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
from itertools import combinations
NO, B = 4084, 200000
AIM = np.array([0, 45, 60, 90, 120, 135]) * DEG       # 12切れの6本の線
SIX = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]                          # となりどうしで6人分
EIGHT = [(0,), (1, 2), (3, 4), (5,), (6,), (7, 8), (9, 10), (11,)]                # となりどうしで8人分
BIG, SMALL, MIDDLE = [0, 5, 6, 11], [1, 4, 7, 10], [2, 3, 8, 9]                   # 45度・15度・30度をねらった切れ


def cuts(z, n, blur): return round_slices(both_ways(line_angles(z, n, blur)))[0]


def marks(*people):
    """どの人数の切れ目も1周に全部入れたときの切れの大きさ（1周を1とした分数）"""
    p = sorted({Fraction(i, n) for n in people for i in range(n)}) + [Fraction(1)]
    return [b - a for a, b in zip(p, p[1:])]


def twelve(z, blur, tidy_up=False):
    """12切れの広さ（1周に対する%）。線の順が入れかわった枚は、細い切れがマイナスになる。tidy_up なら線を並べ直す"""
    a = AIM + z[:, :6] * blur * DEG
    if tidy_up: a = np.sort(a, 1)
    a = np.concatenate([a, a + math.pi], 1)
    w = np.roll(a, -1, 1) - a; w[:, -1] += 2 * math.pi
    return w / (2 * math.pi) * 100


def share(w, groups): return np.stack([w[:, list(g)].sum(1) for g in groups], 1)


def mixed(g, w):
    """角の合う切れを、離れた所からでたらめに組む：6人は45度＋15度と30度＋30度、8人は45度と15度＋30度"""
    pick = lambda ix: np.take_along_axis(w[:, ix], np.argsort(g.random((len(w), len(ix))), 1), 1)
    b, s, m = pick(BIG), pick(SMALL), pick(MIDDLE)
    return np.concatenate([b + s, m[:, :2] + m[:, 2:]], 1), np.concatenate([b, s + m], 1)


def shuffled(g, w, people):
    return np.take_along_axis(w, np.argsort(g.random(w.shape), 1), 1).reshape(len(w), people, -1).sum(2)


def table(z, z24, g, blur):
    """1人分の最大÷最小（6人・8人）"""
    w = twelve(z, blur); ok = w.min(1) > 0; far = mixed(g, w); t = cuts(z24, 24, blur); tidy_w = twelve(z, blur, True)
    return {"始めから6切れ・8切れ": (ratio(cuts(z, 6, blur)), ratio(cuts(z, 8, blur))),
            "12切れ、となりどうしで1人分": (ratio(share(w, SIX)[ok]), ratio(share(w, EIGHT)[ok])),
            "12切れ、角の合う切れをでたらめに組む": (ratio(far[0][ok]), ratio(far[1][ok])),
            "24切れ、となりどうしで1人分": (ratio(t.reshape(len(t), 6, 4).sum(2)), ratio(t.reshape(len(t), 8, 3).sum(2))),
            "24切れ、でたらめに4切れ・3切れ": (ratio(shuffled(g, t, 6)), ratio(shuffled(g, t, 8))),
            "（確かめ）12切れ、線を並べ直して全部の枚を数える、となりどうし": (ratio(share(tidy_w, SIX)), ratio(share(tidy_w, EIGHT)))}, 100 * ok.mean()


def main():
    res = {"field_check": checked()}; T = [Fraction(1, 6)] * 6, [Fraction(1, 8)] * 8; m = marks(6, 8)
    assert [sum(m[i] for i in g) for g in SIX] == T[0] and [sum(m[i] for i in g) for g in EIGHT] == T[1]
    res["six_or_eight"] = dict(fewest=len(m), degrees=[float(360 * v) for v in m], biggest_over_smallest=float(max(m) / min(m)), all_same_size=math.lcm(6, 8), pieces_each_6=[len(g) for g in SIX], pieces_each_8=[len(g) for g in EIGHT])
    rows = []
    for a, b in combinations(range(4, 13), 2):
        v = marks(a, b); assert len(v) == a + b - math.gcd(a, b); rows.append([a, b, len(v), math.lcm(a, b), float(max(v) / min(v))])
    write(RES / "pairs.csv", ["少ない人数", "多い人数", "最少の切れの数", "全部同じ大きさにそろえる切れの数", "最少のときの最大÷最小"], rows); res["pairs"] = {f"{r[0]}か{r[1]}": r[2:] for r in rows}
    res["three_ways"] = {"か".join(map(str, p)): dict(cuts=len(marks(*p)), all_same_size=math.lcm(*p), biggest_over_smallest=float(max(marks(*p)) / min(marks(*p)))) for p in ((6, 8, 10), (4, 6, 8), (6, 8, 12), (8, 10, 12))}
    z, z24 = gen(NO, 1).standard_normal((RUNS, 12)), gen(NO, 3).standard_normal((RUNS, 12))
    r = gen(NO, 9); Z, Z24 = r.standard_normal((B, 12)), r.standard_normal((B, 12)); rows, res["blur"] = [], {}
    for blur in (3, 5):
        one, kept = table(z, z24, gen(NO, 2), blur); two, kept2 = table(Z, Z24, r, blur); again = []
        for j in range(1, 6): g = gen(NO * 100 + j, 1); q = g.standard_normal((RUNS, 12)); again.append(table(q, g.standard_normal((RUNS, 12)), g, blur)[0])
        res["blur"][blur] = {"kept_pct_20000": kept, "kept_pct_200000": kept2, "rows": {}}
        for k in one:
            v = dict(run_20000=[middle(x) for x in one[k]], remakes=[[f([np.median(a[k][i]) for a in again]) for f in (min, max)] for i in (0, 1)], run_200000=[middle(x) for x in two[k]])
            res["blur"][blur]["rows"][k] = v
            for i, n in enumerate((6, 8)): rows.append([k, blur, n, v["run_20000"][i][0], *v["remakes"][i], *v["run_200000"][i]])
    write(RES / "blur.csv", ["切り方と組み方", "ぶれ_度", "人数", "2万枚_倍", "作り直しの小さい端_倍", "作り直しの大きい端_倍", "20万枚_倍", "20万枚_95%の幅の下", "20万枚_95%の幅の上"], rows)
    write(DATA / "twelve_slices.csv", ["切れ", "始まる向き_度", "大きさ_度", "6人のときの組", "8人のときの組"], [[i + 1, float(360 * sum(m[:i])), float(360 * v), 1 + next(j for j, g in enumerate(SIX) if i in g), 1 + next(j for j, g in enumerate(EIGHT) if i in g)] for i, v in enumerate(m)])

    # 図1：12切れの組み方
    from matplotlib.patches import Wedge
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.6)); start = [float(360 * sum(m[:i])) for i in range(13)]
    for x, g, n in ((ax[0], SIX, 6), (ax[1], EIGHT, 8)):
        for j, ix in enumerate(g):
            for i in ix:
                x.add_patch(Wedge((0, 0), R, start[i], start[i + 1], facecolor=BLUE, alpha=(.5, .2)[j % 2], edgecolor=INK, lw=1))
                t = (start[i] + start[i + 1]) / 2 * DEG; far = 10.2 if start[i + 1] - start[i] < 20 else 8.2; x.text(far * math.cos(t), far * math.sin(t), f"{start[i + 1] - start[i]:.0f}度", ha="center", va="center", fontsize=9.5)
            a, b = start[ix[0]], start[ix[-1] + 1]; t = (a + b) / 2 * DEG; x.text(13.4 * math.cos(t), 13.4 * math.sin(t), str(j + 1), ha="center", va="center", fontsize=12)
        x.set_xlim(-14.4, 14.4); x.set_ylim(-14.4, 14.4); x.set_aspect("equal"); x.axis("off")
        x.set_title(f"{n}人のとき：" + ("全員が2切れずつ（60度分）" if n == 6 else "1切れの人が4人、2切れの人が4人（45度分）"), fontsize=12)
    fig.suptitle("同じ12切れを、6人にも8人にも同じ量で配る（外の数字は何人目の分か）", fontsize=13)
    save(fig, "a4084_twelve_slices.png", SRC + "。ぶれのない切り方")
    # 図2：人数の組ごとの最少の数
    fig, a_ = plt.subplots(figsize=(8.4, 6)); G = np.full((9, 9), np.nan)
    for a, b, n in rows_pairs(res): G[a - 4, b - 4] = n
    from matplotlib.colors import LinearSegmentedColormap
    a_.imshow(G, cmap=LinearSegmentedColormap.from_list("b", ["#eaf2fb", BLUE]), vmin=8, vmax=26, aspect="auto")
    for i in range(9):
        for j in range(i + 1, 9): a_.text(j, i, int(G[i, j]), ha="center", va="center", fontsize=13, fontweight="bold" if (i, j) == (2, 4) else "normal")
    a_.add_patch(plt.Rectangle((3.5, 1.5), 1, 1, fill=False, edgecolor=INK, lw=2)); a_.set_xticks(range(1, 9), [f"{n}人" for n in range(5, 13)]); a_.set_yticks(range(8), [f"{n}人" for n in range(4, 12)]); a_.set_xlim(.5, 8.5); a_.set_ylim(7.5, -.5)
    a_.set_xlabel("多い方の人数"); a_.set_ylabel("少ない方の人数"); a_.set_title("どちらの人数でも同じ量に配れる、最少の切れの数（枠は6人か8人）"); a_.spines[["left", "bottom"]].set_visible(False); a_.tick_params(length=0)
    save(fig, "a4084_pairs.png", SRC + "。式どおりの値（2つの人数の和−最大公約数）", y=.02)
    # 図3：手のぶれ
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9), sharey=True)
    pick = [("始めから6切れ・8切れ", ORANGE, 1, "始めからその人数に切る"), ("12切れ、となりどうしで1人分", BLUE, 1, "12切れ、となりどうしで1人分"), ("12切れ、角の合う切れをでたらめに組む", BLUE, .45, "12切れ、離れた切れをでたらめに組む"), ("24切れ、でたらめに4切れ・3切れ", GRAY, 1, "24切れ、離れた切れをでたらめに組む")]
    for x, blur in zip(ax, (3, 5)):
        for q, (k, c, al, t) in enumerate(pick):
            v = [w[0] for w in res["blur"][blur]["rows"][k]["run_200000"]]; p = np.arange(2) + (q - 1.5) * .21; x.bar(p, v, .2, color=c, alpha=al, label=t)
            for a, b in zip(p, v): x.text(a, b + .03, show(b), ha="center", fontsize=10)
        x.set_xticks(range(2), ["6人に配る", "8人に配る"]); x.set_title(f"ぶれ{blur}度"); x.set_ylim(0, 2.75)
    ax[0].set_ylabel("いちばん多い人÷いちばん少ない人（倍、真ん中の値）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout()
    save(fig, "a4084_blur.png", SRC + "。20万枚の真ん中の値")
    (RES / "a4084_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def rows_pairs(res): return [[*map(int, k.split("か")), v[0]] for k, v in res["pairs"].items()]


if __name__ == "__main__":
    main()
