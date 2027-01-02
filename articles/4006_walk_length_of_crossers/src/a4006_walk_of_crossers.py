"""4006 線を横切った動物が一晩に歩いた長さの平均は、原にいる全部の動物の平均の何倍か"""
NO = 4006
import csv, json
from common import *

N = 20_000                                             # 主な値の晩の数
TURNS = (STRAIGHT, TURN, WINDING)
NAME = {10.0: "ほぼまっすぐ（10度）", 25.0: "共通の場（25度）", 60.0: "よく曲がる（60度）"}
COL = {10.0: GREEN, 25.0: BLUE, 60.0: ORANGE}
SEED = [NO, 1]
AGAIN = [[NO * 100 + j, 1] for j in range(1, 6)]       # 作り直し5通りの種
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
SRC = f"出典：作成者が置いた架空の雪の原（記事{NO}。乱数の種 {NO}、作り直しは {NO}01〜{NO}05）"


def pm(parts, scale=1.0):
    """まとまりごとの（分子, 分母）から、[値, ±の幅]"""
    v, e = ratio(parts); return [r4(scale * v), r4(scale * e)]


def spread(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return [r4(min(rows)), r4(max(rows))]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    back = list(csv.reader(open(path, encoding="utf-8")))
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in back)


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


# ---- 倍 ----
KEYS = ("one_animal_one_vote", "one_track_one_vote", "marked_mean_m", "all_mean_m", "unmarked_ratio", "tracks_per_animal", "marked_share_pct")
WIDTH = 200.0                                          # 歩いた長さの区切り（m）
BINS = np.arange(300.0, 2701.0, WIDTH)


def tally(seed, nights=N, lengths=(LINE,), detail=False, **kw):
    """線の長さごとの、まとまりごとの（分子, 分母）。分母の平均は、まとまりごとの平均でなく全部を合わせて割るため、あとで掛ける"""
    P = {ln: [] for ln in lengths}; more = []
    for w in blocks(seed, nights, **kw):
        s = w["sum"]
        for ln in lengths:
            t = table(crossings(w, float(ln)), w); on = t > 0
            P[ln].append([s[on].sum(), on.sum(), (s * t).sum(), t.sum(), s.sum(), s.size, s[~on].sum(), (~on).sum()])
        if detail:
            k = [t == 1, t == 2, t >= 3]; b = np.digitize(s, BINS) - 1; b = np.minimum(b, len(BINS) - 2)
            more.append([[(s[m].sum(), m.sum()) for m in k], [(m.sum(), on.sum()) for m in k]] + [[(on[b == j].sum(), (b == j).sum()) for j in range(len(BINS) - 1)]]
                        + [[(t[b == j].sum(), t.sum()) for j in range(len(BINS) - 1)]] + [[(on[b == j].sum(), on.sum()) for j in range(len(BINS) - 1)]])
    P = {ln: np.array(p, float) for ln, p in P.items()}
    return (P, more) if detail else P


def of_all(p, a):
    """（合計 a, 数 a+1）の平均が、全部の動物の平均の何倍か。幅は、まとまりを1つずつ抜いて出す"""
    s, n = p.sum(0), len(p); f = lambda q: (q[a] / q[a + 1]) / (q[4] / q[5])
    out = np.array([f(s - q) for q in p])
    return f(s), 1.96 * np.sqrt((n - 1) / n * ((out - out.mean()) ** 2).sum())


def values(p):
    two = lambda v: [r4(v[0]), r4(v[1])]
    return {"one_animal_one_vote": two(of_all(p, 0)), "one_track_one_vote": two(of_all(p, 2)), "marked_mean_m": pm(p[:, [0, 1]]), "all_mean_m": pm(p[:, [4, 5]]),
            "unmarked_ratio": two(of_all(p, 6)), "tracks_per_animal": pm(p[:, [3, 1]]), "marked_share_pct": pm(p[:, [1, 5]], 100)}


def by_formula(short, long):
    """跡1本を1票にした倍（式）：1＋（標準偏差÷平均）の2乗。どの長さも同じ出やすさのとき"""
    m, sd = (short + long) / 2, (long - short) / 12 ** .5; return r4(1 + (sd / m) ** 2)


main, remake, pooled, more = {}, {}, {}, {}
for t in TURNS:
    P, d = tally(SEED, detail=True, turn=t); main[t] = values(P[LINE])
    part = lambda i: np.array([b[i] for b in d], float)
    more[t] = {"walk_by_tracks_m": [pm(part(0)[:, j]) for j in range(3)], "share_by_tracks_pct": [pm(part(1)[:, j], 100) for j in range(3)],
               "marked_pct_by_length": [pm(part(2)[:, j], 100) for j in range(len(BINS) - 1)],
               "tracks_pct_by_length": [pm(part(3)[:, j], 100) for j in range(len(BINS) - 1)], "marked_animals_pct_by_length": [pm(part(4)[:, j], 100) for j in range(len(BINS) - 1)]}
    ag = [tally(s, turn=t)[LINE] for s in AGAIN]
    remake[t] = {"one_animal_one_vote": spread([of_all(a, 0)[0] for a in ag]), "one_track_one_vote": spread([of_all(a, 2)[0] for a in ag])}
    pooled[t] = values(np.concatenate(ag))

RANGES = [(0.0001, 3000.0), (300.0, 2700.0), (900.0, 2100.0), (1200.0, 1800.0), (1500.0, 1500.0)]
label = lambda a, b: "全員1,500m" if a == b else f"{int(a):,}〜{int(b):,}m"
ranges = [[label(a, b), by_formula(a, b), {t: main[t] if a == 300 else values(tally(SEED, turn=t, short=a, long=b)[LINE]) for t in TURNS}] for a, b in RANGES]
LENGTHS = (250, 500, 1000, 2000)
lines = {t: {ln: values(p) for ln, p in tally(SEED, lengths=LENGTHS, turn=t).items()} for t in TURNS}
steps = {"刻み10m": {t: values(tally(SEED, turn=t, step=10.0)[LINE]) for t in TURNS}, "刻み5m（1万晩）": {t: values(tally(SEED, N // 2, turn=t, step=5.0)[LINE]) for t in TURNS}}


# ---- 書き出し ----
S = lambda d: {str(int(t)): v for t, v in d.items()}
dump({"formula_one_track_one_vote": by_formula(SHORT, LONG), "main": S(main), "remake5": S(remake), "remake5_together_100000": S(pooled), "detail": S(more),
      "length_bins_m": [float(b) for b in BINS], "ranges": [{"range": a, "formula_one_track": f, **S(v)} for a, f, v in ranges],
      "line_length": {str(int(t)): {str(k): v for k, v in d.items()} for t, d in lines.items()}, "steps": {k: S(v) for k, v in steps.items()}})
cols = [k + s for k in KEYS for s in ("", "_pm")]; flat = lambda v: [x for k in KEYS for x in v[k]]
write_csv(RES / "settings.csv", ["置き方", "向きの変わり方（度）"] + cols,
          [["歩く長さ " + a, int(t)] + flat(v[t]) for a, _, v in ranges for t in TURNS] + [[f"線{ln}m", int(t)] + flat(lines[t][ln]) for ln in LENGTHS for t in TURNS]
          + [[k, int(t)] + flat(v[t]) for k, v in steps.items() for t in TURNS])
write_csv(DATA / "by_walk_length.csv", ["歩いた長さの下（m）", "歩いた長さの上（m）"] + [f"{n}_{int(t)}度（%）{s}" for t in TURNS for n in ("跡を付けた割合", "跡を付けた動物の中の割合", "跡の中の割合") for s in ("", "の±")],
          [[int(BINS[j]), int(BINS[j + 1])] + [x for t in TURNS for k in ("marked_pct_by_length", "marked_animals_pct_by_length", "tracks_pct_by_length") for x in more[t][k][j]] for j in range(len(BINS) - 1)])


# ---- 図 ----
fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.9), constrained_layout=True)
mid = (BINS[:-1] + BINS[1:]) / 2
for t in TURNS:
    y = np.array(more[t]["marked_pct_by_length"]); axs[0].errorbar(mid, y[:, 0], y[:, 1], fmt="o-", color=COL[t], label=NAME[t], capsize=2)
axs[0].set_ylim(0, 45); axs[0].set_xlim(0, 2800); axs[0].set_xlabel("一晩に歩いた長さ（m）"); axs[0].set_ylabel("線に跡を付けた動物の割合（%）"); axs[0].legend(frameon=False, fontsize=10)
axs[0].set_title("長く歩いた動物ほど、線に跡を付けた割合が高い")
x = np.arange(3); w_ = .36
for i, t in enumerate(TURNS):
    for j, k in enumerate(KEYS[:2]):
        v, e = main[t][k]; axs[1].bar(i + (j - .5) * w_, v, w_, yerr=e, color=COL[t] if j == 0 else "white", edgecolor=COL[t], hatch=None if j == 0 else "//", error_kw=dict(ecolor=INK, capsize=3))
        axs[1].text(i + (j - .5) * w_, 1.245, f"{t1(v, 3)}倍", ha="center", fontsize=9.5)
axs[1].axhline(by_formula(SHORT, LONG), color=INK, ls=":", lw=1); axs[1].axhline(1, color=GRAY, lw=1)
h = [plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, hatch="//"), plt.Line2D([], [], color=INK, ls=":"), plt.Line2D([], [], color=GRAY, lw=1)]
axs[1].legend(h, ["動物1匹を1票", "跡1本を1票", f"式の値 {t1(by_formula(SHORT, LONG), 3)}倍（跡1本を1票）", "全部の動物の平均"], frameon=False, fontsize=9.5, loc="upper center", ncol=2)
axs[1].set_ylim(0, 1.6); axs[1].set_xticks(x, [NAME[t] for t in TURNS]); axs[1].set_ylabel("全部の動物の平均に対する倍"); axs[1].set_title("歩いた長さの平均は、票の決め方と曲がり方で動く")
save(fig, "a4006_two_votes.png", SRC + "。2万晩ずつ。縦の線は95%の幅")

fig, ax = plt.subplots(figsize=(8.8, 4.8))
for i, t in enumerate(TURNS):
    ax.plot(range(len(ranges)), [v[t]["one_animal_one_vote"][0] for *_, v in ranges], "o-", color=COL[t], label=NAME[t] + "・1匹を1票")
ax.plot(range(len(ranges)), [f for _, f, _ in ranges], ":", color=INK, label="跡1本を1票（式の値）")
ax.set_xticks(range(len(ranges)), [a for a, *_ in ranges]); ax.set_ylim(.95, 1.4); ax.set_ylabel("全部の動物の平均に対する倍（軸は0.95から）"); ax.set_xlabel("一晩に歩く長さ（この間のどの長さも同じ出やすさ。平均はどれも1,500m）")
ax.legend(frameon=False, fontsize=10); ax.set_title("歩く長さがそろうほど、倍は1に近づく")
save(fig, "a4006_spread.png", SRC)

fig, ax = plt.subplots(figsize=(8.8, 4.8))
for i, t in enumerate(TURNS):
    y = np.array(more[t]["walk_by_tracks_m"]); q = np.arange(3) + (i - 1) * .26
    ax.bar(q, y[:, 0], .25, yerr=y[:, 1], color=COL[t], label=NAME[t], error_kw=dict(ecolor=INK, capsize=2))
    for a, b, s in zip(q, y, more[t]["share_by_tracks_pct"]): ax.text(a, b[0] + b[1] + 30, f"{t1(b[0], 0)}m\n（{t1(s[0])}%）", ha="center", fontsize=8.5)
ax.axhline(1500, color=INK, ls=":", lw=1, label="全部の動物の平均（置いた値1,500m）"); ax.set_ylim(0, 2900); ax.set_xticks(range(3), ["跡1本", "跡2本", "跡3本以上"]); ax.set_ylabel("歩いた長さの平均（m）")
ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center"); ax.set_title("1匹が付けた跡の数ごとの、歩いた長さ（かっこは跡を付けた動物の中の割合）", fontsize=12)
save(fig, "a4006_by_tracks.png", SRC + "。2万晩ずつ。縦の線は95%の幅")
