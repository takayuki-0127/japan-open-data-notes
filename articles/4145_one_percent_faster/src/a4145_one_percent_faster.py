"""4145 同じ型を1%だけ速く打つ組と重ねると、4周・8周・16周までの打のうち、30ミリ秒以内で同時に聞こえるのは何%ずつか"""
import csv, json
from common import *

NO = 4145
SRC = "出典：作成者が置いた架空の型（記事4145。乱数の種 4145）"
N, HITS, LAPS, FAST = 4000, 8, 16, .01
UPTO = (4, 8, 16)
R4 = lambda x: round_half_up(x, 4)
pct = lambda a: R4(float(np.mean(a)) * 100)


def play(seed, n=N, hits=HITS, laps=LAPS, fast=FAST, shake=SHAKE, width=TOGETHER):
    """もとの速さの組の打ごとに、速い組のどれかの打が width 秒以内にあるか（型×周×打）。
    own は、もとは同じ打どうしだけを見たとき"""
    rng = np.random.default_rng(seed)
    x = draw(rng, hits, n); pos = np.nonzero(GRID[x])[1].reshape(n, hits)
    more = laps + math.ceil(laps * fast) + 1
    a = (pos[:, None] + BEATS * np.arange(laps)[:, None]) * BEAT_SEC
    b = (pos[:, None] + BEATS * np.arange(more)[:, None]) * BEAT_SEC / (1 + fast)
    a = (a + shake * rng.standard_normal(a.shape)).reshape(n, -1)
    b = (b + shake * rng.standard_normal(b.shape)).reshape(n, -1)
    hit, own = np.zeros(a.shape, bool), np.zeros(a.shape, bool)
    for j in range(b.shape[1]):
        lo, hi = max(0, j - hits * (more - laps) - hits), min(a.shape[1], j + hits + 1)
        d = np.abs(a[:, lo:hi] - b[:, j:j + 1]) <= width
        hit[:, lo:hi] |= d
        if lo <= j < hi:
            own[:, j] = d[:, j - lo]
    return x, hit.reshape(n, laps, hits), own.reshape(n, laps, hits)


def realign(seed, every, n=N, laps=LAPS, fast=FAST):
    """速い組が every 周を打ち終えたら待ち、次の周の始めを、もとの速さの組とそろえ直すとき"""
    rng = np.random.default_rng(seed)
    pos = np.nonzero(GRID[draw(rng, HITS, n)])[1].reshape(n, HITS)
    lap = np.arange(laps)[:, None]; start = lap // every * every
    a = (pos[:, None] + BEATS * lap) * BEAT_SEC
    b = (BEATS * start + (pos[:, None] + BEATS * (lap - start)) / (1 + fast)) * BEAT_SEC
    a = (a + SHAKE * rng.standard_normal(a.shape)).reshape(n, -1)
    b = (b + SHAKE * rng.standard_normal(b.shape)).reshape(n, -1)
    hit = np.zeros(a.shape, bool)
    for s in range(-HITS, HITS + 1):
        i = np.arange(max(0, -s), min(a.shape[1], a.shape[1] - s))
        hit[:, i] |= np.abs(a[:, i] - b[:, i + s]) <= TOGETHER
    return hit.reshape(n, laps, HITS)


def upto(o):
    return [pct(o[:, :n]) for n in UPTO]


def bell(z):
    return .5 * (1 + math.erf(z / math.sqrt(2)))


def near(laps=LAPS, fast=FAST, shake=SHAKE, width=TOGETHER):
    """式：拍 n の打と、速い組の n+j 拍目の打（あるとして）が width 秒以内になる割合（拍×j、j は0〜4）"""
    sd = shake * math.sqrt(2)
    t = np.array([[(n + j) * BEAT_SEC / (1 + fast) - n * BEAT_SEC for j in range(5)] for n in range(BEATS * laps)])
    return np.vectorize(lambda d: bell((width - d) / sd) - bell((-width - d) / sd))(t)


def by_type(table, laps):
    """式：8拍の型12,870通りの1つずつの、laps 周までの同時の割合（%）"""
    w = table[:BEATS * laps].reshape(laps, BEATS, -1).mean(0)
    g = GRID[types(HITS)].astype(float)
    return sum((g * np.roll(g, -j, 1)) @ w[:, j] for j in range(w.shape[1])) / HITS * 100


def other_way():
    """別の作り：300通りの型で、全部の打どうしの差を取る"""
    rng = np.random.default_rng([NO, 9]); c, n = np.zeros(3), np.zeros(3)
    for _ in range(300):
        p = np.sort(rng.choice(16, 8, replace=False)); t = np.concatenate([p + 16 * i for i in range(18)]) * .25
        a = t[:128] + rng.normal(0, .02, 128); b = t / 1.01 + rng.normal(0, .02, len(t))
        h = np.abs(a[:, None] - b[None]).min(1) <= .03
        for i, k in enumerate(UPTO):
            c[i] += h[:8 * k].sum(); n[i] += 8 * k
    return [R4(v) for v in c / n * 100]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    x, hit, own = play([NO, 1])
    half = [R4(half_width(hit[:, :n].mean((1, 2))) * 100) for n in UPTO]
    again = [play([NO * 100 + i, 1]) for i in range(1, 6)]
    A = np.array([upto(h) for _, h, _ in again])
    out["main"] = {"laps": list(UPTO), "together_pct": upto(hit), "half_width_pct": half,
                   "remake_low": A.min(0).tolist(), "remake_high": A.max(0).tolist(), "same_clap_only_pct": upto(own),
                   "other_clap_only_pct": [R4(a - b) for a, b in zip(upto(hit), upto(own))]}
    # 周ごと（式は、型の全部の平均。ほかの打と同時は、その拍に打がある割合7÷15を掛ける）
    tab = near(); w = np.array([1] + [7 / 15] * 4)
    lap_formula = (tab * w).sum(1).reshape(LAPS, BEATS).mean(1) * 100
    own_formula = tab[:, 0].reshape(LAPS, BEATS).mean(1) * 100
    lap = [{"lap": i + 1, "together_pct": pct(hit[:, i]), "same_clap_pct": pct(own[:, i]), "formula_pct": R4(lap_formula[i]),
            "same_clap_formula_pct": R4(own_formula[i]), "upto_lap_pct": pct(hit[:, :i + 1])} for i in range(LAPS)]
    wcsv(DATA / "by_lap.csv", lap)
    out["formula_upto_pct"] = [R4(lap_formula[:n].mean()) for n in UPTO]
    out["max_gap_lap_formula"] = R4(max(abs(r["together_pct"] - r["formula_pct"]) for r in lap))
    out["one_beat_laps"] = R4(1 / FAST / BEATS)
    # 型ごと（式。12,870通りの全部）
    t8 = types(HITS); pairs = COUNT[t8 & turn(t8, 1)]
    T = {n: by_type(tab, n) for n in UPTO}
    out["by_type"] = {str(n): {"mean": R4(T[n].mean()), "low": R4(T[n].min()), "high": R4(T[n].max()), "p10": R4(np.quantile(T[n], .1)),
                               "p90": R4(np.quantile(T[n], .9)), "low_type": show(t8[T[n].argmin()]), "high_type": show(t8[T[n].argmax()])} for n in UPTO}
    out["by_type"]["types_8_above_4_pct"] = pct(T[8] > T[4])
    wcsv(RES / "by_neighbours.csv", [{"neighbour_pairs": int(k), "types": int((pairs == k).sum()), **{f"upto_{n}_pct": R4(T[n][pairs == k].mean()) for n in UPTO}}
                                     for k in np.unique(pairs)])
    # 決まりを変える
    rows = [{"case": "1%速い（主）", **dict(zip(("upto_4_pct", "upto_8_pct", "upto_16_pct"), upto(hit)))}]
    for name, kw in (("速さの差なし", dict(fast=0.)), ("0.25%速い", dict(fast=.0025)), ("0.5%速い", dict(fast=.005)), ("2%速い", dict(fast=.02)),
                     ("ぶれなし", dict(shake=0.)), ("ぶれ10ミリ秒", dict(shake=.01)), ("ぶれ30ミリ秒", dict(shake=.03)),
                     ("許す幅20ミリ秒", dict(width=.02)), ("許す幅50ミリ秒", dict(width=.05)), ("4拍の型", dict(hits=4)), ("10拍の型", dict(hits=10))):
        rows.append({"case": name, **dict(zip(("upto_4_pct", "upto_8_pct", "upto_16_pct"), upto(play([NO, 1], **kw)[1])))})
    wcsv(RES / "by_rule.csv", rows)
    long = play([NO, 1], n=1000, laps=64)[1]
    out["long"] = {str(n): pct(long[:, :n]) for n in (16, 32, 64)}
    re = []
    for k in (1, 2, 4, 8):
        v = [realign([NO, 2, k], k)] + [realign([NO * 100 + i, 2, k], k) for i in range(1, 6)]
        re.append({"every_laps": k, **dict(zip(("upto_4_pct", "upto_8_pct", "upto_16_pct"), upto(v[0]))),
                   "upto_16_remake_low": min(pct(o) for o in v[1:]), "upto_16_remake_high": max(pct(o) for o in v[1:])})
    wcsv(RES / "by_realign.csv", re); out["realign"] = re
    out["no_speed_gap_formula_pct"] = R4(near(1, 0.)[0, 0] * 100)
    out["other_way_pct"] = other_way()
    with open(RES / "a4145_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1 周ごと
    X = np.arange(1, LAPS + 1)
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.plot(X, [r["together_pct"] for r in lap], "o-", color=BLUE, lw=2, label="どれかの打と同時")
    ax.plot(X, [r["same_clap_pct"] for r in lap], ":", color=INK, lw=1.6, label="もとは同じ打どうしだけ")
    for i in (1, 7, 13):
        ax.text(i + .15, lap[i - 1]["together_pct"] + 2, f"{round_half_up(lap[i - 1]['together_pct'], 1)}%", fontsize=10)
    ax.set_xticks(X); ax.set_ylim(0, 72); ax.set_xlabel("何周目か（1周16拍・4秒）"); ax.set_ylabel("同時に聞こえる打（%）")
    ax.set_title("1%速い組との重なりは、下がったあと、別の打と合って戻る"); ax.legend(frameon=False)
    save(fig, "a4145_by_lap.png", SRC)

    # 図2 1つの型の、1・3・7周目（3つの割合がどれも型の平均に近い型）
    near_mean = sum((T[n] - T[n].mean()) ** 2 for n in UPTO); k = int(near_mean.argmin()); v = int(t8[k])
    out_type = [i for i in range(BEATS) if v >> i & 1]
    fig, axes = plt.subplots(3, 1, figsize=(9, 4.8), sharex=True)
    for ax, L in zip(axes, (1, 3, 7)):
        t0 = (L - 1) * 16 * BEAT_SEC
        a = np.array([p * BEAT_SEC for p in out_type])
        b = np.array([(p + 16 * m) * BEAT_SEC / (1 + FAST) - t0 for m in range(L + 1) for p in out_type])
        b = b[(b > -.1) & (b < 4)]
        same = np.abs(a[:, None] - b[None]).min(1) <= TOGETHER
        ax.vlines(a, .55, 1.05, color=np.where(same, BROWN, BLUE), lw=4)
        bs = np.abs(b[:, None] - a[None]).min(1) <= TOGETHER
        ax.vlines(b, -.05, .45, color=np.where(bs, BROWN, ORANGE), lw=4)
        ax.set_yticks([.2, .8]); ax.set_yticklabels(["1%速い組", "もとの組"], fontsize=10); ax.set_ylim(-.15, 1.2)
        ax.set_title(f"{L}周目：8打のうち{int(same.sum())}打が同時（茶色）", fontsize=11, loc="left"); ax.set_xlim(-.1, 4.02)
    axes[-1].set_xlabel("その周の始めからの秒")
    fig.suptitle("同時の割合が平均に最も近い型の例（手のぶれなし）", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a4145_example.png", SRC)

    # 図3 速さの差
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    pick = [rows[i] for i in (2, 3, 0, 4)]
    for m, (key, name, h) in enumerate((("upto_4_pct", "4周まで", ""), ("upto_8_pct", "8周まで", "//"), ("upto_16_pct", "16周まで", ".."))):
        y = [r[key] for r in pick]; px = np.arange(4) + (m - 1) * .27
        ax.bar(px, y, .25, color=BLUE, alpha=(1, .75, .5)[m], hatch=h, edgecolor="white", label=name)
        for p, q in zip(px, y):
            ax.text(p, q + 1, f"{round_half_up(q, 1)}", ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["0.25%速い", "0.5%速い", "1%速い", "2%速い"]); ax.set_ylim(0, 68)
    ax.set_ylabel("同時に聞こえる打（%）"); ax.set_title("「4周までと8周までがほぼ同じ」は、速さの差が1%のときの形"); ax.legend(frameon=False)
    save(fig, "a4145_by_speed.png", SRC)


if __name__ == "__main__":
    main()
