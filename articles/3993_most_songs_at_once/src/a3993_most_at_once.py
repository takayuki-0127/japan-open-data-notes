"""3993 10羽が歌う林で、同時に聞こえた声のいちばん多い数を「羽数」と読むと、5分・20分・60分聞いて何羽ずつになるのか？（鳥の声の聞き分け）

同じ朝の始めの5分・20分・60分で、同時に聞こえた歌の最多の数を朝ごとに数える。羽数を1〜20羽に変えた表も作り、最多から羽数を逆に読む。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import (SONG, BOUT, FIELD_EXPECTED, field_check, rounded, round_half_up, mornings, most_together, save,
                    RES, DATA, BLUE, ORANGE, GREEN, GRAY, INK, LIGHT)

NO = 3993
RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空の場（記事3993。乱数の種 3993）"
TIMES = (1, 2, 5, 10, 20, 30, 60)
MAIN = (5, 20, 60)
r4 = round_half_up


def ms(x):
    """平均と95%の幅（1朝を1つの単位）"""
    x = np.asarray(x, float)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def run(rng, runs, n=10, T=3600.0, times=TIMES, **kw):
    song = kw.get("song", SONG)
    d, w, t = mornings(rng, runs, n, T, **kw)
    return {m: most_together(d, t, T, runs, m * 60, song) for m in times}, (d, w, t)


def count_one_by_one(d, t, runs, until):
    """別の作り：朝ごと・歌ごとに、始まった瞬間に続いている歌を1つずつ数える"""
    out = []
    for r in range(runs):
        x = t[d == r].tolist()
        best = sum(1 for s in x if s < 0)
        for a in x:
            if 0 <= a < until:
                best = max(best, sum(1 for s in x if s <= a < s + SONG))
        out.append(best)
    return np.array(out)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    x, (d, w, t) = run(RNG(NO), 3000)
    out["main"] = {f"{m}min": ms(x[m]) for m in TIMES}
    out["mornings_by_most"] = {f"{m}min": np.bincount(x[m], minlength=11).tolist() for m in MAIN}
    out["mornings_10_together"] = int((x[60] >= 10).sum())
    k = d < 40
    out["one_by_one_check"] = {"mornings": 40, "mismatch_20min": int((count_one_by_one(d[k], t[k], 40, 1200.0) != x[20][:40]).sum())}

    # 図1に使う朝：5分・20分・60分の最多が、平均を丸めた5・5・6の朝のうち、番号のいちばん小さい朝
    aim = [int(r4(out["main"][f"{m}min"][0], 0)) for m in MAIN]
    day = int(np.flatnonzero((x[5] == aim[0]) & (x[20] == aim[1]) & (x[60] == aim[2]))[0])
    s, b = t[d == day], w[d == day]
    c = np.array([((s <= a) & (a < s + SONG)).sum() for a in s])
    top = float(s[(s >= 0) & (s < 1200) & (c == aim[1])][0])
    out["figure1"] = {"morning": day + 1, "most_5_20_60": aim, "first_time_of_20min_most_s": r4(top)}
    del d, w, t

    rem = []
    for i in range(1, 6):
        y, _ = run(RNG(NO * 10 + i), 3000, times=MAIN)
        rem.append([r4(y[m].mean()) for m in MAIN] + [int(y[60].max())])
    out["remake"] = {"means_5_20_60_and_largest": rem,
                     "range": {f"{m}min": [min(q[j] for q in rem), max(q[j] for q in rem)] for j, m in enumerate(MAIN)}}

    r = RNG(NO * 10 + 6)
    rows, lines, share = [], {}, {}
    for name, kw in (("まとまって歌う（歌う時間と休む時間が平均5分ずつ）", dict(bout=BOUT)), ("歌1秒", dict(song=1.0)), ("歌3秒", dict(song=3.0)),
                     ("歌4秒", dict(song=4.0)), ("間隔10秒", dict(gap=10.0)), ("間隔40秒", dict(gap=40.0)), ("間隔がほぼ決まり（2割のずれ）", dict(jitter=.2))):
        y, _ = run(r, 1000, times=MAIN, **kw)
        rows.append([name, 10] + [v for m in MAIN for v in ms(y[m])])
    for n in (2, 3, 5, 7, 15, 20, 30, 40):
        y, _ = run(r, 1000, n)
        rows.append([f"{n}羽", n] + [v for m in MAIN for v in ms(y[m])])
        lines[n] = {m: ms(y[m]) for m in TIMES}
    out["changed"] = {q[0]: {f"{m}min": q[2 + 3 * j:5 + 3 * j] for j, m in enumerate(MAIN)} for q in rows}
    lines[10] = {m: out["main"][f"{m}min"] for m in TIMES}
    out["by_minutes"] = {f"{n}羽": {f"{m}min": lines[n][m] for m in TIMES} for n in sorted(lines)}

    # 足した数え：1〜20羽を1羽ずつ、20分・3,000朝
    r = RNG(NO * 10 + 7)
    tab = np.zeros((21, 21), int)
    for n in range(1, 21):
        y, _ = run(r, 3000, n, 1200.0, (20,))
        tab[n] = np.bincount(y[20], minlength=21)
    pct = tab / 30.0
    out["read_back_20min"] = {str(m): {"most_common_birds": int(pct[:, m].argmax()), "share_there_pct": r4(pct[:, m].max()),
                                       "birds_with_10pct_or_more": [int(v) for v in np.flatnonzero(pct[:, m] >= 10)[[0, -1]]],
                                       "birds_with_1pct_or_more": [int(v) for v in np.flatnonzero(pct[:, m] >= 1)[[0, -1]]],
                                       "share_at_10_birds_pct": r4(pct[10, m])} for m in (4, 5, 6, 7, 8)}
    out["mean_most_20min_by_birds"] = {str(n): r4((tab[n] * np.arange(21)).sum() / 3000) for n in range(1, 21)}
    out["most_equals_birds_pct_20min"] = {str(n): r4(pct[n, n]) for n in range(1, 21)}
    (RES / "a3993_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(RES / "changed.csv", "w", newline="", encoding="utf-8") as f:
        c_ = csv.writer(f, lineterminator="\n")
        c_.writerow(["setting", "birds"] + [f"{q}_{m}min" for m in MAIN for q in ("mean", "low95", "high95")]); c_.writerows(rows)
    with open(DATA / "most_20min_by_birds.csv", "w", newline="", encoding="utf-8") as f:
        c_ = csv.writer(f, lineterminator="\n")
        c_.writerow(["birds"] + [f"mornings_most_{m}" for m in range(0, 13)] + ["mornings_most_13_or_more"])
        for n in range(1, 21):
            c_.writerow([n] + tab[n, :13].tolist() + [int(tab[n, 13:].sum())])

    # ---- 図1：歌の帯 ----
    lo = float(np.floor(top) - 30); hi = lo + 60
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for a, q in zip(s, b):
        if a + SONG > lo and a < hi:
            ax.barh(q + 1, SONG, left=a, height=.62, color=BLUE if a <= top < a + SONG else LIGHT)
    ax.axvline(top, color=INK, lw=1, ls=":")
    ax.text(top + .5, 10.95, f"{aim[1]}羽がいっしょに歌った瞬間", fontsize=10, color=INK, va="center")
    ax.set_xlim(lo, hi); ax.set_ylim(.3, 11.5); ax.set_yticks(range(1, 11), [f"{i}羽目" for i in range(1, 11)])
    ax.set_xlabel("聞き始めてからの時間（秒）"); ax.set_title(f"10羽の林の60秒：同時に聞こえた最多は{aim[1]}で、10ではない")
    save(fig, "a3993_song_strip.png", SRC + f"。5分・20分・60分の最多が、平均に近い{aim[0]}・{aim[1]}・{aim[2]}だった最初の朝（{day + 1:,}朝目）")

    # ---- 図2：聞く長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for n, col, mk in ((20, ORANGE, "s"), (10, BLUE, "o"), (5, GREEN, "^")):
        y = [lines[n][m][0] for m in TIMES]
        ax.plot(range(len(TIMES)), y, color=col, marker=mk, lw=2)
        for i, q in enumerate(y):
            ax.text(i, q + .28, f"{r4(q, 1):.1f}", ha="center", fontsize=9.5, color=INK)
        ax.text(len(TIMES) - .8, y[-1], f"本当は{n}羽", color=col, va="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(TIMES)), [f"{m}分" for m in TIMES]); ax.set_xlim(-.3, len(TIMES) + .3); ax.set_ylim(0, 10)
    ax.set_xlabel("聞いた長さ（目盛りの間は等しくない）"); ax.set_ylabel("同時に聞こえた最多の数（朝の平均）")
    ax.set_title("5羽・10羽・20羽の林とも、最多の平均は60分でも羽数に届かない")
    save(fig, "a3993_most_by_minutes.png", SRC.replace("種 3993", "種 3993・39936") + "。10羽は3,000朝、5羽と20羽は1,000朝")

    # ---- 図3：最多から羽数を逆に読む ----
    cm = LinearSegmentedColormap.from_list("b", ["white", LIGHT, BLUE])
    fig, ax = plt.subplots(figsize=(10, 4.6)); q = pct[1:21, 1:11].T
    ax.imshow(q, cmap=cm, vmin=0, vmax=75, aspect="auto", origin="lower")
    for i in range(q.shape[0]):
        for j in range(20):
            if q[i, j] >= .5:
                ax.text(j, i, f"{r4(q[i, j], 0):.0f}", ha="center", va="center", fontsize=9, color="white" if q[i, j] > 57 else INK)
    ax.set_xticks(range(20), range(1, 21)); ax.set_yticks(range(10), range(1, 11)); ax.tick_params(length=0)
    for v in ax.spines.values():
        v.set_visible(False)
    ax.set_xlabel("本当の羽数"); ax.set_ylabel("20分の最多の数")
    ax.set_title("20分の最多が同じ数になる羽数は、何通りもある（数字は朝の割合、%）")
    save(fig, "a3993_read_back.png", SRC.replace("種 3993", "種 39937") + "。羽数ごとに3,000朝。0.5%より少ないマスは空けた")


if __name__ == "__main__":
    main()
