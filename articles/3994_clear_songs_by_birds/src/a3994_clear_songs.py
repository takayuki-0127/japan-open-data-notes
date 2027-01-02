"""3994 羽数を1羽から20羽まで増やすと、重ならずに1分に聞ける歌の数は、何羽でいちばん多くなり、10羽・20羽ではその何割になるのか？（鳥の声の聞き分け）

歌の数の平均は式で出る。式で出ない分として、10分で1回でも重ならずに聞けた鳥の数と、1回も聞けない1分の割合を数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SONG, GAP, BOUT, FIELD_EXPECTED, field_check, rounded, round_half_up, mornings, clear, alone_formula, save,
                    RES, DATA, BLUE, GRAY, INK, LIGHT)

NO = 3994
RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空の場（記事3994。乱数の種 3994）"
r4 = round_half_up


def ms(x):
    x = np.asarray(x, float)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def run(rng, runs, n, T=600.0, **kw):
    """返り値は朝ごとの、1分あたりの重ならない歌・歌の合計・重ならずに聞けた鳥の数・1回も聞けない1分の数"""
    song = kw.get("song", SONG)
    d, w, t = mornings(rng, runs, n, T, **kw)
    inn = (t >= 0) & (t < T)
    ok = clear(d, t, T, song) & inn
    M = int(T // 60)
    per = np.bincount(d[ok], minlength=runs)
    birds = np.bincount(np.unique(d[ok] * 1000 + w[ok]) // 1000, minlength=runs)
    mins = np.bincount(d[ok] * M + (t[ok] // 60).astype(int), minlength=runs * M).reshape(runs, M)
    return {"per_min": per / M, "songs": np.bincount(d[inn], minlength=runs), "birds": birds, "empty": (mins == 0).sum(1), "minutes": M}


def formula(n, gap=GAP, song=SONG):
    return 60 / gap * n * float(alone_formula(n, gap, song))


def near_birds(n, minutes=10):
    """近い式：1羽の重ならない歌の数を、でたらめに起きる回数と見る"""
    return n * (1 - np.exp(-60 / GAP * minutes * float(alone_formula(n))))


def row(v):
    return {"per_min": ms(v["per_min"]), "clear_pct": r4(100 * (v["per_min"] * v["minutes"]).sum() / v["songs"].sum()),
            "birds": ms(v["birds"]), "empty_min_pct": r4(100 * v["empty"].sum() / v["minutes"] / len(v["empty"]))}


def one_by_one():
    """別の作り：歌を2つずつ全部くらべて、重ならない歌を数える"""
    T = 600.0; bad = total = 0
    for n in (5, 14, 20):
        d, w, t = mornings(RNG([NO, 9, n]), 20, n, T)
        c = clear(d, t, T)
        for r in range(20):
            k = np.flatnonzero(d == r); x = t[k].tolist(); b = w[k].tolist()
            for i, a in enumerate(x):
                if 0 <= a < T:
                    free = all(j == i or b[j] == b[i] or abs(x[j] - a) >= SONG for j in range(len(x)))
                    bad += int(free != bool(c[k[i]])); total += 1
    return {"songs_compared": total, "mismatch": bad}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "one_by_one_check": one_by_one()}
    ns = list(range(1, 21))
    f = {n: formula(n) for n in range(1, 61)}
    top = max(f, key=f.get)
    out["formula"] = {"peak_birds": top, "peak_per_min": r4(f[top]), "per_min": {str(n): r4(f[n]) for n in ns},
                      "pct_of_peak": {str(n): r4(100 * f[n] / f[top]) for n in (3, 4, 5, 6, 10, 14, 20)}}
    r = RNG(NO); main_ = {}
    for n in ns:
        v = run(r, 3000, n); main_[n] = row(v)
        main_[n].update(formula=r4(f[n]), near_birds=r4(near_birds(n)), near_empty_pct=r4(100 * np.exp(-f[n])))
    out["main"] = {str(n): main_[n] for n in ns}
    pk = max(ns, key=lambda n: main_[n]["per_min"][0]); pb = max(ns, key=lambda n: main_[n]["birds"][0])
    out["peak"] = {"songs_birds": pk, "pct_10": r4(100 * main_[10]["per_min"][0] / main_[pk]["per_min"][0]),
                   "pct_20": r4(100 * main_[20]["per_min"][0] / main_[pk]["per_min"][0]), "heard_birds": pb, "heard_birds_value": main_[pb]["birds"]}

    rem = []
    for i in range(1, 6):
        r = RNG(NO * 10 + i)
        q = {n: run(r, 3000, n) for n in (3, 4, 5, 6, 10, 20, 12, 13, 14, 15, 16)}
        p = max((3, 4, 5, 6, 10, 20), key=lambda n: q[n]["per_min"].mean()); h = max((12, 13, 14, 15, 16), key=lambda n: q[n]["birds"].mean())
        z = q[p]["per_min"].mean()
        rem.append({"peak_birds": p, "peak_per_min": r4(z), "pct_10": r4(100 * q[10]["per_min"].mean() / z), "pct_20": r4(100 * q[20]["per_min"].mean() / z),
                    "heard_peak_birds": h, "heard_14": r4(q[14]["birds"].mean()), "heard_20": r4(q[20]["birds"].mean()),
                    "empty_20_pct": r4(100 * q[20]["empty"].sum() / 30000)})
    out["remake"] = rem
    out["remake_range"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in rem[0]}

    # 決まりを変える（800朝ずつ）
    r = RNG(NO * 10 + 6); grid = list(range(1, 13)) + [14, 16, 18, 20, 25, 30]; ch = {}; rows = []
    for name, kw in (("まとまって歌う", dict(bout=BOUT)), ("歌1秒", dict(song=1.0)), ("歌3秒", dict(song=3.0)), ("間隔10秒", dict(gap=10.0)),
                     ("間隔40秒", dict(gap=40.0)), ("間隔がほぼ決まり（2割のずれ）", dict(jitter=.2)), ("間隔が5%のずれでほぼ決まり", dict(jitter=.05))):
        q = {n: row(run(r, 800, n, **kw)) for n in grid}
        p = max(grid, key=lambda n: q[n]["per_min"][0]); h = max(grid, key=lambda n: q[n]["birds"][0]); z = q[p]["per_min"][0]
        ch[name] = {"peak_birds": p, "peak_per_min": q[p]["per_min"], "pct_10": r4(100 * q[10]["per_min"][0] / z), "pct_20": r4(100 * q[20]["per_min"][0] / z),
                    "heard_peak_birds": h, "heard_peak": q[h]["birds"], "heard_20": q[20]["birds"], "empty_20_pct": q[20]["empty_min_pct"]}
        rows += [[name, n, *q[n]["per_min"], *q[n]["birds"], q[n]["empty_min_pct"]] for n in grid]
    out["changed_800"] = ch
    out["changed_formula"] = {}
    for g, L in ((20, 2), (20, 1), (20, 3), (10, 2), (40, 2)):
        z = {n: formula(n, g, L) for n in range(1, 61)}; p = max(z, key=z.get)
        out["changed_formula"][f"間隔{g}秒・歌{L}秒"] = {"peak_birds": p, "peak_per_min": r4(z[p]), "pct_10": r4(100 * z[10] / z[p]), "pct_20": r4(100 * z[20] / z[p])}

    # 足した数え1：聞く長さを5分・10分・20分に（3,000朝）
    r = RNG(NO * 10 + 7); length = {}
    for m in (5, 10, 20):
        q = {n: row(run(r, 3000, n, 60.0 * m)) for n in range(6, 21)}
        h = max(q, key=lambda n: q[n]["birds"][0])
        length[m] = {"heard_peak_birds": h, "heard": {str(n): q[n]["birds"] for n in q}, "near_peak_birds": max(ns, key=lambda n: near_birds(n, m))}
    out["by_minutes"] = {f"{m}min": length[m] for m in length}

    # 足した数え2：主な値を、別の種で15,000朝
    r = RNG(NO * 10 + 8); q = {}
    for n in (4, 5, 10, 13, 14, 15, 20):
        v = [run(r, 3000, n) for _ in range(5)]
        q[n] = row({k: (v[0][k] if k == "minutes" else np.concatenate([u[k] for u in v])) for k in v[0]})
    out["more_15000"] = {str(n): q[n] for n in q}
    out["more_15000_pct_of_5birds"] = {str(n): r4(100 * q[n]["per_min"][0] / q[5]["per_min"][0]) for n in (4, 10, 20)}
    (RES / "a3994_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(RES / "by_birds.csv", "w", newline="", encoding="utf-8") as g:
        c = csv.writer(g, lineterminator="\n")
        c.writerow(["birds", "songs_per_min", "songs_low95", "songs_high95", "formula_per_min", "clear_pct", "birds_heard", "birds_low95", "birds_high95", "near_birds_heard", "empty_minutes_pct", "near_empty_pct"])
        for n in ns:
            v = main_[n]; c.writerow([n, *v["per_min"], v["formula"], v["clear_pct"], *v["birds"], v["near_birds"], v["empty_min_pct"], v["near_empty_pct"]])
    with open(RES / "changed.csv", "w", newline="", encoding="utf-8") as g:
        c = csv.writer(g, lineterminator="\n")
        c.writerow(["setting", "birds", "songs_per_min", "songs_low95", "songs_high95", "birds_heard", "birds_low95", "birds_high95", "empty_minutes_pct"]); c.writerows(rows)

    # ---- 図1：1分の歌の帯。10分・200朝の中から、1分の重ならない歌が平均を丸めた数と同じ、最初の朝の最初の1分 ----
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 7.4), height_ratios=[5, 10, 20], sharex=True); strips = []
    for ax, n in zip(axes, (5, 10, 20)):
        d, w, t = mornings(RNG([NO, 1, n]), 200, n, 600.0); ok = clear(d, t, 600.0)
        inn = (t >= 0) & (t < 600); cnt = np.bincount(d[ok & inn] * 10 + (t[ok & inn] // 60).astype(int), minlength=2000)
        tot = np.bincount(d[inn] * 10 + (t[inn] // 60).astype(int), minlength=2000)
        i = int(np.flatnonzero((cnt == r4(f[n], 0)) & (tot == 3 * n))[0]); day, mi = i // 10, i % 10
        k = (d == day) & (t > 60 * mi - SONG) & (t < 60 * mi + 60)
        for a, q, z in zip(t[k] - 60 * mi, w[k], ok[k]):
            ax.barh(q, SONG, left=a, height=.75, color=BLUE if z else LIGHT)
            strips.append([n, day + 1, mi + 1, int(q) + 1, r4(a), int(z)])
        ax.set_xlim(0, 60); ax.set_ylim(-.7, n - .3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_title(f"{n}羽：この1分に始まった歌は{tot[i]}、重ならない歌は{cnt[i]}", fontsize=11, loc="left")
    axes[0].barh([0], [0], color=BLUE, label="重ならない歌"); axes[0].barh([0], [0], color=LIGHT, label="重なった歌")
    axes[0].legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=10)
    axes[-1].set_xlabel("その1分の中の時刻（秒）。1段が1羽"); fig.tight_layout()
    save(fig, "a3994_one_minute.png", SRC + "。歌の数と重ならない歌の数が、式の平均を丸めた数と同じだった最初の1分を選んだ")
    with open(DATA / "one_minute_strips.csv", "w", newline="", encoding="utf-8") as g:
        c = csv.writer(g, lineterminator="\n"); c.writerow(["birds", "morning", "minute", "bird", "start_s", "clear"]); c.writerows(strips)

    # ---- 図2：1分の数と羽数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for L, ls in ((1, "--"), (3, "-.")):
        y = [formula(n, 20, L) for n in ns]; ax.plot(ns, y, color=GRAY, ls=ls, lw=1.6)
        ax.text(*((20.4, y[-1]) if L == 1 else (4.2, 2.9)), f"歌{L}秒", color=GRAY, va="center", fontsize=11)
    ax.plot(ns, [f[n] for n in ns], color=INK, ls=":", lw=1.4, label="式の値（歌2秒）")
    ax.plot(ns, [main_[n]["per_min"][0] for n in ns], "o", color=BLUE, ms=6, label="数えた値（歌2秒）")
    ax.text(20.4, f[20] + .1, "歌2秒", color=BLUE, va="center", fontsize=11, fontweight="bold")
    for n in (5, 10, 20):
        ax.text(n, f[n] + .45, f"{r4(f[n], 1):.1f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0, 22); ax.set_ylim(0, 13)
    ax.set_xlabel("林にいる羽数"); ax.set_ylabel("重ならずに聞ける歌（1分あたり）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("歌2秒の場の山は4〜5羽。歌の長さを変えると、山の羽数も動く")
    save(fig, "a3994_songs_by_birds.png", SRC + "。歌1秒と歌3秒は式の値")

    # ---- 図3：声の分かる鳥と、1回も聞けない1分 ----
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    a1.plot(ns, ns, color=INK, ls=":", lw=1.4); a1.text(17.2, 18.6, "本当の羽数", fontsize=10, ha="right", color=INK)
    a1.plot(ns, [main_[n]["birds"][0] for n in ns], "-o", color=BLUE, ms=5)
    for n, dy in ((5, -1.5), (10, -1.5), (pb, .7), (20, .7)):
        a1.text(n, main_[n]["birds"][0] + dy, f"{r4(main_[n]['birds'][0], 1):.1f}", ha="center", fontsize=10, color=INK)
    a1.set_ylim(0, 21); a1.set_yticks(range(0, 21, 5)); a1.set_ylabel("10分で1回でも重ならずに聞けた鳥（羽）")
    a2.bar(ns, [main_[n]["empty_min_pct"] for n in ns], color=BLUE, width=.7)
    for n in (5, 10, pb, 20):
        a2.text(n, main_[n]["empty_min_pct"] + .8, f"{r4(main_[n]['empty_min_pct'], 1):.1f}", ha="center", fontsize=10, color=INK)
    a2.set_ylim(0, 45); a2.set_ylabel("重ならない歌が1つもない1分（%）")
    for ax in (a1, a2):
        ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlabel("林にいる羽数")
    fig.suptitle(f"歌2秒・10分では、声の分かる鳥は{pb}羽の林あたりがいちばん多い", fontsize=13); fig.tight_layout()
    save(fig, "a3994_birds_heard.png", SRC + "。羽数ごとに3,000朝")


if __name__ == "__main__":
    main()
