"""3995 歌う回数の平均が同じでも、まとまって歌う鳥は、ばらばらに歌う鳥に比べて、5分・10分聞いて一度も鳴かない割合が何ポイント高いのか？（鳥の声の聞き分け）

1羽だけを見る。ばらばらは平均100秒に1回、まとまって歌う鳥は歌う時間に平均50秒に1回（歌う時間と休む時間は平均5分ずつ）。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SONG, BOUT, FIELD_EXPECTED, field_check, rounded, round_half_up, songs, save,
                    RES, DATA, BLUE, PURPLE, GRAY, INK, LIGHT)

NO = 3995
RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空の場（記事3995。乱数の種 3995）"
TS = (3, 5, 10, 20)
r4 = round_half_up


def first_song(rng, B, minutes, **kw):
    """聞き始めてから、最初の歌が始まるまでの秒。来なければ無限大"""
    t, w = songs(rng, B, minutes * 60.0, **kw)
    out = np.full(B, np.inf); k = t >= 0
    np.minimum.at(out, w[k], t[k])
    return out


def pct(first, m):
    p = float((first >= m * 60).mean()); h = 1.96 * np.sqrt(p * (1 - p) / (len(first) - 1))
    return [r4(100 * p), r4(100 * (p - h)), r4(100 * (p + h))]


def diff(a, b, m):
    x, y = float((a >= m * 60).mean()), float((b >= m * 60).mean())
    h = 1.96 * np.sqrt(x * (1 - x) / (len(a) - 1) + y * (1 - y) / (len(b) - 1))
    return [r4(100 * (y - x)), r4(100 * (y - x - h)), r4(100 * (y - x + h))]


def plain_formula(T, gap=100.0):
    """ばらばら：聞き始めに歌っている途中（歌2秒÷間隔）か、間の途中かで分けた式"""
    q = gap - SONG; s = 2 * np.linspace(0, 1, 2001); g = np.exp(-(T - s) / q)
    return (1 - SONG / gap) * np.exp(-T / q) + SONG / gap * float(((g[1:] + g[:-1]) / 2).mean())


def bout_formula(T, gap=50.0, on=300.0, off=300.0):
    """まとまって歌う：歌う・休むを行き来し、歌う時間に 1÷gap の割合で歌うと見た式（歌の長さ2秒の間あきは入れない目安）"""
    A = np.array([[-1 / on - 1 / gap, 1 / on], [1 / off, -1 / off]]); w, V = np.linalg.eig(A)
    P = (V * np.exp(w * T)) @ np.linalg.inv(V); a = on / (on + off)
    return float(np.real(np.array([a, 1 - a]) @ P @ np.ones(2)))


def one_by_one(B=20000):
    """別の作り：1羽ずつ、2時間前から歌わせて、聞く時間に歌が始まるかを見る（乱数も別）"""
    r = RNG([NO, 9]); out = {}
    for name, gap, bout in (("plain", 100.0, None), ("bout", 50.0, BOUT)):
        miss = {5: 0, 10: 0}
        for _ in range(B):
            now = -7200.0; first = np.inf
            singing = True; left = np.inf
            if bout:
                singing = r.random() < .5; left = now + r.exponential(300.0)
            while now < 600.0:
                now += r.exponential(gap - SONG)
                while now >= left:
                    singing = not singing; left += r.exponential(300.0)
                if now >= 600.0:
                    break
                if now >= 0 and singing:
                    first = now; break
                now += SONG
            for m in miss:
                miss[m] += first >= m * 60
        out[name] = {f"{m}min": pct(np.where(np.arange(B) < v, np.inf, 0.0), m) for m, v in miss.items()}
    return {"birds": B, **out}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    r = RNG(NO)
    a = first_song(r, 100000, 20, gap=100.0); b = first_song(r, 100000, 20, gap=50.0, bout=BOUT)
    out["main"] = {f"{m}min": {"plain": pct(a, m), "bout": pct(b, m), "difference": diff(a, b, m),
                               "times": r4((b >= m * 60).mean() / max((a >= m * 60).mean(), 1e-12))} for m in TS}
    out["formula"] = {f"{m}min": {"plain": r4(100 * plain_formula(m * 60)), "bout_rough": r4(100 * bout_formula(m * 60)),
                                  "difference_rough": r4(100 * (bout_formula(m * 60) - plain_formula(m * 60)))} for m in TS}
    out["one_by_one_check"] = one_by_one()

    rem = []
    for i in range(1, 6):
        r = RNG(NO * 10 + i)
        x = first_song(r, 100000, 10, gap=100.0); y = first_song(r, 100000, 10, gap=50.0, bout=BOUT)
        rem.append({f"{k}_{m}min": v for m in (5, 10) for k, v in (("plain", pct(x, m)[0]), ("bout", pct(y, m)[0]), ("difference", diff(x, y, m)[0]),
                                                                  ("times", r4((y >= m * 60).mean() / (x >= m * 60).mean())))})
    out["remake"] = rem
    out["remake_range"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in rem[0]}

    r = RNG(NO * 10 + 6); ch = {}
    for name, g, bt, fix in (("まとまり1分", 50., (60., 60.), False), ("まとまり2分", 50., (120., 120.), False), ("まとまり15分", 50., (900., 900.), False),
                             ("まとまり30分", 50., (1800., 1800.), False), ("5分歌い15分休む（歌う時は25秒に1回）", 25., (300., 900.), False),
                             ("15分歌い5分休む（歌う時は75秒に1回）", 75., (900., 300.), False), ("いつも5分歌い5分休む", 50., BOUT, True)):
        q = first_song(r, 40000, 20, gap=g, bout=bt, fixed=fix); ch[name] = {f"{m}min": pct(q, m) for m in TS}
        if fix:
            always = q
    for g in (40., 200., 400.):
        x = first_song(r, 40000, 20, gap=g); y = first_song(r, 40000, 20, gap=g / 2, bout=BOUT)
        ch[f"平均{g:.0f}秒に1回・ばらばら"] = {f"{m}min": pct(x, m) for m in TS}; ch[f"平均{g:.0f}秒に1回・まとまり"] = {f"{m}min": pct(y, m) for m in TS}
    out["changed_40000"] = ch

    # 足した数え1：歌う時間の割合を変え、差がいちばん大きくなる聞く長さ（1〜60分、1分おき。4万羽ずつ）
    r = RNG(NO * 10 + 7); mins = np.arange(1, 61); curve = {}; peak = {}
    base = np.concatenate([first_song(r, 10000, 60, gap=100.0) for _ in range(4)])
    p0 = np.array([(base >= m * 60).mean() for m in mins])
    for name, on, off in (("10分のうち平均7分30秒歌う", 450., 150.), ("10分のうち平均5分歌う", 300., 300.), ("10分のうち平均2分30秒歌う", 150., 450.), ("10分のうち平均1分歌う", 60., 540.)):
        g = 100.0 * on / (on + off)
        q = np.concatenate([first_song(r, 10000, 60, gap=g, bout=(on, off)) for _ in range(4)])
        y = np.array([(q >= m * 60).mean() for m in mins]) - p0; curve[name] = 100 * y; j = int(y.argmax()); m = int(mins[j])
        ff = np.array([bout_formula(v * 60., g, on, off) - plain_formula(v * 60.) for v in mins])
        near = np.flatnonzero(y >= y.max() - .01) + 1
        peak[name] = {"song_every_s_while_singing": g, "peak_min": m, "peak_difference": diff(base, q, m), "within_1point_min": [int(near[0]), int(near[-1])],
                      "rough_formula_peak_min": int(mins[ff.argmax()]), "rough_formula_peak": r4(100 * ff.max()),
                      "at_5min": diff(base, q, 5), "at_10min": diff(base, q, 10), "at_60min": diff(base, q, 60)}
    out["share_of_singing_time_40000"] = peak

    # 足した数え2：主な値を別の種で100万羽
    r = RNG(NO * 10 + 8)
    x = np.concatenate([first_song(r, 50000, 10, gap=100.0) for _ in range(20)]); y = np.concatenate([first_song(r, 50000, 10, gap=50.0, bout=BOUT) for _ in range(20)])
    out["more_1000000"] = {f"{m}min": {"plain": pct(x, m), "bout": pct(y, m), "difference": diff(x, y, m)} for m in (5, 10)}
    (RES / "a3995_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(RES / "changed.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["setting"] + [f"{q}_{m}min" for m in TS for q in ("pct", "low95", "high95")])
        for name, k in (("ばらばら（10万羽）", "plain"), ("まとまり5分（10万羽）", "bout")):
            c.writerow([name] + [v for m in TS for v in out["main"][f"{m}min"][k]])
        for name, q in ch.items():
            c.writerow([name] + [v for m in TS for v in q[f"{m}min"]])
    with open(DATA / "difference_by_minutes.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["minutes", "plain_pct"] + ["difference_" + v for v in ("sing_75pct", "sing_50pct", "sing_25pct", "sing_10pct")])
        for i, m in enumerate(mins):
            c.writerow([m, r4(100 * p0[i])] + [r4(v[i]) for v in curve.values()])

    # ---- 図1：1羽ずつの歌の帯 ----
    n = 20; fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    r = RNG([NO, 1])
    want = [round(n * out["main"]["5min"][k][0] / 100) for k in ("plain", "bout")]
    for ax, col, name, kw, aim in ((axes[0], BLUE, "ばらばらに歌う鳥", dict(gap=100.0), want[0]), (axes[1], PURPLE, "まとまって歌う鳥", dict(gap=50.0, bout=BOUT), want[1])):
        t, w = songs(r, n * 400, 600.0, **kw); k = t >= 0
        f5 = np.bincount(w[k & (t < 300)], minlength=n * 400).reshape(400, n); tot = np.bincount(w[k & (t < 600)], minlength=n * 400).reshape(400, n)
        g = int(np.flatnonzero(((f5 == 0).sum(1) == aim) & (np.abs(tot.sum(1) - 6 * n) <= 6))[0])
        for i in range(n):
            z = t[k & (w == g * n + i) & (t < 600)]; none5 = f5[g, i] == 0
            ax.barh(i, 5, height=.84, color=LIGHT if none5 else "white", alpha=.55)
            ax.vlines(z / 60, i - .33, i + .33, color=col, lw=2)
        ax.axvline(5, color=INK, lw=1, ls=":"); ax.set_xlim(0, 10); ax.set_ylim(-.7, n - .3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xlabel("聞き始めてからの時間（分）。1段が1羽"); ax.set_title(f"{name}：始めの5分に鳴かないのは20羽中{aim}羽", fontsize=11.5)
    fig.tight_layout()
    save(fig, "a3995_song_strips.png", SRC + "。水色は、始めの5分に一度も鳴かなかった鳥。5分に鳴かない羽数が割合どおりで、歌の数が平均に近い、最初の20羽の組を選んだ")

    # ---- 図2：聞く長さと、一度も鳴かない割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); m20 = np.arange(0, 21)
    for q, col, ls, name in ((b, PURPLE, "-", "まとまって歌う（平均5分ずつ、長さはでたらめ）"), (always, GRAY, "--", "いつも5分歌い5分休む"), (a, BLUE, "-", "ばらばらに歌う")):
        ax.plot(m20, [100 * (q >= m * 60).mean() for m in m20], color=col, ls=ls, lw=2.2, label=name)
    for m in (5, 10):
        for q, col, dx, dy in ((b, PURPLE, .25, 1.5), (a, BLUE, -.2, 2.2 if m == 10 else -4.2)):
            v = 100 * (q >= m * 60).mean(); ax.plot([m], [v], "o", color=col); ax.text(m + dx, v + dy, f"{r4(v, 1):.1f}%", fontsize=10.5, color=col, ha="left" if dx > 0 else "right" if m == 5 else "center")
    ax.set_ylim(-1, 102); ax.set_xlim(0, 20.3); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_xlabel("聞いた長さ（分）"); ax.set_ylabel("一度も鳴かない鳥の割合（%）")
    ax.legend(frameon=False); ax.set_title("でたらめな長さでまとまる鳥は黙ったままが多く、いつも5分ずつなら10分で差が消える")
    save(fig, "a3995_none_by_minutes.png", SRC.replace("種 3995", "種 3995・39956") + "。ばらばら・まとまりは10万羽、いつも5分ずつは4万羽")

    # ---- 図3：差がいちばん大きい聞く長さ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for (name, y), ls, lw in zip(curve.items(), (":", "-", "--", "-."), (1.8, 2.8, 1.8, 1.8)):
        j = int(y.argmax()); ax.plot(mins[j], y[j], "o", color=PURPLE)
        ax.plot(mins, y, color=PURPLE, ls=ls, lw=lw, label=f"{name}：{mins[j]}分でいちばん大きく{r4(y[j], 1):.1f}")
    ax.set_xlim(0, 60); ax.set_ylim(0, 60); ax.set_xlabel("聞いた長さ（分）"); ax.set_ylabel("ばらばらに歌う鳥との差（ポイント）")
    h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, loc="upper right"); ax.set_title("歌う時間が短くかたまる鳥ほど、差は大きく、長く残る")
    save(fig, "a3995_difference_by_minutes.png", SRC.replace("種 3995", "種 39957") + "。歌う回数の平均はどれも100秒に1回。4万羽ずつ、1分おき")


if __name__ == "__main__":
    main()
