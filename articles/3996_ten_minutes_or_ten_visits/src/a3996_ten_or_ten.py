"""3996 まとまって歌う鳥1羽に気づく割合は、続けて10分聞くのと、10分おきに1分ずつ10回聞くのとで、何%ずつなのか？（鳥の声の聞き分け）

同じ鳥に、2つの聞き方を当てる。気づく＝聞いている間に1回でも歌が始まる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (SONG, BOUT, FIELD_EXPECTED, field_check, rounded, round_half_up, songs, save,
                    RES, DATA, BLUE, PURPLE, GRAY, INK, LIGHT)

NO = 3996
RNG = np.random.default_rng
SRC = "出典：作成者が置いた架空の場（記事3996。乱数の種 3996）"
T = 6000.0
MAIN = [(10, 1, 10), (1, 10, 10)]                    # （1回の長さ 分, 回数, 何分おき）
PLAN = MAIN + [(1, 10, 2), (1, 10, 5), (1, 10, 7), (2, 5, 10), (5, 2, 10), (5, 2, 50), (1, 5, 10), (.5, 10, 10)]
NAMES = ["10分×1回", "1分×10回・10分おき", "1分×10回・2分おき", "1分×10回・5分おき", "1分×10回・7分おき", "2分×5回・10分おき", "5分×2回・10分おき", "5分×2回・50分おき", "1分×5回・10分おき", "30秒×10回・10分おき"]
r4 = round_half_up


def pct(x):
    x = np.asarray(x, float) * 100.0; h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def notice(t, w, B, plan):
    """聞き方ごとに、鳥に気づいたか"""
    out = []
    for m, k, every in plan:
        ok = (t >= 0) & (t % (every * 60) < m * 60) & (t < k * every * 60)
        hit = np.zeros(B, bool); hit[w[ok]] = True; out.append(hit)
    return out


def run(rng, B, plan, **kw):
    t, w = songs(rng, B, T, **kw)
    return notice(t, w, B, plan)


def rough(m, k, every, gap=50.0, on=300.0, off=300.0):
    """目安の式：歌う・休むを行き来し、聞いている間だけ 1÷gap の割合で気づくと見る（歌の長さ2秒の間あきは入れない）"""
    def go(A, s):
        w, V = np.linalg.eig(A); return np.real((V * np.exp(w * s)) @ np.linalg.inv(V))
    S = np.array([[-1 / on, 1 / on], [1 / off, -1 / off]]); L = S - np.diag([1 / gap, 0])
    p = np.array([on, off]) / (on + off)
    for i in range(k):
        p = p @ go(L, m * 60.0)
        if i < k - 1:
            p = p @ go(S, (every - m) * 60.0)
    return 100 * (1 - p.sum())


def one_by_one(B=20000):
    """別の作り：1羽ずつ、2時間前から歌わせて、歌の始まりが聞いている間に入るかを見る（乱数も別）"""
    r = RNG([NO, 9]); out = {}
    for name, fixed in (("でたらめな長さ", False), ("いつも5分ちょうど", True)):
        hit = [0, 0]
        for _ in range(B):
            now = -7200.0; a = b = False
            sing = r.random() < .5; turn = now + (300.0 * r.random() if fixed else r.exponential(300.0))
            while True:
                now += r.exponential(50.0 - SONG)
                while now >= turn:
                    sing = not sing; turn += 300.0 if fixed else r.exponential(300.0)
                if now >= 5460.0 or (a and b):
                    break
                if sing and now >= 0:
                    a |= now < 600.0; b |= now % 600.0 < 60.0
                now += SONG
            hit[0] += a; hit[1] += b
        out[name] = [pct(np.arange(B) < v) for v in hit]
    return {"birds": B, **out}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    steps = [(1, k, 10) for k in range(1, 11)]; cont = [(m, 1, 10) for m in range(1, 11)]
    a = run(RNG(NO), 50000, MAIN + steps + cont, gap=50., bout=BOUT)
    d = 100.0 * (a[1].astype(float) - a[0]); h = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    out["main"] = {"one_10min": pct(a[0]), "ten_1min": pct(a[1]), "difference": [r4(d.mean()), r4(d.mean() - h), r4(d.mean() + h)],
                   "only_ten_1min_pct": r4(100 * (a[1] & ~a[0]).mean()), "only_one_10min_pct": r4(100 * (a[0] & ~a[1]).mean())}
    out["by_visits"] = {str(k): pct(a[1 + k]) for k in range(1, 11)}
    out["by_minutes_in_a_row"] = {str(m): pct(a[11 + m]) for m in range(1, 11)}
    out["rough_formula"] = {"one_10min": r4(rough(10, 1, 10)), "ten_1min": r4(rough(1, 10, 10))}
    out["one_by_one_check"] = one_by_one()
    rem = [[r4(100 * x.mean()) for x in run(RNG(NO * 10 + i), 50000, MAIN, gap=50., bout=BOUT)] for i in range(1, 6)]
    out["remake"] = rem
    out["remake_range"] = {"one_10min": [min(q[0] for q in rem), max(q[0] for q in rem)], "ten_1min": [min(q[1] for q in rem), max(q[1] for q in rem)],
                           "difference": [min(r4(q[1] - q[0]) for q in rem), max(r4(q[1] - q[0]) for q in rem)]}

    r = RNG(NO * 10 + 6); ch = {}
    for name, kw in (("まとまり5分", dict(gap=50., bout=BOUT)), ("まとまり1分", dict(gap=50., bout=(60., 60.))), ("まとまり2分", dict(gap=50., bout=(120., 120.))),
                     ("まとまり15分", dict(gap=50., bout=(900., 900.))), ("まとまり30分", dict(gap=50., bout=(1800., 1800.))), ("ばらばら100秒に1回", dict(gap=100.)),
                     ("いつも5分歌い5分休む", dict(gap=50., bout=BOUT, fixed=True)), ("いつも4分歌い4分休む", dict(gap=50., bout=(240., 240.), fixed=True)),
                     ("いつも6分歌い6分休む", dict(gap=50., bout=(360., 360.), fixed=True)), ("まとまり5分・歌う時に20秒に1回", dict(gap=20., bout=BOUT)), ("まとまり5分・歌う時に150秒に1回", dict(gap=150., bout=BOUT))):
        ch[name] = {n: pct(x) for n, x in zip(NAMES, run(r, 20000, PLAN, **kw))}
    out["changed_20000"] = ch

    # 足した数え：いつも同じ長さで入れかわる鳥の、ひと回りの長さを10分からずらす（2万羽ずつ）
    r = RNG(NO * 10 + 7); shift = {}
    for c in (8, 8.5, 9, 9.5, 9.8, 9.9, 10, 10.1, 10.2, 10.5, 11, 11.5, 12):
        x = run(r, 20000, MAIN, gap=50., bout=(30. * c, 30. * c), fixed=True); shift[c] = [pct(v) for v in x]
    out["fixed_cycle_20000"] = {f"{c:g}min": {"one_10min": v[0], "ten_1min": v[1]} for c, v in shift.items()}
    # 歌う時間と休む時間が、少しだけばらつくとき（1回ごとの長さ＝5分×（1±割合の左右対称の山））
    r = RNG(NO * 10 + 8); wob = {}
    for s in (0., .02, .05, .1, .2, .3):
        B = 20000; t, w = songs(r, B, T, gap=50.)
        n = 60; L = 300. * np.maximum(1 + s * r.standard_normal((B, n)), .05)
        edge = np.cumsum(L, 1) - 300. * 20 - 600. * r.random(B)[:, None]     # 20回分前から動かす
        if edge[:, -1].min() < T:
            raise RuntimeError("回数が足りない")
        turns = np.zeros(len(t), int)
        for j in range(n):
            turns += t >= edge[w, j]
        k = turns % 2 == 0; wob[s] = [pct(v) for v in notice(t[k], w[k], B, MAIN)]
    out["wobble_20000"] = {f"{100 * s:g}%": {"one_10min": v[0], "ten_1min": v[1]} for s, v in wob.items()}
    (RES / "a3996_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    with open(RES / "changed.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["bird", "way", "noticed_pct", "low95", "high95"])
        for name, q in ch.items():
            for n, v in q.items():
                c.writerow([name, n, *v])
    with open(DATA / "fixed_cycle.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["cycle_min", "one_10min_pct", "one_low95", "one_high95", "ten_1min_pct", "ten_low95", "ten_high95"])
        for q, v in shift.items():
            c.writerow([q, *v[0], *v[1]])

    # ---- 図1：聞く時間と、鳥の歌 ----
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True, height_ratios=[7, 5]); rows = []
    for ax, n, fixed, name, col, miss in ((axes[0], 7, False, "歌う時間・休む時間が平均5分ずつで、長さはでたらめ", PURPLE, (1, 0)), (axes[1], 5, True, "いつも5分歌い、5分休む", GRAY, (0, 2))):
        t, w = songs(RNG([NO, 1, int(fixed)]), n * 400, T, gap=50., bout=BOUT, fixed=fixed)
        x = [v.reshape(400, n) for v in notice(t, w, n * 400, MAIN)]
        g = int(np.flatnonzero(((~x[0]).sum(1) == miss[0]) & ((~x[1]).sum(1) == miss[1]))[0])
        ax.axvspan(0, 10, color=LIGHT, alpha=.45, lw=0)
        for v in range(0, 100, 10):
            ax.axvspan(v, v + 1, color=BLUE, alpha=.45, lw=0)
        for i in range(n):
            z = t[(w == g * n + i) & (t >= 0) & (t < T)] / 60; ax.vlines(z, i - .32, i + .32, color=col, lw=1.3); rows += [[name, i + 1, r4(v)] for v in z]
            if not x[1][g, i]:
                ax.text(101, i, "1分×10回では気づかない", fontsize=9, va="center", color=INK)
            elif not x[0][g, i]:
                ax.text(101, i, "続けて10分では気づかない", fontsize=9, va="center", color=INK)
        ax.set_ylim(-.6, n - .4); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_title(name, fontsize=11, loc="left"); ax.set_xlim(0, 100)
    axes[1].set_xticks(range(0, 101, 10)); axes[1].set_xlabel("聞き始めてからの時間（分）。1段が1羽、縦の線が1回の歌")
    fig.suptitle("続けて10分（薄い帯）と、10分おきの1分を10回（濃い帯）", fontsize=13); fig.tight_layout()
    save(fig, "a3996_when_to_listen.png", SRC + "。気づかない羽数の割合が、数えた値に近い最初の組を選んだ")
    with open(DATA / "figure1_songs.csv", "w", newline="", encoding="utf-8") as f:
        c = csv.writer(f, lineterminator="\n"); c.writerow(["kind", "bird", "start_min"]); c.writerows(rows)

    # ---- 図2：2つの聞き方と、鳥の歌い方 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True)
    m = out["main"]; bars = [("まとまって歌う\n（平均5分ずつ、長さはでたらめ）", PURPLE, m["one_10min"][0], m["ten_1min"][0])]
    for n, col, q in (("ばらばらに歌う\n（平均100秒に1回）", BLUE, "ばらばら100秒に1回"), ("いつも5分歌い\n5分休む", GRAY, "いつも5分歌い5分休む")):
        bars.append((n, col, ch[q][NAMES[0]][0], ch[q][NAMES[1]][0]))
    for ax, (n, col, u, v) in zip(axes, bars):
        ax.bar([0, 1], [u, v], color=col, width=.62); ax.set_xticks([0, 1], ["続けて\n10分", "10分おきに\n1分×10回"]); ax.set_title(n, fontsize=11.5)
        for i, z in enumerate((u, v)):
            ax.text(i, z + 1.5, f"{r4(z, 1):.1f}%", ha="center", fontsize=11, color=INK)
    axes[0].set_ylim(0, 112); axes[0].set_yticks(range(0, 101, 20)); axes[0].set_ylabel("気づいた割合（%）")
    fig.suptitle("分けて聞くと気づきやすいかは、鳥の歌い方で変わり、逆にもなる", fontsize=13); fig.tight_layout()
    save(fig, "a3996_two_ways.png", SRC.replace("種 3996", "種 3996・39966") + "。左は5万羽、中と右は2万羽")

    # ---- 図3：ひと回りの長さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); cs = list(shift)
    ax.plot(cs, [shift[c][0][0] for c in cs], color=INK, ls=":", lw=1.6, marker="s", ms=4, label="続けて10分")
    ax.plot(cs, [shift[c][1][0] for c in cs], color=GRAY, lw=2.2, marker="o", label="10分おきに1分×10回")
    for c in (9, 9.5, 9.8, 9.9, 10, 10.1, 10.2, 10.5, 11):
        v = shift[c][1][0]; left = c < 10
        dx, dy = (0, -5) if c == 10 else (-.07 if left else .07, -4 if v > 90 else 0)
        ax.text(c + dx, v + dy, f"{r4(v, 1):.1f}", ha="center" if c == 10 else "right" if left else "left", va="center", fontsize=9.5, color=INK)
    ax.set_ylim(0, 105); ax.set_xticks(range(8, 13)); ax.set_xlabel("歌う時間＋休む時間の長さ（分。いつも同じ長さ、半分ずつ）"); ax.set_ylabel("気づいた割合（%）")
    ax.legend(frameon=False, loc="lower left"); ax.set_title("ひと回りの長さが、聞く間隔の10分とそろうと落ちこむ")
    save(fig, "a3996_cycle_length.png", SRC.replace("種 3996", "種 39967") + "。2万羽ずつ")


if __name__ == "__main__":
    main()
