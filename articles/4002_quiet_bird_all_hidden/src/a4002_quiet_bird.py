"""4002 1分に1回しか歌わない静かな1羽の声が、5分の間に全部ほかの声と重なる割合"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"


def rng_of(k=0):
    """k=0 は主な値（種＝記事の番号）、1〜5 は作り直し、6 は置き方を変えた値、7〜9 は足した確かめ（番号×10＋k）"""
    return np.random.default_rng(NO if k == 0 else NO * 10 + k)


def ms(x, k=1.0):
    """平均と、±1.96×標準誤差の下・上"""
    x = np.asarray(x, float) * k; h = 1.96 * x.std(ddof=1) / len(x) ** .5
    return [r4(x.mean()), r4(x.mean() - h), r4(x.mean() + h)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


NO = 4002
NS = (5, 10, 20)
SRC = f"出典：作成者が置いた架空の林と鳥（記事{NO}、乱数の種 {NO}）"


def one(rng, R, n, T=300., mygap=60., song=2., need=0., **kw):
    """R 朝。返り値は (全部重なった朝か, 1回も歌わない朝か, 静かな鳥の1回ずつの歌が重なったか, 歌った回数)"""
    me, w = songs(rng, R, T, gap=mygap, song=song); k = (me >= 0) & (me < T); me, w = me[k], w[k]
    t, b = songs(rng, R * n, T, song=song, **kw); d = b // n
    x = np.sort(line_up(d, t, T, song)); y = line_up(w, me, T, song); s = song - need
    hit = np.searchsorted(x, y + s, "left") - np.searchsorted(x, y - s, "right") > 0
    a = np.bincount(w, minlength=R); free = np.bincount(w[~hit], minlength=R)
    return (a > 0) & (free == 0), a == 0, hit, a


def run(rng, R, n, **kw):
    z = [one(rng, 1000, n, **kw) for _ in range(R // 1000)]
    return [np.concatenate([b[q] for b in z]) for q in range(4)]


def visits(rng, R, n, **kw):
    """同じ朝を、続けて5分聞くのと、10分おきに1分ずつ5回聞くのとで比べる（全部重なった朝, 1回も歌わない朝）"""
    T = 2460.; o = []
    for _ in range(R // 1000):
        me, w = songs(rng, 1000, T, gap=60.); t, b = songs(rng, 1000 * n, T, **kw)
        x = np.sort(line_up(b // n, t, T)); y = line_up(w, me, T); hit = np.searchsorted(x, y + 2, "left") - np.searchsorted(x, y - 2, "right") > 0; q = []
        for k in ((me >= 0) & (me < 300), (me >= 0) & (me % 600 < 60)):
            a = np.bincount(w[k], minlength=1000); f = np.bincount(w[k & ~hit], minlength=1000); q += [(a > 0) & (f == 0), a == 0]
        o.append(q)
    return [np.concatenate([p[j] for p in o]) for j in range(4)]


def by_hand(rng, R, n, T=300.):
    """別の作り：1羽ずつ、歌を1つずつ順に作り、差が2秒より短い相手がいるかを1つずつ見る"""
    def bird(gap):
        t = -2 * rng.random() if rng.random() < 2 / gap else None; o = [] if t is None else [t]; t = rng.exponential(gap - 2) + (0 if t is None else t + 2)
        while t < T + 2: o.append(t); t += 2 + rng.exponential(gap - 2)
        return o
    c = 0
    for _ in range(R):
        me = [t for t in bird(60.) if 0 <= t < T]; ot = [t for _ in range(n) for t in bird(20.)]
        c += bool(me) and all(any(abs(t - u) < 2 for u in ot) for t in me)
    p = c / R; h = 1.96 * (p * (1 - p) / R) ** .5
    return [r4(100 * p), r4(100 * (p - h)), r4(100 * (p + h))]


def main():
    r = rng_of(); M = {}
    for n in NS:
        h, z, p, a = run(r, 20000, n); cnt = np.bincount(a) / len(a); po = 1 - float(alone_formula(n + 1))
        M[n] = {"all_hidden_pct": ms(h, 100), "no_song_pct": r4(100 * z.mean()), "among_sang_pct": r4(100 * h.sum() / (~z).sum()), "one_song_hidden_pct": r4(100 * p.mean()), "one_song_formula_pct": r4(100 * po),
                "all_hidden_guide_pct": r4(100 * (cnt[1:] * po ** np.arange(1, len(cnt))).sum()), "by_song_count_pct": {str(j): [r4(100 * h[a == j].mean()), r4(100 * po ** j), int((a == j).sum())] for j in range(1, 11)}, "songs_mean": r4(a.mean())}
    re = np.array([[100 * run(rr, 20000, n)[0].mean() for n in NS] for k in range(1, 6) for rr in [rng_of(k)]])
    for j, n in enumerate(NS): M[n]["redo"] = [r4(re[:, j].min()), r4(re[:, j].max())]
    r = rng_of(8)
    for n in NS: M[n]["runs_200000"] = ms(run(r, 200000, n)[0], 100)
    r = rng_of(6); more = {n: r4(100 * run(r, 8000, n)[0].mean()) for n in (7, 15, 30)}; var = {}; silent = {}
    for nm, kw in (("10分聞く", dict(T=600.)), ("20分聞く", dict(T=1200.)), ("60分聞く（3,000朝）", dict(T=3600.)), ("歌1秒", dict(song=1.)), ("歌3秒", dict(song=3.)), ("静かな鳥が30秒に1回", dict(mygap=30.)), ("静かな鳥が120秒に1回", dict(mygap=120.)),
                   ("まわりがまとまって歌う", dict(bout=BOUT)), ("まわりが40秒に1回", dict(gap=40.)), ("1秒より長く重なった時だけ隠れる", dict(need=1.))):
        q = [run(r, 3000 if "60分" in nm else 8000, n, **kw) for n in NS]; var[nm] = [r4(100 * v[0].mean()) for v in q]; silent[nm] = [r4(100 * v[1].mean()) for v in q]
    r = rng_of(7); vis = {}
    for nm, kw in (("まわりがばらばらに歌う", {}), ("まわりがまとまって歌う", dict(bout=BOUT))):
        for n in NS:
            a, az, b, bz = visits(r, 10000, n, **kw); vis[f"{nm}・{n}羽"] = {"5分続けて": ms(a, 100), "1分を5回": ms(b, 100), "差": ms(b.astype(float) - a, 100), "1回も歌わない": [r4(100 * az.mean()), r4(100 * bz.mean())]}
    hand = {n: by_hand(rng_of(9), 4000, n) for n in NS}
    dump({"main": M, "more_birds": more, "variants_5_10_20": var, "variants_no_song_5_10_20": silent, "five_visits": vis, "by_hand_4000": hand})
    write_csv(RES / "by_birds.csv", ["まわりの羽数", "全部重なった朝（%）", "幅の下", "幅の上", "作り直しの小さい値", "作り直しの大きい値", "20万朝の値", "20万朝の幅の下", "20万朝の幅の上", "1回の歌が重なる割合（%）", "同じ割合の式（%）", "1回も歌わない朝（%）", "歌った朝だけで割った値（%）"],
              [[n, *v["all_hidden_pct"], *v["redo"], *v["runs_200000"], v["one_song_hidden_pct"], v["one_song_formula_pct"], v["no_song_pct"], v["among_sang_pct"]] for n, v in M.items()])
    write_csv(RES / "variants.csv", ["変えた決まり", "5羽（%）", "10羽（%）", "20羽（%）"], [[k, *v] for k, v in var.items()])
    write_csv(DATA / "by_song_count.csv", ["まわりの羽数", "静かな鳥が歌った回数", "全部重なった朝（%）", "1回の割合を掛け合わせた値（%）", "朝の数"], [[n, j, *v] for n in NS for j, v in M[n]["by_song_count_pct"].items()])

    # 図1：10羽の朝の歌の帯。静かな1羽が平均どおり5回歌い、全部重なった最初の朝
    rr = rng_of()
    for _ in range(20): one(rr, 1000, 5)
    me, w = songs(rr, 1000, 300., gap=60.); t, b = songs(rr, 10000, 300.); x = np.sort(line_up(b // 10, t, 300.)); y = line_up(w, me, 300.); hit = np.searchsorted(x, y + 2, "left") - np.searchsorted(x, y - 2, "right") > 0
    k = (me >= 0) & (me < 300); a = np.bincount(w[k], minlength=1000); f = np.bincount(w[k & ~hit], minlength=1000); i = int(np.flatnonzero((a == 5) & (f == 0))[0])
    fig, ax = plt.subplots(figsize=(11.5, 4.6)); mine = me[(w == i) & k]
    for s in mine: ax.axvspan(s, s + 2, color=BROWN, alpha=.18, lw=0)
    for j in range(10):
        s = t[b == i * 10 + j]; near = (np.abs(s[:, None] - mine[None]) < 2).any(1); ax.barh([j + 1] * len(s), 2, left=s, height=.62, color=[BLUE if u else LIGHT for u in near])
    ax.barh([-.4] * len(mine), 2, left=mine, height=.8, color=BROWN)
    ax.set_yticks([-.4] + list(range(1, 11))); ax.set_yticklabels(["静かな1羽"] + [f"まわり{j}" for j in range(1, 11)]); ax.set_xlim(0, 300); ax.set_xlabel("聞き始めてからの秒数")
    for c, n in ((BROWN, "静かな1羽の歌"), (BLUE, "それに重なった歌"), (LIGHT, "まわりのほかの歌")): ax.barh([0], [0], color=c, label=n)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.3)); ax.set_title("5回歌ったのに、5回ともほかの声と重なった朝"); save(fig, f"a{NO}_one_morning.png", SRC + f"。10羽の始めの1,000朝のうち、5回歌って全部重なった最初の朝（{i + 1}朝目）", y=-.12)

    # 図2：羽数ごと
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); N = [5, 7, 10, 15, 20, 30]; v = [M[n]["runs_200000"][0] if n in M else more[n] for n in N]
    ax.plot(N, v, color=BLUE, lw=2.6, marker="o", label="5分で全部重なった朝"); ax.plot(N, [100 * (1 - float(alone_formula(n + 1))) for n in N], color=INK, ls=":", lw=1.6, label="1回の歌が重なる割合（式）")
    for n, u in zip(N, v): ax.text(n + .5, u - 5.5, f"{t1(u)}%", fontsize=10.5)
    ax.set_xlim(0, 33); ax.set_ylim(0, 106); ax.set_xticks([0] + N); ax.set_xlabel("まわりの羽数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("まわりが多いほど、静かな1羽は丸ごと隠れやすい")
    save(fig, f"a{NO}_by_birds.png", SRC.replace(f"種 {NO}", f"種 {NO}8・{NO}6") + "。5・10・20羽は20万朝、7・15・30羽は8,000朝")

    # 図3：置き方を変えた値
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 5), sharey=True); nm = ["もと"] + list(var)
    for j, (ax, n) in enumerate(zip(axs, NS)):
        v = [M[n]["all_hidden_pct"][0]] + [q[j] for q in var.values()]; ax.barh(range(len(v)), v, .62, color=[BLUE] + [GRAY] * len(var))
        for i, u in enumerate(v): ax.text(u + 1.5, i, t1(u), va="center", fontsize=10)
        ax.set_xlim(0, 116); ax.set_xticks(range(0, 101, 25)); ax.set_title(f"まわり{n}羽"); ax.set_xlabel("全部重なった朝（%）")
    axs[0].set_yticks(range(len(nm))); axs[0].set_yticklabels(nm); axs[0].invert_yaxis(); fig.tight_layout(); save(fig, f"a{NO}_variants.png", SRC.replace(f"種 {NO}", f"種 {NO}・{NO}6") + "。もとは2万朝、ほかは8,000朝（60分は3,000朝）")


if __name__ == "__main__":
    main()
