"""4004 1kmの道を10分・20分・40分で歩くと、道の両側100m以内の鳥のうち、一度でも声の聞こえる鳥の割合"""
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


NO = 4004
M3 = (10, 20, 40)
SRC = f"出典：作成者が置いた架空の道と鳥（記事{NO}、乱数の種 {NO}）"


def run(rng, N, m, gap=100., hear=100., pad=0., ends=0., stops=None, **kw):
    """N 羽、m 分で歩く。返り値は (一度でも聞こえたか, 道からの離れ m, 道の始まりからの位置 m)"""
    T = m * 60.; x = -ends + (1000 + 2 * ends) * rng.random(N); y = 100. * (2 * rng.random(N) - 1)
    t, w = songs(rng, N, T, gap=gap, **kw); k = (t >= 0) & (t < T); t, w = t[k], w[k]
    p = (np.floor(t / T * stops) + .5) * 1000 / stops if stops else -pad + (1000 + 2 * pad) * t / T
    h = np.zeros(N, bool); h[w[np.hypot(p - x[w], y[w]) <= hear]] = True
    return h, np.abs(y), x


def by_formula(m, gap=100., song=2.):
    """計算の値（%）。人の100m以内にいる秒数 L のあいだに、1回も歌が始まらない割合を、林の幅で平均する。
    聞こえ始めに歌っている途中（song÷gap の割合）なら、歌い終わるまでの分だけ待つ"""
    X, Y = np.meshgrid((np.arange(2000) + .5) / 2, (np.arange(200) + .5) / 2); half = np.sqrt(100 ** 2 - Y ** 2)
    L = (np.minimum(X + half, 1000) - np.maximum(X - half, 0)) * m * 60 / 1000; q = (1 - song / gap) * np.exp(-L / (gap - song)); u = (np.arange(50) + .5) / 50 * song
    for v in u: q = q + song / gap / 50 * np.exp(-np.maximum(L - v, 0) / (gap - song))
    return float(100 * (1 - q).mean())


def twice(rng, N, **kw):
    """同じ鳥・同じ歌で、合わせて20分の歩き方を3つ比べる：1回を20分、10分で行って10分で戻る、10分で歩いて1時間後の始まりから同じ向きにもう1回"""
    o = []
    for _ in range(N // 20000):
        x = 1000 * rng.random(20000); y = 100. * (2 * rng.random(20000) - 1); t, w = songs(rng, 20000, 4200., **kw); k = (t >= 0) & (t < 4200); t, w = t[k], w[k]; q = []
        for go, p in ((t < 1200, t / 1.2), (t < 1200, np.where(t < 600, t / .6, 2000 - t / .6)), ((t < 600) | (t >= 3600), (t % 3600) / .6)):
            h = np.zeros(20000, bool); h[w[go & (np.hypot(p - x[w], y[w]) <= 100)]] = True; q.append(h)
        o.append(q)
    return [np.concatenate([p[j] for p in o]) for j in range(3)]


def by_hand(rng, N, m):
    """別の作り：1羽ずつ、歌を1つずつ順に作り、その時の人の場所との離れを見る"""
    c = 0
    for _ in range(N):
        x, y = 1000 * rng.random(), 200 * rng.random() - 100; t = rng.exponential(98.) + (2 * rng.random() if rng.random() < .02 else 0)
        while t < m * 60:
            if (t / (m * 60) * 1000 - x) ** 2 + y * y <= 10000: c += 1; break
            t += 2 + rng.exponential(98.)
    p = c / N; h = 1.96 * (p * (1 - p) / N) ** .5
    return [r4(100 * p), r4(100 * (p - h)), r4(100 * (p + h))]


def main():
    r = rng_of(); a = [run(r, 60000, m) for m in M3]; pc = lambda v: r4(100 * v.mean()); T = {}
    re = np.array([[100 * run(rr, 60000, m)[0].mean() for m in M3] for k in range(1, 6) for rr in [rng_of(k)]])
    r8 = rng_of(8); big = [np.concatenate([run(r8, 60000, m)[0] for _ in range(10)]) for m in M3]
    for j, (m, (h, y, x)) in enumerate(zip(M3, a)):
        end = (x < 100) | (x > 900)
        T[m] = {"heard_pct": ms(h, 100), "redo": [r4(re[:, j].min()), r4(re[:, j].max())], "birds_600000": ms(big[j], 100), "formula_pct": r4(by_formula(m)), "within50m_pct": pc(h[y < 50]), "50to100m_pct": pc(h[y >= 50]), "near_road_ends_pct": pc(h[end]), "middle_pct": pc(h[~end])}
    r = rng_of(6); more = {m: pc(run(r, 30000, m)[0]) for m in (5, 80)}; var = {}
    for nm, kw in (("まとまって歌う（5分歌い5分休む、平均の数は同じ）", dict(gap=50., bout=BOUT)), ("まとまって歌う（15分ずつ）", dict(gap=50., bout=(900., 900.))), ("50秒に1回歌う", dict(gap=50.)), ("20秒に1回歌う", dict(gap=20.)), ("200秒に1回歌う", dict(gap=200.)),
                   ("聞こえるのは70mまで", dict(hear=70.)), ("聞こえるのは150mまで", dict(hear=150.)), ("100m手前から100m先まで歩く", dict(pad=100.)), ("道の端の100m先の鳥も入れる", dict(ends=100.)), ("5か所に立ち止まる", dict(stops=5)), ("10か所に立ち止まる", dict(stops=10))):
        var[nm] = [pc(run(r, 30000, m, **kw)[0]) for m in M3]
    r = rng_of(7); two = {}
    for nm, kw in (("ばらばらに歌う", dict(gap=100.)), ("まとまって歌う", dict(gap=50., bout=BOUT))):
        o, b, l = twice(r, 60000, **kw); two[nm] = {"1回を20分": ms(o, 100), "10分で行って10分で戻る": ms(b, 100), "10分で歩き、1時間後にもう1回": ms(l, 100), "往復との差": ms(b.astype(float) - o, 100), "1時間後との差": ms(l.astype(float) - o, 100)}
    r = rng_of(9); hand = {m: by_hand(r, 60000, m) for m in M3}
    dump({"main": T, "minutes_5_80": more, "variants_10_20_40": var, "same_20_minutes": two, "by_hand_60000": hand})
    write_csv(RES / "by_minutes.csv", ["歩く時間（分）", "聞こえた鳥（%）", "幅の下", "幅の上", "作り直しの小さい値", "作り直しの大きい値", "60万羽の値", "60万羽の幅の下", "60万羽の幅の上", "計算の値", "道から50m以内（%）", "50〜100m（%）", "道の両端から100m以内（%）", "それより真ん中（%）"],
              [[m, *v["heard_pct"], *v["redo"], *v["birds_600000"], *list(v.values())[3:]] for m, v in T.items()])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"{m}分（%）" for m in M3], [[k, *v] for k, v in var.items()])
    write_csv(RES / "same_20_minutes.csv", ["鳥の歌い方", "歩き方", "聞こえた鳥（%）", "幅の下", "幅の上"], [[k, q, *u] for k, v in two.items() for q, u in list(v.items())[:3]])
    e = np.arange(0, 101, 10); d = [[pc(h[(y >= p) & (y < p + 10)]) for h, y, x in a] for p in e[:-1]]
    write_csv(DATA / "by_distance_from_road.csv", ["道からの離れの始め（m）", "終わり（m）"] + [f"{m}分（%）" for m in M3], [[p, p + 10, *v] for p, v in zip(e[:-1], d)])

    # 図1：同じ60羽を10分・40分で歩いた例
    for s in range(1000):
        g = np.random.default_rng([NO, s]); x, y = 1000 * g.random(60), 200 * g.random(60) - 100; H = []
        for m in (10, 40):
            t, w = songs(g, 60, m * 60., gap=100.); k = (t >= 0) & (t < m * 60); t, w = t[k], w[k]; h = np.zeros(60, bool); h[w[np.hypot(t / m / .06 - x[w], y[w]) <= 100]] = True; H.append(h)
        if H[0].sum() == 35 and H[1].sum() == 57: break
    fig, axs = plt.subplots(2, 1, figsize=(10.6, 5.6), sharex=True)
    for ax, m, h in zip(axs, (10, 40), H):
        ax.axhline(0, color=INK, lw=2); ax.scatter(x[h], y[h], s=42, color=BLUE, label="一度でも聞こえた鳥"); ax.scatter(x[~h], y[~h], s=42, color=LIGHT, marker="X", label="一度も聞こえなかった鳥"); ax.set_ylim(-108, 108); ax.set_xlim(-10, 1010); ax.set_ylabel("道からの離れ（m）"); ax.set_title(f"{m}分で歩く：60羽のうち{int(h.sum())}羽")
    axs[1].set_xlabel("道の始まりからの位置（m）"); fig.tight_layout(); axs[1].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.2)); save(fig, f"a{NO}_road_map.png", SRC.replace(f"種 {NO}", f"種 {NO} と {s}") + f"。羽数が平均の割合（59%・95%）に合う最初の例（{s + 1}つ目）", y=-.05)

    # 図2：歩く時間と割合
    fig, ax = plt.subplots(figsize=(8.8, 5)); X = [5, 10, 20, 40, 80]; v = [more[5]] + [T[m]["heard_pct"][0] for m in M3] + [more[80]]; q = var["まとまって歌う（5分歌い5分休む、平均の数は同じ）"]
    ax.plot(range(5), v, color=BLUE, marker="o", lw=2.8, label="ばらばらに歌う鳥（主な場）"); ax.plot([1, 2, 3], q, color=PURPLE, marker="s", lw=2.8, label="まとまって歌う鳥（平均の数は同じ）"); ax.plot(range(5), [by_formula(m) for m in X], color=INK, ls=":", lw=1.6, label="計算の値")
    for i, u in enumerate(v): ax.text(i - .06, u + 3, f"{t1(u)}%", ha="right" if i else "center", fontsize=10.5)
    for i, u in enumerate(q): ax.text(i + 1.08, u - 6, f"{t1(u)}%", fontsize=10.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{m}分" for m in X]); ax.set_xlim(-.4, 4.4); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("1kmを歩く時間"); ax.set_ylabel("一度でも声の聞こえた鳥（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("ゆっくり歩くほど多く聞こえるが、まとまって歌う鳥は残る")
    save(fig, f"a{NO}_by_minutes.png", SRC.replace(f"種 {NO}", f"種 {NO}・{NO}6") + "。道の始まりから終わりまでの両側100mの鳥。10・20・40分の青は6万羽、ほかは3万羽")

    # 図3：置き方を変えた値
    nm = ["もと（100秒に1回、ばらばら）"] + list(var); fig, axs = plt.subplots(1, 3, figsize=(13.2, 5.4), sharey=True)
    for j, (ax, m) in enumerate(zip(axs, M3)):
        v = [T[m]["heard_pct"][0]] + [u[j] for u in var.values()]; ax.barh(range(len(v)), v, .62, color=[BLUE, PURPLE, PURPLE] + [GRAY] * 9)
        for i, u in enumerate(v): ax.text(u + 1.5, i, t1(u), va="center", fontsize=10)
        ax.set_xlim(0, 118); ax.set_xticks(range(0, 101, 25)); ax.set_title(f"{m}分で歩く"); ax.set_xlabel("聞こえた鳥（%）")
    axs[0].set_yticks(range(len(nm))); axs[0].set_yticklabels(nm); axs[0].invert_yaxis(); fig.tight_layout(); save(fig, f"a{NO}_variants.png", SRC.replace(f"種 {NO}", f"種 {NO}・{NO}6") + "。もとは6万羽、ほかは3万羽。紫はまとまって歌う鳥。立ち止まる行は、歩く時間を除く")


if __name__ == "__main__":
    main()
