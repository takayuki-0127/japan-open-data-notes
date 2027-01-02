"""4003 鳴き始めが5分ずつ違う4種の鳥で、1朝だけ聞いた順が全部合う割合"""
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


NO = 4003
A, B = (4, 4, 4, 4), (4, 4, 4, 20)
NAMES = ("始めの種", "2番目の種", "3番目の種", "最後の種")
SRC = f"出典：作成者が置いた架空の鳥（記事{NO}、乱数の種 {NO}）"


def run(rng, M, ns=A, sd=5., step=5., days=1, day_sd=0.):
    """M 回分。返り値は (順が全部合ったか, 種ごとの最初の声の、朝の平均の時刻 分)"""
    x = np.zeros((M, 4))
    for _ in range(days):
        x += np.stack([step * i + day_sd * rng.standard_normal(M) + sd * rng.standard_normal((M, k)).min(1) for i, k in enumerate(ns)], 1)
    return (np.diff(x, axis=1) > 0).all(1), x / days


def nth(rng, M, ns, sd, days):
    """最初の声の代わりに、1・2・3・4羽目の声と、その種の全羽の平均で順を決めた時、全部合う割合（%）"""
    x = np.zeros((5, M, 4))
    for _ in range(days):
        for i, k in enumerate(ns):
            v = np.sort(5 * i + sd * rng.standard_normal((M, k)), axis=1); x[:4, :, i] += v[:, :4].T; x[4, :, i] += v.mean(1)
    return [r4(100 * (np.diff(y, axis=1) > 0).all(1).mean()) for y in x]


# 乱数を使わない足し算。山の形を細かく刻んで、最初の1羽の時刻の広がりを出す
Z = np.arange(-12, 12, .001)
DEN = np.exp(-Z * Z / 2) / (2 * np.pi) ** .5
CUM = np.cumsum(DEN) * .001 - DEN * .0005


def early(k):
    """k 羽の最初の1羽が、種の時刻より早い分（ばらつき1分あたり）"""
    return -float((Z * k * DEN * (1 - CUM) ** (k - 1)).sum() * .001)


def by_sum(ns, sd=5., step=5.):
    """1朝の順が全部合う割合（%）"""
    t = np.arange(-60, 80, .005); g = np.ones(len(t))
    for i, k in enumerate(ns):
        u = np.clip((t - step * i) / sd, -11.9, 11.9); f = k * np.interp(u, Z, DEN) * (1 - np.interp(u, Z, CUM)) ** (k - 1) / sd
        c = f * g; g = np.cumsum(c) * .005 - c * .0025
    return float(100 * g[-1])


def main():
    r = rng_of(); a, xa = run(r, 100000, A); b, xb = run(r, 100000, B)
    re = np.array([[100 * run(rr, 100000, q)[0].mean() for q in (A, B)] for k in range(1, 6) for rr in [rng_of(k)]]); M = {}
    for j, (nm, q, x, o) in enumerate((("4羽ずつ", A, xa, a), ("最後の種だけ20羽", B, xb, b))):
        M[nm] = {"order_ok_pct": ms(o, 100), "redo": [r4(re[:, j].min()), r4(re[:, j].max())], "sum_without_random_pct": r4(by_sum(q)), "first_song_mean_min": [r4(v) for v in x.mean(0)],
                 "first_song_mean_by_sum": [r4(5 * i - 5 * early(k)) for i, k in enumerate(q)], "last_species_place_pct": [r4(100 * ((x[:, :3] < x[:, 3:]).sum(1) == p).mean()) for p in range(4)]}
    r = rng_of(6); var = {}
    for nm, kw in (("ばらつき2分", dict(sd=2.)), ("ばらつき8分", dict(sd=8.)), ("ばらつき10分", dict(sd=10.)), ("種の間が2分", dict(step=2.)), ("種の間が10分", dict(step=10.)), ("種ごとに、日によっても3分ずれる", dict(day_sd=3.))):
        var[nm] = [r4(100 * run(r, 50000, q, **kw)[0].mean()) for q in (A, B)]
    birds = {}
    for nm, q in (("1羽ずつ", (1,) * 4), ("20羽ずつ", (20,) * 4), ("始めの種だけ20羽", (20, 4, 4, 4)), ("3番目の種だけ20羽", (4, 4, 20, 4)), ("最後の種だけ8羽", (4, 4, 4, 8)), ("最後の種だけ40羽", (4, 4, 4, 40))): birds[nm] = r4(100 * run(r, 50000, q)[0].mean())
    D = (1, 3, 5, 10, 30); many = {f"ばらつき{sd:.0f}分・{nm}": {k: r4(100 * run(r, 20000, q, sd=sd, days=k)[0].mean()) for k in D} for sd in (5., 10.) for nm, q in (("4羽ずつ", A), ("最後の種だけ20羽", B))}
    r = rng_of(7); second = {f"ばらつき{sd:.0f}分・{nm}・{d}朝": nth(r, 20000, q, sd, d) for sd in (5., 10.) for nm, q in (("4羽ずつ", A), ("最後の種だけ20羽", B)) for d in (1, 30)}
    r = rng_of(8); long = {f"ばらつき{sd:g}分・最後の種だけ20羽": {k: r4(100 * run(r, 20000, B, sd=sd, days=k)[0].mean()) for k in (1, 30, 100)} for sd in (5., 6., 7., 10.)}
    ten = np.array([[100 * run(np.random.default_rng([NO, 9, s]), 4000, B, sd=10., days=k)[0].mean() for k in (5, 30)] for s in range(10)])
    gap = early(20) - early(4); swap = {"ばらつきが何分を超えると、最後の種の平均が3番目より早いか": r4(5 / gap), "ばらつき5分なら、最後の種が何羽から3番目より早いか": next(k for k in range(4, 400) if 5 * (early(k) - early(4)) > 5),
        "ばらつき10分の最初の声の平均": [r4(5 * i - 10 * early(k)) for i, k in enumerate(B)]}
    dump({"main": M, "variants_4_and_last20": var, "bird_counts": birds, "mean_of_mornings": many, "nth_bird_1_2_3_4_all": second, "longer": long,
          "ten_seeds_sd10_last20": {"5朝": [r4(ten[:, 0].min()), r4(ten[:, 0].max())], "30朝": [r4(ten[:, 1].min()), r4(ten[:, 1].max())], "30朝が5朝より低い種の数": int((ten[:, 1] < ten[:, 0]).sum())}, "swap_by_sum": swap})
    write_csv(RES / "by_mornings.csv", ["置き方"] + [f"{k}朝（%）" for k in D], [[k, *v.values()] for k, v in many.items()])
    write_csv(RES / "variants.csv", ["変えた決まり", "4羽ずつ（%）", "最後の種だけ20羽（%）"], [["もと", M["4羽ずつ"]["order_ok_pct"][0], M["最後の種だけ20羽"]["order_ok_pct"][0]]] + [[k, *v] for k, v in var.items()])
    write_csv(RES / "nth_bird.csv", ["置き方", "1羽目（%）", "2羽目（%）", "3羽目（%）", "4羽目（%）", "全羽の平均（%）"], [[k, *v] for k, v in second.items()])
    e = np.arange(-25, 30.5, 1); H = [np.histogram(x[:, i], e)[0] / 1000 for x in (xa, xb) for i in range(4)]
    write_csv(DATA / "first_song_minutes.csv", ["分の始め", "分の終わり"] + [f"{q}・{n}（%）" for q in ("4羽ずつ", "最後の種だけ20羽") for n in NAMES], [[e[j], e[j + 1]] + [r4(h[j]) for h in H] for j in range(len(e) - 1)])

    # 図1：最初の声の時刻の広がり
    fig, axs = plt.subplots(2, 1, figsize=(9.4, 6.6), sharex=True); c = (e[1:] + e[:-1]) / 2
    for s, (ax, x, col, nm) in enumerate(zip(axs, (xa, xb), (BLUE, ORANGE), ("4種とも4羽ずつ", "最後の種だけ20羽"))):
        for i in range(4):
            h = H[4 * s + i]; last = i == 3; ax.plot(c, h, color=col if last else GRAY, lw=2.8 if last else 1.6, ls="-" if last else ("-", "--", "-.")[i], label=NAMES[i]); ax.plot([x[:, i].mean()], [17.6], "v", color=col if last else GRAY, ms=9 if last else 7)
        ax.set_ylim(0, 19); ax.set_yticks(range(0, 16, 5)); ax.set_ylabel("朝の割合（%、1分ごと）"); ax.set_title(f"{nm}：順が全部合う朝は{t1((a if s == 0 else b).mean() * 100)}%"); ax.legend(frameon=False, loc="upper left")
    axs[1].set_xlabel("最初の声の時刻（分。0は始めの種の時刻）"); axs[0].text(29.5, 17.1, "▼は平均", ha="right"); fig.tight_layout(); save(fig, f"a{NO}_first_songs.png", SRC + "。10万朝ずつ")

    # 図2：朝を重ねる
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.7), sharey=True)
    for ax, sd in zip(axs, (5, 10)):
        for nm, col in (("4羽ずつ", BLUE), ("最後の種だけ20羽", ORANGE)):
            v = list(many[f"ばらつき{sd}分・{nm}"].values()); ax.plot(range(5), v, color=col, marker="o", lw=2.6, label=nm)
            ax.text(-.12, v[0] - 1.5, f"{t1(v[0])}%", ha="right", fontsize=10.5); ax.text(4, v[4] + 3.5, f"{t1(v[4])}%", ha="center", fontsize=10.5)
        ax.set_xticks(range(5)); ax.set_xticklabels([f"{k}朝" for k in D]); ax.set_xlim(-.9, 4.5); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("平均した朝の数"); ax.set_title(f"鳴き始めのばらつき{sd}分")
    axs[0].set_ylabel("順が全部合う割合（%）"); axs[0].legend(frameon=False, loc="lower right", title="種の羽数"); fig.tight_layout(); save(fig, f"a{NO}_by_mornings.png", SRC.replace(f"種 {NO}", f"種 {NO}6") + "。最初の声を朝の数だけ平均して順を決める。2万回ずつ")

    # 図3：置き方を変えた値
    rows = [("もと（ばらつき5分・間5分）", [M["4羽ずつ"]["order_ok_pct"][0], M["最後の種だけ20羽"]["order_ok_pct"][0]])] + list(var.items()); fig, ax = plt.subplots(figsize=(9.6, 5.4)); y = np.arange(len(rows))
    for j, (col, nm) in enumerate(((BLUE, "4羽ずつ"), (ORANGE, "最後の種だけ20羽"))):
        v = [q[j] for _, q in rows]; ax.barh(y + (j - .5) * .38, v, .36, color=col, label=nm)
        for i, u in enumerate(v): ax.text(u + 1, i + (j - .5) * .38, f"{t1(u)}%", va="center", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels([k for k, _ in rows]); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_xticks(range(0, 101, 20)); ax.set_xlabel("1朝で順が全部合う割合（%）"); ax.legend(frameon=False, title="種の羽数", loc=(.66, .4)); ax.set_title("最後の種が多いと、この7つの置き方のどれでも順は合いにくい")
    save(fig, f"a{NO}_variants.png", SRC.replace(f"種 {NO}", f"種 {NO}・{NO}6") + "。もとは10万朝、ほかは5万朝")


if __name__ == "__main__":
    main()
