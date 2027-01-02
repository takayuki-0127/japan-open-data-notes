"""4079 切る中心が2cmずれた8切れでは、最大÷最小が何倍になり、1つおきに4切れずつ分けた2人の合計は何ポイント違うのか？（丸い生地の切り分け）

4本の直線が、生地の中心から0〜3cm離れた同じ点を通る。離れる向きは1枚ごとにでたらめ。
2人の分け方は、1つおきに4切れずつと、続けて4切れずつの2通り。差は、生地全体を100%としたポイントで出す。
"""
import csv, json, time
from common import *

NO = 4079
SRC = f"出典：作成者が置いた架空の丸い生地（記事{NO}。乱数の種 {NO}）"
BIG = 200000


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、別の種の大きな数え直しは [記事番号, 9]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def mid(v):
    """真ん中の値と95%の幅"""
    m, lo, hi = middle(v)
    return {"middle": m, "low": lo, "high": hi}


def share(hit):
    return {"pct": 100 * np.mean(hit), "half_width": 100 * half_width(hit)}


def avg(v):
    return {"mean": np.mean(v), "half_width": half_width(v)}


def low_high(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return {"smallest": a.min(0), "largest": a.max(0)}


def draw_dough(ax, ways, x, y, fills, texts=None, pale=1.0):
    """丸い生地を1枚描く。ways は点 (x, y) からふちへ向かう向き（小さい順）、fills は切れごとの色"""
    c, s = np.cos(ways), np.sin(ways)
    b = x * c + y * s
    r = -b + np.sqrt(b * b + R * R - x * x - y * y)
    e = np.arctan2(y + r * s, x + r * c)
    n = len(ways)
    for i in range(n):
        t = np.linspace(0, (e[(i + 1) % n] - e[i]) % (2 * math.pi), 60) + e[i]
        px, py = np.r_[x, R * np.cos(t)], np.r_[y, R * np.sin(t)]
        ax.fill(px, py, facecolor=fills[i] or "white", edgecolor=INK, lw=1.1, alpha=pale if fills[i] else 1)
        ax.fill(px, py, facecolor="none", edgecolor=INK, lw=1.1)
        if texts:
            m = t[30]
            ax.text(x + .66 * (R * math.cos(m) - x), y + .66 * (R * math.sin(m) - y), texts[i], ha="center", va="center", fontsize=9, color=INK)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-R - .6, R + .6); ax.set_ylim(-R - .6, R + .6)

OFFS = (0, 1, 2, 3)
Q = .6744897501960817


def cuts(z, turn, n=8, blur=BLUR, off=2.0):
    return round_slices(both_ways(line_angles(z, n, blur)), off * np.cos(turn), off * np.sin(turn))[0]


def spokes(z, turn, off):
    a = np.sort(np.arange(8) * math.pi / 4 + BLUR * DEG * z[:, :8], 1)
    return round_slices(a, off * np.cos(turn), off * np.sin(turn))[0]


def gaps(a):
    """1つおき・続けて の、2人の合計の差（ポイント、符号つき）"""
    n = a.shape[1]
    return (a[:, ::2].sum(1) - a[:, 1::2].sum(1)) / DOUGH * 100, (a[:, :n // 2].sum(1) - a[:, n // 2:].sum(1)) / DOUGH * 100


def look(a):
    alt, side = (np.abs(v) for v in gaps(a))
    return {"ratio": mid(ratio(a)), "alternate": {**mid(alt), "mean": alt.mean()}, "in_a_row": {**mid(side), "mean": side.mean()}}


def people(a, k):
    """k人で、k−1切れおきに取るとき・続けて取るときの、いちばん多い人といちばん少ない人の差（ポイント）"""
    n = a.shape[1]
    s = np.stack([a[:, i::k].sum(1) for i in range(k)], 1) / DOUGH * 100
    r = a.reshape(len(a), k, n // k).sum(2) / DOUGH * 100
    return {"skipping": mid(s.max(1) - s.min(1)), "in_a_row": mid(r.max(1) - r.min(1))}


def by_hand(z, turn, runs=40, parts=4000):
    """別の作り：1切れを細い三角形4,000個に分けて足す。広さの最大の差（平方cm）"""
    w = both_ways(line_angles(z[:runs], 8)); a = cuts(z[:runs], turn[:runs]); worst = 0.0
    for i in range(runs):
        x, y = 2 * math.cos(turn[i, 0]), 2 * math.sin(turn[i, 0]); e = np.append(w[i], w[i, 0] + 2 * math.pi)
        for j in range(8):
            t = np.linspace(e[j], e[j + 1], parts + 1); t = (t[1:] + t[:-1]) / 2; b = x * np.cos(t) + y * np.sin(t)
            worst = max(worst, abs(((-b + np.sqrt(b * b + R * R - 4)) ** 2 / 2).sum() * (e[j + 1] - e[j]) / parts - a[i, j]))
    return worst


def draw(seed=None, part=1, runs=RUNS):
    """標準のぶれと、中心が離れる向き。主な値だけは、離れる向きを [記事番号, 2] から引く"""
    g = gen(part, seed); z = g.standard_normal((runs, 12))
    return z, (gen(2) if seed is None and part == 1 else g).random((runs, 1)) * 2 * math.pi


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    z, turn = draw(); bz, bt = draw(part=9, runs=BIG)
    out["main_20000"] = {f"ずれ{o}cm": {f"ぶれ{b}度": look(cuts(z, turn, 8, b, o)) for b in (0, 3, 5)} for o in OFFS}
    out["big"] = {f"ずれ{o}cm": look(cuts(bz, bt, 8, 5, o)) for o in OFFS}
    out["big_3"] = {f"ずれ{o}cm": look(cuts(bz, bt, 8, 3, o)) for o in OFFS}
    zero = np.abs(gaps(cuts(bz, bt, 8, 5, 0))[0])
    out["same_dough_change_from_0cm"] = {f"ずれ{o}cm": np.abs(np.abs(gaps(cuts(bz, bt, 8, 5, o))[0]) - zero).mean() for o in OFFS[1:]}
    s = 4 * 2 * 5 / 3.6
    out["formula_alternate_0cm"] = {"middle": Q * s, "mean": (2 / math.pi) ** .5 * s}
    rows = []
    for q in range(1, 6):
        x = look(cuts(*draw(q))); rows.append([x["ratio"]["middle"], x["alternate"]["middle"], x["alternate"]["mean"], x["in_a_row"]["middle"]])
    out["remake_2cm"] = {"order": ["最大÷最小", "1つおき 真ん中の値", "1つおき 平均", "続けて 真ん中の値"], **low_high(rows)}
    out["by_slices_2cm"] = {f"{n}切れ": {f"ぶれ{b}度": look(cuts(z, turn, n, b, 2)) for b in (0, 5)} for n in (4, 6, 8, 10, 12)}
    out["spokes"] = {f"ずれ{o}cm": look(spokes(z, turn, o)) for o in (0, 2)}
    out["people_12_slices"] = {f"{k}人": {f"ずれ{o}cm": {f"ぶれ{b}度": people(cuts(z, turn, 12, b, o), k) for b in (0, 3, 5)} for o in (0, 2)} for k in (2, 3, 4)}
    # 離れる向きを決めたとき：線を22.5度から45度おきに置き、1本目の線から測った向きへ2cm離す
    w = both_ways(line_angles(z, 8) + math.pi / 8); d = {}
    for name, g in (("1本目の線にそう向き", 0), ("1本目と2本目の間", 22.5), ("2本目の線にそう向き", 45), ("1本目の線に直角", 90)):
        p = (22.5 + g) * DEG; d[name] = look(round_slices(w, 2 * math.cos(p), 2 * math.sin(p))[0])
    out["fixed_direction_2cm"] = d
    out["by_hand_worst_gap_below_1e5"] = by_hand(z, turn) < 1e-5
    a = cuts(z, turn); r = ratio(a); alt, side = (np.abs(v) for v in gaps(a)); g = out["big"]["ずれ2cm"]
    k = int(np.flatnonzero((np.abs(r - g["ratio"]["middle"]) < .1) & (np.abs(alt - g["alternate"]["middle"]) < 1) & (np.abs(side - g["in_a_row"]["middle"]) < 1.5))[0])
    out["drawn_run"] = {"run": k + 1, "ratio": r[k], "alternate": alt[k], "in_a_row": side[k]}
    dump(out)

    wcsv(RES / "by_offset.csv", ["回数と種", "ずれ_cm", "ぶれ_度", "最大÷最小", "1つおきの差_真ん中の値", "1つおきの差_平均", "続けて4切れの差_真ん中の値", "続けて4切れの差_平均"],
         [[nm, o, b, x["ratio"]["middle"], x["alternate"]["middle"], x["alternate"]["mean"], x["in_a_row"]["middle"], x["in_a_row"]["mean"]]
          for nm, o, b, x in [("20,000枚", o, b, out["main_20000"][f"ずれ{o}cm"][f"ぶれ{b}度"]) for o in OFFS for b in (0, 3, 5)]
          + [("別の種の20万枚", o, b, out[key][f"ずれ{o}cm"]) for o in OFFS for b, key in ((3, "big_3"), (5, "big"))]])
    wcsv(RES / "by_slices.csv", ["切れの数", "ぶれ_度", "最大÷最小", "1つおきの差_真ん中の値", "続けて半分ずつの差_真ん中の値"],
         [[n, b, x["ratio"]["middle"], x["alternate"]["middle"], x["in_a_row"]["middle"]] for n in (4, 6, 8, 10, 12) for b in (0, 5) for x in [out["by_slices_2cm"][f"{n}切れ"][f"ぶれ{b}度"]]])
    wcsv(DATA / "gap_per_dough.csv", ["枚", "離れる向き_度", "最大÷最小_ずれ2cm", "1つおきの差_ずれ2cm", "続けて4切れの差_ずれ2cm", "1つおきの差_ずれ0cm"],
         [[i + 1, turn[i, 0] / DEG, r[i], alt[i], side[i], v] for i, v in enumerate(np.abs(gaps(cuts(z, turn, off=0))[0])[:2000])])

    w1 = both_ways(line_angles(z[k:k + 1], 8))[0]; cx, cy = 2 * math.cos(turn[k, 0]), 2 * math.sin(turn[k, 0])
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.6)); pc = a[k] / DOUGH * 100
    for ax, c, own, name, v in ((axs[0], BLUE, [i % 2 == 0 for i in range(8)], "1つおきに4切れずつ", alt[k]), (axs[1], ORANGE, [i < 4 for i in range(8)], "続けて4切れずつ", side[k])):
        draw_dough(ax, w1, cx, cy, [c if q else None for q in own], [f"{round_half_up(q, 1)}%" for q in pc], .55)
        ax.plot(0, 0, "+", color=INK, ms=9, mew=1.6); ax.plot(cx, cy, "o", color=PURPLE, ms=7)
        ax.set_title(f"{name}\n差は{round_half_up(v, 1)}ポイント", fontsize=12)
    save(fig, "a4079_two_people.png", SRC + f"。ずれ2cm・ぶれ5度の{k + 1}枚目（比と2つの差が、どれも真ん中の値に近い最初の枚）。\n＋は生地の中心、紫の丸は切った中心。色を塗った4切れが1人目の分", y=.09)

    b5, b3 = out["big"], out["big_3"]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(OFFS, [b5[f"ずれ{o}cm"]["alternate"]["middle"] for o in OFFS], "o-", color=BLUE, lw=2.2, label="1つおきに4切れずつ")
    ax.plot(OFFS, [b5[f"ずれ{o}cm"]["in_a_row"]["middle"] for o in OFFS], "s-", color=ORANGE, lw=2.2, label="続けて4切れずつ")
    ax.axhline(out["formula_alternate_0cm"]["middle"], color=INK, ls=":", lw=1.2, label="式：ずれ0cmの1つおき")
    for o in OFFS[1:]:
        ax.text(o, b5[f"ずれ{o}cm"]["in_a_row"]["middle"] + .7, f"{round_half_up(b5[f'ずれ{o}cm']['in_a_row']['middle'], 1)}", ha="center", color=INK, fontsize=10)
    for o in (0, 2, 3):
        ax.text(o, b5[f"ずれ{o}cm"]["alternate"]["middle"] - 1.6, f"{round_half_up(b5[f'ずれ{o}cm']['alternate']['middle'], 1)}", ha="center", color=INK, fontsize=10)
    ax.set_xticks(OFFS); ax.set_ylim(0, 25); ax.set_xlim(-.2, 3.2); ax.set_xlabel("切る中心のずれ（cm）"); ax.set_ylabel("2人の合計の差（真ん中の値、ポイント）")
    ax.set_title("1つおきの差は、中心がずれてもほぼ動かない（ぶれ5度）"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a4079_gap_by_offset.png", SRC + "。別の種の20万枚。生地全体を100%としたポイント")

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.array(OFFS)
    for q, (b, al, get) in enumerate(((0, .3, lambda o: out["main_20000"][f"ずれ{o}cm"]["ぶれ0度"]), (3, .6, lambda o: b3[f"ずれ{o}cm"]), (5, 1, lambda o: b5[f"ずれ{o}cm"]))):
        y = [get(o)["ratio"]["middle"] for o in OFFS]
        ax.bar(x + (q - 1) * .26, y, .24, color=PURPLE, alpha=al, label=f"ぶれ{b}度")
        for u, v in zip(x, y):
            ax.text(u + (q - 1) * .26, v + .04, f"{round_half_up(v, 2):.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_ylim(0, 3.5); ax.set_xlabel("切る中心のずれ（cm）"); ax.set_ylabel("最大÷最小（真ん中の値、倍）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("最大÷最小は、中心がずれるほど大きくなる")
    save(fig, "a4079_ratio_by_offset.png", SRC + "。ぶれ0度は20,000枚、3度・5度は別の種の20万枚")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
