"""4077 1本の向きが標準偏差5度ぶれると、4切れ・8切れ・12切れでは、最大の切れは最小の切れの何倍ずつなのか？（丸い生地の切り分け）

共通の場（場の種4077）の丸い生地を、中心を通る直線で4・6・8・10・12切れに切り、1枚ごとの 最大÷最小 の真ん中の値を出す。
4切れだけは式と並べる。ぶれの大きさ・切り方・ぶれの形・中心の外れを変えた値も出す。
"""
import csv, json, time
from common import *

NO = 4077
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

COUNTS = (4, 6, 8, 10, 12)
MAIN = (4, 8, 12)
Q = .6744897501960817      # 左右対称の山の形で、真ん中の50%が入る幅（標準偏差の何倍か）


def cuts(z, n, blur=BLUR, x=0.0, y=0.0):
    return round_slices(both_ways(line_angles(z, n, blur)), x, y)[0]


def spokes(z, n, blur=BLUR):
    """中心からふちへ1本ずつ切る（直線は中心で止まる）"""
    return round_slices(np.sort(np.arange(n) * 2 * math.pi / n + blur * DEG * z[:, :n], 1))[0]


def full(v):
    p = np.percentile(v, [10, 90])
    return {**mid(v), "mean": v.mean(), "p10": p[0], "p90": p[1], "over2": share(v > 2), "over4_doughs": int((v > 4).sum())}


def formula4(blur):
    """4切れの真ん中の値：大きさは2種類だけで、角の差は 2×√2×ぶれ の山の形"""
    d = Q * blur * 2 ** .5
    return (90 + d) / (90 - d)


def by_hand(z, n, blur, runs=500):
    """別の作り：1枚ずつ、角の差だけから普通の計算で 最大÷最小 を出し、広さの式から出した値との最大の差を返す"""
    a, worst = ratio(cuts(z[:runs], n, blur)), 0.0
    for i in range(runs):
        w = sorted((j * 360 / n + blur * float(z[i, j])) % 180 for j in range(n // 2))
        d = [q - p for p, q in zip(w, w[1:])] + [180 - w[-1] + w[0]]
        worst = max(worst, abs(max(d) / min(d) / a[i] - 1))
    return worst


def same_blur(z, n, goal):
    """n切れの真ん中の値が goal 倍になる、ぶれの大きさ（度）を2つに分けながら探す"""
    lo, hi = .5, 20.0
    for _ in range(18):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if np.median(ratio(cuts(z, n, m))) < goal else (lo, m)
    return (lo + hi) / 2


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    z = gen().standard_normal((RUNS, 12))
    out["main"] = {f"{b}度": {f"{n}切れ": full(ratio(cuts(z, n, b))) for n in COUNTS} for b in (1, 2, 3, 5, 7)}
    out["formula_4"] = {f"{b}度": formula4(b) for b in (1, 2, 3, 5, 7)}
    out["remake"] = {f"{b}度": low_high([[np.median(ratio(cuts(gen(1, q).standard_normal((RUNS, 12)), n, b))) for n in MAIN] for q in range(1, 6)]) for b in (3, 5)}
    big = gen(9).standard_normal((BIG, 12))
    out["big"] = {f"{b}度": {f"{n}切れ": mid(ratio(cuts(big, n, b))) for n in MAIN} for b in (3, 5)}
    a = cuts(z, 8)
    out["against_mean_8"] = {"largest": mid(a.max(1) / (DOUGH / 8)), "smallest": mid(a.min(1) / (DOUGH / 8))}
    flat = gen(2).uniform(-math.sqrt(3), math.sqrt(3), (RUNS, 12))
    long_ = gen(3).standard_exponential((RUNS, 12)) - 1
    off = gen(4).normal(0, 1, (RUNS, 2))
    v = {"主な置き方": lambda n: cuts(z, n),
         "中心からふちへ1本ずつ切る": lambda n: spokes(z, n),
         "ぶれが切れの角に比例（8切れで5度）": lambda n: cuts(z, n, 360 / n / 9),
         "ぶれの形が平ら": lambda n: cuts(flat, n),
         "ぶれの形が右に長い": lambda n: cuts(long_, n),
         "中心も縦横1cmずつずれる": lambda n: cuts(z, n, BLUR, off[:, :1], off[:, 1:])}
    out["variants"] = {k: {f"{n}切れ": mid(ratio(f(n))) for n in MAIN} for k, f in v.items()}
    goal = float(np.median(ratio(cuts(big, 8))))
    out["same_as_8_slices"] = {"goal": goal, "blur_4": same_blur(big, 4, goal), "blur_12": same_blur(big, 12, goal)}
    out["by_hand_worst_gap_below_1e9"] = {f"{n}切れ": by_hand(z, n, 5) < 1e-9 for n in COUNTS}
    m = out["main"]
    pick = {n: int(np.flatnonzero(np.abs(ratio(cuts(z, n)) - m["5度"][f"{n}切れ"]["middle"]) < .0018)[0]) for n in MAIN}
    out["drawn_run"] = {f"{n}切れ": {"run": pick[n] + 1, "ratio": ratio(cuts(z, n))[pick[n]]} for n in MAIN}
    dump(out)

    wcsv(RES / "ratio_by_slices.csv", ["ぶれ_度", "切れの数", "最大÷最小_真ん中の値", "真ん中の値の幅_下", "真ん中の値の幅_上", "平均", "10%点", "90%点", "2倍を超えた枚_%", "2倍を超えた枚の±_%"],
         [[int(b[0]), n, x["middle"], x["low"], x["high"], x["mean"], x["p10"], x["p90"], x["over2"]["pct"], x["over2"]["half_width"]]
          for b in m for n in COUNTS for x in [m[b][f"{n}切れ"]]])
    wcsv(RES / "variants.csv", ["置き方"] + [f"{n}切れの最大÷最小" for n in MAIN], [[k] + [x[f"{n}切れ"]["middle"] for n in MAIN] for k, x in out["variants"].items()])
    wcsv(DATA / "ratio_per_dough.csv", ["枚"] + [f"最大÷最小_{n}切れ_{b}度" for b in (5, 3) for n in MAIN],
         [[i + 1] + list(r) for i, r in enumerate(np.stack([ratio(cuts(z, n, b))[:2000] for b in (5, 3) for n in MAIN], 1))])

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.9))
    for ax, n in zip(axs, MAIN):
        w = both_ways(line_angles(z[pick[n]:pick[n] + 1], n)); s = round_slices(w)[0][0]
        hi, lo = np.isclose(s, s.max()), np.isclose(s, s.min())
        draw_dough(ax, w[0], 0, 0, [BLUE if h else LIGHT if l else None for h, l in zip(hi, lo)], ["最大" if h else "最小" if l else "" for h, l in zip(hi, lo)], .75)
        ax.set_title(f"{n}切れ：{round_half_up(s.max() / s.min(), 2):.2f}倍", fontsize=12)
    save(fig, "a4077_three_doughs.png", SRC + "。ぶれ5度。最大÷最小が真ん中の値に近い（差0.0018未満）最初の1枚ずつ", y=.08)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for b, c, k in (("5度", BLUE, "o-"), ("3度", LIGHT, "s-")):
        g = [m[b][f"{n}切れ"] for n in COUNTS]; y = [x["middle"] for x in g]
        dx = .12 if b == "5度" else -.12
        ax.errorbar(np.array(COUNTS) + dx, y, [[p - x["p10"] for p, x in zip(y, g)], [x["p90"] - p for p, x in zip(y, g)]], fmt=k, color=c, capsize=4, lw=2, label=f"1本のぶれ{b}（縦の線は10%点〜90%点）")
        for n, p in zip(COUNTS, y):
            if n in MAIN and b == "5度":
                ax.text(n + (.3 if n == 12 else .2), p + (-.02 if n == 12 else .11), f"{round_half_up(p, 2):.2f}倍", color=INK, fontsize=10, va="top" if n == 12 else "bottom")
    ax.set_ylim(0, 3); ax.set_xlim(3.3, 13.3); ax.set_xticks(COUNTS); ax.set_xlabel("切れの数"); ax.set_ylabel("最大の切れ÷最小の切れ（真ん中の値、倍）")
    ax.axhline(1, color=GRAY, lw=.8, ls=":"); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("同じぶれでも、切れの数が多いほど大きさの差は開く")
    save(fig, "a4077_ratio_by_slices.png", SRC + "。20,000枚")

    fig, axs = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True, sharey=True)
    for ax, n in zip(axs, MAIN):
        r = ratio(cuts(z, n)); h, e = np.histogram(r, np.arange(1, 4.0001, .05))
        ax.bar(e[:-1], h / RUNS * 100, .05, align="edge", color=BLUE, edgecolor="white", lw=.4)
        x = m["5度"][f"{n}切れ"]; ax.axvline(x["middle"], color=INK, lw=1.4); ax.axvline(2, color=GRAY, ls="--", lw=1)
        ax.text(3.98, 22, f"{n}切れ　真ん中 {round_half_up(x['middle'], 2):.2f}倍\n2倍を超えた枚 {round_half_up(x['over2']['pct'], 1)}%\n4倍を超えた枚は{(r > 4).sum():,}枚（図の外）", ha="right", va="top", fontsize=9.5)
        ax.set_ylabel("枚の割合（%）")
    axs[0].set_title("1枚ごとの最大÷最小の散らばり（ぶれ5度）"); axs[-1].set_xlabel("最大の切れ÷最小の切れ（倍）。黒い線は真ん中の値、点線は2倍"); axs[-1].set_xlim(1, 4)
    save(fig, "a4077_spread_per_dough.png", SRC + "。20,000枚")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
