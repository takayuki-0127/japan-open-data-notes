"""3908 同じ36マスの枠でも、2×18・3×12・4×9・6×6と形を変えると、敷き方の数は何通りずつで、60マスの枠では、いちばん多い形はどれなのか？（板の敷き詰め方）

広さをそろえて形だけを変え、敷き方の数を数え上げる。乱数は使わない。
短い辺が12マスまでの形だけでできる144マスまでの広さで、正方形にいちばん近い形がいちばん多いかも確かめる。
"""
import csv, json
from common import *

R4 = lambda x: round_half_up(x, 4)


def gen(*a):
    return np.random.default_rng(list(a))


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def band(x):
    m, a, b = mean_band(x)
    return {"mean": R4(m), "low95": R4(a), "high95": R4(b), "n": len(x)}


def filled(K):
    return K[left_over(K) == 0]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        w.writerows([r.values() for r in rows])


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

NO, SRC = 3908, "出典：作成者が置いた架空のデータ（記事3908）。"


def shapes(n, least=2):
    return [a for a in range(least, n + 1) if n % a == 0 and a * a <= n]


def lay(K):
    """縦長の枠を、行と列を入れかえて横長に直す"""
    return np.array([TOP, BOTTOM, LEFT, RIGHT, EMPTY], np.uint8)[K.T]


def main():
    out = {"field_check": checked(), "ways": {}, "length3": {}, "per_cell_long40": {}}; rows = []
    for n in (12, 18, 36, 40, 48, 60, 72, 84, 96, 100, 120, 144):
        c = {f"{a}x{n // a}": count(a, n // a) for a in shapes(n, 1) if a <= 12}; b = max(c, key=c.get); out["ways"][str(n)] = {**c, "most": b, "nearest_square": list(c)[-1]}
        for k, v in c.items():
            a = int(k.split("x")[0]); assert n > 100 or v == count_long(a, n // a, 2)
            rows.append({"cells": n, "frame": k, "ways": v, "per_cell": R4(v ** (1 / n)), "times_2_wide": R4(v / c[f"2x{n // 2}"]), "is_most": int(k == b)})
    write_csv(RES / "ways_by_shape.csv", rows)
    area = []
    for n in range(4, 145, 2):
        a = shapes(n)
        if len(a) < 2 or max(a) > 12:
            continue
        c = [count(k, n // k) for k in a]; b = int(np.argmax(c))
        area.append({"cells": n, "nearest_square": f"{a[-1]}x{n // a[-1]}", "nearest_square_ways": c[-1], "most": f"{a[b]}x{n // a[b]}", "most_ways": c[b], "most_over_nearest": R4(c[b] / c[-1]), "short_sides": " ".join(map(str, a)), "always_up": int(all(p < q for p, q in zip(c, c[1:]))), "has_odd_short_side": int(any(k % 2 for k in a))})
    write_csv(DATA / "areas_to_144.csv", area); L = [r for r in area if r["most"] != r["nearest_square"]]
    out["areas"] = {"compared": len(area), "nearest_square_loses": [[r["cells"], r["most"], r["nearest_square"], r["most_over_nearest"]] for r in L], "always_up": sum(r["always_up"] for r in area), "not_always_up": sum(1 - r["always_up"] for r in area),
                    "not_always_up_without_odd_short_side": sum(1 - r["always_up"] for r in area if not r["has_odd_short_side"]), "without_odd_short_side": sum(1 - r["has_odd_short_side"] for r in area)}
    for n in (36, 60):
        out["length3"][str(n)] = {f"{a}x{n // a}": count_long(a, n // a, 3) for a in shapes(n, 1)}
    wide = []
    for w in range(2, 13):
        v = count(40, w); out["per_cell_long40"][str(w)] = R4(float(v) ** (1 / 40 / w)); wide.append({"width": w, "length": 40, "ways": v, "per_cell": out["per_cell_long40"][str(w)]})
    write_csv(DATA / "per_cell_long40.csv", wide); dump(out, "a3908_main.json")

    # 図1：4つの形
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.4), gridspec_kw={"width_ratios": [18, 9]}); W = out["ways"]["36"]
    for q, (a, b) in zip((ax[0, 0], ax[1, 0], ax[0, 1], ax[1, 1]), ((2, 18), (3, 12), (4, 9), (6, 6))):
        k = all_ways(b, a)[1000]; draw_ways(q, k if a == b else lay(k)); q.set_title(f"{a}×{b}：{W[f'{a}x{b}']:,}通り", fontsize=13)
    fig.suptitle("どれも36マスの枠（板は18枚）", y=.98)
    save(fig, "a3908_four_shapes.png", SRC + "絵は、全部の敷き方を並べた順の1,001通り目（細長い枠は、短い辺を横にして並べた順）", y=.04)
    # 図2：36と60
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for q, n, u, yl in ((ax[0], 36, 1, "敷き方の数（通り）"), (ax[1], 60, 10 ** 4, "敷き方の数（万通り）")):
        c = {k: v for k, v in out["ways"][str(n)].items() if isinstance(v, int)}; q.bar(range(len(c)), [v / u for v in c.values()], .6, color=BLUE)
        for i, v0 in enumerate(c.values()):
            q.text(i, v0 / u + max(c.values()) / u * .015, f"{v0:,}", ha="center", va="bottom", fontsize=9.5)
        q.set_xticks(range(len(c))); q.set_xticklabels([k.replace("x", "×") for k in c]); q.set_ylabel(yl); q.set_title(f"{n}マスの枠"); q.set_ylim(0, max(c.values()) / u * 1.1)
    save(fig, "a3908_36_and_60.png", SRC + "右へ行くほど正方形に近い形")
    # 図3：幅の効きと、負ける広さ
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4)); q = ax[0]; z = list(out["per_cell_long40"].values()); q.plot(range(2, 13), z, color=BLUE, marker="o")
    for i, t in enumerate(z):
        q.text(i + 2, t + (.006 if i % 2 == 0 else -.006), f"{t:.4f}", ha="center", va="bottom" if i % 2 == 0 else "top", fontsize=8.5)
    q.set_xticks(range(2, 13)); q.set_xlabel("枠の幅（マス）"); q.set_ylabel("1マスあたりの倍率（倍）"); q.set_ylim(1.22, 1.34); q.set_title("長さ40マスの枠：奇数の幅は下がる")
    q = ax[1]; b = q.bar(range(len(L)), [r["most_over_nearest"] for r in L], .55, color=BLUE); q.axhline(1, color=INK, ls="--", lw=1)
    for i, r in enumerate(L):
        q.text(i, r["most_over_nearest"] + .02, f"{r['most_over_nearest']:.2f}倍", ha="center", fontsize=10)
    q.set_xticks(range(len(L))); q.set_xticklabels([f"{r['cells']}マス\n{r['most'].replace('x', '×')}÷{r['nearest_square'].replace('x', '×')}" for r in L]); q.set_ylim(0, 1.6); q.set_ylabel("正方形にいちばん近い形の何倍か"); q.set_title("正方形にいちばん近い形が最多でない広さ")
    save(fig, "a3908_width_and_areas.png", SRC + "左の縦軸は1.22から。右は、短い辺が2〜12マスの形だけで比べられる144マスまでの広さ")


if __name__ == "__main__":
    main()
