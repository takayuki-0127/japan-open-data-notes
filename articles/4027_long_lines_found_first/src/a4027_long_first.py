"""4027 残る線が長い輪ほどきのこが出やすい原で、3回・5回の秋に一度は見つかる輪は何%か"""
import csv, json
from common import *

NO, MEAN, FIELDS_HERE = 4027, 0.4, 500
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、場の乱数の種 {FIELD_SEED}）"
r4 = lambda v: round_half_up(v, 4)
LONG, STRAIGHT, ROOT_L = (lambda L, k: 1 - np.exp(-k * L)), (lambda L, k: np.minimum(k * L, 1)), (lambda L, k: 1 - np.exp(-k * np.sqrt(L)))


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def ring_lines(year, seed=FIELD_SEED, fields=FIELDS_HERE, rate=RATE):
    """残る輪ごとの線の長さ（m）と、原の番号"""
    L, F = [], []
    for k in range(fields):
        r, who, _, width = arcs(*make_field(seed, k, rate), year); z = np.bincount(who, width * r[who], len(r)); z = z[z > 0]
        L.append(z); F.append(np.full(len(z), k))
    return np.concatenate(L), np.concatenate(F)


def solve(L, form, mean):
    """全部の輪の平均が mean になる出やすさの係数（はさみうち）"""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        m = (lo + hi) / 2; lo, hi = (m, hi) if form(L, m).mean() < mean else (lo, m)
    return m


def by_field(value, F):
    """輪の値の平均（%）・幅の下・幅の上（原を1つの単位にする）"""
    a, b = np.bincount(F, value), np.bincount(F).astype(float); q = a.sum() / b.sum(); keep = b > 0; a, b = a[keep], b[keep]
    h = 1.96 * (a - q * b).std(ddof=1) / np.sqrt(len(a)) / b.mean(); return [r4(100 * v) for v in (q, q - h, q + h)]


def found(L, F, form=LONG, mean=MEAN, times=range(1, 21)):
    """n 回の秋に一度は見つかる輪の割合と、どの輪も同じ出やすさとの差（ポイント）"""
    k = solve(L, form, mean); p = form(L, k); o = {"係数": r4(k)}
    for n in times:
        miss = (1 - p) ** n; same = (1 - mean) ** n
        o[n] = {"長い輪ほど": by_field(1 - miss, F), "どの輪も同じ（式）": r4(100 * (1 - same)), "差": by_field(miss - same, F)}
    return o


def gap(o): return [o[n]["差"][0] for n in (3, 5, 10)]


def peak(o):
    n = max(range(1, 21), key=lambda j: o[j]["差"][0]); return {"差がいちばん開く秋の回数": n, "その差": o[n]["差"][0], "9割をこえる秋の回数": next((j for j in range(1, 21) if o[j]["長い輪ほど"][0] >= 90), None)}


def main():
    got = rounded(field_check()); L, F = ring_lines(60); main_o = found(L, F); k = solve(L, LONG, MEAN); p = LONG(L, k)
    lines = {"輪の数": len(L), "平均（m）": r4(L.mean()), "10・50・90%点（m）": [r4(v) for v in np.quantile(L, [.1, .5, .9], method="inverted_cdf")], "出やすさの10・50・90%点（%）": [r4(100 * v) for v in np.quantile(p, [.1, .5, .9], method="inverted_cdf")]}
    g = np.random.default_rng([NO, 1]); hit = g.random((len(L), 5)) < p[:, None]; same = g.random((len(L), 5)) < MEAN
    drawn = {n: {"長い輪ほど": by_field(hit[:, :n].any(1) * 1.0, F), "どの輪も同じ": by_field(same[:, :n].any(1) * 1.0, F), "差": by_field(same[:, :n].any(1) * 1.0 - hit[:, :n].any(1), F)} for n in (1, 3, 5)}
    rank = np.argsort(np.argsort(L, kind="stable"), kind="stable") * 3 // len(L)
    third = {name: {"長さの平均（m）": r4(L[rank == j].mean()), **{n: r4(100 * (1 - (1 - p[rank == j]) ** n).mean()) for n in (1, 3, 5, 10)}} for j, name in enumerate(("短い3分の1", "真ん中", "長い3分の1"))}
    size = {n: {"見つかった輪の長さの平均÷残る輪の平均": r4((L * (1 - (1 - p) ** n)).sum() / (1 - (1 - p) ** n).sum() / L.mean()), "見つかった輪の線の長さの割合（%）": r4(100 * (L * (1 - (1 - p) ** n)).sum() / L.sum())} for n in (1, 3, 5, 10)}
    again = [found(*ring_lines(60, NO * 100 + i)) for i in range(1, 6)]
    var = {"主な場": main_o}
    for T in (30, 45, 90): var[f"{T}年目の原"] = found(*ring_lines(T))
    var["生まれる数を1年に0.5つに"] = found(*ring_lines(60, rate=0.5)); var["生まれる数を1年に2つに"] = found(*ring_lines(60, rate=2.0))
    var["出やすさが長さにそのまま比例（上限100%）"] = found(L, F, STRAIGHT); var["長さの平方根で出やすさを決める"] = found(L, F, ROOT_L)
    var["平均2割"] = found(L, F, mean=0.2); var["平均6割"] = found(L, F, mean=0.6)
    miss = {3: [], 5: []}; FF = []                                          # 60〜64年目に線が伸び縮みするまま
    for f in range(FIELDS_HERE):
        born, place = make_field(FIELD_SEED, f); n = int(np.searchsorted(born, 60)); z = []
        for T in range(60, 65): r, who, _, width = arcs(born, place, T); z.append(np.bincount(who, width * r[who], len(r))[:n])
        z = np.array(z); z = z[:, z[0] > 0]; q = 1 - LONG(z, k); FF.append(np.full(z.shape[1], f)); miss[3].append(q[:3].prod(0)); miss[5].append(q.prod(0))
    moving = {n: by_field(1 - np.concatenate(v), np.concatenate(FF)) for n, v in miss.items()}
    spread = {n: r4(100 * (1 - np.prod([(0.6 + i) / (1 + i) for i in range(n)]))) for n in (1, 3, 5)}      # 輪ごとにでたらめな出やすさ（0と1の近くに寄る形、平均4割）の式
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "lines_60": lines, "main": main_o, "drawn_each_autumn": drawn, "thirds（一度は見つかる%）": third, "size_of_found": size,
               "again（3・5・10回の差）": [gap(o) for o in again], "again_range（3・5・10回の差）": [[min(v), max(v)] for v in zip(*map(gap, again))], "again_found_range（3・5回）": [[min(v), max(v)] for v in zip(*([o[n]["長い輪ほど"][0] for n in (3, 5)] for o in again))],
               "variants（3・5・10回の差）": {a: gap(o) for a, o in var.items()}, "peak": {a: peak(o) for a, o in var.items()}, "again_peak": [peak(o) for o in again], "lines_move_60_to_64": moving, "random_by_ring_formula": spread},
              open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_autumns.csv", ["秋の回数", "どの輪も同じ（式、%）", "長い輪ほど出やすい（%）", "幅の下", "幅の上", "差（ポイント）", "差の幅の下", "差の幅の上"], [[n, o["どの輪も同じ（式）"], *o["長い輪ほど"], *o["差"]] for n, o in main_o.items() if n != "係数"])
    write_csv(RES / "by_setting.csv", ["置き方", "秋の回数", "どの輪も同じ（式、%）", "長い輪ほど出やすい（%）", "差（ポイント）", "差の幅の下", "差の幅の上"], [[a, n, o[n]["どの輪も同じ（式）"], o[n]["長い輪ほど"][0], *o[n]["差"]] for a, o in var.items() for n in range(1, 21)])
    write_csv(DATA / "rings_first20.csv", ["原", "残る線の長さ（m）", "1回の秋に出る割合（%）"], [[f + 1, r4(a), r4(100 * b)] for f, a, b in zip(F.tolist(), L, p) if f < 20])

    t = list(range(1, 11)); same_y = [main_o[n]["どの輪も同じ（式）"] for n in t]; y = [main_o[n]["長い輪ほど"][0] for n in t]
    fig, ax = plt.subplots(figsize=(8, 4.8)); ax.fill_between(t, y, same_y, color=ORANGE, alpha=0.12, lw=0)
    ax.plot(t, same_y, color=INK, ls=":", lw=2, marker="o", ms=4, label="どの輪も同じ出やすさ（式）"); ax.plot(t, y, color=ORANGE, lw=2.4, marker="o", ms=5, label="残る線が長い輪ほど出やすい")
    for n in (3, 5): ax.annotate(f"{round_half_up(main_o[n]['差'][0], 1)}ポイント少ない", (n, y[n - 1]), xytext=(6, -18), textcoords="offset points", color=ORANGE)
    ax.set_ylim(0, 105); ax.set_xticks(t); ax.set_xlabel("見に行く秋の回数"); ax.set_ylabel("一度は見つかる輪（残る輪のうち%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("平均の出やすさが同じ4割でも、線の長さで差があると見つかる輪は少ない"); save(fig, f"a{NO}_found_by_autumns.png", SRC + "。60年目の500の原の、残る輪の全部")

    fig, ax = plt.subplots(figsize=(8, 4.6)); names = list(third)
    for d, n, a in ((-0.27, 1, 0.35), (0, 3, 0.65), (0.27, 5, 1.0)):
        v = [third[m][n] for m in names]; ax.bar(np.arange(3) + d, v, 0.25, color=ORANGE, alpha=a, label=f"{n}回の秋")
        for j in range(3): ax.text(j + d, v[j] + 1.5, f"{round_half_up(v[j], 1)}", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{m}\n（平均{round_half_up(third[m]['長さの平均（m）'], 1)}m）" for m in names]); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("一度は見つかる輪（%）"); ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=3.2)
    ax.set_title("残る線が短い3分の1の輪は、5回の秋でも半分近くが見つからない"); save(fig, f"a{NO}_by_length.png", SRC + "。残る線の長さの順に、輪を3つに分けた", y=-0.05)

    fig, ax = plt.subplots(figsize=(8, 4.8)); t = list(range(1, 16))
    for a, c, ls, name in (("平均2割", GRAY, "--", "平均2割"), ("主な場", ORANGE, "-", "平均4割（主な場）"), ("平均6割", GRAY, "-", "平均6割")): ax.plot(t, [var[a][n]["差"][0] for n in t], color=c, ls=ls, lw=2.4, marker="o", ms=4, label=name)
    ax.set_ylim(0, 15); ax.set_xticks(t); ax.set_xlabel("見に行く秋の回数"); ax.set_ylabel("どの輪も同じ場との差（ポイント）"); ax.legend(frameon=False, loc="upper left", ncol=3, handlelength=3.2)
    ax.set_title("差がいちばん開く回数は、平均の出やすさで変わる"); save(fig, f"a{NO}_gap.png", SRC + "。60年目の500の原")
    print(got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
