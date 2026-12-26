"""3714 明るい糸と暗い糸を縦も横も1本・2本・4本ずつ交互に使うと、同じ色が5目以上続く所はどの本数でいちばん少ないか（織り柄の糸の浮き）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空の布（乱数の種 3705。記事3714）"
WIDTHS = (1, 2, 4)
LEAST = (3, 4, 5, 6, 7)
CASES = {"主な場": {}, "隣の縦糸も同じ枠でよい": dict(end="free"), "続けて同じ踏み方でよい": dict(pick="free"), "枠に順に通す": dict(end="straight"),
         "上げる枠を1〜3つから": dict(sizes=(1, 2, 3)), "80本×80段": dict(ends=80, picks=80)}
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]


def cloth_of(seed=FIELD_SEED, ends=ENDS, picks=PICKS, sizes=(LIFT,), end="no", pick="no"):
    u, v = draw_field(seed); t = lift_table(SHAFTS, sizes)
    th = np.repeat((np.arange(ends) % SHAFTS)[None], RUNS, 0) if end == "straight" else (pick_free if end == "free" else pick_no_repeat)(u[:, :ends], SHAFTS)
    return weave(th, t[(pick_free if pick == "free" else pick_no_repeat)(v[:, :picks], len(t))])


def show(cloth, n, dark_weft_first=False):
    """目の色（True が明るい糸）。縦も横も n 本ずつ交互で、1本目は明るい糸"""
    a = np.arange(cloth.shape[2]) // n % 2 == 0
    b = (np.arange(cloth.shape[1]) // n % 2 == 0) ^ dark_weft_first
    return np.where(cloth, a[None, None, :], b[None, :, None])


def runs_of(cloth, n, **k):
    """同じ色の続き [布, 長さ]。（縦の並びの続き、横の並びの続き）"""
    h = float_hist(show(cloth, n, **k))
    return h[KINDS[0]] + h[KINDS[1]], h[KINDS[2]] + h[KINDS[3]]


def table(cloth, widths=WIDTHS, **k):
    """[本数, 何目以上, 布] の数"""
    out = []
    for n in widths:
        v, h = runs_of(cloth, n, **k); out.append([(v + h)[:, L:].sum(1) for L in LEAST])
    return np.array(out)


def expected(ends=ENDS, picks=PICKS, sizes=(LIFT,), end="no", pick="no", widths=WIDTHS):
    """式の値：1枚あたりの数の見込み [本数, 何目以上]。1本の並びを1目ずつ進め、（枠か上げ方, 続きの長さ, 色）ごとの割合を足していく"""
    t = lift_table(SHAFTS, sizes); M = len(t)
    step = lambda n, how: np.full((n, n), 1 / n) if how == "free" else np.roll(np.eye(n), 1, 1) if how == "straight" else (1 - np.eye(n)) / (n - 1)

    def one(side, P, start, other, own):
        """side：上がるか [状態]、other：相手の糸の色（並びの順）、own：自分の糸の色（縦糸が表のとき warp の色）"""
        n = len(other); col = lambda k: np.where(side, *((own, other[k]) if own is not None else (warp[k], weft_me)))
        d = np.zeros((len(side), n + 1, 2)); d[np.arange(len(side)), 1, col(0)] = start; done = np.zeros(n + 1)
        for k in range(1, n):
            e = np.einsum("src,sq->qrc", d, P); c = col(k); q = np.arange(len(side)); new = np.zeros_like(d)
            new[q, 1:, c] = e[q, :-1, c]; stop = e[q, :, 1 - c]; new[q, 1, c] += stop.sum(1); done += stop.sum(0); d = new
        return done + d.sum((0, 2))

    out = []
    for w in widths:
        warp, weft = np.arange(ends) // w % 2, np.arange(picks) // w % 2; h = np.zeros(max(ends, picks) + 1)
        for c in (0, 1):                       # 縦の並び：どの枠でも同じなので枠1で出す
            h[:picks + 1] += (warp == c).sum() * one(t[:, 0], step(M, pick), 1 / M, weft, c)
        for c in (0, 1):                       # 横の並び：上げ方の全部で平均する
            weft_me = c; s0 = np.eye(SHAFTS)[0] if end == "straight" else np.full(SHAFTS, 1 / SHAFTS)
            h[:ends + 1] += (weft == c).sum() * sum(one(r, step(SHAFTS, end), s0, warp, None) for r in t) / M
        out.append([float(h[L:].sum()) for L in LEAST])
    return out


def by_hand(cloth, n, least):
    """別の作り：1目ずつたどって、同じ色が least 目以上続く所を数える（布1枚）"""
    P, E = cloth.shape
    col = [[(j // n if cloth[i, j] else i // n) % 2 for j in range(E)] for i in range(P)]
    lines = col + [[col[i][j] for i in range(P)] for j in range(E)]; count = 0
    for line in lines:
        run = 1
        for a, b in zip(line, line[1:] + [None]):
            if a == b:
                run += 1
            else:
                count += run >= least; run = 1
    return count


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def least_share(T):
    """本数ごとの、その本数だけがいちばん少ない布の割合（%）[何目以上, 本数]"""
    s = np.sort(T, 0); alone = s[0] < s[1]
    return [[float(100 * ((T[k, L] == s[0, L]) & alone[L]).mean()) for k in range(len(T))] for L in range(len(LEAST))]


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = cloth_of(); T = table(F); five = LEAST.index(LONG)
    out["main"] = {n: {"count": mean_band(T[k, five]), "times_of_2": ratio_band(T[k, five], T[1, five])} for k, n in enumerate(WIDTHS)}
    out["split"] = {n: [float(x[:, LONG:].sum(1).mean()) for x in runs_of(F, n)] for n in WIDTHS}
    out["least"] = {L: [mean_band(T[k, i]) for k in range(3)] for i, L in enumerate(LEAST)}
    out["least_share"] = dict(zip(LEAST, least_share(T)))
    odd = table(F, (3, 5)); out["other_widths"] = {n: mean_band(odd[k, five]) for k, n in enumerate((3, 5))}
    dark = table(F, dark_weft_first=True); out["dark_weft_first"] = [float(dark[k, five].mean()) for k in range(3)]
    out["by_hand"] = {"cloths": 20, "same": all(by_hand(F[q], n, L) == T[k, i, q] for q in range(20) for k, n in enumerate(WIDTHS) for i, L in enumerate(LEAST))}
    first = [int(T[k, five, 0]) for k in range(3)]; out["cloth1"] = first
    write(DATA / "cloths.csv", ["cloth", "every_1", "every_2", "every_4"], [(q + 1, *(int(T[k, five, q]) for k in range(3))) for q in range(RUNS)])
    out["cases"] = {}
    for name, m in CASES.items():
        t = T if not m else table(cloth_of(**m)); out["cases"][name] = {L: [float(t[k, i].mean()) for k in range(3)] for i, L in enumerate(LEAST)}
    out["formula"] = {name: {L: [e[k][i] for k in range(3)] for i, L in enumerate(LEAST)} for name, e in ((c, expected(**m)) for c, m in CASES.items())}
    out["formula_other_widths"] = dict(zip((3, 5), (r[five] for r in expected(widths=(3, 5)))))
    out["weaves"] = {}
    for name, c in (("綾織り", twill()), ("平織り", plain())):
        t = table(c); out["weaves"][name] = {L: [int(t[k, i, 0]) for k in range(3)] for i, L in enumerate(LEAST)}
    rm, share = [], []; miss = lambda t: int((t[1, five] >= np.minimum(t[0, five], t[2, five])).sum())
    out["cloths_2_not_fewest"] = {"main": miss(T), "remake": []}
    for s in REMAKE:
        t = table(cloth_of(seed=s)); rm.append(t.mean(2)); share.append(least_share(t)); out["cloths_2_not_fewest"]["remake"].append(miss(t))
    rm, share = np.array(rm), np.array(share)
    out["remake"] = {L: [[float(rm[:, k, i].min()), float(rm[:, k, i].max())] for k in range(3)] for i, L in enumerate(LEAST)}
    out["remake_least_share"] = {L: [[float(share[:, i, k].min()), float(share[:, i, k].max())] for k in range(3)] for i, L in enumerate(LEAST)}
    json.dump(out, open(RES / "a3714_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(RES / "by_least.csv", ["least", "width", "mean", "band_low", "band_high", "remake_min", "remake_max", "pct_cloths_fewest", "formula"],
          [(L, n, *(f"{x:.6f}" for x in (*out["least"][L][k], *out["remake"][L][k], out["least_share"][L][k], out["formula"]["主な場"][L][k]))) for L in LEAST for k, n in enumerate(WIDTHS)])
    write(RES / "cases.csv", ["case", "least", "every_1", "every_2", "every_4", "formula_1", "formula_2", "formula_4"],
          [(c, L, *(f"{x:.6f}" for x in (*v[L], *out["formula"].get(c, v)[L]))) for d in (out["cases"], out["weaves"]) for c, v in d.items() for L in LEAST])

    # 図1：1枚目の布
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 4))
    for k, n in enumerate(WIDTHS):
        z = show(F[:1], n)[0]
        ax[k].imshow(np.where(z[..., None], matplotlib.colors.to_rgb(LIGHT), matplotlib.colors.to_rgb(INK)), interpolation="nearest")
        ax[k].set_xticks([]); ax[k].set_yticks([]); ax[k].set_title(f"{n}本ずつ：{first[k]}か所", fontsize=12)
    h = [matplotlib.patches.Patch(fc=LIGHT, label="明るい糸が表に見える目"), matplotlib.patches.Patch(fc=INK, label="暗い糸が表に見える目")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.03))
    fig.suptitle("同じ布（1枚目）の糸の色だけを変えた図と、同じ色が5目以上続く所の数", fontsize=13)
    save(fig, "a3714_cloth1.png", SRC, y=-.05)

    # 図2：5目以上
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = np.arange(3)
    S = [("でたらめな柄（10,000枚の平均）", BLUE, [out["main"][n]["count"][0] for n in WIDTHS]), ("綾織り", GREEN, out["weaves"]["綾織り"][LONG]), ("平織り", PURPLE, out["weaves"]["平織り"][LONG])]
    for i, (name, c, v) in enumerate(S):
        ax.bar(x + (i - 1) * .27, v, .25, color=c, label=name)
        for a, b in zip(x, v):
            ax.text(a + (i - 1) * .27, b + 5, f"{round_half_up(b, 1):g}", ha="center", fontsize=9.5)
    b = np.array([out["main"][n]["count"] for n in WIDTHS])
    ax.errorbar(x - .27, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], fmt="none", ecolor=INK, capsize=2, lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"{n}本ずつ" for n in WIDTHS]); ax.set_ylim(0, 400); ax.set_ylabel("同じ色が5目以上続く所（1枚）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("でたらめな柄は2本ずつ、綾織りは1本ずつがいちばん少ない（5目以上）", fontsize=12.5)
    save(fig, "a3714_five.png", SRC, y=-.03)

    # 図3：何目以上で数えるか
    fig, ax = plt.subplots(1, 5, figsize=(12, 3.8), sharey=True)
    for i, L in enumerate(LEAST):
        v = [r[0] for r in out["least"][L]]; best = int(np.argmin(v))
        for k in range(3):
            ax[i].bar(k, v[k], .68, color=BLUE, ec=INK, lw=2.2 if k == best else 0)
            ax[i].text(k, v[k] + 7, f"{round_half_up(v[k], 1):g}", ha="center", fontsize=9, fontweight="bold" if k == best else None)
        ax[i].set_xticks(range(3)); ax[i].set_xticklabels(["1本", "2本", "4本"]); ax[i].set_title(f"{L}目以上：{WIDTHS[best]}本が最少", fontsize=11.5)
    ax[0].set_ylabel("同じ色が続く所（1枚の平均）"); ax[0].set_ylim(0, 500)
    fig.legend(handles=[matplotlib.patches.Patch(fc=BLUE, ec=INK, lw=2.2, label="黒い縁：3つの中でいちばん少ない本数")], loc="lower center", frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.09))
    fig.suptitle("何目以上を数えるかで、いちばん少ない本数が変わる（でたらめな柄10,000枚）", fontsize=13, y=1.03)
    save(fig, "a3714_by_least.png", SRC, y=-.09)


if __name__ == "__main__":
    main()
