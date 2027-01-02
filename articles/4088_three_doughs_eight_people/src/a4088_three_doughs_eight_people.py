"""記事4088：3枚の8切れを8人に3切れずつ配り、配り方ごとに、いちばん多い人÷いちばん少ない人を数える"""
import csv, json
from common import *

NO = 4088
SOURCE = "出典：作成者が置いた架空のデータ（記事4088）"


def gen(part=1):
    return np.random.default_rng([NO, part])


def remake(j):
    """作り直しの種（j は1から）"""
    return np.random.default_rng([NO * 100 + j, 1])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def checked_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def share(hits):
    """当てはまった割合（%）と±"""
    return [float(np.mean(hits)) * 100, half_width(hits) * 100]


def low_high(rows):
    """作り直しの、いちばん小さい値といちばん大きい値"""
    a = np.array(rows, float)
    return [[float(x), float(y)] for x, y in zip(a.min(0), a.max(0))]


WAYS = ("でたらめ", "生地ごとに1切れずつ（でたらめ）", "大きい順を毎回1人目から", "折り返し", "今いちばん少ない人へ大きい切れ")


def cut8(z, doughs=3, blur=BLUR, spokes=False):
    """z（回数×48）から doughs 枚を8切れずつに切った、切れの広さ（回数×8×枚数）"""
    out = []
    for d in range(doughs):
        q = z[:, 12 * d:12 * d + 12]
        if spokes: a = round_slices(np.sort(np.arange(8) * math.pi / 4 + blur * DEG * q[:, :8], 1))[0]
        else: a = round_slices(both_ways(line_angles(q, 8, blur)))[0]
        out.append(a)
    return np.stack(out, 1).reshape(len(z), -1)


def pick(a, order):
    return np.take_along_axis(a, order, 1)


def shuffled(a, g):
    return pick(a, np.argsort(g.random(a.shape), 1)).reshape(len(a), 8, -1).sum(2)


def one_from_each(a, g):
    m = a.shape[1] // 8
    return np.stack([pick(a[:, 8 * d:8 * d + 8], np.argsort(g.random((len(a), 8)), 1)) for d in range(m)], 2).sum(2)


def by_size(a, seen=None):
    """見立ての大きい順に、8切れずつの組に並べる（回数×枚数×8）"""
    return pick(a, np.argsort(-(a if seen is None else seen), 1, kind="stable")).reshape(len(a), -1, 8)


def fold(s):
    return sum(s[:, d] if d % 2 == 0 else s[:, d, ::-1] for d in range(s.shape[1]))


def to_the_least(s, look=None):
    """組ごとに、見立ての合計が今いちばん少ない人から順に、大きい切れを渡す"""
    look = s if look is None else look
    got, seen = s[:, 0].copy(), look[:, 0].copy()
    for d in range(1, s.shape[1]):
        o = np.argsort(seen, 1, kind="stable")
        np.put_along_axis(got, o, pick(got, o) + s[:, d], 1); np.put_along_axis(seen, o, pick(seen, o) + look[:, d], 1)
    return got


def all_ways(a, g):
    s = by_size(a); r = shuffled(a, g); e = one_from_each(a, g)
    return dict(zip(WAYS, (r, e, s.sum(1), fold(s), to_the_least(s))))


def most_and_least(got):
    """もらう量が、いちばん多い・いちばん少ない人になった回の割合（%）。同じ量の人が何人かいる回は、その全員に数える"""
    top, low = got.max(1, keepdims=True), got.min(1, keepdims=True)
    return (got > top - 1e-6).mean(0) * 100, (got < low + 1e-6).mean(0) * 100


def one_by_one_check(a, g, runs=500):
    """別の作り：1回ずつ、1切れずつ人に渡す。ちがう値の数"""
    want = all_ways(a, g); f, l, r = want[WAYS[3]], want[WAYS[4]], want[WAYS[2]]; bad = 0
    for i in range(runs):
        pile = sorted((float(x) for x in a[i]), reverse=True); x, y, w = [0.0] * 8, [0.0] * 8, [0.0] * 8
        for q, v in enumerate(pile):
            turn, seat = divmod(q, 8); x[seat if turn % 2 == 0 else 7 - seat] += v; w[seat] += v
        left = pile[:]
        for turn in range(3):
            for p in sorted(range(8), key=lambda p: y[p]): y[p] += left.pop(0)   # 組の始めに少ない順を決め、大きい切れから渡す
        for u, v in ((x, f[i]), (y, l[i]), (w, r[i])): bad += abs(max(u) / min(u) - max(v) / min(v)) > 1e-9
    return {"runs": runs, "compared": 3 * runs, "mismatch": bad}


def main():
    res = {"field_check": checked_field()}
    z = gen(1).standard_normal((RUNS, 48)); rows, tab = [], {}
    for b in (3, 5, 7):
        a = cut8(z, blur=b); w = all_ways(a, gen(2)); t = {}
        for k, v in w.items():
            q = ratio(v); t[k] = {"middle": middle(q), "mean": q.mean(), "p10_p90": np.percentile(q, [10, 90]), "over_1.2_%": share(q > 1.2)}; rows.append([b, k, *middle(q), q.mean(), *np.percentile(q, [10, 90])])
        t["first_two_most_when_folding_%"] = share(w["折り返し"][:, 0] > w["折り返し"].max(1) - 1e-6); t["folding_wider_than_random_%"] = share(ratio(w["折り返し"]) > ratio(w["でたらめ"])); tab[f"blur{b}"] = t
        if b == 5:
            A, W = a, w; v = w["折り返し"]; hi, lo = most_and_least(v); res["fold_by_person"] = {"share_of_mean_%": v.mean(0) / (3 * DOUGH / 8) * 100, "most_%": hi, "least_%": lo, "largest_gap_inside_pairs_cm2": np.abs(v[:, ::2] - v[:, 1::2]).max()}
    res["table"] = tab
    write_csv(RES / "ways.csv", ["ぶれ_度", "配り方", "最大÷最小_真ん中の値", "真ん中の値の95%幅_下", "真ん中の値の95%幅_上", "平均", "10%点", "90%点"], rows)
    write_csv(RES / "fold_by_person.csv", ["何人目", "もらう量の平均_1人分を100", "いちばん多い回_%", "いちばん少ない回_%"], [[i + 1, *[res["fold_by_person"][k][i] for k in ("share_of_mean_%", "most_%", "least_%")]] for i in range(8)])
    res["one_by_one_check"] = one_by_one_check(A, gen(2))
    rem = []
    for j in range(1, 6): g = remake(j); a = cut8(g.standard_normal((RUNS, 48))); rem.append([np.median(ratio(v)) for v in all_ways(a, g).values()])
    res["remakes"] = dict(zip(WAYS, low_high(rem)))
    g = gen(9); a = np.concatenate([cut8(g.standard_normal((RUNS, 48))) for _ in range(10)]); w = all_ways(a, g)
    res["runs_200000"] = {k: middle(ratio(v)) for k, v in w.items()}; res["runs_200000_p10_p90"] = {k: np.percentile(ratio(v), [10, 90]) for k, v in w.items()}; res["folding_wider_200000_%"] = share(ratio(w["折り返し"]) > ratio(w["でたらめ"])); res["first_two_most_200000_%"] = share(w["折り返し"][:, 0] > w["折り返し"].max(1) - 1e-6)
    var = []
    for m in (1, 2, 3, 4): var.append([f"{m}枚を8人に", *[np.median(ratio(v)) for v in all_ways(cut8(z, m), gen(2)).values()]])
    var.append(["3枚、中心から1本ずつ切る", *[np.median(ratio(v)) for v in all_ways(cut8(z, spokes=True), gen(2)).values()]])
    write_csv(RES / "variants.csv", ["置き方（ぶれ5度）", *WAYS], var); res["variants"] = {v[0]: v[1:] for v in var}

    v = all_ways(cut8(z, spokes=True), gen(2))["折り返し"]; hi, lo = most_and_least(v); res["fold_by_person_spokes"] = {"share_of_mean_%": v.mean(0) / (3 * DOUGH / 8) * 100, "most_%": hi, "least_%": lo}

    # 大小の見立てがぶれる
    miss, e = [], gen(3).standard_normal(A.shape); base = np.median(ratio(W["でたらめ"]))
    for er in (0, .05, .1, .15, .2, .3, .5):
        seen = A * (1 + er * e); s, look = by_size(A, seen), by_size(seen, seen); f, l = ratio(fold(s)), ratio(to_the_least(s, look))
        miss.append([er, np.median(f), np.median(l), np.median(ratio(s.sum(1))), *share(f > ratio(W["でたらめ"])), *share(l < f)])
    write_csv(RES / "misjudged.csv", ["見立てのぶれ", "折り返し", "今いちばん少ない人へ大きい切れ", "大きい順を毎回1人目から", "折り返しがでたらめより開いた回_%", "その±", "少ない人への方が折り返しよりそろった回_%", "その±（少ない人へ）"], miss)
    res["misjudged"] = {str(v[0]): v[1:] for v in miss}
    (RES / "a4088_main.json").write_text(json.dumps(tidy(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：同じ24切れを2通りに配る
    r1, r2 = ratio(W["でたらめ"]), ratio(W["折り返し"]); i = int(np.argmin(np.abs(r1 - np.median(r1)) + np.abs(r2 - np.median(r2))))
    o = np.argsort(gen(2).random(A.shape), 1)[i]; left = A[i][o].reshape(8, 3); s = by_size(A[i:i + 1])[0]; right = np.stack([s[0], s[1, ::-1], s[2]], 1); one = DOUGH / 8 * 3
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.9), sharey=True); out = []
    for ax, q, col, name, r in ((axs[0], left, BLUE, "でたらめ", r1[i]), (axs[1], right, ORANGE, "折り返し", r2[i])):
        low = np.zeros(8)
        for d, al in zip(range(3), (.95, .65, .38)): ax.bar(range(1, 9), q[:, d] / one * 100, .72, bottom=low, color=col, alpha=al, edgecolor="white"); low += q[:, d] / one * 100
        for x, y in enumerate(low): ax.text(x + 1, 116, f"{round_half_up(y, 0):.0f}", ha="center", fontsize=10)
        ax.axhline(100, color=INK, ls=":", lw=1.2); ax.set_title(f"{name}：最大÷最小 {round_half_up(r, 2):.2f}倍", fontsize=12); ax.set_xlabel("何人目か"); ax.set_xticks(range(1, 9)); out.append(low)
    axs[0].set_ylabel("もらう3切れの合計（1人分の平均を100）"); axs[0].set_ylim(0, 128); fig.suptitle("同じ24切れを、2通りに配る（ぶれ5度）", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, "a4088_one_run.png", SOURCE + "。2つの配り方の値が、どちらも真ん中の値に近い回を選んだ。色の濃さは1・2・3切れ目")
    write_csv(DATA / "one_run.csv", ["何人目", "でたらめ_1人分を100", "折り返し_1人分を100"], [[k + 1, out[0][k], out[1][k]] for k in range(8)])

    # 図2：配り方ごとの真ん中の値と10〜90%点
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for y, k in enumerate(WAYS[::-1]):
        t = {"middle": res["runs_200000"][k], "p10_p90": res["runs_200000_p10_p90"][k]}; col = {"でたらめ": BLUE, "折り返し": ORANGE}.get(k, GRAY); ax.plot(t["p10_p90"], [y, y], color=col, lw=6, alpha=.45, solid_capstyle="butt"); ax.plot(t["middle"][0], y, "o", color=col, ms=10); ax.text(t["middle"][0], y + .2, f"{round_half_up(t['middle'][0], 2):.2f}倍", ha="center", va="bottom", fontsize=10)
    ax.set_yticks(range(5), WAYS[::-1]); ax.set_ylim(-.5, 4.7); ax.set_xlim(1, 1.5); ax.set_xlabel("いちばん多い人÷いちばん少ない人（倍。1倍＝全員同じ）"); ax.set_title("折り返すとでたらめよりそろうが、1倍にはならない（ぶれ5度）")
    save(fig, "a4088_five_ways.png", SOURCE + "。20万回。丸は真ん中の値、帯は10%点から90%点。横の軸は1倍（全員同じ）から")

    # 図3：見立てのぶれ
    c = np.array(miss, float); fig, ax = plt.subplots(figsize=(8.4, 4.8)); x = c[:, 0] * 100
    ax.axhline(base, color=BLUE, lw=2, label="でたらめ（見立てを使わない）"); ax.plot(x, c[:, 1], "o-", color=ORANGE, label="折り返し"); ax.plot(x, c[:, 2], "s-", color=GRAY, label="今いちばん少ない人へ大きい切れ")
    ax.set_ylim(1, 1.32); ax.set_xlim(-1, 51); ax.set_xlabel("大小の見立てのぶれ（切れの広さに対する標準偏差、%）"); ax.set_ylabel("最大÷最小（倍、真ん中の値）"); ax.set_title("見立てがぶれるほど、折り返しの効き目は小さくなる（ぶれ5度）"); ax.legend(frameon=False, loc="lower right")
    save(fig, "a4088_misjudged.png", SOURCE + "。見立てのぶれごとに20,000回。縦の軸は1倍（全員同じ）から")


if __name__ == "__main__":
    main()
