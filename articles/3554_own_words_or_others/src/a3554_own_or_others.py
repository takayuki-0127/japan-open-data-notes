"""3554 付けた本人が自分の言葉で探すのと、別の人が探すのとで、見つかる割合は何倍違うのか（自由な札）

共通の場（場の種3549）で、ある1人が受け持った資料の中から、その中身の資料を探す。
付けた本人は自分の好きな言い方で、別の人は5人のうちほかの1人の好きな言い方で探す。候補を見せる確かめだけ種3554。
"""
import csv, json, time
from common import *

SCENE = 3554
REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]
SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549・3554）"
SRC0 = "出典：作成者が置いた架空の資料と札（乱数の種 3549）"


def band(v):
    return list(mean_band(v))


def spread(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def flat(name, d):
    """三つ組（値・幅の下・幅の上）を csv の1行にする"""
    r = {"name": name}
    for k, v in d.items():
        r[k], r[k + "_low"], r[k + "_high"] = (float(i) for i in v)
    return r


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def t(x, nd=1):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def dots(ax, names, vals, colors, nd=1, unit=""):
    """置き方ごとの点と幅の線"""
    y = np.arange(len(names))[::-1]; hi = max(v[2] for v in vals)
    for i, v, c in zip(y, vals, colors):
        ax.plot(v[1:], [i, i], color=INK, lw=1.2); ax.plot(v[0], i, "o", color=c, ms=8); ax.text(v[2] + hi * .025, i, t(v[0], nd) + unit, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9.5); ax.set_xlim(0, hi * 1.2); ax.grid(axis="x", color="#e8e8e4", lw=.8); ax.set_axisbelow(True)


def follow(f, seed, rate=.7):
    """候補を見せる付け方：資料を順に付け、同じ中身に前に付いた札でいちばん多い言い方を、rate の割合で選ぶ"""
    rng = np.random.default_rng([seed, 0]); pick = rng.random((PILES, DOCS)) < rate; P = np.arange(PILES)
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); out = f["own"].copy()
    for i in range(DOCS):
        c = f["content"][:, i]; b = best[P, c]; form = np.where(pick[:, i] & (b >= 0), b, f["own"][:, i]); out[:, i] = form
        h = f["has"][:, i]; p, c, form = P[h], c[h], form[h]; n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


WHO = ("self", "other", "outsider", "top")               # 本人・別の付け手・付けていない人（好みどおり）・いちばん多い札
STEP = 20                                              # 一度に数える山の数（メモリを抑える）
DOC_BINS = [(1, 2), (3, 5), (6, 10), (11, 9999)]


def hits(f, form, m, a, b, tags):
    """山 a〜b−1 の、受け持ちの数 D［山×中身×付けた人］と、探して見つかる数。本人・別の人は［…×探す人］"""
    p = np.arange(b - a)[:, None]; key = (p * CONTENTS + f["content"][a:b]).astype(np.int64) * m + f["who"][a:b]; shape = (b - a, CONTENTS, m)
    D = np.bincount(key.ravel(), minlength=np.prod(shape)).reshape(shape)
    T = np.bincount((key * FORMS + form[a:b])[f["has"][a:b]], minlength=np.prod(shape) * FORMS).reshape(*shape, FORMS); fav = f["fav"][a:b, :, :m].astype(np.int64)
    H = np.take_along_axis(T, np.broadcast_to(fav[:, :, None, :], shape + (m,)), -1)
    top = np.take_along_axis(T, np.broadcast_to(tags[a:b].argmax(-1)[:, :, None, None], shape + (1,)), -1)[..., 0]
    return D, T, H, top, fav


def scene(f, form, m, full=False):
    """山ごとの、見つかる割合と1件も見つからない割合（%）。full なら内わけも数える"""
    tags = count_tags(f["content"], form, f["has"]); r = {}; pool = {}
    def add(name, v, w):
        r.setdefault(name, []).append(100 * (v * w).reshape(len(v), -1).sum(1) / w.reshape(len(v), -1).sum(1))
    def put(name, v, w): x = pool.setdefault(name, [0, 0]); x[0] += float((v * w).sum()); x[1] += float(w.sum())
    for a in range(0, PILES, STEP):
        b = min(a + STEP, PILES); D, T, H, top, fav = hits(f, form, m, a, b, tags); ok = D > 0; d1 = np.maximum(D, 1); e = np.eye(m, dtype=bool); like = f["like"][a:b, :, None, :]
        me, ot = ok[..., None] & e, ok[..., None] & ~e; R = H / d1[..., None]; Z = (H == 0).astype(float)
        val = {"self": (R, Z, me), "other": (R, Z, ot), "outsider": ((T * like).sum(-1) / d1, ((T == 0) * like).sum(-1), ok), "top": (top / d1, (top == 0).astype(float), ok)}
        for w in WHO if full else WHO[:2]:
            x, z, g = val[w]; add(w, x, g); add(w + "_zero", z, g)
            for n in FORM_COUNTS if full else ():
                q = g & (f["n"][a:b] == n).reshape((b - a, CONTENTS) + (1,) * (g.ndim - 2)); add(f"{w}_{n}", x, q); add(f"{w}_zero_{n}", z, q)
        if full:
            same = fav[:, :, :, None] == fav[:, :, None, :]; put("same_word", same, ot); put("zero_from_differ", ~same, ot & (H == 0)); put("other_near_mean", np.abs(R - .444341) < .05, ot)
            for k, s in (("same", same), ("differ", ~same)): put("other_" + k, R, ot & s); put("other_zero_" + k, Z, ot & s)
            for lo, hi in DOC_BINS:
                q = ((D >= lo) & (D <= hi))[..., None]; put(f"pairs_{lo}_{hi}", np.broadcast_to(q, R.shape), ot)
                for w, g in (("self", me), ("other", ot)): put(f"{w}_{lo}_{hi}", R, g & q); put(f"{w}_zero_{lo}_{hi}", Z, g & q)
            i = np.where(H == 0, 0, np.ceil(np.round(R * 10, 9))).astype(int)
            for k, g in (("self", me), ("other", ot)): pool.setdefault("hist_" + k, np.zeros(11)); pool["hist_" + k] += np.bincount(i[g], minlength=11)
    r = {k: np.concatenate(v) for k, v in r.items()}
    return r, {k: (100 * v / v.sum()).tolist() if k.startswith("hist") else 100 * v[0] / v[1] for k, v in pool.items()}


def summary(r):
    d = {k: band(v) for k, v in r.items()}; d["times"] = list(ratio_band(r["self"], r["other"])); d["gap"] = band(r["self"] - r["other"])
    return d


def run(kw, seed=FIELD_SEED):
    f = make_field(seed, **kw); return summary(scene(f, f["own"], kw.get("taggers", TAGGERS))[0])


def whole(f, form):
    """山の全部の資料を探すとき：付けた5人のだれかの言葉・付けていない人の好みどおりの言葉・いちばん多い札"""
    docs, tags = count_docs(f["content"]), count_tags(f["content"], form, f["has"])
    v = np.take_along_axis(tags, f["fav"][:, :, :TAGGERS].astype(int), -1).mean(-1); v = np.where(docs > 0, v / np.maximum(docs, 1), np.nan)
    return {"tagger": band(pile_mean(v)), "outsider": band(pile_mean(found_by_liking(tags, docs, f["like"]))), "top": band(pile_mean(found_by_top(tags, docs)))}


def naive(f):
    """1つ目の山を1件ずつ見る素朴な作り：本人・別の人の見つかる割合、別の人が1件も見つけられない割合"""
    n, hit = {}, {}
    for c, w, k, h in zip(*(f[x][0].tolist() for x in ("content", "who", "own", "has"))):
        n[c, w] = n.get((c, w), 0) + 1
        for j in range(TAGGERS):
            if h and k == f["fav"][0, c, j]: hit[c, w, j] = hit.get((c, w, j), 0) + 1
    a = [hit.get((c, w, w), 0) / x for (c, w), x in n.items()]; b = [hit.get((c, w, j), 0) / x for (c, w), x in n.items() for j in range(TAGGERS) if j != w]
    return [100 * sum(a) / len(a), 100 * sum(b) / len(b), 100 * sum(x == 0 for x in b) / len(b)]


def main():
    t0 = time.time(); out = {"field_check": check()}; f = make_field()
    r, inner = scene(f, f["own"], TAGGERS, True); m = summary(r); out["main"] = m; out["inner"] = inner
    out["by_forms_times"] = {str(n): list(ratio_band(r[f"self_{n}"], r[f"other_{n}"])) for n in FORM_COUNTS}
    s = sum(formula_liking(n) for n in FORM_COUNTS) / 3; own = 100 * (1 - MISS) * (HABIT + (1 - HABIT) * s / 80)
    out["formula"] = {"liked_same": s / 80, "self": own, "other": s, "times": own / s}
    out["whole_pile"] = whole(f, f["own"])
    form = follow(f, SCENE); c, ci = scene(f, form, TAGGERS, True); out["show"] = summary(c); out["show"]["self_change"] = band(c["self"] - r["self"]); out["show"]["other_change"] = band(c["other"] - r["other"])
    out["show_inner"] = {k: ci[k] for k in ("other_same", "other_differ")}; out["show_whole_pile"] = whole(f, form)
    nv = naive(f); got = [float(r[k][0]) for k in ("self", "other", "other_zero")]; out["naive_pile1"] = {"naive": nv, "got": got, "equal": bool(np.allclose(nv, got, atol=1e-9))}
    out["habits"] = {str(h): run(dict(habit=h)) for h in (0, .5, .8, 1.0)}
    rows = [run({}, s) for s in REMAKE]; out["remake"] = spread(rows)
    out["variants"] = {n: run(kw) for n, kw in VARIANTS if n != "1人で付ける"}
    with open(RES / "a3554_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    keep = ("self", "other", "times", "gap", "self_zero", "other_zero"); cut = lambda d: {k: d[k] for k in keep}
    write_csv(RES / "settings.csv", [flat("主な置き方", cut(m)), flat("候補を見せる", cut(out["show"]))] + [flat(f"癖{round(100 * float(k))}%", cut(v)) for k, v in out["habits"].items()] + [flat(f"作り直し{i + 1}", cut(v)) for i, v in enumerate(rows)] + [flat(k, cut(v)) for k, v in out["variants"].items()])
    names = ["1件も見つからない"] + [f"{10 * i}%より多く{10 * i + 10}%まで" for i in range(10)]
    write_csv(DATA / "found_spread.csv", [{"found": n, "self_pct": a, "other_pct": b} for n, a, b in zip(names, inner["hist_self"], inner["hist_other"])])
    write_csv(DATA / "by_docs.csv", [{"docs_from": lo, "docs_to": hi if hi < 9999 else "", "share_of_pairs_pct": inner[f"pairs_{lo}_{hi}"], **{f"{w}{z}": inner[f"{w}{z}_{lo}_{hi}"] for w in ("self", "other") for z in ("", "_zero")}} for lo, hi in DOC_BINS])

    # 図1：本人と別の人（全部と、言い方の数ごと）
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5)); x = np.arange(4)
    for ax, z, ti in ((axes[0], "", "見つかる割合の平均（%）"), (axes[1], "_zero", "1件も見つけられない組（%）")):
        for w, c, dx, lab in (("self", BLUE, -.2, "付けた本人"), ("other", GREEN, .2, "別の人")):
            v = [m[w + z]] + [m[f"{w}{z}_{n}"] for n in FORM_COUNTS]; ax.bar(x + dx, [i[0] for i in v], .38, color=c, label=lab)
            for i, q in zip(x + dx, v): ax.plot([i, i], q[1:], color=INK, lw=1.2); ax.text(i, q[2] + 1.2, t(q[0]), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(["全部", "言い方\n1通り", "言い方\n3通り", "言い方\n6通り"]); ax.set_ylim(0, 100); ax.set_title(ti, fontsize=11.5)
    for w, dx in (("self", -.2), ("other", .2)): axes[0].plot([dx - .19, dx + .19], [out["formula"][w]] * 2, color=INK, ls=":", lw=1.6, label="式の値（全部）" if dx < 0 else None)
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right", ncol=3); fig.suptitle("それぞれの好きな言い方で、1人の受け持ち分の中を探す", fontsize=12.5); fig.tight_layout(); save(fig, "a3554_self_and_other.png", SRC0 + "。山200通りの平均。細い線は95%の幅")

    # 図2：見つかる割合の分かれ方
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.6), sharex=True, sharey=True); lab = ["0件"] + [f"〜{10 * i + 10}%" for i in range(10)]
    for ax, k, c, n in ((axes[0], "self", BLUE, "付けた本人"), (axes[1], "other", GREEN, "別の人")):
        v = inner["hist_" + k]; ax.bar(range(11), v, .8, color=c, label=n)
        for i, q in enumerate(v): ax.text(i, q + .8, t(q), ha="center", fontsize=8.5)
        ax.set_ylim(0, 46); ax.set_ylabel("組の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper center"); ax.set_title(f"平均は {t(m[k][0])}%", fontsize=10.5, loc="left")
    axes[1].set_xticks(range(11)); axes[1].set_xticklabels(lab, fontsize=9); axes[1].set_xlabel("その組で見つかる割合（10%きざみ）"); fig.suptitle("別の人は、1件も見つからないか、よく見つかるかに分かれる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3554_split.png", SRC0 + "。200通りの山の、受け持ちのある組を全部まとめた割合")

    # 図3：差が縮む例・開く例
    fig, ax = plt.subplots(figsize=(8, 5.4)); h = out["habits"]
    rowsf = [("主な置き方（癖8割）", m, BLUE), ("癖10割", h["1.0"], GRAY), ("癖5割", h["0.5"], GRAY), ("癖なし", h["0"], BROWN), ("候補を見せる", out["show"], ORANGE)] + [(k, v, GRAY) for k, v in out["variants"].items() if k != "人の癖なし"]
    dots(ax, [i[0] for i in rowsf], [i[1]["times"] for i in rowsf], [i[2] for i in rowsf], 2, "倍"); ax.axvline(1, color=INK, ls=":", lw=1.2); ax.set_xlabel("本人は別の人の何倍見つかるか（点線は1倍＝差がない）")
    ax.set_title("癖がなければ差は消え、全部6通りなら開く", fontsize=12.5); fig.tight_layout(); save(fig, "a3554_by_setting.png", SRC + "。山200通りの平均どうしの割り算。細い線は95%の幅")
    print("done", round(time.time() - t0, 1), out["naive_pile1"])


if __name__ == "__main__":
    main()
