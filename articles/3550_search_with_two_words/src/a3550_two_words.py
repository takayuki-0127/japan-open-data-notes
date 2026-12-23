"""3550 言い方が6通りある中身を、よく使われる2つの言葉で探すと、1つの言葉で探すより何ポイント上がるか。5人の山と1人の山（自由な札）

共通の場（場の種3549）の札を数えるだけで、この場面の乱数は引かない。
2つの言葉は、その山でその中身に多く付いた順の上位2つ。みんなの好みの順で選ぶ場合（式で決まる）と分けて出す。
"""
import csv, json, time
from common import *

REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]


def basic(f, form=None):
    """中身ごとの資料の数と、言い方ごとの札の数"""
    form = f["own"] if form is None else form
    return count_docs(f["content"]), count_tags(f["content"], form, f["has"])


def band(v):
    return list(mean_band(v))


def span(rows, key):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[key][0] for r in rows]
    return [min(v), max(v)]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def dump(path, out):
    with open(path, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549）"
PEOPLE = (1, 2, 3, 5, 10, 20)


def words(f, n=6):
    """多い順に1〜6つの言葉で探したときの、山ごとの見つかる割合（言い方が n 通りの中身だけの平均）"""
    docs, tags = basic(f); return [pile_mean(found_by_top(tags, docs, w), f["n"] == n) for w in range(1, FORMS + 1)]


def measure(f, n=6):
    r = words(f, n); return {"one": band(r[0]), "two": band(r[1]), "up": band(r[1] - r[0])}


def liked(f):
    """みんなの好みの1番、1番と2番で探したとき"""
    docs, tags = basic(f); g = f["n"] == 6; v = [pile_mean(np.where(docs > 0, x / np.maximum(docs, 1), np.nan), g) for x in (tags[..., 0], tags[..., 0] + tags[..., 1])]
    return {"one": band(v[0]), "two": band(v[1]), "up": band(v[1] - v[0])}


def naive(f):
    """別の作り：1つ目の山を1件ずつ数え、多い順の1つと2つで見つかる割合を出す"""
    docs, tags = {}, {}
    for c, w, h in zip(f["content"][0].tolist(), f["own"][0].tolist(), f["has"][0].tolist()):
        docs[c] = docs.get(c, 0) + 1
        if h:
            tags.setdefault(c, []).append(w)
    one, two = [], []
    for c in docs:
        if f["n"][0, c] == 6:
            t = sorted((tags.get(c, []).count(w) for w in range(6)), reverse=True); one.append(t[0] / docs[c]); two.append((t[0] + t[1]) / docs[c])
    return [100 * sum(one) / len(one), 100 * sum(two) / len(two)]


def main():
    t0 = time.time(); out = {"field_check": check()}
    f5, f1 = make_field(), make_field(taggers=1); r5, r1 = words(f5), words(f1)
    out["main"] = {"five": measure(f5), "one_person": measure(f1), "difference": band((r5[1] - r5[0]) - (r1[1] - r1[0])),
                   "piles_five_larger": int(((r5[1] - r5[0]) > (r1[1] - r1[0])).sum())}
    out["by_words"] = {"five": [band(x) for x in r5], "one_person": [band(x) for x in r1]}
    out["taken_of_rest"] = {k: 100 * out["main"][k]["up"][0] / (r[5].mean() - r[0].mean()) for k, r in (("five", r5), ("one_person", r1))}
    out["three_forms"] = {"five": measure(f5, 3), "one_person": measure(f1, 3)}
    e = LEAN_LOW + (LEAN_HIGH - LEAN_LOW) * (np.arange(20000) + .5) / 20000; w = np.arange(1, 7)[:, None] ** -e
    out["by_liking_order"] = {"five": liked(f5), "one_person": liked(f1), "formula_one": float(80 * (w[0] / w.sum(0)).mean()), "formula_up": float(80 * (w[1] / w.sum(0)).mean())}
    q = {}
    for k, f in (("five", f5), ("one_person", f1)):
        docs, tags = basic(f); u = (found_by_top(tags, docs, 2) - found_by_top(tags, docs, 1))[(f["n"] == 6) & (docs > 0)]
        q[k] = {"contents": len(u), "q10_50_90": [100 * float(q_inv(u, x)) for x in (.1, .5, .9)], "under5": float(100 * (u < .05).mean()), "zero": float(100 * (u == 0).mean())}
        q[k]["hist"] = np.histogram(100 * u, np.arange(0, 55, 5))[0].tolist()
    out["content_up"] = q
    out["taggers"] = [dict(taggers=t, **measure(make_field(taggers=t))) for t in PEOPLE]
    rows5, rows1 = [measure(make_field(s)) for s in REMAKE], [measure(make_field(s, taggers=1)) for s in REMAKE]
    out["remake"] = {"five": {k: span(rows5, k) for k in rows5[0]}, "one_person": {k: span(rows1, k) for k in rows1[0]},
                     "difference": [min(a["up"][0] - b["up"][0] for a, b in zip(rows5, rows1)), max(a["up"][0] - b["up"][0] for a, b in zip(rows5, rows1))]}
    out["cases"] = [dict(name=k, **measure(make_field(**kw))) for k, kw in VARIANTS if "counts" not in kw]
    d, t = basic(f5); own, nv = [float(r5[0][0]), float(r5[1][0])], naive(f5)
    out["naive_pile1"] = {"got": own, "naive": nv, "equal": all(abs(a - b) < 1e-9 for a, b in zip(own, nv))}
    out["one_person_always_same_word"] = measure(make_field(taggers=1, habit=1.0))   # 1人がいつも好きな言い方だけを使う場合
    dump(RES / "a3550_main.json", out)
    flat = lambda name, r: dict(name=name, **{f"{k}{s}": r[k][i] for k in ("one", "two", "up") for i, s in enumerate(("", "_low", "_high"))})
    write_csv(RES / "cases.csv", [flat("主な置き方（5人）", out["main"]["five"])] + [flat(r["name"], r) for r in out["cases"]] + [flat(f"{r['taggers']}人で付ける", r) for r in out["taggers"]])
    write_csv(DATA / "by_words.csv", [dict(words=i + 1, five=float(r5[i].mean()), one_person=float(r1[i].mean())) for i in range(6)])
    write_csv(DATA / "per_pile.csv", [dict(pile=p + 1, five_one=float(r5[0][p]), five_two=float(r5[1][p]), one_person_one=float(r1[0][p]), one_person_two=float(r1[1][p])) for p in range(PILES)])

    # 図1：5人の山と1人の山
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); m = [out["main"]["five"], out["main"]["one_person"]]
    for k, c, dx, lab in (("one", BLUE, -.2, "いちばん多い1つの言葉で探す"), ("two", ORANGE, .2, "多い順の2つの言葉で探す")):
        ax.bar(np.arange(2) + dx, [r[k][0] for r in m], .38, color=c, label=lab)
        ax.errorbar(np.arange(2) + dx, [r[k][0] for r in m], [[r[k][0] - r[k][1] for r in m], [r[k][2] - r[k][0] for r in m]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        for i, r in enumerate(m):
            ax.text(i + dx, r[k][0] - 5, f"{round_half_up(r[k][0], 2):.2f}%", ha="center", fontsize=10, color="white")
    ax.axhline(80, color=INK, ls=":", lw=1.2, label="付け忘れ2割での上限（80%）")
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"{a}\n（+{round_half_up(r['up'][0], 2):.2f}ポイント）" for a, r in zip(("5人で付けた山", "1人で付けた山"), m)])
    ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("見つかる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("2つ目の言葉の効き目は、1人の山では小さい（言い方が6通りの中身）", fontsize=12); save(fig, "a3550_two_words.png", SRC + "。山200通りの平均。細い線は幅")

    # 図2：言葉の数
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3), sharey=True)
    for ax, r, name in zip(axes, (r5, r1), ("5人で付けた山", "1人で付けた山")):
        v = [x.mean() for x in r]; ax.plot(range(1, 7), v, color=ORANGE, lw=2, marker="o", label="多い順の2つ以上の言葉"); ax.plot([1], [v[0]], "o", color=BLUE, ms=9, label="いちばん多い1つの言葉", zorder=5)
        ax.axhline(80, color=INK, ls=":", lw=1.2, label="上限（80%）"); ax.set_title(name, fontsize=11.5); ax.set_xlabel("探すのに使う言葉の数"); ax.set_xticks(range(1, 7)); ax.set_ylim(0, 92)
        for i, t in enumerate(v):
            ax.text(i + 1, t - 6, f"{round_half_up(t, 1)}", ha="center", fontsize=9)
    axes[0].set_ylabel("見つかる割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="lower right"); fig.suptitle("言葉を足すほど、上がりは小さくなる（言い方が6通りの中身）", fontsize=12.5); fig.tight_layout()
    save(fig, "a3550_by_words.png", SRC + "。多い順は、その山で付いた札の数の順")

    # 図3：付ける人数
    fig, ax = plt.subplots(figsize=(7.6, 4.3)); v = [r["up"] for r in out["taggers"]]; x = np.arange(len(v))
    ax.bar(x[1:], [i[0] for i in v[1:]], .6, color=ORANGE, label="2人以上"); ax.bar(x[:1], [v[0][0]], .6, color=BROWN, label="1人（あまり効かない例）")
    ax.errorbar(x, [i[0] for i in v], [[i[0] - i[1] for i in v], [i[2] - i[0] for i in v]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, t in enumerate(v):
        ax.text(i, t[0] + .6, f"{round_half_up(t[0], 2):.2f}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['taggers']}人" for r in out["taggers"]]); ax.set_ylim(0, 29); ax.set_xlabel("付ける人の数"); ax.set_ylabel("2つ目の言葉での上がり（ポイント）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2); ax.set_title("小さいのは1人のときだけで、2人から先はゆるく下がる", fontsize=12); save(fig, "a3550_taggers.png", SRC + "。言い方が6通りの中身。人数だけを変えた")
    print("done", round(time.time() - t0, 1), out["naive_pile1"]["equal"])


if __name__ == "__main__":
    main()
