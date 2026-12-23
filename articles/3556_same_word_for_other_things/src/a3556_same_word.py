"""3556 言い方の1割がほかの中身の札と同じ言葉だと、出てきた資料に関係のない資料は平均何%まざるのか（自由な札）

共通の場（場の種3549）で、使える言い方の1割を、違う中身の2つずつの組にして同じ言葉にする（種3556）。
中身を同じ確率で選び、好みどおりの言葉で探す場合と、いちばん多い札で探す場合とを分けて数える。
"""
import csv, json, time
from common import *

SCENE = 3556
REMAKE = [354901, 354902, 354903, 354904, 354905]    # 場を作り直す5通りの種（場面の乱数は、これに100を足した種）
VARIANTS = [("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
            ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
            ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
            ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("全部の中身が6通り", dict(counts=(6,)))]
SRC = "出典：作成者が置いた架空の資料と札（乱数の種 3549・3556）"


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


def follow(f, seed, rate=.7):
    """候補を見せる付け方：資料を順に付け、同じ中身に前に付いた札でいちばん多い言い方を、rate の割合で選ぶ"""
    rng = np.random.default_rng([seed, 0]); pick = rng.random((PILES, DOCS)) < rate; P = np.arange(PILES)
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); out = f["own"].copy()
    for i in range(DOCS):
        c = f["content"][:, i]; b = best[P, c]; form = np.where(pick[:, i] & (b >= 0), b, f["own"][:, i]); out[:, i] = form
        h = f["has"][:, i]; p, c, form = P[h], c[h], form[h]; n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


WORDS = CONTENTS * FORMS


def shared(f, seed, share=.1):
    """使える言い方の share の割合を、違う中身の2つずつの組にする。言い方ごとの相手の番号（なしは −1）［山×(中身×6)］"""
    rng = np.random.default_rng([seed, 0]); mate = np.full((PILES, WORDS), -1)
    for p in range(PILES):
        ok = np.flatnonzero(f["like"][p].ravel() > 0); n = int(round(share * len(ok) / 2))
        while True:
            x = rng.permutation(ok)[:2 * n]; a, b = x[:n], x[n:]
            if (a // FORMS != b // FORMS).all(): break
        mate[p, a] = b; mate[p, b] = a
    return mate


def search(f, form, mate):
    """言葉ごとの、出てきた資料の数 tot と関係のない資料の数 oth。w は好みどおりに選ぶ重み、q はいちばん多い札を選ぶ重み（出てきた探し方だけ）"""
    tags = count_tags(f["content"], form, f["has"]); T = tags.reshape(PILES, -1); oth = np.where(mate >= 0, np.take_along_axis(T, np.maximum(mate, 0), 1), 0); tot = T + oth
    q = np.zeros((PILES, WORDS)); q[np.arange(PILES)[:, None], np.arange(CONTENTS) * FORMS + tags.argmax(-1)] = 1
    return tot, oth, oth / np.maximum(tot, 1), f["like"].reshape(PILES, -1) * (tot > 0), q * (tot > 0)


def per_pile(r, w): return 100 * (w * r).sum(1) / w.sum(1)


def summary(s):
    tot, oth, r, w, q = s; h = r >= .5; d = {"mean": band(per_pile(r, w)), "half": band(per_pile(h, w)), "top_mean": band(per_pile(r, q)), "top_half": band(per_pile(h, q))}
    d["half_minus_mean"] = band(per_pile(h, w) - per_pile(r, w)); return d


def pooled(r, w): return {"mean": [100 * i for i in ratio_band((w * r).sum(1), w.sum(1))], "half": [100 * i for i in ratio_band((w * (r >= .5)).sum(1), w.sum(1))]}


def naive(f, mate):
    """1つ目の山を1件ずつ見る素朴な作り：好みどおりの言葉での平均と、半分以上の割合"""
    n = {}
    for c, k, h in zip(*(f[x][0].tolist() for x in ("content", "own", "has"))):
        if h: n[c * FORMS + k] = n.get(c * FORMS + k, 0) + 1
    a = b = s = 0.0
    for i in range(WORDS):
        x, y = n.get(i, 0), n.get(int(mate[0, i]), 0); g = float(f["like"][0, i // FORMS, i % FORMS])
        if x + y: s += g; a += g * y / (x + y); b += g * (y >= x)
    return [100 * a / s, 100 * b / s]


def main():
    t0 = time.time(); out = {"field_check": check()}; f = make_field(); mate = shared(f, SCENE); s = search(f, f["own"], mate); tot, oth, r, w, q = s
    m = summary(s); out["main"] = m; like = f["like"].reshape(PILES, -1); hit = mate >= 0
    out["words"] = {"ready": float((like > 0).sum(1).mean()), "shared": float(hit.sum(1).mean())}
    out["inner"] = {"searches_shared": band(per_pile(hit, w)), "if_shared": pooled(r, w * hit), "no_hit": band(100 * (like * (tot == 0)).sum(1) / CONTENTS), "over_90": band(per_pile(r >= .9, w)),
                    "top_searches_shared": band(per_pile(hit, q)), "top_if_shared": pooled(r, q * hit), "by_documents": [100 * i for i in ratio_band((w * oth).sum(1), (w * tot).sum(1))]}
    kind = np.tile(np.arange(FORMS), CONTENTS)
    out["by_form_rank"] = {str(j + 1): pooled(r, w * (kind == j)) for j in range(FORMS)}; out["by_forms"] = {str(n): pooled(r, w * np.repeat(f["n"] == n, FORMS, 1)) for n in FORM_COUNTS}
    g = w * hit; i = np.where(oth == 0, 0, np.ceil(np.round(r * 10, 9))).astype(int); hist = np.bincount(i.ravel(), g.ravel(), minlength=11); out["spread_if_shared_pct"] = (100 * hist / hist.sum()).tolist()
    out["by_share"] = {str(x): summary(s if x == .1 else search(f, f["own"], shared(f, SCENE, x))) for x in (.02, .05, .1, .2, .4)}
    c = search(f, follow(f, SCENE), mate); out["show"] = summary(c)
    for k, rr, a, b in (("mean", 0, w, c[3]), ("half", .5, w, c[3]), ("top_mean", 0, q, c[4]), ("top_half", .5, q, c[4])):
        u, v = (r >= rr, c[2] >= rr) if rr else (r, c[2]); out["show"][k + "_change"] = band(per_pile(v, b) - per_pile(u, a))
    out["naive_pile1"] = {"naive": naive(f, mate), "got": [float(per_pile(r, w)[0]), float(per_pile(r >= .5, w)[0])]}
    run = lambda g, seed: summary(search(g, g["own"], shared(g, seed)))
    rows = [run(make_field(x), x + 100) for x in REMAKE]; out["remake"] = spread(rows); out["variants"] = {n: run(make_field(**kw), SCENE) for n, kw in VARIANTS}
    with open(RES / "a3556_main.json", "w", encoding="utf-8") as h: json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [flat("主な置き方", m), flat("候補を見せる", {k: v for k, v in out["show"].items() if not k.endswith("_change")})] + [flat(f"作り直し{i + 1}", v) for i, v in enumerate(rows)] + [flat(k, v) for k, v in out["variants"].items()])
    write_csv(DATA / "by_share.csv", [{"shared_pct": 100 * float(k), **{a: b for a, b in flat("", v).items() if a != "name"}} for k, v in out["by_share"].items()])
    names = ["0%"] + [f"{10 * i}%より多く{10 * i + 10}%まで" for i in range(10)]
    write_csv(DATA / "spread_if_shared.csv", [{"unrelated": n, "searches_pct": v} for n, v in zip(names, out["spread_if_shared_pct"])])

    # 図1：同じ言葉に当たる探し方の内わけ
    I = out["inner"]; fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), gridspec_kw=dict(width_ratios=[1, 1.7])); ax = axes[0]; a = I["searches_shared"][0]
    ax.bar([0], [100 - a], .5, color="white", edgecolor=INK, label="当たらない（関係のない資料は0%）"); ax.bar([0], [a], .5, bottom=[100 - a], color=PURPLE, label="同じ言葉に当たる"); ax.text(0, 50 - a / 2, t(100 - a) + "%", ha="center", fontsize=11); ax.text(0, 100 - a / 2, t(a) + "%", ha="center", va="center", fontsize=11, color="white")
    ax.set_xlim(-.7, .7); ax.set_xticks([]); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("探し方の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper center"); ax.set_title("同じ言葉に当たるか", fontsize=11.5)
    ax = axes[1]; v = out["spread_if_shared_pct"]; ax.bar(range(11), v, .8, color=PURPLE)
    for i, x in enumerate(v): ax.text(i, x + .4, t(x), ha="center", fontsize=9)
    ax.set_xticks(range(11)); ax.set_xticklabels(["0%"] + [f"〜{10 * i + 10}" for i in range(10)], fontsize=9); ax.set_xlabel("出てきた資料のうち、関係のない資料の割合（%、10%きざみ）"); ax.set_ylabel("当たった探し方のうち（%）"); ax.set_ylim(0, max(v) * 1.15); ax.set_title(f"当たった探し方の内わけ（平均 {t(I['if_shared']['mean'][0])}%）", fontsize=11.5)
    fig.suptitle("ほとんどの探し方では0%、当たった探し方では大きくばらつく（好みどおりの言葉）", fontsize=12.5); fig.tight_layout(); save(fig, "a3556_inside.png", SRC + "。言い方の1割が同じ言葉")

    # 図2：探す言葉ごと
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); B = out["by_form_rank"]; vals = [(m["top_mean"], m["top_half"]), (m["mean"], m["half"])] + [(B[str(j)]["mean"], B[str(j)]["half"]) for j in range(1, 7)]
    x = np.array([0, 1, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    for j, (c, e, h, lab) in enumerate(((PURPLE, PURPLE, None, "関係のない資料の割合の平均"), ("white", PURPLE, "//", "半分以上が関係のない探し方の割合"))):
        ax.bar(x + (j - .5) * .4, [v[j][0] for v in vals], .38, color=c, edgecolor=e, hatch=h, label=lab)
        for i, v in zip(x + (j - .5) * .4, vals): ax.plot([i, i], v[j][1:], color=INK, lw=1.2); ax.text(i, v[j][2] + .2, t(v[j][0]), ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["いちばん\n多い札", "好みどおり\nの言葉"] + [f"{j}番目に\n好まれる" for j in range(1, 7)], fontsize=9); ax.set_ylabel("割合（%）"); ax.set_ylim(0, max(v[j][2] for v in vals for j in (0, 1)) * 1.2); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("好まれない言葉で探すほど、関係のない資料が多い", fontsize=12.5); fig.tight_layout(); save(fig, "a3556_by_word.png", SRC + "。言い方の1割が同じ言葉。細い線は95%の幅")

    # 図3：割合と置き方
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5), gridspec_kw=dict(width_ratios=[1, 1.15])); ax = axes[0]; xs = [100 * float(k) for k in out["by_share"]]
    for k, c, ls, lab in (("mean", PURPLE, "-", "平均（好みどおりの言葉）"), ("half", PURPLE, "--", "半分以上（好みどおりの言葉）"), ("top_mean", BLUE, "-", "平均（いちばん多い札）")): ax.plot(xs, [v[k][0] for v in out["by_share"].values()], color=c, ls=ls, marker="o", ms=5, lw=2, label=lab)
    ax.plot([0, 15], [0, 15], color=INK, ls=":", lw=1.3, label="同じ言葉の割合と同じだけまざるなら"); ax.set_xlim(0, 42); ax.set_ylim(0, 24); ax.set_xlabel("ほかの中身と同じ言葉の言い方の割合（%）"); ax.set_ylabel("関係のない資料の平均・半分以上の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("同じ言葉の割合", fontsize=11.5)
    ax = axes[1]; rowsf = [("主な置き方", m, PURPLE), ("候補を見せる", out["show"], BROWN)] + [(k, v, GRAY) for k, v in out["variants"].items()]; y = np.arange(len(rowsf))[::-1]
    for i, (n, v, c) in zip(y, rowsf):
        ax.plot(v["mean"][0], i + .12, "o", color=c, ms=8); ax.plot(v["half"][0], i - .16, "D", mfc="white", mec=c, mew=1.6, ms=6.5); ax.plot(v["mean"][1:], [i + .12] * 2, color=INK, lw=1); ax.plot(v["half"][1:], [i - .16] * 2, color=INK, lw=1)
    ax.set_yticks(y); ax.set_yticklabels([i[0] for i in rowsf], fontsize=9.5); ax.set_xlim(0, 6.4); ax.set_xlabel("%（好みどおりの言葉）"); ax.set_title("置き方（同じ言葉は1割のまま）", fontsize=11.5); ax.grid(axis="x", color="#e8e8e4", lw=.8); ax.set_axisbelow(True)
    ax.legend([plt.Line2D([], [], marker="o", ls="", color=INK, ms=8), plt.Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=6.5)], ["平均", "半分以上の割合"], frameon=False, fontsize=9.5, loc="lower left")
    fig.tight_layout(); save(fig, "a3556_by_setting.png", SRC + "。細い線は95%の幅")
    print("done", round(time.time() - t0, 1), out["naive_pile1"])


if __name__ == "__main__":
    main()
