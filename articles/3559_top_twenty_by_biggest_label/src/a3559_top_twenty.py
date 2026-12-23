"""3559 いちばん多い札の件数で中身の多い順を作ると、本当に多い上位20の中身は何種が落ちるのか？（自由な札）

共通の場（場の種3549）の札を中身ごとにまとめ、件数の順に並べて、本当の資料の数の上位と比べる。
"""
import json
from common import *

ART = 3559
REMAKE = [354901, 354902, 354903, 354904, 354905]      # 場を作り直す種
TOP = 20
SRC = "出典：作成者が置いた架空の資料の山200通り（乱数の種 3549）"
VARIANTS = [                                           # 置き方を1つだけ変えた場
    ("好みに偏りなし", dict(low=0, high=0)), ("好みの偏りを全部1", dict(low=1, high=1)), ("好みの偏りを全部2", dict(low=2, high=2)),
    ("1人で付ける", dict(taggers=1)), ("20人で付ける", dict(taggers=20)), ("人の癖なし", dict(habit=0)),
    ("中身の多さに偏りなし", dict(skew=0)), ("中身の多さの偏り1", dict(skew=1.0)),
    ("付け忘れ0%", dict(miss=0)), ("付け忘れ40%", dict(miss=.4)), ("言い方が全部6通り", dict(counts=(6,)))]


def wcsv(path, rows):
    """辞書の並びを csv に書く。3つ並んだ値は _low・_high の列に分ける"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, tuple): d[k], d[k + "_low"], d[k + "_high"] = v
            else: d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(flat[0]) + "\n")
        for d in flat:
            f.write(",".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in d.values()) + "\n")


def spread(rows, main):
    """作り直し5通りの、いちばん小さい値と大きい値。主の値がその中にあるか"""
    out = {}
    for k in rows[0]:
        if k in main and isinstance(rows[0][k], tuple):
            v = [r[k][0] for r in rows]; out[k] = {"min": min(v), "max": max(v), "main": main[k][0], "main_inside": bool(min(v) <= main[k][0] <= max(v))}
    return out


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(v, nd=1):
    """図の数字：計算の端数（小数10桁より下）を落としてから四捨五入する"""
    return f"{round_half_up(round(float(v), 10), nd):.{nd}f}"


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]


def runs(fn):
    """作り直し5通りと、置き方を変えた11通り"""
    rem = [{"seed": s, **fn(make_field(s), s + 100, {})} for s in REMAKE]
    var = [{"variant": n, **fn(make_field(**kw), ART, kw)} for n, kw in VARIANTS]
    return rem, var


def setting_rows(m, rem, var):
    return [("主な場", m)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(rem)] + [(r["variant"], r) for r in var]
VARIANTS += [("言い方が全部1通り", dict(counts=(1,))), ("言い方が全部3通り", dict(counts=(3,)))]


def follow(f, seed, rate=.7):
    """資料を順に付ける。同じ中身に前に付いた札でいちばん多い言い方（同じ数なら先にその数になったほう）を候補に見せ、1件ごとに rate の割合で選ぶ"""
    rng = np.random.default_rng([seed, 0]); pick = rng.random((PILES, DOCS)) < rate; p0 = np.arange(PILES)
    n = np.zeros((PILES, CONTENTS, FORMS), np.int32); best = np.full((PILES, CONTENTS), -1, np.int8); out = f["own"].copy()
    for i in range(DOCS):
        c = f["content"][:, i]; b = best[p0, c]; form = np.where(pick[:, i] & (b >= 0), b, f["own"][:, i]); out[:, i] = form
        h = f["has"][:, i]; p, c, form = p0[h], c[h], form[h]; n[p, c, form] += 1
        b = best[p, c]; best[p, c] = np.where((b < 0) | (n[p, c, form] > n[p, c, np.maximum(b, 0)]), form, b)
    return out


def kinds(v):
    """種の数：末尾の0を落として書く（200通りの平均なので、小数は3桁で書ききれる）"""
    return lab(v, 3).rstrip("0").rstrip(".")


def top_set(v, k): return np.argsort(-v, 1, kind="stable")[:, :k]     # 同じ件数なら番号の小さい中身が先


def dropped(true, seen, k):
    """本当の上位 k 種のうち、並べた上位 k 種に入らない中身の数（山ごと）"""
    a, b = top_set(true, k), top_set(seen, k); return np.array([k - len(np.intersect1d(a[p], b[p])) for p in range(PILES)], float)


def orders(f, form, seed):
    """並べるのに使う件数：いちばん多い札、上から2つの札の合計、全部の札の合計、好みどおりに1つ選んだ言葉の札"""
    docs = count_docs(f["content"]); t = count_tags(f["content"], form, f["has"]); s = np.sort(t, -1)
    w = pick_form(np.random.default_rng([seed, 1]).random((PILES, CONTENTS)), f["like"])
    return docs, {"biggest": t.max(-1), "two": s[..., -2:].sum(-1), "sum": t.sum(-1), "liking": np.take_along_axis(t, w[..., None].astype(int), -1)[..., 0]}


def scene(f, seed, kw):
    docs, o = orders(f, f["own"], seed); _, c = orders(f, follow(f, seed), seed); d = {k: mean_band(dropped(docs, v, TOP)) for k, v in o.items()}
    d["shown"] = mean_band(dropped(docs, c["biggest"], TOP)); d["biggest_minus_sum"] = mean_band(dropped(docs, o["biggest"], TOP) - dropped(docs, o["sum"], TOP)); return d


def main():
    out = start(); f = make_field(); m = scene(f, ART, {}); out["main"] = m; docs, o = orders(f, f["own"], ART); n = f["n"]; P = np.arange(PILES)[:, None]
    out["formula_random_pick"] = TOP - TOP * TOP / CONTENTS
    sizes = [{"top": k, **{q: mean_band(dropped(docs, o[q], k)) for q in ("biggest", "liking", "two", "sum")}} for k in (10, 20, 50)]; out["by_top"] = sizes; wcsv(DATA / "by_top.csv", sizes)
    piles = {q: dropped(docs, o[q], TOP) for q in ("biggest", "liking", "sum")}
    out["pile_quantiles_0_10_50_90_100"] = {q: [float(q_inv(v, i)) for i in (0, .1, .5, .9, 1)] for q, v in piles.items()}
    wcsv(DATA / "piles.csv", [{"pile": p + 1, **{q: int(v[p]) for q, v in piles.items()}} for p in range(PILES)])
    a, b = top_set(docs, TOP), top_set(o["biggest"], TOP); inn = []
    for k in FORM_COUNTS:      # 言い方の数ごとの内わけ
        g = np.array([len(np.setdiff1d(a[p][n[p, a[p]] == k], b[p])) for p in range(PILES)], float); w = np.array([len(np.setdiff1d(b[p][n[p, b[p]] == k], a[p])) for p in range(PILES)], float)
        x, y = 100 * (n[P, a] == k).mean(1), 100 * (n[P, b] == k).mean(1)
        inn.append({"forms": k, "true_pct": mean_band(x), "seen_pct": mean_band(y), "in_true": mean_band(x * TOP / 100), "dropped": mean_band(g), "came_in": mean_band(w), "dropped_share_pct": float(100 * g.sum() / (x.sum() * TOP / 100))})
    out["by_forms"] = inn; wcsv(RES / "by_forms.csv", inn)
    out["true_first_kept_piles"] = int(sum(a[p, 0] in b[p] for p in range(PILES)))
    r = np.array([np.flatnonzero(np.argsort(-o["biggest"][p], kind="stable") == a[p, 0])[0] + 1 for p in range(PILES)]); out["rank_of_true_first_10_50_90_100"] = [float(q_inv(r, i)) for i in (.1, .5, .9, 1)]
    ex = [{"rank_true": int(np.flatnonzero(top_set(docs, CONTENTS)[0] == c)[0]) + 1, "content": int(c) + 1, "forms": int(n[0, c]), "docs": int(docs[0, c]), "labels_sum": int(o["sum"][0, c]), "biggest_label": int(o["biggest"][0, c]), "rank_by_biggest": int(np.flatnonzero(top_set(o["biggest"], CONTENTS)[0] == c)[0]) + 1} for c in a[0]]
    out["pile1_top20"] = ex; wcsv(DATA / "pile1_top20.csv", ex)
    rem, var = runs(scene); out["remake_range"] = spread(rem, m); wcsv(RES / "remake.csv", rem); wcsv(RES / "variants.csv", var); finish(out, "a3559_main.json")

    # 図1：山ごとの落ちた数
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True)
    for ax, q, c, t in zip(axes, ("biggest", "liking", "sum"), (BLUE, GREEN, ORANGE), ("いちばん多い札1つの件数で並べる", "好みどおりに選んだ言葉1つの件数で並べる", "札を全部足した件数で並べる")):
        v = piles[q].astype(int); h = np.bincount(v, minlength=21); ax.bar(range(21), h, color=c, width=.8, label="山の数"); ax.axvline(m[q][0], color=INK, ls="-", lw=1.4, label="200通りの平均")
        ax.text(m[q][0] + .2, 113, f"平均 {kinds(m[q][0])}種", fontsize=9.5, va="top"); ax.set_ylim(0, 120); ax.set_title(t, fontsize=11.5, loc="left"); ax.set_ylabel("山（200通りのうち）", fontsize=9); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    axes[2].set_xticks(range(0, 21, 2)); axes[2].set_xlabel("本当の上位20種のうち、上位20から落ちた中身（種）"); fig.tight_layout()
    save(fig, "a3559_dropped_per_pile.png", SRC + "。5人・付け忘れ20%")

    # 図2：言い方の数ごとの内わけ
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); x = np.arange(3); ax = axes[0]
    for o_, k, st, lb in ((-.2, "true_pct", dict(fc="white", ec=INK, lw=1.2), "本当の上位20"), (.2, "seen_pct", dict(color=BLUE), "いちばん多い札の件数で並べた上位20")):
        ax.bar(x + o_, [r[k][0] for r in inn], width=.38, label=lb, **st)
        for i, r in enumerate(inn): ax.text(i + o_, r[k][2] + 1.2, lab(r[k][0]) + "%", ha="center", fontsize=9.5)
    ax.set_ylim(0, 80); ax.set_ylabel("上位20に占める割合（%）"); ax.set_title("上位20の顔ぶれ", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax = axes[1]
    for o_, k, st, lb in ((-.2, "dropped", dict(color=BLUE), "落ちた中身"), (.2, "came_in", dict(color=LIGHT), "代わりに入った中身")):
        ax.bar(x + o_, [r[k][0] for r in inn], width=.38, label=lb, **st)
        for i, r in enumerate(inn): ax.text(i + o_, r[k][2] + .1, kinds(r[k][0]), ha="center", fontsize=9.5)
    ax.set_ylim(0, 7.4); ax.set_ylabel("中身（種、200通りの平均）"); ax.set_title("落ちた中身と、代わりに入った中身", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in axes: ax.set_xticks(x, ["1通り", "3通り", "6通り"]); ax.set_xlabel("その中身の言い方の数")
    fig.suptitle("主な場では、言い方が割れた中身が落ち、言い方が1通りの中身が代わりに入る", y=1.0); fig.tight_layout(); save(fig, "a3559_who_drops.png", SRC + "。5人・付け忘れ20%。いちばん多い札の件数で並べた場合")

    # 図3：置き方を変える
    rows = setting_rows(m, rem, var); fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.2), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t, c in ((axes[0], "biggest", "いちばん多い札1つの件数で並べる", BLUE), (axes[1], "sum", "札を全部足した件数で並べる", ORANGE)):
        for yi, (nm, r_) in zip(y, rows):
            v = r_[k]; ax.barh(yi, v[0], height=.66, color=c if nm == "主な場" else GRAY); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=2); ax.text(v[2] + .2, yi, kinds(v[0]), va="center", fontsize=8.5)
        ax.set_xlim(0, 15); ax.set_xlabel("落ちた中身（20種のうち）"); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(y, [r_[0] for r_ in rows], fontsize=9); R = lambda c: plt.Rectangle((0, 0), 1, 1, fc=c)
    fig.legend([R(BLUE), R(ORANGE), R(GRAY)], ["主な場（いちばん多い札）", "主な場（札を全部足す）", "作り直し・置き方を変えた場"], loc="lower center", bbox_to_anchor=(.5, -.045), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3559_by_setting.png", SRC + "。作り直しは種 354901〜354905。黒い細い線は95%の幅", y=-.05)


if __name__ == "__main__":
    main()
