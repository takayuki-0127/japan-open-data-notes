"""3536 言い方が2つある用語と4つある用語とで、5人で書いたときにゆれる割合は何ポイント違い、
いちばん多い言い方でない所の割合は何ポイント違うのか？（用語のゆれ）

共通の場（場の種3525）の出る回数と、好みを引く乱数をそのまま使い、用語の言い方の好まれる割合だけを置きかえて比べる。
"""
import json
from common import *

REMAKE = [352501, 352502, 352503, 352504, 352505]      # 場を作り直す種
VARIANTS = [                                           # 置き方を1つだけ変えた場
    ("出やすさの偏りなし", dict(skew=0.0)), ("出やすさの偏りを弱く（−0.7乗）", dict(skew=0.7)),
    ("好まれる割合を全部50%", dict(low=.5, high=.5)), ("好まれる割合を80〜95%", dict(low=.8, high=.95)),
    ("1人1用語 平均1回", dict(per=250)), ("1人1用語 平均10回", dict(per=2500)), ("用語の3割で書き手の癖", dict(habit=.3))]
SRC = "出典：作成者が置いた架空の文書200通り（乱数の種 3525）"


def pct(t, minus=0.0):
    """比と幅を%に直す"""
    return tuple(100 * (i - minus) for i in t)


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


def spread(rows, keys):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return {k: [float(min(r[k][0] for r in rows)), float(max(r[k][0] for r in rows))] for k in keys}


def start():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def lab(v, nd):
    """図の数字：計算の端数（小数10桁より下）を落としてから四捨五入する"""
    return round_half_up(round(float(v), 10), nd)


def err(t):
    """平均からの、幅の下と上の長さ"""
    return [[t[0] - t[1]], [t[2] - t[0]]]


def shares(q):
    """好まれる割合の置き方。q：共通の場の割合［文書×用語×4つ］"""
    top = q[..., 0]
    return {"four": q, "two_ratio": q[..., :2] / q[..., :2].sum(-1, keepdims=True), "two_same_top": np.stack([top, 1 - top], -1),
            "four_equal": np.full(q.shape, .25), "two_equal": np.full(q.shape[:2] + (2,), .5)}


def write(u, share, seed, writers=5):
    return count_forms(u, written({"uses": u, "fav": make_favorite(share, seed)}, writers))


def compare(f, seed, writers=5):
    s = shares(f["share"]); c = {k: write(f["uses"], v, seed, writers) for k, v in s.items()}; d = {}
    for k in c: d[k + "_waver"] = mean_band(waver_pct(c[k])); d[k + "_fix"] = mean_band(fix_pct(c[k]))
    for n, a, b in (("ratio", "four", "two_ratio"), ("same_top", "four", "two_same_top"), ("equal", "four_equal", "two_equal")):
        d[f"diff_{n}_waver"] = mean_band(waver_pct(c[a]) - waver_pct(c[b])); d[f"diff_{n}_fix"] = mean_band(fix_pct(c[a]) - fix_pct(c[b]))
    return d


def formula(kind, writers=5):
    """ゆれた用語の割合の式の値（%）。1つの言い方しか出ない割合を書き手の掛け算で出し、用語と好まれる割合で平均する"""
    q = TOP_LOW + (TOP_HIGH - TOP_LOW) * (np.arange(2000) + .5) / 2000
    p = shares(np.stack([q] + [(1 - q) * r for r in REST], -1)[None])[kind][0]
    lam = PER_CHAPTER * CHAPTERS / writers * term_weight()[:, None]; a = 1 - np.exp(-lam); none = np.exp(-lam * writers)
    return float(100 * (1 - none - sum((1 - a + a * p[:, k]) ** writers - none for k in range(p.shape[1]))).mean())


def main():
    out = start(); f = make_field(); m = compare(f, FIELD_SEED); out["main"] = m
    out["formula_waver"] = {k: formula(k) for k in ("four", "two_ratio", "two_same_top", "four_equal", "two_equal")}
    # 4つと2つ（比を保つ）の差を、言い方をまとめる分と、いちばん好まれる割合が上がる分に分ける（この順に変えた場合）
    out["split"] = {k: {"merge_forms": m[f"diff_same_top_{k}"][0], "raise_top_share": m[f"two_same_top_{k}"][0] - m[f"two_ratio_{k}"][0]} for k in ("waver", "fix")}
    out["mean_top_share_pct"] = {k: float(100 * v[..., 0].mean()) for k, v in shares(f["share"]).items()}
    people = [{"writers": w, **(m if w == 5 else compare(f, FIELD_SEED, w))} for w in (2, 5, 10)]; out["writers"] = people; wcsv(RES / "writers.csv", people)
    # いちばん好まれる割合を全部の用語で同じにして、少しずつ変える
    sweep = []
    for t in (50, 60, 70, 80, 90, 95):
        p = t / 100; four = np.broadcast_to([p] + [(1 - p) * r for r in REST], (DOCS, TERMS, 4)); two = np.broadcast_to([p, 1 - p], (DOCS, TERMS, 2))
        a, b = write(f["uses"], four, FIELD_SEED), write(f["uses"], two, FIELD_SEED)
        sweep.append({"top_share_pct": t, "four_waver": mean_band(waver_pct(a)), "two_waver": mean_band(waver_pct(b)), "four_fix": mean_band(fix_pct(a)), "two_fix": mean_band(fix_pct(b)),
                      "diff_waver": mean_band(waver_pct(a) - waver_pct(b)), "diff_fix": mean_band(fix_pct(a) - fix_pct(b))})
    out["by_top_share"] = sweep; wcsv(DATA / "by_top_share.csv", sweep)
    # 書き手の癖の場は、2つの用語に当てはめられないので流さない
    var = [{"variant": n, **compare(make_field(**kw), FIELD_SEED)} for n, kw in VARIANTS if "habit" not in kw]; out["variants"] = var; wcsv(RES / "variants.csv", var)
    rem = [{"seed": s, **compare(make_field(s), s)} for s in REMAKE]; wcsv(RES / "remake.csv", rem); out["remake_range"] = spread(rem, [k for k in rem[0] if k != "seed"])
    finish(out, "a3536_main.json")

    # 図1：4つと、2つの置き方2通り
    kinds = (("four", BLUE, "4つ\n（主な場）"), ("two_ratio", ORANGE, "2つ\n（残る2つの比は同じ）"), ("two_same_top", BROWN, "2つ（いちばん好まれる\n割合は同じ）"))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, k, t, yl, top in ((axes[0], "waver", "ゆれた用語の割合", "割合（%、用語の数で割る）", 62), (axes[1], "fix", "いちばん多い言い方でない所の割合", "割合（%、延べ回数で割る）", 31)):
        for i, (n, col, lb) in enumerate(kinds):
            v = m[f"{n}_{k}"]; ax.bar(i, v[0], width=.6, color=col); ax.errorbar(i, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
            tx = f"{lab(v[0], 1)}%"
            if i: tx += f"\n（−{lab(m[('diff_ratio_', 'diff_same_top_')[i - 1] + k][0], 1)}ポイント）"
            ax.text(i, v[2] + top * .012, tx, ha="center", va="bottom", fontsize=9.5)
        ax.set_xticks(range(3), [i[2] for i in kinds], fontsize=9); ax.set_ylim(0, top); ax.set_title(t, fontsize=12); ax.set_ylabel(yl)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE, BROWN)], ["言い方4つ", "2つ：好まれない2つをなくし、比を保つ", "2つ：いちばん好まれる割合を4つと同じにする"], loc="lower center", bbox_to_anchor=(.5, -.07), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("4つと2つの差は、いちばん好まれる割合を同じにすると大きく縮む", y=1.0); fig.tight_layout()
    save(fig, "a3536_four_and_two.png", SRC + "。書き手5人・20章。黒い細い線は95%の幅。（　）は4つとの差。左右で縦軸の目盛りが違う", y=-.09)

    # 図2：いちばん好まれる割合を変える
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); x = [r["top_share_pct"] for r in sweep]
    for ax, k, t, top in ((axes[0], "waver", "ゆれた用語の割合", 85), (axes[1], "fix", "いちばん多い言い方でない所の割合", 62)):
        ax.plot(x, [r["four_" + k][0] for r in sweep], "-", color=BLUE, marker="o", label="言い方4つ"); ax.plot(x, [r["two_" + k][0] for r in sweep], "--", color=BROWN, marker="s", mfc="white", mew=1.6, label="言い方2つ")
        ax.plot(25, m["four_equal_" + k][0], "D", color=BLUE, ms=8, label="4つが25%ずつ")
        ax.set_xlim(20, 98); ax.set_ylim(0, top); ax.set_xticks([25] + x); ax.set_xlabel("いちばん好まれる言い方の割合（%、全部の用語で同じ）"); ax.set_ylabel("割合（%）"); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9)
    fig.suptitle("いちばん好まれる割合が高いほど、4つと2つの差は縮む", y=1.0); fig.tight_layout()
    save(fig, "a3536_by_top_share.png", SRC + "。書き手5人・20章。2つの50%は、半々の場。左右で縦軸の目盛りが違う")

    # 図3：置き方を変える
    rows = [("主な場", m)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(rem)] + [(r["variant"], r) for r in var] + [("書き手2人", people[0]), ("書き手10人", people[2])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.2), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t in ((axes[0], "waver", "ゆれた用語の割合の差"), (axes[1], "fix", "いちばん多い言い方でない所の割合の差")):
        for yi, (n, r) in zip(y, rows):
            for o, q, col in ((.19, "ratio", ORANGE), (-.19, "same_top", BROWN)):
                v = r[f"diff_{q}_{k}"]; ax.barh(yi + o, v[0], color=col, alpha=1 if n == "主な場" else .5, height=.36); ax.errorbar(v[0], yi + o, xerr=err(v), color=INK, lw=.9, capsize=1.5)
                ax.text(v[2] + .25, yi + o, f"{lab(v[0], 2):.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 22); ax.set_xlabel("4つ−2つ（ポイント）"); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (ORANGE, BROWN)], ["2つ：残る2つの比は同じ", "2つ：いちばん好まれる割合は同じ"], loc="lower center", bbox_to_anchor=(.5, -.045), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3536_by_setting.png", SRC + "。濃い棒が主な場、薄い棒が作り直し（種 352501〜352505）と置き方を変えた場。黒い線は95%の幅", y=-.05)


if __name__ == "__main__":
    main()
