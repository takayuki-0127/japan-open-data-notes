"""3535 1人で書いても使うたびに5%は別の言い方が出ると、ゆれる用語は何%になり、同じ癖を5人の文書に足すと、
ゆれる用語といちばん多い言い方でない所は何ポイントずつ増えるのか？（用語のゆれ）

共通の場（場の種3525）の20章。使う1回ごとに5%で、自分の好きな言い方でない3つから、みんなの好みの比で選ぶ（種3535）。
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


def slips(f, rate, seed, writers):
    """使うたびに rate の割合で、自分の好きな言い方でない言い方が出る（ほかの3つから、好まれる割合の比で）。言い方ごとの回数"""
    u = f["uses"]; form = written(f, writers); b = np.random.default_rng([seed, 0]).binomial(u, rate); c = count_forms(u - b, form)
    r = np.random.default_rng([seed, 1]); p = np.broadcast_to(f["share"][:, :, None, :], u.shape + (4,)).copy()
    np.put_along_axis(p, form[..., None].astype(int), 0, -1); p /= p.sum(-1, keepdims=True)
    left = b.copy(); room = np.ones(u.shape)
    for k in range(4):
        x = r.binomial(left, np.clip(np.where(room > 1e-12, p[..., k] / np.maximum(room, 1e-12), 0), 0, 1)) if k < 3 else left
        c[..., k] += x.sum(-1); left = left - x; room = room - p[..., k]
    return c


def formula(rate, writers):
    """ゆれた用語の割合の式の値（%）。「1つの言い方しか出ない割合」を書き手の掛け算で出し、用語と好まれる割合で平均する"""
    q = TOP_LOW + (TOP_HIGH - TOP_LOW) * (np.arange(400) + .5) / 400; p = np.stack([q] + [(1 - q) * r for r in REST])
    lam = PER_CHAPTER * CHAPTERS / writers * term_weight()[:, None]; none = np.exp(-lam * writers); res = 1 + 3 * none
    for k in range(4):      # k 番の言い方しか出ない割合：好きな言い方が j の書き手から、k 番でない言い方が1回も出ない
        one = sum(p[j] * np.exp(-lam * (rate if j == k else 1 - rate * p[k] / (1 - p[j]))) for j in range(4)); res = res - one ** writers
    return float(100 * res.mean())


def compare(f, rate, seed, writers, detail=False):
    c0 = count_forms(f["uses"], written(f, writers)); c = slips(f, rate, seed, writers)
    a0, a, b0, b = waver_pct(c0), waver_pct(c), fix_pct(c0), fix_pct(c)
    d = {"waver_before": mean_band(a0), "waver_after": mean_band(a), "waver_add": mean_band(a - a0),
         "fix_before": mean_band(b0), "fix_after": mean_band(b), "fix_add": mean_band(b - b0)}
    if detail:
        g0, g = wavering(c0), wavering(c)
        d["terms"] = {n: [float(100 * g0[:, i:j].mean()), float(100 * g[:, i:j].mean())] for n, i, j in (("top200", 0, 200), ("rest800", 200, 1000))}
        d["newly_wavering_among_not_yet_pct"] = float(100 * (g & ~g0).sum() / (~g0).sum()); d["lost_wavering_terms"] = int((g0 & ~g).sum())
    return d


def main():
    out = start(); f = make_field(); s = 3535; people = []
    for w in (1, 2, 5, 10):
        r = compare(f, .05, s, w, True); people.append({"writers": w, **{k: v for k, v in r.items() if isinstance(v, tuple)}}); out[f"writers_{w}"] = r
    wcsv(DATA / "by_writers.csv", people)
    out["formula"] = {str(w): {"before": formula_waver(w) if w > 1 else 0.0, "after": formula(.05, w)} for w in (1, 2, 5, 10)}
    one, five = out["writers_1"], out["writers_5"]
    rates = []
    for q in (.01, .02, .05, .1, .2):
        for w in (1, 5):
            r = {k: v for k, v in (out[f"writers_{w}"] if q == .05 else compare(f, q, s, w)).items() if isinstance(v, tuple)}
            rates.append({"rate_pct": 100 * q, "writers": w, **r, "formula_waver_after": formula(q, w)})
    out["rates"] = rates; wcsv(RES / "rates.csv", rates); del f
    var, rem = [], []
    for n, kw in VARIANTS:
        h = make_field(**kw); var += [{"variant": n, "writers": w, **compare(h, .05, s, w)} for w in (1, 5)]; del h
    for t in REMAKE:
        h = make_field(t); rem += [{"seed": t, "writers": w, **compare(h, .05, t + 100, w)} for w in (1, 5)]; del h
    out["variants"] = var; wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", rem)
    keys = ("waver_before", "waver_after", "waver_add", "fix_before", "fix_after", "fix_add")
    out["remake_range"] = {str(w): spread([r for r in rem if r["writers"] == w], keys) for w in (1, 5)}
    finish(out, "a3535_main.json")

    # 図1：足す前と足した後
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, k, t, yl, top in ((axes[0], "waver", "ゆれた用語の割合", "割合（%、用語の数で割る）", 72), (axes[1], "fix", "いちばん多い言い方でない所の割合", "割合（%、延べ回数で割る）", 36)):
        for i, r in enumerate((one, five)):
            for j, (m, col) in enumerate((("before", BLUE), ("after", ORANGE))):
                v = r[f"{k}_{m}"]; ax.bar(i + (j - .5) * .36, v[0], width=.33, color=col); ax.errorbar(i + (j - .5) * .36, v[0], yerr=err(v), color=INK, lw=1, capsize=3)
                ax.text(i + (j - .5) * .36, v[2] + top * .012, f"{lab(v[0], 1)}%", ha="center", fontsize=9.5)
            ax.text(i, r[f"{k}_after"][2] + top * .09, f"+{lab(r[k + '_add'][0], 1)}ポイント", ha="center", fontsize=9.5, color=ORANGE)
        ax.set_xticks((0, 1), ("1人で20章", "5人で20章")); ax.set_ylim(0, top); ax.set_title(t, fontsize=12); ax.set_ylabel(yl)
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE)], ["書き手の中ではゆれない", "使うたびに5%は別の言い方が出る"], loc="lower center", bbox_to_anchor=(.5, -.07), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("同じ5%の癖でも、ゆれた用語の増え方は1人の文書のほうが大きい", y=1.0); fig.tight_layout()
    save(fig, "a3535_before_after.png", SRC + "。5%の癖は種 3535。黒い細い線は95%の幅。左右で縦軸の目盛りが違う", y=-.09)

    # 図2：別の言い方が出る割合
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); x = [0, 1, 2, 5, 10, 20]
    for ax, k, t, top in ((axes[0], "waver", "ゆれた用語の割合", 80), (axes[1], "fix", "いちばん多い言い方でない所の割合", 45)):
        for w, mk, ls, lb in ((5, "o", "-", "5人で書く"), (1, "s", "--", "1人で書く")):
            r = [i for i in rates if i["writers"] == w]; y = [r[0][k + "_before"][0]] + [i[k + "_after"][0] for i in r]
            ax.plot(x, y, ls, color=ORANGE, marker=mk, ms=6, mfc=ORANGE if w == 5 else "white", mew=1.6, label=lb); ax.plot(0, y[0], mk, color=BLUE, ms=8, label="癖なし" if w == 5 else None)
            if k == "waver": ax.plot(x[1:], [i["formula_waver_after"] for i in r], ":", color=INK, lw=1.3, label="式の値" if w == 1 else None, zorder=4)
        ax.set_ylim(0, top); ax.set_xticks(x); ax.set_xlabel("使うたびに別の言い方が出る割合（%）"); ax.set_ylabel("割合（%）"); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="lower right" if k == "waver" else "upper left")
    fig.tight_layout(); save(fig, "a3535_by_rate.png", SRC + "。癖は種 3535。左右で縦軸の目盛りが違う")

    # 図3：足した分が置き方でどう動くか（5人の文書）
    rows = [("主な場", five)] + [(f"作り直し{i + 1}", r) for i, r in enumerate(r for r in rem if r["writers"] == 5)] + [(r["variant"], r) for r in var if r["writers"] == 5]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, k, t in ((axes[0], "waver_add", "ゆれた用語の割合の増え"), (axes[1], "fix_add", "いちばん多い言い方でない所の割合の増え")):
        for yi, (n, r) in zip(y, rows):
            v = r[k]; ax.barh(yi, v[0], color=ORANGE if n == "主な場" else GRAY, height=.62); ax.errorbar(v[0], yi, xerr=err(v), color=INK, lw=1, capsize=2); ax.text(v[2] + .25, yi, f"{lab(v[0], 2):.2f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 19); ax.set_xlabel("5%の癖を足した増え（ポイント）"); ax.set_title(t, fontsize=12)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=9)
    axes[1].legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (ORANGE, GRAY)], ["主な場（5人・20章）", "作り直し・置き方を変えた場"], frameon=False, fontsize=9, loc="center right")
    fig.tight_layout(); save(fig, "a3535_by_setting.png", SRC + "。癖は種 3535。作り直しは種 352501〜352505（癖は 352601〜352605）。黒い線は95%の幅", y=0)


if __name__ == "__main__":
    main()
