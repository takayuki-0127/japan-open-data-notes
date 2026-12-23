"""3498 見当の散らばりが人によって3倍まで違う20人で、前の10問の当たりで選んだ上位5人だけの見当は、20人全員の見当より、外れが小さくなるのか、大きくなるのか？（みんなの見当）

共通の場（場の種3489）の架空の見当を使う。散らばりは人の持ち物で、前の問いでも次の1問でも同じ。場面の種 3498 で、人ごとの散らばりと前の問いのずれを引く。
"""
import json
from common import *

REMAKES = (348901, 348902, 348903, 348904, 348905)


def band(v):
    return dict(zip(("mean", "low", "high"), mean_band(v)))


def rband(p, q):
    return dict(zip(("ratio", "low", "high"), ratio_band(p, q)))


def flat(prefix, d):
    return {prefix + "_" + k: v for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("%.6f" % r[k] if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def start_results():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(rows, key):
    """幅つきの図のための、平均と上下の長さ"""
    m = np.array([r[key + "_mean"] for r in rows]); lo = np.array([r[key + "_low"] for r in rows]); hi = np.array([r[key + "_high"] for r in rows])
    return m, np.array([m - lo, hi - m])


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SRC = "出典：作成者が置いた架空の見当の場（%s）"


P, TOP, ASKED = 20, 5, 10                # 人数、選ぶ人数、前に聞いた問いの数


def mm(g):
    return miss(middle(g))


def scene(seed=FIELD_SEED):
    """次の1問のずれ［人×回］、前の問いのずれ［問い×人×回］、人ごとの散らばりを決める乱数［人×回］"""
    k = 3498 + seed - FIELD_SEED
    return make_noise(seed)[0][:P], np.random.default_rng([k, 0]).standard_normal((50, P, RUNS), dtype=np.float32), np.random.default_rng([k, 1]).random((P, RUNS))


def row(name, f, sd, asked=ASKED, top=TOP, lean=0.):
    """前の asked 問で「見当と本当の数の差」の平均が小さい順に top 人を選び、次の1問で全員と比べる。lean：人ごとにいつも同じ向きのずれ（対数）"""
    own, past, _ = f; w = np.zeros((P, RUNS))
    for k in range(asked):
        w += np.abs(np.exp(lean + sd * past[k]) - 1)
    o = np.argsort(w, 0, kind="stable")[:top]; g = np.exp(lean + sd * own); s = np.broadcast_to(sd, g.shape); a, b = mm(np.take_along_axis(g, o, 0)), mm(g)
    low = np.argsort(s, 0, kind="stable")[:TOP]; rank = np.argsort(np.argsort(s, 0, kind="stable"), 0)
    r = {"name": name, "asked": asked, "top": top, **flat("top", band(a)), **flat("all", band(b)), **flat("gap", band(a - b)), **flat("times", rband(a, b)), "top_closer_pct": float(100 * (a < b).mean()),
         "any_five": float(mm(g[:TOP]).mean()), "smallest_five": float(mm(np.take_along_axis(g, low, 0)).mean()), "smallest_five_found": float((np.take_along_axis(rank, o, 0) < TOP).sum(0).mean()),
         "spread_picked": float(np.take_along_axis(s, o, 0).mean()), "spread_all": float(s.mean())}
    r["top_count"] = r.pop("top"); return r, a, b


def main():
    out = start_results(); f = scene(); u = f[2]; U = lambda lo, hi: lo + (hi - lo) * u; one = lambda *a, **k: row(*a, **k)[0]
    sd = U(.25, .75); r, a, b = row("0.25〜0.75", f, sd); out["main"] = r; g = np.exp(sd * f[0])
    out["any_five"] = band(mm(g[:TOP])); out["smallest_five"] = band(mm(np.take_along_axis(g, np.argsort(sd, 0, kind="stable")[:TOP], 0)))
    five = np.full((P, 1), .8); five[:5] = .1
    lay = [one("全員0.5", f, np.full((P, 1), .5)), one("0.4〜0.6", f, U(.4, .6)), r, one("0.1〜0.9", f, U(.1, .9)), one("0.1〜1.5", f, U(.1, 1.5)), one("0.05〜1.5", f, U(.05, 1.5)), one("5人が0.1、15人が0.8", f, five)]
    for q in (lay[0], lay[-1]):
        q["any_five"] = q["smallest_five"] = q["smallest_five_found"] = float("nan")   # 散らばりが同じ人がいて、小さい5人・でたらめな5人が番号で決まるため出さない
    always = np.where(np.arange(P)[:, None] < 12, np.log(1.6), 0.); lean = one("20人のうち12人がいつも1.6倍多め（散らばりは全員0.3）", f, np.full((P, 1), .3), lean=always)
    lean["any_five"] = lean["smallest_five"] = lean["smallest_five_found"] = float("nan")
    tops = [one("上位%d人" % t, f, sd, top=t) if t != TOP else r for t in (1, 3, 5, 8, 10, 15)]; asks = [one("前の%d問" % q, f, sd, asked=q) if q != ASKED else r for q in (1, 3, 10, 30, 50)]
    more = [one("0.1〜0.9で50問", f, U(.1, .9), asked=50), one("0.1〜1.5で50問", f, U(.1, 1.5), asked=50)]
    rem = []
    for s in REMAKES:
        h = scene(s); q = one("", h, .25 + .5 * h[2]); w = one("", h, .05 + 1.45 * h[2]); rem.append({"seed": s, "top": q["top_mean"], "all": q["all_mean"], "gap": q["gap_mean"], "times": q["times_ratio"], "gap_wide_0.05_1.5": w["gap_mean"]})
    out["remake"] = {k: [min(q[k] for q in rem), max(q[k] for q in rem)] for k in rem[0] if k != "seed"}
    out.update(by_spread=lay, always_high=lean, by_top=tops, by_asked=asks, more=more); out = json.loads(json.dumps(out).replace("NaN", "null"))
    finish(out, "a3498_main.json"); blank = lambda rows: [{k: ("" if v != v else v) for k, v in q.items()} for q in rows]
    wcsv(RES / "by_spread.csv", blank(lay + [lean])); wcsv(RES / "by_top_and_asked.csv", tops + asks + more); wcsv(RES / "remake.csv", rem)
    wcsv(DATA / "runs.csv", [{"run": i + 1, "miss_top5": float(a[i]), "miss_all20": float(b[i])} for i in range(2000)])

    # 図1：置き方で向きが逆になる
    src = SRC % "乱数の種 3489・3498"; rows = lay + [dict(lean, name="12人がいつも1.6倍多め\n（散らばりは全員0.3）")]
    fig, ax = plt.subplots(figsize=(9, 6.4)); y = np.arange(len(rows))[::-1]
    for k, c, d, l in (("top", BROWN, .19, "前の10問で選んだ上位5人"), ("all", BLUE, -.19, "20人全員")):
        m, e = err(rows, k); ax.barh(y + d, m, .36, color=c, xerr=e, error_kw=EB, label=l)
        for i, q in zip(y, rows):
            ax.text(q[k + "_high"] + .4, i + d, "%.2f" % round_half_up(q[k + "_mean"], 2), va="center", fontsize=9)
    for i, q in zip(y, rows):
        v = q["gap_mean"]; ax.text(41.5, i, ("差は0を\nまたぐ" if q["gap_low"] < 0 < q["gap_high"] else "5人の方が\n遠い" if v > 0 else "5人の方が\n近い"), va="center", ha="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([q["name"] + ("（主）" if q is r else "") for q in rows]); ax.set_xlim(0, 45); ax.set_xticks(range(0, 41, 10)); ax.set_xlabel("真ん中の値の外れ（%）"); ax.set_ylabel("人ごとの散らばり"); ax.legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(.88, .5))
    ax.set_title("選んだ5人と20人全員のどちらが近いかは、散らばりの差の置き方で逆になる"); save(fig, "a3498_by_spread.png", src + "。20,000回の平均。細い線は平均の確かさの幅（95%）", y=.03)

    # 図2：選ぶ人数と、前の問いの数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, rows, k, t in ((axes[0], tops, "top_count", "選ぶ人数（前の10問で選ぶ）"), (axes[1], asks, "asked", "前の問いの数（上位5人を選ぶ）")):
        m, e = err(rows, "top"); x = np.arange(len(rows)); ax.errorbar(x, m, e, color=BROWN, marker="o", lw=1.7, label="選んだ人だけ", **EB); ax.axhline(r["all_mean"], color=BLUE, lw=1.7, label="20人全員（%.2f%%）" % round_half_up(r["all_mean"], 2))
        for i, v in zip(x, m):
            ax.text(i + .06, v + .9, "%.2f" % round_half_up(v, 2), fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([str(q[k]) + ("人" if k == "top_count" else "問") for q in rows]); ax.set_xlim(-.3, len(rows) - .4); ax.set_ylim(0, 30); ax.set_xlabel(t); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    axes[0].set_ylabel("真ん中の値の外れ（%）"); fig.suptitle("散らばり0.25〜0.75の場では、数えたどの選び方も20人全員に届かない", y=1.0)
    save(fig, "a3498_top_and_asked.png", src + "。20,000回の平均。横の間隔は等しくない", y=-.03)

    # 図3：選ぶ効き目と人数
    fig, ax = plt.subplots(figsize=(8.6, 4)); b4 = [(out["any_five"], "でたらめな5人", dict(color="white", edgecolor=BROWN, lw=1.5)), ({k: r["top_" + k] for k in ("mean", "low", "high")}, "前の10問で選んだ上位5人", dict(color=BROWN)),
          (out["smallest_five"], "散らばりが本当に小さい5人\n（ふつうは分からない）", dict(color="white", edgecolor=BROWN, hatch="///", lw=1.2)), ({k: r["all_" + k] for k in ("mean", "low", "high")}, "20人全員", dict(color=BLUE))]
    for i, (q, n, st) in enumerate(b4):
        ax.barh(3 - i, q["mean"], .58, xerr=[[q["mean"] - q["low"]], [q["high"] - q["mean"]]], error_kw=EB, label=n.replace("\n", ""), **st); ax.text(q["high"] + .3, 3 - i, "%.2f%%" % round_half_up(q["mean"], 2), va="center", fontsize=10)
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([n for _, n, _ in b4]); ax.set_xlim(0, 24); ax.set_xlabel("真ん中の値の外れ（%）"); ax.set_title("選ぶ効き目はあるが、5人に減る分を取り戻せない（散らばり0.25〜0.75）", fontsize=12)
    save(fig, "a3498_pick_effect.png", src + "。20,000回の平均。細い線は平均の確かさの幅（95%）", y=-.05)
    print(json.dumps({k: out[k] for k in ("main", "any_five", "smallest_five", "remake")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
