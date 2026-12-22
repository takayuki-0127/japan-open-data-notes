"""2863 探す回数の平均で並べ方を比べるのと、10番より後ろまで探した回数の割合で比べるのとで、良い並べ方は入れかわるのか？（前に戻す並べ方）

落ち着いた後は共通の場（種2853）、始めの時期は種2863の1,000回。間の向きは種を変えた3通りでも見る。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, RUNS, USES, SETTLED, save, make_field, run_rule, Shelf, shares, shares_two_level, mean_band,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NAME = {"front": "前へ戻す", "swap": "1つ前と入れかえる", "count": "使った回数の順"}
SRC = "出典：作成者が置いた架空の場（物100・使う回数100,000回を100回。乱数の種 2853）"


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")


SEED = 2863
EVERY = 50
LIMS = (5, 10, 20)


def early(p, T, seed, R=1000):
    """始めの並びから T 回使う。50回ごとに、今の並びで次の1回を探す回数の見込みと、5・10・20番より後ろまで探す見込みの割合（時点×回）。
    実際の探す回数（使う順×回）も返す"""
    F = make_field(p=p, seed=seed, runs=R, uses=T); E = {}; A = {}
    for r in ("front", "swap"):
        s = Shelf(F["pos0"], r); e = {"mean": [], **{w: [] for w in LIMS}}; a = np.empty((T, R), np.int16)
        for t in range(T):
            if t % EVERY == 0:
                e["mean"].append(((s.pos + 1.0) * p).sum(1))
                for w in LIMS:
                    e[w].append(((s.pos >= w) * p).sum(1) * 100)
            a[t] = s.use(F["x"][t])[0]
        E[r] = {k: np.array(v) for k, v in e.items()}; A[r] = a
    return E, A


def cross(d):
    """差 d（時点×回、1つ前と入れかえる−前へ戻す）の平均が、最後に正から0以下になる時点と、回を引き直した500回の幅"""
    def one(v):
        w = np.where(v > 0)[0]
        return int((w[-1] + 1) * EVERY) if len(w) else 0
    g = np.random.default_rng(2); R = d.shape[1]; b = [one(d[:, g.integers(0, R, R)].mean(1)) for _ in range(500)]
    return {"at": one(d.mean(1)), "lo": int(np.quantile(b, .025)), "hi": int(np.quantile(b, .975))}


def between(A, lo, hi):
    """lo+1〜hi 回目の実際の探す回数を2つの物差しで比べる"""
    f, s = (A[r][lo:hi] for r in ("front", "swap")); mf, ms = f.mean(0), s.mean(0); qf, qs = (f > 10).mean(0) * 100, (s > 10).mean(0) * 100
    return {"from": lo + 1, "to": hi, "mean": {"front": band(mf), "swap": band(ms), "swap_minus_front": band(ms - mf)},
            "beyond10_pct": {"front": band(qf), "swap": band(qs), "swap_minus_front": band(qs - qf)}}


def main():
    t0 = time.time(); out = start()

    # ---- 落ち着いた後（共通の場） ----
    F = make_field(); out["settled"] = {}
    for r in NAME:
        k = run_rule(F, r)[SETTLED:]; out["settled"][r] = {"mean": band(k.mean(0)), "beyond10_pct": band((k > 10).mean(0) * 100)}
    del F, k; print("settled", round(time.time() - t0, 1))

    # ---- でたらめな並びから（種2863、1,000回） ----
    out["early"] = {}; keep = None; rows = []
    for sh, T in ((.6, 10_000), (.3, 10_000), (.9, 10_000)):
        E, A = early(shares(100, sh), T, SEED); D = {k: E["swap"][k] - E["front"][k] for k in E["front"]}
        d = {"cross_mean": cross(D["mean"]), "cross_beyond": {w: cross(D[w]) for w in LIMS}}
        a, b = d["cross_beyond"][10]["at"], d["cross_mean"]["at"]; d["between"] = between(A, a, b); out["early"][sh] = d
        rows += [(sh, "平均", *d["cross_mean"].values())] + [(sh, f"{w}番より後ろの割合", *d["cross_beyond"][w].values()) for w in LIMS]
        if sh == .6:
            keep = E; span = (a, b)
        del A; print("early", sh, round(time.time() - t0, 1))
    wcsv(RES / "cross_points.csv", ["top10pct_share", "measure", "at", "lo", "hi"], rows)

    # ---- 種を変えた確かめ：間は主な場で決めたまま、別の乱数の1,000回で向きを見る ----
    out["other_seed"] = {}
    for s in (286301, 286302, 286303):
        E, A = early(shares(), 3_000, s); D = {k: E["swap"][k] - E["front"][k] for k in E["front"]}
        v = between(A, *span); out["other_seed"][s] = {"cross_mean": cross(D["mean"]), "cross_beyond10": cross(D[10]), **v}
        dm = (A["swap"][span[0]:span[1]].astype(int) - A["front"][span[0]:span[1]]).mean(0)
        dq = ((A["swap"][span[0]:span[1]] > 10).astype(int) - (A["front"][span[0]:span[1]] > 10)).mean(0)
        out["other_seed"][s]["runs_both_directions_pct"] = float(((dm > 0) & (dq < 0)).mean() * 100)
        print("seed", s, round(time.time() - t0, 1))
    n = len(keep["front"]["mean"]); t = np.arange(n) * EVERY
    out["at"] = {int(x): {r: {k: float(keep[r][k][x // EVERY].mean()) for k in ("mean", 10)} for r in ("front", "swap")} for x in (0, 500, 1000, 2000, 5000)}
    wcsv(DATA / "early_by_time.csv", ["uses", "front_mean", "swap_mean", "front_beyond10_pct", "swap_beyond10_pct"],
         [(int(t[j]), *(float(keep[r][k][j].mean()) for k in ("mean", 10) for r in ("front", "swap"))) for j in range(n)])
    dump("a2863_main.json", out)

    # ---- 図1：時期ごとの2つの物差し ----
    src = "出典：作成者が置いた架空の場（物100、始めの並びはでたらめ、1,000回の平均。乱数の種 2863）"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3)); o = out["early"][.6]
    for ax, k, tt, yl, x0 in ((axes[0], "mean", "平均で比べる", "探す回数の見込みの平均（番目）", o["cross_mean"]["at"]), (axes[1], 10, "10番より後ろの割合で比べる", "10番より後ろまで探す見込みの割合（%）", o["cross_beyond"][10]["at"])):
        ax.axvspan(*span, color="#f1efe8", lw=0)
        for r, col in (("front", BLUE), ("swap", ORANGE)):
            ax.plot(t, keep[r][k].mean(1), color=col, lw=2, label=NAME[r])
        ax.axvline(x0, color=INK, lw=1, ls="--"); top = ax.get_ylim()[1]; ax.set_ylim(0, top)
        ax.text(x0 + 60, top * .93, f"{x0:,}回で入れかわる", fontsize=9.5); ax.set_xlim(0, 4000); ax.set_xlabel("始めから使った回数"); ax.set_ylabel(yl); ax.set_title(tt); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.tight_layout(); save(fig, "a2863_by_time.png", src + "。色の帯は、2つの物差しで良い方が分かれる間")

    # ---- 図2：入れかわる間（偏り3通り） ----
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    for j, (sh, lab) in enumerate(((.3, "上位1割が3割"), (.6, "上位1割が6割（主）"), (.9, "上位1割が9割"))):
        d = out["early"][sh]; a, b = d["cross_beyond"][10]["at"], d["cross_mean"]["at"]; y = 2 - j
        ax.barh(y, a, color=BLUE, height=.5); ax.barh(y, b - a, left=a, color="#e2ddcd", height=.5); ax.barh(y, 7000 - b, left=b, color=ORANGE, height=.5)
        ax.text(a, y + .3, f"{a:,}", ha="center", va="bottom", fontsize=9); ax.text(b, y + .3, f"{b:,}", ha="center", va="bottom", fontsize=9)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(["上位1割が3割", "上位1割が6割（主）", "上位1割が9割"]); ax.set_xlim(0, 7000); ax.set_ylim(-.45, 2.6); ax.set_xlabel("始めから使った回数")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="どちらでも「前へ戻す」が少ない"), Patch(color="#e2ddcd", label="物差しで分かれる"), Patch(color=ORANGE, label="どちらでも「1つ前と入れかえる」が少ない")],
              frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(.42, -.2), columnspacing=1.2)
    ax.set_title("良い並べ方が物差しで分かれる間は、偏りで長さが変わる"); save(fig, "a2863_skews.png", src, y=-.14)

    # ---- 図3：落ち着いた後 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, k, yl, u in ((axes[0], "mean", "探す回数の平均（番目）", ""), (axes[1], "beyond10_pct", "10番より後ろまで探した割合（%）", "%")):
        v = [out["settled"][r][k]["mean"] for r in NAME]; ax.bar(range(3), v, color=(BLUE, ORANGE, GREEN), width=.6); ax.set_ylim(0, max(v) * 1.15)
        for i, z in enumerate(v):
            ax.text(i, z + max(v) * .015, f"{c.round_half_up(z, 4):.4f}{u}", ha="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["前へ戻す", "1つ前と\n入れかえる", "使った\n回数の順"]); ax.set_ylabel(yl)
    fig.suptitle("落ち着いた後は、どちらの物差しでも順は同じ"); fig.tight_layout()
    save(fig, "a2863_settled.png", SRC + "。50,001〜100,000回目")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
