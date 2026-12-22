"""2991 底の数で器の数を見込むのと、ふちの長さの合計を1周で割って見込むのとで、残る割合10%のときの見込みの振れは何割違うのか？（かけらの数）

共通の場（場の種2985）の2,000回で、底とふちの見込み（どちらも残る割合で割り戻す）の標準偏差を比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の器のかけら（記事2991、乱数の種 2985）"


def band(v):
    """回ごとの値：平均、平均の幅（±1.96×標準偏差÷√回数）、1回の振れ（10%点〜90%点）"""
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi, "q10": float(q_inv(v, .1)), "q90": float(q_inv(v, .9))}


def pct(v):
    """回ごとの当てはまる・当てはまらないから、割合（%）と幅。幅は0〜100で止める"""
    m, lo, hi = mean_band(100. * np.asarray(v))
    return {"mean": m, "lo": max(0., lo), "hi": min(100., hi)}


def rband(fn, *cols):
    """平均どうしの割り算と、回を束にした引き直しの幅"""
    m, lo, hi = boot_band(fn, *cols)
    return {"mean": m, "lo": lo, "hi": hi}


def flat(**cols):
    """幅つきの値を、csv の1行に平らに並べる"""
    r = {}
    for k, b in cols.items():
        r.update({f"{k}_{z}": b[z] for z in ("mean", "lo", "hi")} if isinstance(b, dict) else {k: b})
    return r


def wcsv(folder, name, rows):
    ks = list(rows[0])
    with open(folder / name, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def err(bs):
    """誤差の線の長さ（下・上）"""
    return [[b["mean"] - b["lo"] for b in bs], [b["hi"] - b["mean"] for b in bs]]


def r2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def finish(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


# ---- 場を250回ずつに分けて作る（メモリを抑える） ----
def field_parts(seed=FIELD_SEED, runs=RUNS, split=1, rim_share=RIM_SHARE, shape=SHAPE, step=250):
    """共通の場と同じ順に乱数を引き、step 回分ずつ返す。つなげると make_field と同じ場になる（片の広さは使わないので返さない）"""
    kind = np.repeat(np.arange(len(COUNTS)), COUNTS); lo, hi = np.array(N_LO)[kind], np.array(N_HI)[kind]
    gv, gw, gu = (np.random.default_rng([seed, j]) for j in (0, 1, 2))
    m = max(N_HI) * split; i = np.arange(m)
    for a in range(0, runs, step):
        s = min(step, runs - a)
        n = (lo + np.floor(gv.random((s, len(kind))) * (hi - lo + 1)).astype(np.int64)) * split
        w = gw.standard_gamma(shape, (s, len(kind), m)); u = gu.random((s, len(kind), m))
        real = i < n[:, :, None]; u = np.where(real, u, 2.0)
        k = np.maximum(2, np.floor(rim_share * (n - 1) + 0.5 + 1e-9).astype(np.int64))
        rim = np.where(real & (i >= 1) & (i <= k[:, :, None]), w, 0.0); rim /= rim.sum(2, keepdims=True)
        yield {"kind": kind, "n": n, "rim": rim, "u": u}


def gather(fn, **kw):
    """分けて作った場ごとに fn で回ごとの値を出し、つなげる"""
    rs = [fn(F) for F in field_parts(**kw)]
    return {k: np.concatenate([r[k] for r in rs]) for k in rs[0]}


def parts_check():
    """分けて作った場が、共通の場の作り方と1つも違わないことを、200回分で確かめる"""
    rows = []
    for kw in (dict(), dict(split=2), dict(split=3), dict(shape=1.), dict(shape=10., split=2), dict(rim_share=.3)):
        A = make_field(runs=200, **kw); P = list(field_parts(runs=200, step=60, **kw))
        B = {x: np.concatenate([q[x] for q in P]) for x in ("n", "rim", "u")}
        same = all(np.array_equal(A[x], B[x]) for x in B)
        for p in KEEPS:
            k = keep_even(A, p); same &= bool(np.array_equal(count_linked(k), np.concatenate([count_linked(keep_even(q, p)) for q in P])))
            same &= bool(np.array_equal(sum_rim(A, k), np.concatenate([sum_rim(q, keep_even(q, p)) for q in P])))
        assert same
        rows.append({"setting": kw, "runs": 200, "same": same})
    return rows


def key(p):
    return f"p{round(100 * p)}"


def sd(v):
    return float(np.std(v, ddof=1))


def spread(x, y, reps=2000):
    """底の見込み x とふちの見込み y の標準偏差（個）と、ふちの方が何%小さいか。幅は回を束にした引き直し（2,000回、種1）"""
    g = np.random.default_rng(1); r = np.empty((reps, 3))
    for i in range(reps):
        j = g.integers(0, len(x), len(x)); a, c = sd(x[j]), sd(y[j]); r[i] = a, c, 100 * (1 - c / a)
    m = (sd(x), sd(y), 100 * (1 - sd(y) / sd(x)))
    return {n: {"mean": float(m[i]), "lo": float(np.quantile(r[:, i], .025)), "hi": float(np.quantile(r[:, i], .975))} for i, n in enumerate(("sd_base", "sd_rim", "less_pct"))}


def estimates(F):
    """残る割合ごとの、底とふちの見込み（残る割合で割り戻す）と、ふちの長さの2乗の合計"""
    r = {"rim2": (F["rim"] ** 2).sum((1, 2))}
    for p in KEEPS:
        k = keep_even(F, p); r[f"{key(p)}_base"], r[f"{key(p)}_rim"] = count_base(k) / p, sum_rim(F, k) / p
        if p == .1:
            for st in (.05, .1): r[f"p10_rim_step{round(100 * st)}"] = (np.floor(F["rim"] / st + .5) * st * k).sum((1, 2)) / p
    return r


def f_sd(p, rim2):
    """式：底とふちの見込みの標準偏差"""
    b, r = (200 * p * (1 - p)) ** .5 / p, (p * (1 - p) * rim2.mean()) ** .5 / p
    return {"sd_base": float(b), "sd_rim": float(r), "less_pct": float(100 * (1 - r / b))}


def uneven(shape, k):
    """器ごと・場所ごとに残る割合が5%か15%（半々）のとき。見込みは10%で割り戻す"""
    q = .1 * np.random.default_rng([2991, k]).choice([.5, 1.5], shape); a, r = 0, []
    for F in field_parts():
        s = len(F["u"]); z = F["u"] < q[a:a + s]; a += s; r.append((count_base(z) / .1, sum_rim(F, z) / .1))
    return [np.concatenate(v) for v in zip(*r)]


def main():
    out = {"field_check": checked(), "parts_check": parts_check()}
    A = gather(estimates); M = {}
    for p in KEEPS:
        x, y = A[f"{key(p)}_base"], A[f"{key(p)}_rim"]
        M[key(p)] = {"mean_base": band(x), "mean_rim": band(y), **spread(x, y), "formula": f_sd(p, A["rim2"]),
                     "off50_base_pct": pct(np.abs(x - 200) > 50 + 1e-9), "off50_rim_pct": pct(np.abs(y - 200) > 50)}
    out["main"] = M

    x = A["p10_base"]; sets = [{"setting": "主な場（残る10%）", **flat(**{k: M["p10"][k] for k in ("sd_base", "sd_rim", "less_pct")}), "formula_less_pct": M["p10"]["formula"]["less_pct"]}]
    def add(nm, a, b, f=None): sets.append({"setting": nm, **flat(**spread(a, b)), "formula_less_pct": f if f is not None else ""})
    for st in (5, 10): add(f"ふちを{st}%きざみで読む", x, A[f"p10_rim_step{st}"])
    for nm, kw in (("片の数が2倍", dict(split=2)), ("ふちの付く片が3割", dict(rim_share=.3)), ("片の広さのばらつき大", dict(shape=1.))):
        G = gather(estimates, **kw); add(nm, G["p10_base"], G["p10_rim"], f_sd(.1, G["rim2"])["less_pct"])
    add("器ごとに残る割合が5%か15%", *uneven((RUNS, 200, 1), 5))
    a, b = uneven((RUNS, 1, 1), 6); add("場所ごとに残る割合が5%か15%", a, b)
    wcsv(RES, "by_setting.csv", sets); out["by_setting"] = sets
    out["place_uneven"] = {"mean_base": band(a), "mean_rim": band(b), "off50_base_pct": pct(np.abs(a - 200) > 50 + 1e-9), "off50_rim_pct": pct(np.abs(b - 200) > 50)}
    out["read_step10_mean"] = band(A["p10_rim_step10"]); out["read_step5_mean"] = band(A["p10_rim_step5"])

    # ---- 場の作り直し（この記事の5通りと、企画の12本で共通に試した3通り） ----
    remade = []
    for s in (*range(299101, 299106), 298501, 298502, 298503):
        G = gather(estimates, seed=s); r = spread(G["p10_base"], G["p10_rim"])
        remade.append({"seed": s, **flat(**r), "formula_less_pct": f_sd(.1, G["rim2"])["less_pct"]})
    wcsv(RES, "remade_fields.csv", remade); out["remade_fields"] = remade
    v = [r["less_pct_mean"] for r in remade]; out["remade_less_pct"] = {"min": min(v), "max": max(v), "mean": float(np.mean(v)), "min_own5": min(v[:5]), "max_own5": max(v[:5])}
    wcsv(DATA, "runs_keep10.csv", [{"run": i + 1, "base_estimate": float(a), "rim_estimate": float(b)} for i, (a, b) in enumerate(zip(x, A["p10_rim"]))])
    finish(out, "a2991_main.json")

    # ---- 図 ----
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, sharey=True); bins = np.arange(45, 366, 10); P = M["p10"]
    for ax, v, c, lb, n in ((axs[0], x, ORANGE, "底の数からの見込み", "sd_base"), (axs[1], A["p10_rim"], GREEN, "ふちの長さの合計からの見込み", "sd_rim")):
        ax.hist(v, bins=bins, color=c, edgecolor="white", lw=.5, label=lb); ax.axvline(200, color=GRAY, lw=2, label="本当の数（200個）")
        for t in (150, 250): ax.axvline(t, color=INK, lw=1, ls=":", label="200個から50個の線" if t == 150 else None)
        ax.set_ylabel("回数"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.text(.02, .85, f"標準偏差 {r2(P[n]['mean'], 1)}個", transform=ax.transAxes, fontsize=11)
    axs[1].set_xlabel("見込んだ器の数（個）"); axs[0].set_title("真ん中はどちらも200個あたりで、ふちからの見込みの方が散らばりが狭い"); fig.tight_layout()
    save(fig, "a2991_two_spreads.png", SRC + "。残る割合10%、2,000回。10個ごとに数えた")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for dx, n, c, lb in ((-.2, "sd_base", ORANGE, "底の数から"), (.2, "sd_rim", GREEN, "ふちの長さの合計から")):
        bs = [M[key(p)][n] for p in KEEPS]; X = np.arange(3) + dx
        ax.bar(X, [b["mean"] for b in bs], .38, color=c, label=lb); ax.errorbar(X, [b["mean"] for b in bs], err(bs), fmt="none", ecolor=INK, lw=1.2, capsize=3)
        ax.plot(X + .1, [M[key(p)]["formula"][n] for p in KEEPS], ls="none", marker="D", ms=7, mfc=GRAY, mec="white", label="式の値" if dx > 0 else None, zorder=5)
        for a, b in zip(X, bs): ax.text(a, b["hi"] + 1, r2(b["mean"], 1), ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["残る10%", "残る30%", "残る60%"]); ax.set_ylim(0, 52); ax.set_ylabel("見込みの標準偏差（個）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("残る割合が低いほど、どちらの見込みも大きく振れる")
    save(fig, "a2991_by_keep.png", SRC + "。2,000回の標準偏差。黒い線は幅")

    fig, ax = plt.subplots(figsize=(8.4, 6)); ys, lab = [], []; y = 0
    for r in sets:
        ax.barh(y, r["less_pct_mean"], .62, color=GREEN); ax.errorbar(r["less_pct_mean"], y, xerr=[[r["less_pct_mean"] - r["less_pct_lo"]], [r["less_pct_hi"] - r["less_pct_mean"]]], fmt="none", ecolor=INK, lw=1.2, capsize=3)
        ax.text(r["less_pct_hi"] + .8, y, r2(r["less_pct_mean"], 1), va="center", fontsize=10, zorder=6, bbox=dict(fc="white", ec="none", pad=1)); ys.append(y); lab.append(r["setting"]); y += 1
    y += .3
    for i, r in enumerate(remade):
        ax.barh(y, r["less_pct_mean"], .62, color="white", edgecolor=GREEN, hatch="///"); ax.errorbar(r["less_pct_mean"], y, xerr=[[r["less_pct_mean"] - r["less_pct_lo"]], [r["less_pct_hi"] - r["less_pct_mean"]]], fmt="none", ecolor=INK, lw=1.2, capsize=3)
        ax.text(r["less_pct_hi"] + .8, y, r2(r["less_pct_mean"], 1), va="center", fontsize=10, zorder=6, bbox=dict(fc="white", ec="none", pad=1)); ys.append(y); lab.append(f"主な場の作り直し {i + 1}"); y += 1
    f = M["p10"]["formula"]["less_pct"]; ax.axvline(f, color=GRAY, lw=2); ax.text(f, -.75, f"主な場の式 {r2(f, 1)}%", ha="center", fontsize=9.5, zorder=6, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks(ys); ax.set_yticklabels(lab, fontsize=9.5); ax.set_ylim(y - .4, -1.1); ax.set_xlim(0, 66); ax.set_xlabel("ふちからの見込みの標準偏差が、底からより何%小さいか")
    fig.suptitle("主な場は作り直しで3割台前半から4割近く。置き方でも変わる", y=.94, fontsize=13)
    save(fig, "a2991_by_setting.png", SRC + "。残る割合10%。黒い線は幅。斜線は乱数の種を変えた場")


if __name__ == "__main__":
    main()
