"""2782 4日の合計の平均が4打違う2人で、上手な方が上に来る大会は何%なのか、打数の散らばりが多い側に長いと何ポイント変わるのか？（打数の数え方）

共通の場の18の穴を、2人（上手な方 a＝0.50、もう1人 a＝0）が20,000大会×4日回る（乱数の種2782）。
4日の合計が少ない方を上（同じ合計は半分）と数え、差の平均と標準偏差が同じ左右対称の山の形としたときの割合と比べる。
穴ごとの打数の分布を足し合わせて（たたみ込み）合計の分布も出し、比べる穴の数を1・3・9・18・36・72と変える。
"""
import json
import time
from math import erf, sqrt, exp, pi
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2782）"
NO, N = 2782, 20000
LEAF = "#3aa07a"          # 図の緑
A_BETTER = 0.50
SIZES = (1, 3, 9, 18, 36, 72)
R = lambda x, n=4: c.round_half_up(x, n)
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
V = np.arange(c.MAX_STROKE + 1)


def pair(holes, a, seed, n=N):
    return c.play(holes, c.players_from([a, 0.0]), n, np.random.default_rng(seed))   # (大会, 日, 2人, 穴)


def hole_pmf(x):
    """穴ごとの打数の分布（大会と日をまとめる）。x：(大会, 日, 穴) → (18, 16)"""
    return np.stack([np.bincount(x[:, :, h].ravel(), minlength=len(V)) for h in range(18)]) / (x.shape[0] * x.shape[1])


def moments(v, p):
    m = (v * p).sum(); s = sqrt(((v - m) ** 2 * p).sum())
    return m, s, ((v - m) ** 3 * p).sum() / s ** 3, ((v - m) ** 4 * p).sum() / s ** 4 - 3


def conv_all(fs):
    t = np.array([1.0])
    for f in fs:
        t = np.convolve(t, f)
    return t


def compare_pmf(fa, fb):
    """上手な方の合計 A と、もう1人の合計 B の分布から、上に来る割合と左右対称の山とした割合を出す"""
    pd = np.convolve(fb, fa[::-1]); dv = np.arange(len(pd)) - (len(fa) - 1)          # 差＝B−A
    m, s, sk, ku = moments(dv, pd)
    p = pd[dv > 0].sum() + 0.5 * pd[dv == 0].sum()
    va, vb = np.arange(len(fa)), np.arange(len(fb))
    ma, sa, ska, _ = moments(va, fa); mb, sb, skb, _ = moments(vb, fb)
    # 片方だけを、平均と標準偏差が同じ左右対称の山の形に置きかえた割合
    one_a = sum(f * (1 - Phi((x - mb) / sb)) for x, f in zip(va, fa) if f > 0)       # 上手な方だけ右に長い
    one_b = sum(f * Phi((x - ma) / sa) for x, f in zip(vb, fb) if f > 0)             # もう1人だけ右に長い
    z = m / s
    sym = Phi(z); dens = exp(-z * z / 2) / sqrt(2 * pi)
    return {"mean_diff": m, "sd_diff": s, "p_pct": p * 100, "tie_pct": pd[dv == 0].sum() * 100, "sym_pct": sym * 100,
            "gap_points": (p - sym) * 100, "skew_better": ska, "skew_other": skb, "skew_diff": sk, "kurt_diff": ku,
            "skew_term_points": sk / 6 * (z * z - 1) * dens * 100,          # ゆがみの分の目安（展開の式の1つ目の項）
            "peak_term_points": ku / 24 * (3 * z - z ** 3) * dens * 100,     # 山のとがりの分の目安（同じ式の2つ目の項）
            "only_better_skewed_points": (one_a - sym) * 100, "only_other_skewed_points": (one_b - sym) * 100}


def by_size(PA, PB, k):
    """k 個の穴の合計で比べる。18以下は穴の順に k 個ずつの区切り全部の平均、36・72は2日分・4日分"""
    if k <= 18:
        blocks = [list(range(i, i + k)) for i in range(0, 18, k)]
    else:
        blocks = [list(range(18)) * (k // 18)]
    rs = [compare_pmf(conv_all(PA[b]), conv_all(PB[b])) for b in blocks]
    return {"holes": k, "blocks": len(blocks), **{q: float(np.mean([r[q] for r in rs])) for q in rs[0]}}


def direct(S, k):
    """2万大会をそのまま数える（18以下は4日の区切り全部、36は1〜2日目と3〜4日目）"""
    n = S.shape[0]
    x = S.transpose(0, 2, 1, 3).reshape(n, 2, 72)
    t = x.reshape(n, 2, 72 // k, k).sum(-1)
    d = t[:, 1].astype(int) - t[:, 0]
    score = (d > 0) + 0.5 * (d == 0)
    p = score.mean()
    se = score.mean(axis=1).std() / sqrt(n)          # 大会ごとの割合の散らばりから出した揺れ
    return {"direct_p_pct": p * 100, "direct_se_points": se * 100, "direct_sym_pct": Phi(d.mean() / d.std()) * 100}


def rr(d):
    return {k: (R(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    holes, _, _ = c.make_field()
    par = holes["par"]
    # 平均の差が4打になる a を読む
    grid, S = {}, None
    for a in (0.45, 0.50, 0.55, 0.60):
        s = pair(holes, a, NO)
        t = s.sum(axis=(1, 3))
        grid[a] = float(t[:, 1].mean() - t[:, 0].mean())
        if a == A_BETTER:
            S = s
        del s, t
    xs = sorted(grid)
    a_read = float(np.interp(4.0, [grid[x] for x in xs], xs))
    out["choose_a"] = {"grid_mean_diff": {str(k): R(v) for k, v in grid.items()}, "a_read": R(a_read), "a_used": round(a_read, 2)}
    assert round(a_read, 2) == A_BETTER
    print("grid", round(time.time() - t0, 1))

    # 主：4日の合計をそのまま数える
    tot = S.sum(axis=(1, 3)).astype(int)
    A, B = tot[:, 0], tot[:, 1]; D = B - A
    p = (D > 0).mean() + 0.5 * (D == 0).mean(); sym = Phi(D.mean() / D.std())
    sk = lambda x: float(((x - x.mean()) ** 3).mean() / x.std() ** 3)
    out["main_direct"] = rr({"tournaments": N, "mean_better": A.mean(), "mean_other": B.mean(), "mean_diff": D.mean(), "sd_better": A.std(),
                             "sd_other": B.std(), "sd_diff": D.std(), "win_only_pct": (D > 0).mean() * 100, "tie_pct": (D == 0).mean() * 100,
                             "p_pct": p * 100, "sym_pct": sym * 100, "gap_points": (p - sym) * 100, "se_points": sqrt(p * (1 - p) / N) * 100,
                             "skew_hole_over_par": sk((S - par).ravel().astype(float)), "skew_hole_better": sk((S[:, :, 0] - par).ravel().astype(float)),
                             "skew_hole_other": sk((S[:, :, 1] - par).ravel().astype(float)), "skew_total_better": sk(A), "skew_total_other": sk(B), "skew_diff": sk(D)})
    # 穴の数を変える（たたみ込みと直接）
    PA, PB = hole_pmf(S[:, :, 0]), hole_pmf(S[:, :, 1])
    raw = [by_size(PA, PB, k) for k in SIZES]
    # 分布の見積もりの揺れ：20,000大会を5つに分ける
    sub = []
    for g in range(5):
        s = S[g * 4000:(g + 1) * 4000]
        qa, qb = hole_pmf(s[:, :, 0]), hole_pmf(s[:, :, 1])
        sub.append([by_size(qa, qb, k)["gap_points"] for k in SIZES])
    sub = np.array(sub)
    rows = []
    for i, k in enumerate(SIZES):
        rows.append(rr({**raw[i], **direct(S, k), "gap_split5_min": sub[:, i].min(), "gap_split5_max": sub[:, i].max()}))
    out["by_holes"] = rows
    wcsv(RES / "by_holes.csv", rows)
    out["main_conv"] = rows[-1]
    print("by_holes", round(time.time() - t0, 1))

    # 確かめ：平均の差を変える（72穴）
    gaps = []
    for a in (0.25, A_BETTER, 1.00):
        s = S if a == A_BETTER else pair(holes, a, NO)
        x = by_size(hole_pmf(s[:, :, 0]), hole_pmf(s[:, :, 1]), 72)
        gaps.append(rr({"a_better": a, **{q: x[q] for q in ("mean_diff", "sd_diff", "p_pct", "sym_pct", "gap_points")}}))
    out["by_gap"] = gaps
    wcsv(RES / "by_gap.csv", gaps)
    # 確かめ：穴の距離を作り直す
    ref = []
    for k in range(1, 6):
        sd = NO * 100 + k
        h2, _, _ = c.make_field(sd)
        s = pair(h2, A_BETTER, sd)
        pa, pb = hole_pmf(s[:, :, 0]), hole_pmf(s[:, :, 1])
        x72, x1, x18 = by_size(pa, pb, 72), by_size(pa, pb, 1), by_size(pa, pb, 18)
        ref.append(rr({"seed": sd, **{q: x72[q] for q in ("mean_diff", "sd_diff", "p_pct", "sym_pct", "gap_points")},
                       "gap_points_1hole": x1["gap_points"], "gap_points_18holes": x18["gap_points"]}))
    out["refield"] = ref
    wcsv(RES / "refield.csv", ref)
    with open(RES / "a2782_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図のもと
    vals, cnt = np.unique(D, return_counts=True)
    wcsv(DATA / "diff_total_hist.csv", [{"diff": int(v), "tournaments": int(k)} for v, k in zip(vals, cnt)])
    pa1, pb1 = PA.copy(), PB.copy()
    def over_pmf(P):
        o = np.zeros(16)
        for h in range(18):
            for v in V:
                if P[h, v] > 0:
                    o[v - par[h] + 3] += P[h, v] / 18
        return o
    oa, ob = over_pmf(pa1), over_pmf(pb1)
    wcsv(DATA / "hole_over_par.csv", [{"over_par": i - 3, "better_pct": R(oa[i] * 100), "other_pct": R(ob[i] * 100)} for i in range(16)])

    # 図1：1つの穴と、4日の合計の差
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1))
    ax = axes[0]; x = np.arange(-2, 7)
    ax.bar(x - .2, oa[1:10] * 100, width=.38, color=BLUE, label="上手な方")
    ax.bar(x + .2, ob[1:10] * 100, width=.38, color=ORANGE, label="もう1人")
    ax.set_xticks(x); ax.set_xticklabels([f"{v:+d}".replace("-", "−") if v else "0" for v in x], fontsize=9)
    ax.set_xlabel("1つの穴の打数−基準"); ax.set_ylabel("穴の割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("1つの穴では多い側に長い", fontsize=12)
    ax = axes[1]
    w = 2; lo = -46
    e = np.arange(lo, 58, w)
    h = np.array([cnt[(vals >= a) & (vals < a + w)].sum() for a in e]) / N * 100
    mid = e + (w - 1) / 2
    ax.bar(mid, h, width=w * .9, color=LIGHT, label="数えた大会")
    xx = np.linspace(-46, 56, 300); mm, ss = D.mean(), D.std()
    ax.plot(xx, w * np.exp(-(xx - mm) ** 2 / 2 / ss ** 2) / ss / sqrt(2 * pi) * 100, color=INK, lw=1.5, label="左右対称の山の形")
    ax.axvline(0, color=GRAY, ls="--", lw=1.1)
    ax.set_ylim(0, h.max() * 1.32); ax.set_xlim(-46, 56)
    ax.text(1.5, h.max() * 1.05, "右：上手な方が上", fontsize=9); 
    ax.set_xlabel("4日の合計の差（もう1人−上手な方、打）"); ax.set_ylabel("大会の割合（%、2打刻み）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("4日の合計の差は、ほぼ左右対称", fontsize=12)
    fig.tight_layout()
    save(fig, "a2782_hole_vs_total.png", SRC)

    # 図2：穴の数ごとのポイントの差（左：片方だけと比べる、右：2人ともを拡大）
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3)); xi = np.arange(len(SIZES))
    f4 = lambda v: f"{v:+.4f}".replace("-", "−")
    ax = axes[0]
    for key, col, mk, lab in [("only_better_skewed_points", LEAF, "^", "上手な方だけ多い側に長い"),
                              ("only_other_skewed_points", ORANGE, "s", "もう1人だけ多い側に長い"),
                              ("gap_points", BLUE, "o", "2人とも（この場の打数）")]:
        ax.plot(xi, [q[key] for q in rows], color=col, marker=mk, ms=6, lw=1.8, label=lab)
    for i, q in enumerate(rows):
        ax.annotate(f"{q['only_better_skewed_points']:+.2f}", (i, q["only_better_skewed_points"]), xytext=(3, 8), textcoords="offset points", ha="center", fontsize=8.5, color=LEAF)
        ax.annotate(f"{q['only_other_skewed_points']:+.2f}".replace("-", "−"), (i, q["only_other_skewed_points"]), xytext=(5, -16), textcoords="offset points", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_ylim(-3.8, 4.6); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("片方だけ長いと3ポイント動く", fontsize=12)
    ax.set_ylabel("左右対称とした割合との差（ポイント）")
    ax = axes[1]
    g = np.array([q["gap_points"] for q in rows])
    lo_, hi_ = np.array([q["gap_split5_min"] for q in rows]), np.array([q["gap_split5_max"] for q in rows])
    ax.vlines(xi, lo_, hi_, color=LIGHT, lw=7, label="4,000大会ずつ5つに分けた幅")
    ax.plot(xi, g, color=BLUE, marker="o", ms=6, lw=1.8, label="2人とも（この場の打数）")
    for i, v in enumerate(g):
        ax.annotate(f4(v), (i, lo_[i]), xytext=(16 if i == 1 else 0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=BLUE)
    ax.set_ylim(-0.21, 0.03); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("2人とも長いと0.2ポイント未満（縦の目盛りは左と違う）", fontsize=12)
    for ax in axes:
        ax.axhline(0, color=GRAY, lw=1, zorder=0); ax.set_xlim(-0.45, 5.45)
        ax.set_xticks(xi); ax.set_xticklabels([str(k) for k in SIZES]); ax.set_xlabel("合計する穴の数（18＝1日、72＝4日）")
    fig.tight_layout()
    save(fig, "a2782_gap_by_holes.png", SRC)

    # 図3：ゆがみの減り方
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.plot(xi, [q["skew_better"] for q in rows], color=LEAF, marker="^", lw=1.8, label="上手な方の合計")
    ax.plot(xi, [q["skew_other"] for q in rows], color=ORANGE, marker="s", lw=1.8, label="もう1人の合計")
    ax.plot(xi, [q["skew_diff"] for q in rows], color=BLUE, marker="o", lw=1.8, label="2人の合計の差")
    for i, q in enumerate(rows):
        ax.annotate(f"{q['skew_other']:.4f}", (i, max(q["skew_other"], q["skew_better"])), xytext=(4, 8), textcoords="offset points", ha="left", fontsize=8.5, color=ORANGE)
        ax.annotate(f"{q['skew_diff']:.4f}", (i, q["skew_diff"]), xytext=(0, -21), textcoords="offset points", ha="center", fontsize=8.5, color=BLUE)
    ax.axhline(0, color=GRAY, lw=1); ax.set_ylim(-0.3, max(max(q["skew_other"], q["skew_better"]) for q in rows) * 1.18)
    ax.set_xticks(xi); ax.set_xticklabels([str(k) for k in SIZES]); ax.set_xlabel("合計する穴の数（18＝1日、72＝4日）")
    ax.set_ylabel("ゆがみ（0なら左右対称）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("合計のゆがみは穴を足すと減り、差では初めから小さい")
    save(fig, "a2782_skew_by_holes.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
