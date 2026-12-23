"""3522 形の印と色の印の「両方が近い」と「どちらかが近い」とで、拾える割合と別の写真をまとめる組はどう入れかわるのか？（同じ写真探し）

形の印は共通の場（場の種3513）の64個。色の印64個を同じ決まりで足し、2つの印の合わせ方を変えて数える。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3522。乱数の種 3513・3522）"
REMAKE = [351301, 351302, 351303, 351304, 351305]
RULE = ("shape", "color", "both", "either"); JP = {"shape": "形だけ", "color": "色だけ", "both": "両方が近い", "either": "どちらかが近い"}
TOP = 20                            # 数える線の上限
ALL = PHOTOS * (PHOTOS - 1) // 2


def two_prints(seed=FIELD_SEED, runs=RUNS, both=.5, weak=.3, near=NEAR):
    """both：形が似た組のうち、色も似る組の割合。直しの半分は形を主に、半分は色を主に変え、主でない側のずれは weak 倍。near：似た構図の近さ（形・色とも）。
    返り値：別の写真の組・拾えた割合［回×決まり×線］、色の組のいちばん大きい枚数［回］"""
    H, F, G = [], [], []
    for r in range(runs):
        X, g = make_photos(r, seed, near=near); C, gc = make_photos(r, seed, near=near, who=1); R = np.random.default_rng([3522, seed, r]); many = g.max() + 1
        G.append(np.bincount(gc[gc >= 0]).max())
        also = R.random(many) < both; close = near[0] + (near[1] - near[0]) * R.random(many); mid = R.standard_normal((many, BITS), dtype=np.float32); k = (g >= 0) & also[g]
        a = close[g[k]].astype(np.float32)[:, None]; C[k] = np.sqrt(a) * mid[g[k]] + np.sqrt(1 - a) * R.standard_normal((k.sum(), BITS), dtype=np.float32)
        _, src, lv, s = make_edits(X, r, seed); kind = R.random(len(src)) < .5; sx, sc = np.where(kind, s, weak * s), np.where(kind, weak * s, s)
        Y = X[src] + sx[:, None].astype(np.float32) * R.standard_normal((len(src), BITS), dtype=np.float32); D = C[src] + sc[:, None].astype(np.float32) * R.standard_normal((len(src), BITS), dtype=np.float32)
        A, B = pack(X), pack(C); dx, dc = differ(pack(Y), A[src]), differ(pack(D), B[src])
        F.append([[(v <= L).mean() for L in range(TOP + 1)] for v in (dx, dc, np.maximum(dx, dc), np.minimum(dx, dc))])
        h = np.zeros((3, TOP + 1), np.int64)
        for i in range(0, PHOTOS, 250):                                # 組（i＜j）ごとに、形の違い・色の違い・大きいほうを数える
            p = np.bitwise_count(A[i:i + 250, 0][:, None] ^ A[None, i:, 0]); q = np.bitwise_count(B[i:i + 250, 0][:, None] ^ B[None, i:, 0])
            low = np.tril_indices(len(p)); p[low] = q[low] = 99
            for t, v in enumerate((p, q, np.maximum(p, q))): h[t] += np.bincount(v[v <= TOP], minlength=TOP + 1)
        h = h.cumsum(1); H.append([h[0], h[1], h[2], h[0] + h[1] - h[2]])
    return np.array(H), np.array(F), np.array(G)


def b(v, k=1.0, lo=None, hi=None):
    """値・幅の下・幅の上。lo・hi があれば、そこで止める（組の数は0より下、割合は0と100%の外へ出さない）"""
    return [float(np.clip(k * x, -np.inf if lo is None else lo, np.inf if hi is None else hi)) for x in v]


def table(H, F, lines=(6, 8, 10, 12, 14, 16, 18, 20)):
    return {L: {n: {"found": b(mean_band(F[:, k, L]), 100, 0, 100), "pairs": b(mean_band(H[:, k, L]), 1, 0), "pairs_min": int(H[:, k, L].min()), "pairs_max": int(H[:, k, L].max())} for k, n in enumerate(RULE)} for L in lines}


def against_shape(H, F, L=12):
    """形だけの線12とくらべた、両方・どちらかの線 L の差"""
    out = {}
    for k, n in ((2, "both"), (3, "either")):
        out[n] = {"found_gap": b(gap_band(F[:, k, L], F[:, 0, 12]), 100), "pairs_ratio": b(ratio_band(H[:, k, L], H[:, 0, 12]), 1, 0)}
    return out


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, T):
    return [{"setting": name, "line": L, "rule": n, "found_pct": r["found"][0], "found_lo": r["found"][1], "found_hi": r["found"][2], "pairs": r["pairs"][0], "pairs_lo": r["pairs"][1], "pairs_hi": r["pairs"][2], "pairs_min": r["pairs_min"], "pairs_max": r["pairs_max"]} for L in T for n, r in T[L].items()]


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, F, G = two_prints(); T = out["by_line"] = table(H, F); wcsv(RES / "by_line.csv", flat("main", T))
    out["against_shape_12"] = {L: against_shape(H, F, L) for L in (6, 8, 10, 12, 14, 16)}
    out["formula_unrelated"] = {L: {"one_print": chance(L) * ALL, "both": chance(L) ** 2 * ALL} for L in (8, 12, 16)}
    big = int(H[:, 1, 12].argmax()); rest = np.delete(H[:, 1, 12], big)
    out["color_big_run"] = {"run": big + 1, "pairs": int(H[big, 1, 12]), "largest_group": int(G[big]), "other_runs_min": int(rest.min()), "other_runs_max": int(rest.max()), "other_runs_largest_group_max": int(np.delete(G, big).max())}
    print(json.dumps([T[12], out["against_shape_12"], out["color_big_run"], out["formula_unrelated"]], ensure_ascii=False), flush=True)

    out["cases"], rows = {}, []; keep = {"main": (H, F)}
    for name, kw in (("weak_1", dict(weak=1)), ("weak_06", dict(weak=.6)), ("weak_0", dict(weak=0)), ("color_alike_none", dict(both=0)), ("color_alike_all", dict(both=1)), ("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7)))):
        h, f, _ = two_prints(**kw); t = out["cases"][name] = table(h, f, (8, 10, 12, 14, 16)); out["cases"][name + "_against_shape_12"] = {L: against_shape(h, f, L) for L in (8, 10, 12, 14, 16)}; rows += flat(name, t); keep[name] = (h, f)
        print(name, [(n, r["found"][0], r["pairs"][0]) for n, r in t[12].items()], flush=True)
    wcsv(RES / "cases.csv", rows)

    rem = []
    for s in REMAKE:
        h, f, _ = two_prints(s); rem.append({"seed": s, **{f"found_{n}": float(100 * f[:, k, 12].mean()) for k, n in enumerate(RULE)}, **{f"pairs_{n}": float(h[:, k, 12].mean()) for k, n in enumerate(RULE)}, "found_both_14": float(100 * f[:, 2, 14].mean()), "pairs_both_14": float(h[:, 2, 14].mean()), "found_either_8": float(100 * f[:, 3, 8].mean()), "pairs_either_8": float(h[:, 3, 8].mean())})
    for r in rem: r |= {"gap_both": r["found_both"] - r["found_shape"], "gap_either": r["found_either"] - r["found_shape"], "ratio_either": r["pairs_either"] / r["pairs_shape"]}
    out["remake"] = rem; out["remake_span"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in rem[0] if k != "seed"}; print(out["remake_span"])
    (RES / "a3522_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "runs_line12.csv", [{"run": r + 1, "largest_color_group": int(G[r]), **{f"pairs_{n}": int(H[r, k, 12]) for k, n in enumerate(RULE)}, **{f"found_{n}": float(100 * F[r, k, 12]) for k, n in enumerate(RULE)}} for r in range(RUNS)])

    hat = {"shape": "", "color": "..", "both": "", "either": "//"}
    # ---- 図1：線12での4つの決まり ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, key, c, nd, top in ((ax[0], "found", BLUE, 2, 118), (ax[1], "pairs", ORANGE, 1, 430)):
        for i, n in enumerate(RULE):
            v = T[12][n][key]; a.bar(i, v[0], color=c, edgecolor="white", hatch=hat[n], width=.66, label=("直した写真を拾えた割合" if key == "found" else "別の写真の組") if i == 0 else None)
            a.errorbar(i, v[0], yerr=[[v[0] - max(v[1], 0)], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); a.text(i, v[2] + top * .015, f"{round_half_up(v[0], nd):.{nd}f}", ha="center", fontsize=10)
        a.set_xticks(range(4)); a.set_xticklabels([JP[n] for n in RULE], fontsize=9.5); a.set_ylim(0, top); a.legend(frameon=False, loc="upper left")
    ax[0].set_yticks(range(0, 101, 20)); ax[0].set_ylabel("拾えた割合（%）"); ax[1].set_ylabel("別の写真の組（1回）"); ax[0].set_title("拾える割合"); ax[1].set_title("まちがってまとめる組")
    fig.suptitle("線12個：「両方」は組がほぼ0、「どちらか」は拾いがほぼ全部", y=1.0); fig.tight_layout(); save(fig, "a3522_four_rules.png", SRC + "。20回の平均。細い線は幅")

    # ---- 図2：線をずらす ----
    ls = {"shape": (":", "s"), "both": ("-", "o"), "either": ("--", "^")}; W = (6, 8, 10, 12, 14, 16)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7))
    for n, (st, mk) in ls.items():
        ax[0].plot(W, [T[L][n]["found"][0] for L in W], color=BLUE, ls=st, marker=mk, lw=2, label=JP[n])
        p = [(L, T[L][n]["pairs"][0]) for L in W if T[L][n]["pairs"][0] > 0]; ax[1].plot(*zip(*p), color=ORANGE, ls=st, marker=mk, lw=2, label=JP[n])
    ax[0].axhline(T[12]["shape"]["found"][0], color=INK, lw=.8, label="形だけ・線12個の値"); ax[1].axhline(T[12]["shape"]["pairs"][0], color=INK, lw=.8, label="形だけ・線12個の値")
    ax[1].set_yscale("log"); ax[1].set_ylim(.05, 200000); ax[1].set_ylabel("別の写真の組（1回。目盛りは10倍ごと）"); ax[0].set_ylabel("直した写真を拾えた割合（%）"); ax[0].set_ylim(0, 104); ax[0].legend(frameon=False, loc="lower right"); ax[1].legend(frameon=False, loc="upper left")
    for a in ax: a.set_xticks(W); a.set_xlabel("同じとみなす線（違いが何個以内か）")
    fig.suptitle("線をずらすと、「両方」は拾いを、「どちらか」は組の少なさを取り返す", y=1.0); fig.tight_layout(); save(fig, "a3522_move_the_line.png", SRC + "。20回の平均。0組の点は描いていない")

    # ---- 図3：主でない側の効き方 ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); W3 = (("weak_0", "まったく変わらない\n（0倍）"), ("main", "少し変わる\n（0.3倍。主な場）"), ("weak_06", "かなり変わる\n（0.6倍）"), ("weak_1", "同じだけ変わる\n（1倍）"))
    for j, (n, h) in enumerate((("shape", ".."), ("both", ""), ("either", "//"))):
        for i, (w, _) in enumerate(W3):
            v = 100 * keep[w][1][:, RULE.index(n), 12].mean(); ax.bar(i + (j - 1) * .27, v, width=.25, color=BLUE, edgecolor="white", hatch=h, label=JP[n] if i == 0 else None); ax.text(i + (j - 1) * .27, v + 1, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(4)); ax.set_xticklabels([t for _, t in W3]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("直した写真を拾えた割合（%）"); ax.set_xlabel("直しで、主でない側の印がどれだけ変わるか"); ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_title("2つの印が一緒に変わる直しでは、「どちらか」でも取りこぼす（線12個）"); save(fig, "a3522_edit_hits_both.png", SRC + "。20回の平均", y=-0.07)


if __name__ == "__main__":
    main()
