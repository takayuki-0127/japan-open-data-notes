"""3523 回した向き・裏返した向きの8通りの印を全部比べて近いほうを採ると、別の写真をまとめる組は何倍になるのか？（同じ写真探し）

共通の場（場の種3513）の64個の印を縦8×横8に並べ、4つの向き×裏返しの8通りに並べかえて、いちばん近い向きの違いを採る。
"""
import json
import matplotlib.ticker
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3523。乱数の種 3513・3523）"
REMAKE = [351301, 351302, 351303, 351304, 351305]
TOP = 16                            # 数える線の上限
ALL = PHOTOS * (PHOTOS - 1) // 2
LINES3 = (12, 14, 16)


def turns():
    """縦8×横8に並べた印の、向き4通り×裏返し2通りの並べかえ［8×64］。0番目はそのまま、4番目は左右の裏返し"""
    g = np.arange(64).reshape(8, 8); return np.array([np.rot90(f, k).ravel() for f in (g, g[:, ::-1]) for k in range(4)])


def eight(seed=FIELD_SEED, runs=RUNS, mirror=0., strong=.8, turned=0., **kw):
    """そのままの向きだけ・8通りのうちいちばん近い向きで比べたときの、線以内の別の写真の組の数［回×2×線］。
    mirror：左右がほぼ対称な写真の割合（strong：対称の強さ。1ならぴったり）、turned：でたらめな向きに置いた写真の割合"""
    T = turns(); out = []
    for r in range(runs):
        X, g = make_photos(r, seed, **kw); R = np.random.default_rng([3523, seed, r])
        if mirror: k = R.random(len(X)) < mirror; X[k] = np.float32(np.sqrt(strong / 2)) * (X[k] + X[k][:, T[4]]) + np.float32(np.sqrt(1 - strong)) * R.standard_normal((k.sum(), 64), dtype=np.float32)
        if turned:
            Q = np.random.default_rng([3523, seed, r, 2]); k = Q.random(len(X)) < turned; w = np.where(k, Q.integers(0, 8, len(X)), 0); X = np.take_along_axis(X, T[w], 1)
        B = [pack(X[:, t])[:, 0] for t in T]; A = B[0]; h = np.zeros((2, TOP + 1), np.int64)
        for i in range(0, len(A), 250):                                # 組（i＜j）だけを数える。8通りは、どちらの写真を回しても同じ
            d = np.bitwise_count(A[i:i + 250, None] ^ A[None, i:]); low = np.tril_indices(len(d)); d[low] = 99; h[0] += np.bincount(d[d <= TOP], minlength=TOP + 1)
            for b in B[1:]: np.minimum(d, np.bitwise_count(A[i:i + 250, None] ^ b[None, i:]), out=d)
            d[low] = 99; h[1] += np.bincount(d[d <= TOP], minlength=TOP + 1)
        out.append(h.cumsum(1))
    return np.array(out)


def b3(v, k=1.0):
    return [float(k * x) for x in v]


def look(E, lines=LINES3):
    return {L: {"plain": b3(mean_band(E[:, 0, L])), "eight": b3(mean_band(E[:, 1, L])), "times": b3(ratio_band(E[:, 1, L], E[:, 0, L])) if E[:, 0, L].sum() else None, "added": b3(gap_band(E[:, 1, L], E[:, 0, L])),
                "runs_no_added": int((E[:, 1, L] == E[:, 0, L]).sum())} for L in lines}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, T):
    rows = []
    for L, r in T.items():
        q = {"setting": name, "line": L}
        for k in ("plain", "eight", "times", "added"): q[k], q[k + "_lo"], q[k + "_hi"] = r[k] or (None,) * 3
        rows.append(q)
    return rows


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    E = eight(); W = (8, 10, 12, 14, 16); M = out["main"] = look(E, W)
    for L in W:
        add = 7 * chance(L) * ALL; M[L] |= {"formula_unrelated": chance(L) * ALL, "formula_added": add, "times_from_formula": 1 + add / M[L]["plain"][0]}
    wcsv(RES / "by_line.csv", [{**q, **{k: M[q["line"]][k] for k in ("formula_unrelated", "formula_added", "times_from_formula")}} for q in flat("main", M)]); print(json.dumps(M), flush=True)

    C = out["cases"] = {}; rows = []
    for name, kw in (("no_alike", dict(share=0)), ("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7))), ("turned_all", dict(turned=1.)), ("turned_1in10", dict(turned=.1)),
                     ("mirror_3in10", dict(mirror=.3)), ("no_alike_mirror_all", dict(share=0, mirror=1.)), ("no_alike_mirror_exact", dict(share=0, mirror=1., strong=1.))):
        C[name] = look(eight(**kw)); rows += flat(name, C[name]); print(name, json.dumps(C[name]), flush=True)
    wcsv(RES / "cases.csv", rows)

    T = turns(); f = []
    for r in range(RUNS):                                              # 直した写真を8通りのでたらめな向きに回しておく
        X, g = make_photos(r); Y, src, lv, s = make_edits(X, r); w = np.random.default_rng([3523, FIELD_SEED, r, 1]).integers(0, 8, len(src)); Y = np.take_along_axis(Y, T[w], 1); a = pack(X)[src]
        d = np.array([differ(pack(Y[:, t]), a) for t in T]); f.append([(v <= L).mean() for L in (8, 12, 16) for v in (d[0], d.min(0))])
    f = np.array(f); out["turned_edits_found"] = {L: {"plain": b3(mean_band(f[:, 2 * i]), 100), "eight": b3(mean_band(f[:, 2 * i + 1]), 100)} for i, L in enumerate((8, 12, 16))}; print(out["turned_edits_found"], flush=True)

    rem = []
    for s in REMAKE:
        e = eight(s); rem.append({"seed": s, **{f"times_{L}": float(e[:, 1, L].mean() / e[:, 0, L].mean()) for L in LINES3}, **{f"added_{L}": float((e[:, 1, L] - e[:, 0, L]).mean()) for L in LINES3}})
    out["remake"] = rem; out["remake_span"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in rem[0] if k != "seed"}; print(out["remake_span"])
    (RES / "a3523_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(DATA / "runs.csv", [{"run": r + 1, **{f"{n}_{L}": int(E[r, k, L]) for L in LINES3 for k, n in enumerate(("plain", "eight"))}} for r in range(RUNS)])

    # ---- 図1：線ごとの組の数 ----
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5))
    for ax, L in zip(axes, LINES3):
        m = M[L]; top = m["eight"][2] * 1.42
        for i, (k, h, n) in enumerate((("plain", "", "そのままの向きだけ"), ("eight", "//", "8通りの近いほう"))):
            v = m[k]; ax.bar(i, v[0], color=ORANGE, edgecolor="white", hatch=h, width=.62, label=n if L == 12 else None); ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(i, v[2] + top * .015, f"{round_half_up(v[0], 1):,.1f}組", ha="center", fontsize=9.5)
        ax.set_ylim(0, top); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.set_xticks([0, 1]); ax.set_xticklabels(["そのまま", "8通り"]); ax.set_title(f"線{L}個：{round_half_up(m['times'][0], 2):.2f}倍")
    axes[0].set_ylabel("別の写真の組（1回）"); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .94)); fig.suptitle("似た構図のある主な場では、8通りにしても8倍には遠い（縦軸は図ごとに違う）", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, .92)); save(fig, "a3523_by_line.png", SRC + "。20回の平均。細い線は幅")

    # ---- 図2：置き方ごとの倍率（線16） ----
    S = [("似た構図なし", C["no_alike"]), ("似た構図の写真が、でたらめな向きに置いてある", C["turned_all"]), ("似た構図なし・全部がほぼ左右対称", C["no_alike_mirror_all"]), ("近さ0.2〜0.5", C["near_02_05"]), ("3割がほぼ左右対称", C["mirror_3in10"]),
         ("1割の写真だけ、でたらめな向き", C["turned_1in10"]), ("主な場（近さ0.2〜0.6・向きはそろう）", M), ("似た構図なし・全部がぴったり左右対称", C["no_alike_mirror_exact"]), ("近さ0.2〜0.7", C["near_02_07"])]
    S.sort(key=lambda q: q[1][16]["times"][0]); fig, ax = plt.subplots(figsize=(10, 5))
    for i, (n, c) in enumerate(S):
        v = c[16]["times"]; ax.barh(i, v[0], color=ORANGE, edgecolor="white", hatch="//", height=.62, label="8通りにしたときの別の写真の組の倍率" if i == 0 else None); ax.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.text(v[2] + .1, i, f"{round_half_up(v[0], 2):.2f}倍", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, lw=1); ax.axvline(8, color=GRAY, lw=1.5, ls="--", label="8倍（関わりのない写真の、式の見込み）"); ax.set_yticks(range(len(S))); ax.set_yticklabels([n for n, _ in S], fontsize=9.5); ax.set_xlim(0, 10); ax.set_xlabel("そのままの向きだけの何倍か（線16個）")
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(.795, 0)); ax.set_title("8倍になるかは、もとの近い組の向きがそろっているかで変わる"); save(fig, "a3523_cases.png", SRC + "。20回の平均。細い線は幅。縦の実線は1倍")

    # ---- 図3：8通りの見本 ----
    A = make_photos(0)[0][0] > 0; fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.9)); nm = ["そのまま", "4分の1回す", "半分回す", "4分の3回す"]
    for i, ax in enumerate(axes.ravel()):
        ax.pcolormesh(A[T[i]].reshape(8, 8), cmap=matplotlib.colors.ListedColormap(["white", INK]), edgecolors=LIGHT, lw=.6); ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_title(nm[i % 4] if i < 4 else ("裏返す" if i == 4 else "裏返して" + nm[i % 4]), fontsize=9.5)
    fig.suptitle("1枚の写真の64個の印を、8通りに並べかえた見本（黒が1、白が0）", y=1.02, fontsize=12.5); fig.tight_layout(); save(fig, "a3523_eight_samples.png", SRC + "。1回目の1枚目の写真")


if __name__ == "__main__":
    main()
