"""3521 違い9〜14個の組だけを人の目で確かめると、何組を見ることになり、直した写真を拾える割合は線8個のままより何ポイント上がるのか？（同じ写真探し）

共通の場（場の種3513）の、もとの写真と直した写真を全部まぜて数える。この場面だけの乱数は使わない。
"""
import json
import matplotlib.ticker
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3521。乱数の種 3513）"
REMAKE = [351301, 351302, 351303, 351304, 351305]
TIMES, TOP = 10, 20                 # くり返しと、数える違いの上限
LO, HI = 9, 14                      # 人が見る違いの範囲


def low_counts(A, top, step=250):
    """全部の組（i＜j）のうち、違いが top 以内のものを違いの数ごとに数える"""
    a = A[:, 0]; h = np.zeros(top + 1, np.int64)
    for i in range(0, len(a), step):
        d = np.bitwise_count(a[i:i + step, None] ^ a[None, i:]); k = len(d); q = d[:, :k]
        c = np.bincount(q[q <= top], minlength=top + 1); c[0] += k
        h += np.bincount(d[d <= top], minlength=top + 1) - c // 2      # 四角の中の逆向きの組と自分どうしを引く
    return h


def mixed(seed=FIELD_SEED, runs=TIMES, **kw):
    """1回ごとに、違いの数ごとの［全部の組・同じ写真の組・直した写真ともとの1枚の組］と、写真の枚数［もと・直した］"""
    H, N = [], []
    for r in range(runs):
        X, _ = make_photos(r, seed, **kw); Y, src, _, _ = make_edits(X, r, seed); A, B = pack(X), pack(Y)
        d = differ(B, A[src]); own = [d]
        for g in (1, 2):                                               # 同じもとから出た、直した写真どうし（1〜3枚）
            k = np.nonzero(src[g:] == src[:-g])[0]; own.append(differ(B[k], B[k + g]))
        count = lambda v: np.bincount(v[v <= TOP], minlength=TOP + 1)
        H.append([low_counts(np.concatenate([A, B]), TOP), count(np.concatenate(own)), count(d)]); N.append([len(A), len(B)])
    return np.array(H), np.array(N, float)


def b(v, k=1.0):
    return [float(k * x) for x in v]


def look(H, N, lo=LO, hi=HI):
    """違い lo〜hi の組を人が見るときの値（値・幅の下・幅の上）"""
    s = H[:, :, lo:hi + 1].sum(2).astype(float); see, same, back = s.T; made = N[:, 1]
    return {"see": b(mean_band(see)), "same": b(mean_band(same)), "other": b(mean_band(see - same)), "same_pct": b(ratio_band(same, see), 100),
            "gain": b(mean_band(back / made), 100), "see_min": float(see.min()), "see_max": float(see.max()), "back": b(mean_band(back))}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, r):
    out = {"setting": name}
    for k, v in r.items():
        if isinstance(v, list): out[k], out[k + "_lo"], out[k + "_hi"] = v
        else: out[k] = v
    return out


def stacked(ax, x, rows, labels, top):
    s = [r["same"][0] for r in rows]; o = [r["other"][0] for r in rows]; e = [r["see"] for r in rows]
    ax.bar(x, s, color=BLUE, width=.68, label="同じ写真の組"); ax.bar(x, o, bottom=s, color=ORANGE, width=.68, label="別の写真の組")
    ax.errorbar(x, [v[0] for v in e], yerr=[[v[0] - v[1] for v in e], [v[2] - v[0] for v in e]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, top); ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    for xi, r, v in zip(x, rows, e): ax.text(xi, v[2] + .012 * top, f"{round_half_up(v[0], 0):,.0f}組\n同じ写真{round_half_up(r['same_pct'][0], 1):.1f}%", ha="center", va="bottom", fontsize=8.5)


def main():
    got = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, N = mixed(); made = N[:, 1]; m = look(H, N); f8 = H[:, 2, :LO].sum(1) / made; f14 = H[:, 2, :HI + 1].sum(1) / made
    m |= {"found_8": b(mean_band(f8), 100), "found_14": b(mean_band(f14), 100), "photos_all": float(N.sum(1).mean()), "pairs_all": float((N.sum(1) * (N.sum(1) - 1) / 2).mean()),
          "gain_if_one_in_ten_missed": .9 * m["gain"][0]}
    out["main"] = m; print("main", m, flush=True)

    out["by_range"] = {hi: look(H, N, hi=hi) for hi in range(9, 17)}
    out["one_more"] = {k: look(H, N, k, k) for k in range(9, 17)}      # 1つ広げるごとに足される分
    wcsv(RES / "by_range.csv", [flat(f"9-{hi}", r) for hi, r in out["by_range"].items()])
    wcsv(RES / "one_more.csv", [flat(str(k), r) for k, r in out["one_more"].items()])
    wcsv(DATA / "by_difference.csv", [{"differ": k, "same": float(H[:, 1, k].mean()), "other": float((H[:, 0, k] - H[:, 1, k]).mean()), "edit_and_origin": float(H[:, 2, k].mean())} for k in range(TOP + 1)])

    out["photos"] = {}; base = H[:, 0, LO:HI + 1].sum(1)
    for name, kw in (("1000_g12", dict(photos=1000)), ("2000_g12", dict(photos=2000)), ("4000_g12", None), ("8000_g12", dict(photos=8000)), ("2000_g6", dict(photos=2000, per_group=6)), ("8000_g24", dict(photos=8000, per_group=24))):
        h, n = (H, N) if kw is None else mixed(**kw); r = look(h, n); s = h[:, 0, LO:HI + 1].sum(1); r["times_4000"] = b(ratio_band(s, base)); r["other_times_4000"] = b(ratio_band(s - h[:, 1, LO:HI + 1].sum(1), base - H[:, 1, LO:HI + 1].sum(1)))
        out["photos"][name] = r; print(name, r, flush=True)
    wcsv(RES / "photos.csv", [flat(k, r) for k, r in out["photos"].items()])

    out["cases"] = {k: look(*mixed(**kw)) for k, kw in (("no_alike", dict(share=0)), ("near_02_05", dict(near=(.2, .5))), ("near_02_07", dict(near=(.2, .7))))}
    wcsv(RES / "cases.csv", [flat(k, r) for k, r in out["cases"].items()])

    rem = []
    for s in REMAKE:
        h, n = mixed(s); r = look(h, n); rem.append({"seed": s, "see": r["see"][0], "same_pct": r["same_pct"][0], "found_8": float(100 * (h[:, 2, :LO].sum(1) / n[:, 1]).mean()), "gain": r["gain"][0]})
    out["remake"] = rem; out["remake_span"] = {k: [min(r[k] for r in rem), max(r[k] for r in rem)] for k in rem[0] if k != "seed"}
    print(out["remake_span"]); (RES / "a3521_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：見る範囲を広げる ----
    his = [10, 11, 12, 13, 14, 15, 16]; R = [out["by_range"][h] for h in his]; lab = [f"9〜{h}" for h in his]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.7), width_ratios=[1.35, 1]); stacked(ax[0], range(len(his)), R, lab, 20000)
    ax[0].set_ylabel("人が見る組（1回）"); ax[0].set_xlabel("人が見る違いの範囲（個）"); ax[0].legend(frameon=False, loc="upper left"); ax[0].set_title("見る組は、広げるほど増え方が大きくなる")
    g = [r["gain"][0] for r in R]; ax[1].bar(range(len(his)), g, color=BLUE, width=.68, label="線8個のままより上がる分")
    for i, v in enumerate(g): ax[1].text(i, v + .5, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=9)
    ax[1].set_xticks(range(len(his))); ax[1].set_xticklabels(lab); ax[1].set_ylim(0, 34); ax[1].set_ylabel("拾える割合の上がり（ポイント）"); ax[1].set_xlabel("人が見る違いの範囲（個）"); ax[1].legend(frameon=False, loc="upper left"); ax[1].set_title("上がる分は、広げるほど伸びが縮む")
    fig.tight_layout(); save(fig, "a3521_wider_range.png", SRC + "。もとの写真4,000枚と直した写真、10回の平均。細い線は幅")

    # ---- 図2：違いの数ごとの中身 ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); k = np.arange(0, 17); s = H[:, 1, :17].mean(0); o = (H[:, 0] - H[:, 1])[:, :17].mean(0)
    ax.bar(k, s, color=BLUE, width=.8, label="同じ写真の組"); ax.bar(k, o, bottom=s, color=ORANGE, width=.8, label="別の写真の組")
    for v in (8.5, 14.5): ax.axvline(v, color=INK, lw=1.2, ls=":")
    t = ax.get_ylim()[1] * 1.08; ax.set_ylim(0, t); ax.text(4, t * .94, "8個以内：そのまま同じとみなす", ha="center", fontsize=9.5); ax.text(11.5, t * .94, "9〜14個：人の目で確かめる", ha="center", fontsize=9.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}")); ax.set_xticks(k); ax.set_xlabel("2枚の印の違い（個）"); ax.set_ylabel("組の数（1回）"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .9)); ax.set_title("人が見る範囲の右の端で、別の写真の組が急に増える")
    save(fig, "a3521_by_difference.png", SRC + "。もとの写真4,000枚と直した写真、10回の平均")

    # ---- 図3：枚数を増やす ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True); P = out["photos"]; top = 1.2 * P["8000_g24"]["see"][2]
    stacked(ax[0], [0, 1, 2], [P["2000_g12"], P["4000_g12"], P["8000_g12"]], ["2,000枚", "4,000枚", "8,000枚"], top); ax[0].set_title("構図の数も増える（1組は平均12枚のまま）", fontsize=12)
    stacked(ax[1], [0, 1, 2], [P["2000_g6"], P["4000_g12"], P["8000_g24"]], ["2,000枚\n（1組6枚）", "4,000枚\n（1組12枚）", "8,000枚\n（1組24枚）"], top); ax[1].set_title("構図の数は同じ（1組の枚数が増える）", fontsize=12)
    ax[0].set_ylabel("人が見る組（1回）"); ax[0].set_xlabel("もとの写真の枚数"); ax[1].set_xlabel("もとの写真の枚数"); ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "a3521_more_photos.png", SRC + "。違い9〜14個の組。10回の平均。細い線は幅")


if __name__ == "__main__":
    main()
