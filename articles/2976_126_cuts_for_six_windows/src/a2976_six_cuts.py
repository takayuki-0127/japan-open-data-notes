"""2976 10の行を6つの窓口に分ける区切りを全部並べ、いちばんそろう区切りに残る偏りを見る（受付の窓口）"""
import json, time
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NO = 2976
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2973）"
REMADE = (297601, 297602, 297603)         # 場を作り直す確かめの種


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t):
    return [R(z) for z in t]


def mb(v):
    """1,000回の平均と幅"""
    return band(mean_band(v))


def swing(v):
    """1回の催しの10%点と90%点"""
    return [R(q_inv(v, .1)), R(q_inv(v, .9))]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


K = 6


def random_shares(g, spread):
    """割合の置き直し：10の行の重みを、平均1・標準偏差 spread の右に少し長い形で引いて、合計1に直す"""
    w = g.standard_gamma(1 / spread ** 2, 10); return w / w.sum()


def free_groups(k):
    """行の並びを気にせず k 個に分ける分け方を全部調べる。返り値：分け方の数、いちばん多い窓口の割合（%）のいちばん小さい値、その値になる分け方の数、最初に見つかったもの"""
    s = np.round(SHARES * 100).astype(int).tolist(); out = {"n": 0, "best": 999, "ties": 0, "first": None}
    def go(i, g, who):
        if i == 10:
            if len(g) == k:
                out["n"] += 1; b = max(g)
                if b < out["best"]: out.update(best=b, ties=0, first=[list(z) for z in who])
                if b == out["best"]: out["ties"] += 1
            return
        for j in range(len(g)):
            g[j] += s[i]; who[j].append(i + 1); go(i + 1, g, who); g[j] -= s[i]; who[j].pop()
        if len(g) < k:
            g.append(s[i]); who.append([i + 1]); go(i + 1, g, who); g.pop(); who.pop()
    go(0, [], []); return out


def main():
    t0 = time.time(); out = {"field_check": field()}
    F = make_field(); cuts = all_cuts(K); L = np.round(cut_loads(cuts, SHARES), 9); T = np.round(L.max(1) * K, 6); base = best_cut(K); ib = int(np.flatnonzero((cuts == base).all(1))[0]); tie = np.flatnonzero(T == T.min())
    c10 = window_counts(F["row"], 10); real = np.stack([c10 @ (cuts == k).T.astype(int) for k in range(K)], 0).max(0) * K / PEOPLE      # 回×区切り
    act, after = real[:, ib], real.min(1)
    out["formula"] = {"cuts": len(cuts), "best_times": R(T.min()), "best_ties": len(tie), "middle_times": R(q_inv(T, .5)), "worst_times": R(T.max()), "worst_cut": cut_text(cuts[T.argmax()]), "main_cut": cut_text(base), "main_share_pct": [R(100 * z) for z in L[ib]], "at_most_1p5_cuts": int((T <= 1.5).sum()), "biggest_row_only_times": R(SHARES.max() * K), "average_share_pct": R(100 / K)}
    out["counted"] = {"main_cut_times": mb(act), "main_cut_swing": swing(act), "people_in_busiest": mb(act * PEOPLE / K), "average_people": R(PEOPLE / K), "chosen_after_times": mb(after), "chosen_after_swing": swing(after), "main_minus_after": mb(act - after), "main_was_best_after_pct": R(100 * (act <= after + 1e-9).mean())}
    S = [{"times": R(v), "cuts": int((T == v).sum())} for v in np.unique(T)]; write_csv(RES / "cuts_by_times.csv", S); out["cuts_by_times"] = S
    C = [{"cut": cut_text(cuts[i]), "formula_times": R(T[i]), "counted_times": mb(real[:, i])[0], "lo": mb(real[:, i])[1], "hi": mb(real[:, i])[2], "least_window_pct": R(100 * L[i].min()), "main": int(i == ib)} for i in tie]; write_csv(RES / "best_cuts.csv", C); out["best_cuts"] = C
    write_csv(DATA / "all_126_cuts.csv", [{"cut": cut_text(a), "formula_times": R(t), "counted_times": R(real[:, i].mean()), **{f"window{j + 1}_pct": R(100 * L[i, j]) for j in range(K)}} for i, (a, t) in enumerate(zip(cuts, T))])
    # 並びを気にしない分け方（全部を並べる）
    fr = free_groups(K); out["free_groups"] = {"ways": fr["n"], "best_times": R(fr["best"] / 100 * K), "best_ties": fr["ties"], "example": "｜".join("行" + "・".join(map(str, z)) for z in fr["first"]), "example_share_pct": [R(100 * sum(SHARES[i - 1] for i in z)) for z in fr["first"]]}
    fw = np.empty(10, int)
    for j, z in enumerate(fr["first"]): fw[np.array(z) - 1] = j
    out["free_groups"]["counted_times"] = mb(window_counts(fw[F["row"]], K).max(1) * K / PEOPLE)
    # 窓口の数
    N = []
    for k in range(4, 11): c = all_cuts(k); r = np.round(cut_loads(c, SHARES).max(1) * k, 6); N.append({"windows": k, "cuts": len(c), "best_times": R(r.min()), "middle_times": R(q_inv(r, .5)), "worst_times": R(r.max())})
    write_csv(RES / "by_windows.csv", N); out["by_windows"] = N
    # 名簿の割合を置き直す・行の並びだけを入れかえる（どちらも、いちばんそろう区切りの式の値）
    g = np.random.default_rng([2976, 4]); a = np.array([cut_loads(cuts, random_shares(g, .44)).max(1).min() * K for _ in range(RUNS)]); b = np.round([cut_loads(cuts, g.permutation(SHARES)).max(1).min() * K for _ in range(RUNS)], 6)
    f = lambda v: {"mean": mb(v), "swing": swing(v), "min": R(v.min()), "max": R(v.max())}
    out["roster_redraw"] = f(a); out["order_shuffle"] = {**f(b), "same_or_less_than_1p32_pct": R(100 * (b <= 1.32).mean()), "at_1p14_pct": R(100 * (b == b.min()).mean())}; assert b.min() == R(fr["best"] / 100 * K)
    D = [{"times": R(v), "orders": int((b == v).sum())} for v in np.unique(b)]; write_csv(RES / "order_shuffle.csv", D); out["order_shuffle_counts"] = D
    rem = []
    for s in REMADE:
        x = window_counts(make_field(s)["row"], 10); q = np.stack([x @ (cuts == k).T.astype(int) for k in range(K)], 0).max(0) * K / PEOPLE; rem.append({"seed": s, "main_cut_times": mb(q[:, ib])[0], "chosen_after_times": mb(q.min(1))[0]})
    write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    dump(out)

    # 図1：126通りの偏り
    fig, ax = plt.subplots(figsize=(9, 4.5)); x = [z["times"] for z in S]; y = [z["cuts"] for z in S]; ax.bar(x, y, width=.042, color=[BLUE] + [LIGHT] * (len(S) - 1))
    for a_, b_ in zip(x, y): ax.text(a_, b_ + .35, str(b_), ha="center", fontsize=8)
    ax.axvline(1, color=INK, ls=":", lw=1.4); ax.set_xlim(.95, 3.32); ax.set_ylim(0, 24); ax.set_xlabel("名簿の割合で出した、いちばん多い窓口÷平均（倍）"); ax.set_ylabel("区切りの数（126通りのうち）"); mid = out["formula"]["middle_times"]
    ax.annotate("いちばんそろう区切り\n1.32倍（9通り）", (1.32, 10.2), (1.27, 13), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8)); ax.annotate("真ん中\n1.92倍", (mid, 20.2), (mid - .12, 21.3), ha="right", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8)); ax.annotate("いちばん偏る区切り\n3.24倍（1通り）", (3.24, 2.1), (3.1, 6.2), ha="center", fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.legend(handles=[Patch(color=BLUE, label="いちばんそろう区切り"), Patch(color=LIGHT, label="ほかの区切り"), Line2D([], [], color=INK, ls=":", lw=1.4, label="1倍（ちょうどそろう）")], frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("6つに区切る126通りは、1.32倍から3.24倍まで散らばる"); save(fig, f"a{NO}_all_126_cuts.png", f"出典：作成者が置いた架空のデータ（記事{NO}）。乱数で数えたのではなく、126通りを全部並べた値")

    # 図2：主な区切りと、並びを気にしない分け方
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True, gridspec_kw={"wspace": .06}); av = 100 / K
    for ax, sh, lab, col, h, t in ((axes[0], 100 * L[ib], cut_text(base).split("｜"), BLUE, "", "となり合う行だけをまとめる：1.32倍"), (axes[1], out["free_groups"]["example_share_pct"], out["free_groups"]["example"].split("｜"), PURPLE, "//", "離れた行もまとめてよい：1.14倍")):
        ax.bar(range(K), sh, color=col, hatch=h, ec="white", width=.64); ax.axhline(av, color=GRAY, lw=1.6)
        for i, z in enumerate(sh): ax.text(i, z + .4, f"{R(z, 0):.0f}%", ha="center", fontsize=10)
        ax.set_xticks(range(K)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_title(t, fontsize=12); ax.set_ylim(0, 26)
    axes[0].set_ylabel("その窓口に入る人の割合（%）"); fig.legend(handles=[Patch(color=BLUE, label="となり合う行だけ（主な区切り）"), Patch(fc=PURPLE, hatch="//", ec="white", label="並びを気にしない分け方の例"), Line2D([], [], color=GRAY, lw=1.6, label="1窓口あたりの平均16.7%")], frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, .97)); save(fig, f"a{NO}_neighbour_vs_free.png", f"出典：作成者が置いた架空のデータ（記事{NO}）" + "。名簿の割合で出した値", y=-.03)

    # 図3：行の並びだけを入れかえる
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); x = [z["times"] for z in D]; y = [z["orders"] for z in D]; ax.bar(x, y, width=.04, color=PURPLE, hatch="//", ec="white")
    for a_, b_ in zip(x, y): ax.text(a_, b_ + 4, str(b_), ha="center", fontsize=8.5)
    ax.set_ylim(0, max(y) * 1.25); ax.set_xticks(x); ax.set_xticklabels([f"{z:.2f}" + ("\n（主な場の並び）" if z == 1.32 else "") for z in x], fontsize=9.5); ax.set_xlabel("その並びで、いちばんそろう区切りの偏り（倍）"); ax.set_ylabel("並びの数（1,000通りのうち）")
    ax.legend(handles=[Patch(fc=PURPLE, hatch="//", ec="white", label="行の並びを入れかえた名簿")], frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("10の割合が同じでも、行の並びだけで残る偏りが変わる"); save(fig, f"a{NO}_order_shuffle.png", SRC.replace("種 2973", "種 2976") + "。名簿の割合で出した値", y=-.05)
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
