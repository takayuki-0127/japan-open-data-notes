"""2792 1つの穴で上限の基準＋3まで崩れた1回は、上位10位にいる選手と30位前後の選手とで、4日の順位をそれぞれ何位下げるのか？（打数の数え方）

企画166の共通の場（場の種2781）の上限ありの合計。大会ごとに、合計の少ない順（同じなら記号の若い順）で
10番目と30番目の選手を選び、基準＋3 未満の穴から1つを選んで（種2792）基準＋3 に置きかえる。
確かめの場の作り直しは seed 279201〜279205。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
TEAL = "#3aa07a"          # common.py の GREEN は転がす打の境（20）に使われているので、緑の色はここで置く
SRC = "出典：作成者が置いた架空のデータ（記事2792）"


def topk_by_total(tot, k):
    """合計の少ない順（同じなら記号の若い順）に k 人の選手番号"""
    key = tot.astype(np.int64) * 1000 + np.arange(tot.shape[1])[None, :]
    return np.argsort(key, axis=1)[:, :k]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out):
    with open(c.RES / "a2792_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def new_rank(T, who, add):
    """who の合計に add を足したあとの順位（ほかの選手は変えない。同じ合計は同じ順位）"""
    ix = np.arange(len(T)); nt = T[ix, who] + add
    X = T.copy(); X[ix, who] = nt
    return (X < nt[:, None]).sum(axis=1) + 1


def blow(C, par, T, order, rk, pos, u):
    """pos 番目の選手の、基準＋3 未満の穴1つを基準＋3 に置きかえる。返り値：下がった順位・足した打数・前の順位"""
    ix = np.arange(len(T)); who = order[:, pos - 1]
    add = np.zeros(len(T), dtype=np.int64)
    for i in ix:
        s = C[i, :, who[i]]                              # (日, 穴)
        ok = np.argwhere(s < par + c.CAP_ADD)
        d, h = ok[int(u[i] * len(ok))]
        add[i] = par[h] + c.CAP_ADD - s[d, h]
    old = rk[ix, who]
    return new_rank(T, who, add) - old, add, old


def summ(drop, add, old):
    return {"drop_mean": R(drop.mean()), "drop_median": int(c.q_inv(drop, 0.5)), "drop_q10": int(c.q_inv(drop, 0.1)), "drop_q90": int(c.q_inv(drop, 0.9)),
            "drop_max": int(drop.max()), "no_drop_pct": R((drop == 0).mean() * 100), "add_mean": R(add.mean()), "start_rank_mean": R(old.mean()),
            "drop_per_stroke": R(drop.mean() / add.mean())}


def prep(X):
    T = c.totals(X).astype(np.int64)
    return T, topk_by_total(T, c.N_PLAYER), c.rank_min(T)


def main():
    t0 = time.time()
    out = start()
    holes, pl, S = c.simulate_field()
    par = holes["par"]; C = c.cap(S, holes)
    T, order, rk = prep(C); ix = np.arange(len(T))
    rng = np.random.default_rng(2792)
    u10 = rng.random(len(T)); u30 = rng.random(len(T))          # 10番目の1,000大会分を先に、30番目をあとに
    r10 = blow(C, par, T, order, rk, 10, u10); r30 = blow(C, par, T, order, rk, 30, u30)
    out["main"] = {"pos10": summ(*r10), "pos30": summ(*r30), "ratio_drop_30_over_10": R(r30[0].mean() / r10[0].mean())}
    sel = {}
    for pos in (10, 30):
        old = rk[ix, order[:, pos - 1]]; same = (T == T[ix, order[:, pos - 1]][:, None]).sum(1)
        sel[f"pos{pos}"] = {"start_rank_equals_pos_pct": R((old == pos).mean() * 100), "start_rank_min": int(old.min()), "start_rank_max": int(old.max()),
                            "tied_with_someone_pct": R((same > 1).mean() * 100), "same_total_people_mean": R(same.mean())}
    out["selection"] = sel
    # 20番目・50番目と、前後5人の平均（乱数は上の続き。種2792）
    posr = [dict(position="10番目（主な選び方）", **summ(*r10)), dict(position="30番目（主な選び方）", **summ(*r30))]
    for pos in (20, 50):
        posr.append(dict(position=f"{pos}番目", **summ(*blow(C, par, T, order, rk, pos, rng.random(len(T))))))
    for mid in (10, 30):
        rs = [blow(C, par, T, order, rk, p, rng.random(len(T))) for p in range(mid - 2, mid + 3)]
        posr.append(dict(position=f"{mid-2}〜{mid+2}番目の5人", **summ(*[np.concatenate(z) for z in zip(*rs)])))
    out["positions"] = posr
    # 1〜60番目の選手に、決まった打数だけ足す
    curve = []
    for pos in range(1, 61):
        who = order[:, pos - 1]; old = rk[ix, who]
        curve.append({"position": pos, **{f"drop_add{k}": R((new_rank(T, who, k) - old).mean()) for k in (1, 2, 3)}})
    out["fixed_add"] = [x for x in curve if x["position"] in (1, 10, 20, 30, 40, 50, 60)]
    # 1打きざみの混み具合：合計が並ぶ人・1打ごとの人数
    dens = []
    for pos in (10, 30):
        base = T[ix, order[:, pos - 1]]
        dens.append({"position": pos, **{f"others_at_plus{k}": R((T == (base + k)[:, None]).sum(1).mean() - (1 if k == 0 else 0)) for k in range(0, 4)}})
    out["crowding"] = dens

    def pair(X, holes_, u1, u2):
        T_, o_, r_ = prep(X); pr = holes_["par"]
        a, b = blow(X, pr, T_, o_, r_, 10, u1), blow(X, pr, T_, o_, r_, 30, u2)
        return {"drop_10th": R(a[0].mean()), "drop_30th": R(b[0].mean()), "median_10th": int(c.q_inv(a[0], 0.5)), "median_30th": int(c.q_inv(b[0], 0.5)),
                "add_10th": R(a[1].mean()), "add_30th": R(b[1].mean()), "ratio_30_over_10": R(b[0].mean() / a[0].mean())}
    rob = [dict(variant="主な置き方（上限ありの合計）", **pair(C, holes, u10, u30)),
           dict(variant="上限なしの合計で", **pair(S, holes, u10, u30))]
    del S
    for j in range(1, 6):
        sd = 2792 * 100 + j
        h2, _, S2 = c.simulate_field(seed=sd)
        rob.append(dict(variant=f"場を作り直す（seed {sd}）", **pair(c.cap(S2, h2), h2, u10, u30)))
        del S2
        print(sd, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    dump(out)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "positions.csv", posr)
    wcsv(c.DATA / "drop_by_position.csv", curve)
    wcsv(c.DATA / "tournaments.csv", [{"tournament": i + 1, "p10": f"P{order[i,9]+1:02d}", "rank10_before": int(r10[2][i]), "add10": int(r10[1][i]), "drop10": int(r10[0][i]),
                                       "p30": f"P{order[i,29]+1:02d}", "rank30_before": int(r30[2][i]), "add30": int(r30[1][i]), "drop30": int(r30[0][i])} for i in ix])

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    mx = int(max(r10[0].max(), r30[0].max())); x = np.arange(mx + 1)
    for off, r, col, nm in ((-0.2, r10, c.BLUE, "10番目の選手"), (0.2, r30, c.ORANGE, "30番目の選手")):
        ax.bar(x + off, np.bincount(r[0], minlength=mx + 1), width=0.4, color=col, label=f"{nm}（平均 {R(r[0].mean(),3):.3f}位）")
    ax.set_xticks(range(0, mx + 1, 2)); ax.set_xlabel("崩れ1回で下がった順位（位）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("同じ崩れ1回でも、30番目の選手のほうが多く下がる")
    c.save(fig, "a2792_drop_hist.png", SRC)

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    px = [z["position"] for z in curve]
    for k, col in ((3, c.ORANGE), (2, c.BLUE), (1, TEAL)):
        v = [z[f"drop_add{k}"] for z in curve]
        ax.plot(px, v, "-", color=col, lw=2); ax.text(20, v[19] + 0.35, f"{k}打足す", color=col, fontsize=10, ha="center")
        ax.plot([10, 30], [v[9], v[29]], "o", color=col, ms=5)
    for p in (10, 30):
        ax.axvline(p, color=c.GRAY, lw=0.9, ls=":")
    ax.set_xlim(0, 61); ax.set_ylim(0, 7.8); ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("足す前の並び（合計の少ない順で何番目か）"); ax.set_ylabel("下がる順位の平均（位）")
    ax.set_title("同じ打数を足しても、真ん中ほど順位が多く下がる")
    c.save(fig, "a2792_drop_by_position.png", SRC)

    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    y = np.arange(len(rob))[::-1]
    ax.barh(y + 0.19, [z["drop_10th"] for z in rob], height=0.36, color=c.BLUE, label="10番目"); ax.barh(y - 0.19, [z["drop_30th"] for z in rob], height=0.36, color=c.ORANGE, label="30番目")
    for yy, z in zip(y, rob):
        ax.text(z["drop_10th"] + 0.08, yy + 0.19, f"{z['drop_10th']:.3f}", va="center", fontsize=9); ax.text(z["drop_30th"] + 0.08, yy - 0.19, f"{z['drop_30th']:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([z["variant"] for z in rob], fontsize=9.5); ax.set_xlim(0, 9.5); ax.set_xlabel("下がった順位の平均（位）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("置き方を変えても、30番目のほうが多く下がる")
    c.save(fig, "a2792_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
