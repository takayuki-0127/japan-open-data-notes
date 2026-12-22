"""2797 同じ相手の件が1ms間隔で10件まとめて来ると、10件目は1件目より何ms遅れて終わり、ばらばらに来るときの何倍なのか？（順番を守る処理）

企画167の共通の場（場の種2793、16列）の列に、1つの相手の10件を足して流し直す。200回（別々の時刻に1回ずつ）。
まとめて＝1ms おき、ばらばら＝平均100ms のでたらめな間隔。場面の種2797。確かめの場の作り直しは 279701〜279705。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, lane_of, fifo_lanes, S_draw, field_check, FIELD_EXPECTED, q_inv, round_half_up,
                    S_MEAN, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2797
SRC = "出典：作成者が置いた架空のデータ（記事2797）。場の乱数の種 2793、足した10件の乱数の種 2797"
REPS = 200


def R(x, nd=4):
    return round_half_up(x, nd)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


class Lane:
    """1つの列の場の件と、足す前の終わりの時刻"""
    def __init__(self, F, hot_lane):
        ids = F["ids"]; hot = int(lane_of(ids[0])); r = 500
        while (int(lane_of(ids[r])) == hot) != hot_lane:
            r += 1
        self.rank, self.id, self.lane = r, int(ids[r]), int(lane_of(ids[r]))
        m = lane_of(F["key"]) == self.lane
        self.share = float(m.mean())
        self.t, self.S = F["t"][m], F["S"][m]
        self.end = fifo_lanes(self.t, self.S)["end"]

    def add(self, tb, Sb):
        """件を足して流す。足した件より前に来た件の終わりは変わらず、後に来た件は足した件に関係しないので、
        1件目が来た時刻から最後の件が来た時刻までの件だけを流せばよい（全部を流した値と同じ）"""
        a = np.searchsorted(self.t, tb[0], side="left"); b = np.searchsorted(self.t, tb[-1], side="right")
        f0 = float(self.end[a - 1]) if a else 0.0
        tt = np.r_[self.t[a:b], tb]; SS = np.r_[self.S[a:b], Sb]
        e = fifo_lanes(tt, SS, free0={0: f0})["end"][-len(tb):]
        between = (self.t[a:b] >= tb[0]) & (self.t[a:b] <= tb[-1])
        return e, float(self.S[a:b][between].sum()), int(between.sum())


def draws(reps=REPS):
    rng = np.random.default_rng(NO)
    T = rng.uniform(60_000, 3_540_000, reps)
    z = rng.standard_normal((reps, 10))
    g = rng.standard_exponential((reps, 10)) * 100.0
    return T, z, g


def experiment(L, T, z, g, n=10, step=1.0):
    """返り値：まとめて・ばらばらの、1〜n件目が来てから終わるまで（回×n）と、終わりの差など"""
    rb, rs, db, ds, sumS, oth, noth = [], [], [], [], [], [], []
    for i in range(len(T)):
        Sb = S_draw(z[i, :n])
        t1 = T[i] + np.arange(n) * step
        e, o, no = L.add(t1, Sb)
        rb.append(e - t1); db.append(e[-1] - e[0]); sumS.append(Sb[1:].sum()); oth.append(o); noth.append(no)
        t2 = T[i] + np.cumsum(np.r_[0, g[i, :n - 1]])
        e, _, _ = L.add(t2, Sb)
        rs.append(e - t2); ds.append(e[-1] - e[0])
    return {k: np.array(v) for k, v in dict(rb=rb, rs=rs, db=db, ds=ds, sumS=sumS, oth=oth, noth=noth).items()}


def summary(name, L, X, n, step):
    a, b = X["rb"][:, -1], X["rs"][:, -1]
    return {"variant": name, "n_items": n, "step_ms": step, "reps": len(a), "lane": L.lane, "lane_share_pct": R(100 * L.share),
            "last_minus_first_end_burst_ms": R(X["db"].mean()), "formula_ms": R((n - 1) * S_MEAN),
            "last_response_burst_ms": R(a.mean()), "last_response_spread_ms": R(b.mean()), "ratio": R(a.mean() / b.mean()),
            "first_response_burst_ms": R(X["rb"][:, 0].mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    L = Lane(F, False); H = Lane(F, True)
    T, z, g = draws()
    X = experiment(L, T, z, g)

    # 短く流す作りの確かめ：最初の5回は列の全部の件を流し直した値と比べる
    dmax = 0.0
    for i in range(5):
        for tb in (T[i] + np.arange(10) * 1.0, T[i] + np.cumsum(np.r_[0, g[i, :9]])):
            full = fifo_lanes(np.r_[L.t, tb], np.r_[L.S, S_draw(z[i])])["end"][-10:]
            dmax = max(dmax, float(np.abs(full - L.add(tb, S_draw(z[i]))[0]).max()))

    a, b = X["rb"][:, 9], X["rs"][:, 9]
    idle = X["db"] - X["sumS"] - X["oth"]
    out["main"] = {
        "key_rank0": L.rank, "key_id": L.id, "lane": L.lane, "lane_share_pct": R(100 * L.share), "reps": REPS,
        "end10_minus_end1_burst_ms": R(X["db"].mean()), "formula_9x5_ms": 9 * S_MEAN,
        "end10_minus_end1_burst_median_ms": R(q_inv(X["db"], 0.5)),
        "end10_minus_end1_burst_p10_ms": R(q_inv(X["db"], 0.1)), "end10_minus_end1_burst_p90_ms": R(q_inv(X["db"], 0.9)),
        "split_own_items_2to10_ms": R(X["sumS"].mean()), "split_other_customers_ms": R(X["oth"].mean()), "split_idle_ms": R(idle.mean()),
        "other_customers_items_mean": R(X["noth"].mean()), "reps_with_other_items": int((X["noth"] > 0).sum()),
        "end10_minus_end1_spread_ms": R(X["ds"].mean()),
        "response10_burst_ms": R(a.mean()), "response10_spread_ms": R(b.mean()), "ratio": R(a.mean() / b.mean()),
        "response10_burst_p90_ms": R(q_inv(a, 0.9)), "response10_spread_p90_ms": R(q_inv(b, 0.9)),
        "response1_burst_ms": R(X["rb"][:, 0].mean()),
        "reps_burst_longer": int((a > b).sum()),
        "response_all10_burst_ms": R(X["rb"].mean()), "response_all10_spread_ms": R(X["rs"].mean()),
        "short_vs_full_max_diff_lt_1e-6": bool(dmax < 1e-6)}
    pos = [{"position": k + 1, "burst_mean_ms": R(X["rb"][:, k].mean()), "burst_p90_ms": R(q_inv(X["rb"][:, k], 0.9)),
            "spread_mean_ms": R(X["rs"][:, k].mean()), "spread_p90_ms": R(q_inv(X["rs"][:, k], 0.9)),
            "ratio": R(X["rb"][:, k].mean() / X["rs"][:, k].mean())} for k in range(10)]
    out["by_position"] = pos

    # ---- 確かめ ----
    z20 = np.hstack([z, np.random.default_rng([NO, 1]).standard_normal((REPS, 10))])
    g20 = np.hstack([g, np.random.default_rng([NO, 2]).standard_exponential((REPS, 10)) * 100.0])
    r3 = np.random.default_rng([NO, 3])                      # あとの200回
    T4 = np.r_[T, r3.uniform(60_000, 3_540_000, REPS)]
    z4 = np.vstack([z, r3.standard_normal((REPS, 10))]); g4 = np.vstack([g, r3.standard_exponential((REPS, 10)) * 100.0])
    rob = [summary("主な置き方", L, X, 10, 1.0),
           summary("5件", L, experiment(L, T, z, g, n=5), 5, 1.0),
           summary("20件", L, experiment(L, T, z20, g20, n=20), 20, 1.0),
           summary("0.5msおき", L, experiment(L, T, z, g, step=0.5), 10, 0.5),
           summary("2msおき", L, experiment(L, T, z, g, step=2.0), 10, 2.0),
           summary("列14の相手", H, experiment(H, T, z, g), 10, 1.0),
           summary("400回", L, experiment(L, T4, z4, g4), 10, 1.0)]
    out["hot_lane_key"] = {"key_rank0": H.rank, "key_id": H.id, "lane": H.lane}
    del F
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k); LG = Lane(G, False)
        rob.append(summary(f"場を作り直す {k}", LG, experiment(LG, T, z, g), 10, 1.0)); del G
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "by_position.csv", pos)
    wcsv(DATA / "runs.csv", [{"run": i + 1, "t_ms": R(T[i]), "end10_minus_end1_burst_ms": R(X["db"][i]),
                              "response10_burst_ms": R(a[i]), "response10_spread_ms": R(b[i]),
                              "own_items_2to10_ms": R(X["sumS"][i]), "other_customers_ms": R(X["oth"][i])} for i in range(REPS)])

    # ---- 図1：何件目か ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(1, 11)
    ax.plot(x, [p["burst_mean_ms"] for p in pos], "o-", color=ORANGE, label="まとめて（1msおき）")
    ax.plot(x, [p["spread_mean_ms"] for p in pos], "o-", color=BLUE, label="ばらばら（平均100msおき）")
    ax.text(10, pos[9]["burst_mean_ms"] + 1.8, f"{pos[9]['burst_mean_ms']:.2f}ms", ha="center", fontsize=9.5)
    ax.text(10, pos[9]["spread_mean_ms"] + 1.8, f"{pos[9]['spread_mean_ms']:.2f}ms", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xlabel("何件目か"); ax.set_ylabel("来てから終わるまで（ms、200回の平均）")
    ax.set_ylim(0, pos[9]["burst_mean_ms"] * 1.18); ax.legend(frameon=False, loc="upper left")
    ax.set_title("まとめて来ると、後ろの件ほど終わるまでが長い")
    save(fig, f"a{NO}_by_position.png", SRC)

    # ---- 図2：200回の散らばり ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(0, np.ceil(max(a.max(), b.max()) / 5) * 5 + 5, 5)
    ax.hist(b, bins=bins, color=BLUE, alpha=0.75, label="ばらばら"); ax.hist(a, bins=bins, color=ORANGE, alpha=0.75, label="まとめて")
    ax.set_xlim(0, None); ax.set_xlabel("10件目が来てから終わるまで（ms、5ms刻み）"); ax.set_ylabel("回の数（200回のうち）")
    ax.legend(frameon=False); ax.set_title("10件目が終わるまでの時間の散らばり")
    save(fig, f"a{NO}_hist.png", SRC)

    # ---- 図3：置き方を変えたときの倍率 ----
    fig, ax = plt.subplots(figsize=(8, 5)); y = np.arange(len(rob))[::-1]
    ax.barh(y, [q["ratio"] for q in rob], color=[ORANGE] + [LIGHT] * 6 + [GRAY] * 5, height=0.65)
    for yy, q in zip(y, rob):
        ax.text(q["ratio"] + 0.1, yy, f"{q['ratio']:.2f}倍", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([q["variant"] for q in rob], fontsize=9.5)
    ax.set_xlim(0, max(q["ratio"] for q in rob) * 1.15); ax.set_xlabel("最後の件が来てから終わるまで：まとめて÷ばらばら（倍）")
    ax.set_title("置き方を変えたときの倍率")
    save(fig, f"a{NO}_robust.png", SRC + "。作り直した場の種 279701〜279705")
    print("sec", round(time.time() - t0, 1)); print(json.dumps(out["main"], ensure_ascii=False)); print(*rob, sep="\n"); print(*pos, sep="\n")


if __name__ == "__main__":
    main()
