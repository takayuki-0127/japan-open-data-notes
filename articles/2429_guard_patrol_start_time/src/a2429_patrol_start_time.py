"""2429 見回りの道を同じ周期で回る見張りでは、入口を出る時刻を選べば、見つかる割合は何%まで下がるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、見回りの見張り1人（90度・距離10、周期48秒）だけを当てる。
入口を出る時刻を 0〜47秒（1秒刻み）の48通りにして、全員を同じ時刻に出したときの見つかる割合を数える。
「時刻を選ぶ」を2通り数える：(a) 全員に同じ時刻（48通りでいちばん低い時刻）、
(b) 1人ずつ自分の道に合う時刻（48通りのどれかで見つからなければ見つからない）。
この場面は場面の乱数を使わない（通る人を作り直す確かめだけ make_walkers(seed=242901〜242905)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (make_walkers, walker_points, patrol_guard, detect, any_by_walker, in_view, field_check,
                    FIELD_EXPECTED, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2429
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画136の共通の場（乱数 seed 2421）、見回りの見張り1人"
PERIOD = 48.0
# 見回りの道の4辺の始まりの点と進む量（common.patrol_pos と同じ並び・同じ計算の順）
P0X = c.PATROL_LOOP[:4, 0]; P0Y = c.PATROL_LOOP[:4, 1]
DX = c.PATROL_LOOP[1:, 0] - P0X; DY = c.PATROL_LOOP[1:, 1] - P0Y
FACES = np.array([0.0, 90.0, 180.0, 270.0])


def patrol_seen(pts, t, angle=90.0, rng_=10.0, pspeed=1.0):
    """時刻 t（点ごと）に見回りの見張りの見える所にあるか。
    見回りの速さ pspeed は、速さ1の見回りの時刻 pspeed×t の位置と同じ（周期 48÷pspeed 秒）。
    common.patrol_pos と同じ式を、表から引く形にして速くしたもの（値が同じことを main で確かめる）"""
    s = ((t * pspeed) % PERIOD) * 1.0
    j = np.minimum((s // 12.0).astype(np.int64), 3)
    frac = (s - 12.0 * j) / 12.0
    gx = P0X[j] + frac * DX[j]
    gy = P0Y[j] + frac * DY[j]
    return in_view(pts["x"], pts["y"], gx, gy, FACES[j], angle, rng_)


def found_at(pts, t, **kw):
    return any_by_walker(patrol_seen(pts, t, **kw), pts)


def scan(pts, starts, t0_random, **kw):
    """出る時刻の並び starts（全員同じ）ごとの見つかる人（真偽、starts×人）と、でたらめに出る（共通の場の t0）場合"""
    F = np.array([found_at(pts, pts["el"] + s, **kw) for s in starts])
    rnd = found_at(pts, pts["el"] + t0_random[pts["w"]], **kw)
    by = F.mean(axis=1)
    safe_n = (~F).sum(axis=0)
    return F, {
        "n_choices": int(len(starts)),
        "random_start": float(rnd.mean()),
        "best_common_t": float(starts[int(by.argmin())]), "best_common": float(by.min()),
        "worst_common_t": float(starts[int(by.argmax())]), "worst_common": float(by.max()),
        "mean_over_t": float(by.mean()),
        "best_each": float((safe_n == 0).mean()),
        "safe_n_mean": float(safe_n.mean()),
    }, by


def r(v, nd):
    return round_half_up(v, nd)


def main():
    T0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got,
                           "all_equal": all(got[k] == FIELD_EXPECTED[k] for k in FIELD_EXPECTED) and set(got) == set(FIELD_EXPECTED)}}
    print("field", round(time.time() - T0, 1))

    wk = make_walkers()
    pts = walker_points(wk)
    # 速くした見回りの計算が common の detect と点ごとに同じか（でたらめに出る時刻、出る時刻7秒・31秒）
    pg = patrol_guard(rng_=10.0)
    same = []
    for t in (None, 7.0, 31.0):
        pp = dict(pts)
        if t is not None:
            pp["t"] = pts["el"] + t
        a = c.seen_points(pp, pg)
        b = patrol_seen(pp, pp["t"])
        same.append(bool(np.array_equal(a, b)))
    common_random = float(detect(pts, [pg])["found"].mean())

    starts = np.arange(48.0)
    F, m, by = scan(pts, starts, wk["t0"])
    safe_n = (~F).sum(axis=0)
    best = int(by.argmin()); worst = int(by.argmax())
    m.update({"check_fast_equals_common": same, "random_start_by_common_detect": common_random,
              "rate_by_start": by.tolist(),
              "best_neighbors": {"t-1": float(by[(best - 1) % 48]), "t+1": float(by[(best + 1) % 48])},
              "n_starts_below_40pct": int((by < 0.40).sum()),
              "n_starts_above_80pct": int((by > 0.80).sum()),
              "safe_n_hist": np.bincount(safe_n, minlength=49).tolist(),
              "safe_n_1_or_2": float(np.isin(safe_n, (1, 2)).mean()),
              "safe_n_ge_24": float((safe_n >= 24).mean()),
              "found_at_best_and_safe_elsewhere": float((F[best] & (safe_n > 0)).mean())})
    m["drop_a_pt"] = 100 * (m["random_start"] - m["best_common"])
    m["drop_b_pt"] = 100 * (m["random_start"] - m["best_each"])
    m["ratio_a"] = m["best_common"] / m["random_start"]
    m["ratio_b"] = m["best_each"] / m["random_start"]
    m["mean_over_t_minus_random_pt"] = 100 * (m["mean_over_t"] - m["random_start"])
    out["main"] = m
    print("main", round(time.time() - T0, 1))

    # ---- 確かめ ----
    rob = [{"variant": "1秒刻み（主な数え方）", **{k: m[k] for k in ("n_choices", "random_start", "best_common_t", "best_common",
                                                                 "worst_common_t", "worst_common", "mean_over_t", "best_each", "safe_n_mean")}}]
    def add(name, starts_, pts_=pts, t0_=wk["t0"], **kw):
        _, mm, by_ = scan(pts_, starts_, t0_, **kw)
        rob.append({"variant": name, **{k: mm[k] for k in ("n_choices", "random_start", "best_common_t", "best_common",
                                                          "worst_common_t", "worst_common", "mean_over_t", "best_each", "safe_n_mean")}})
        print(name, round(time.time() - T0, 1))
        return by_
    # 0.5秒刻み（96通り）：整数の時刻は主な数え方の結果を使い、半端の48通りだけを新しく数える
    Fh = np.array([found_at(pts, pts["el"] + s) for s in np.arange(0.5, 48.0, 1.0)])
    Fall = np.empty((96, F.shape[1]), dtype=bool); Fall[0::2] = F; Fall[1::2] = Fh
    by_half = Fall.mean(axis=1); sn = (~Fall).sum(axis=0); hs = np.arange(0.0, 48.0, 0.5)
    rob.append({"variant": "0.5秒刻み（96通り）", "n_choices": 96, "random_start": m["random_start"],
                "best_common_t": float(hs[int(by_half.argmin())]), "best_common": float(by_half.min()),
                "worst_common_t": float(hs[int(by_half.argmax())]), "worst_common": float(by_half.max()),
                "mean_over_t": float(by_half.mean()), "best_each": float((sn == 0).mean()), "safe_n_mean": float(sn.mean())})
    del Fh, Fall
    print("half", round(time.time() - T0, 1))
    add("見える角度60度", starts, angle=60.0)
    add("見える角度180度", starts, angle=180.0)
    add("距離5", starts, rng_=5.0)
    by_slow = add("見回りの速さ0.5（周期96秒、96通り）", np.arange(96.0), pspeed=0.5)
    by_fast = add("見回りの速さ2（周期24秒、24通り）", np.arange(24.0), pspeed=2.0)
    del pts
    for k in range(1, 6):
        wk2 = make_walkers(seed=NO * 100 + k)
        p2 = walker_points(wk2)
        add(f"通る人を作り直す（seed {NO * 100 + k}）", starts, pts_=p2, t0_=wk2["t0"])
        del p2, wk2
    out["robust"] = rob
    reb = [x for x in rob if x["variant"].startswith("通る人を作り直す")]
    out["rebuild_range"] = {k: [min(x[k] for x in reb), max(x[k] for x in reb)]
                            for k in ("random_start", "best_common", "worst_common", "best_each")}
    out["rebuild_best_t"] = [x["best_common_t"] for x in reb]
    out["half_grid_rate_by_start"] = by_half.tolist()
    out["run_sec"] = round(time.time() - T0, 1)

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "rate_by_start.csv", "w", encoding="utf-8") as f:
        f.write("start_s,found_rate_step1,found_rate_step05\n")
        for i, s in enumerate(np.arange(0.0, 48.0, 0.5)):
            v1 = f"{by[int(s)]:.4f}" if s == int(s) else ""
            f.write(f"{s:.1f},{v1},{by_half[i]:.4f}\n")
    with open(DATA / "safe_starts_hist.csv", "w", encoding="utf-8") as f:
        f.write("n_safe_starts_of_48,walkers\n")
        for i, v in enumerate(m["safe_n_hist"]):
            f.write(f"{i},{v}\n")

    # ---- 図1：出る時刻ごとの見つかる割合 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.plot(np.arange(0.0, 48.0, 0.5), 100 * by_half, color=LIGHT, lw=1.2, label="0.5秒刻み")
    ax.plot(starts, 100 * by, "o-", color=BLUE, ms=3.5, lw=1.4, label="1秒刻み（全員が同じ時刻に出る）")
    ax.axhline(100 * m["random_start"], color=GRAY, ls="--", lw=1.2, label=f"出る時刻がでたらめ（0〜600秒） {100 * m['random_start']:.2f}%")
    ax.axhline(100 * m["best_each"], color=ORANGE, ls="--", lw=1.2, label=f"1人ずつ時刻を選ぶ {100 * m['best_each']:.2f}%")
    ax.annotate(f"{best}秒 {100 * m['best_common']:.2f}%", (best, 100 * m["best_common"]), (best + 3, 100 * m["best_common"] - 10),
                fontsize=9, arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8})
    ax.annotate(f"{worst}秒 {100 * m['worst_common']:.2f}%", (worst, 100 * m["worst_common"]), (worst - 15, 100 * m["worst_common"] + 2),
                fontsize=9, arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8})
    ax.set_xlim(-1, 48); ax.set_ylim(0, 105); ax.set_xticks(range(0, 49, 6))
    ax.set_xlabel("入口を出る時刻（秒。見回りが (14,14) を出た時刻を0、周期48秒）")
    ax.set_ylabel("見つかる割合（%）")
    ax.set_title("見回りの見張り1人（90度・距離10）：全員が同じ時刻に出たときの見つかる割合")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    save(fig, f"a{NO}_rate_by_start.png", SRC)

    # ---- 図2：3つの数え方（主な置き方と確かめ） ----
    show = ["1秒刻み（主な数え方）", "見える角度60度", "見える角度180度", "距離5", "見回りの速さ0.5（周期96秒、96通り）", "見回りの速さ2（周期24秒、24通り）"]
    labs = ["主な置き方\n（90度・距離10）", "角度60度", "角度180度", "距離5", "見回りの速さ0.5\n（周期96秒）", "見回りの速さ2\n（周期24秒）"]
    rows = [next(x for x in rob if x["variant"] == s) for s in show]
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    xs = np.arange(len(rows)); w = 0.26
    for i, (key, col, lab) in enumerate([("random_start", GRAY, "出る時刻がでたらめ"), ("best_common", BLUE, "(a) 全員に同じ時刻（いちばん低い時刻）"),
                                         ("best_each", ORANGE, "(b) 1人ずつ時刻を選ぶ")]):
        v = [100 * x[key] for x in rows]
        ax.bar(xs + (i - 1) * w, v, w, color=col, label=lab)
        for xx, vv in zip(xs + (i - 1) * w, v):
            ax.text(xx, vv + 1, f"{vv:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0, 105); ax.set_ylabel("見つかる割合（%）")
    ax.set_title("出る時刻の選び方で見つかる割合はどこまで下がるか")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, f"a{NO}_three_ways.png", SRC + "。周期の中の1秒刻み（0.5は96通り、2は24通り）")

    # ---- 図3：1人ずつの、見つからない出る時刻の数 ----
    h = np.array(m["safe_n_hist"])
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.bar([0], h[:1], color=ORANGE, width=0.8, label=f"0通り：どの時刻でも見つかる（{h[0]:,}人）")
    ax.bar(np.arange(1, 49), h[1:], color=BLUE, width=0.8, label="1通り以上：見つからない時刻がある")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    ax.set_xlim(-1, 49); ax.set_xticks(range(0, 49, 6))
    ax.set_xlabel("48通りの出る時刻のうち、見つからない時刻の数")
    ax.set_ylabel("人数（10,000人のうち）")
    ax.set_title("1人ずつ見ると、ほとんどの人に見つからない出る時刻がある")
    save(fig, f"a{NO}_safe_starts_hist.png", SRC)
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
