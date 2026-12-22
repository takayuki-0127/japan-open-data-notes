"""2679 同じ音が同じ瞬間に10個来るとき、同じ音は1つにまとめる決まりにすると、消える音は何%減るのか？（同時に鳴る音）

burst_field(2679)：ひとつずつの音が1秒に30、同じ音が10個まとめて来る出来事が1秒に1（音の数は平均1秒に40）。
まとめない並びと、同じ音を1つにまとめた並びを、上限32・新しい音を鳴らさない決まりで流す。
「消える音」はもとの音の数で数える（まとめた音が消えたら10個分）。
くらべに、でたらめに来る共通の場（場の種2673）の値も出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    N_SCENES, T_SCENE, WARM, DUR_MU, DUR_SIG, DUR_RANGE, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2679
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のゲームの効果音、同じ瞬間に来る音の置き方は seed {NO}"


def burst_lean(seed, N=N_SCENES, single_rate=30.0, burst_rate=1.0, size=10, T=T_SCENE, warm=WARM):
    """common.burst_field と同じ乱数・同じ並べ方で、t・dur・tm・durm・wm を作る（gid は作らない）。
    途中の配列を早めに捨て、メモリを1GB 以内に収めるために書き直したもの。値は burst_field と同じになる
    （来た時刻で安定に並べ替え、同じ時刻ならひとつずつの音が先・まとめて来る音はその後、の順も同じ）"""
    rng = np.random.default_rng(seed)
    L = T + warm

    def draw(r):
        m = int(np.ceil(r * L + 8 * np.sqrt(r * L) + 10))
        tt = np.cumsum(rng.standard_exponential((N, m)), axis=1) / r - warm
        zz = rng.standard_normal((N, m))
        dd = np.clip(np.exp(DUR_MU + DUR_SIG * zz), *DUR_RANGE)
        tt[tt >= T] = np.inf
        return tt, dd

    def merge(ta, tb_, arrs):
        tt = np.concatenate([ta, tb_], 1)
        order = np.argsort(tt, axis=1, kind="stable")
        tt = np.take_along_axis(tt, order, 1)
        m = int(np.isfinite(tt).sum(1).max())
        out = [np.ascontiguousarray(tt[:, :m])]
        del tt
        for a, b in arrs:
            x = np.take_along_axis(np.concatenate([a, b], 1), order, 1)
            out.append(np.ascontiguousarray(x[:, :m]))
            del x
        return out
    t1, d1 = draw(single_rate)
    t2, d2 = draw(burst_rate)
    tm, durm, wm = merge(t1, t2, [(d1, d2), (np.ones_like(t1), np.full_like(t2, size))])
    t, dur = merge(t1, np.repeat(t2, size, axis=1), [(d1, np.repeat(d2, size, axis=1))])
    return {"t": t, "dur": dur, "tm": tm, "durm": durm, "wm": wm, "T": T}


def pair(single_rate=30.0, burst_rate=1.0, size=10, limit=32, keep=False):
    B = burst_lean(NO, single_rate=single_rate, burst_rate=burst_rate, size=size)
    o1 = simulate(B["t"], B["dur"], limit)
    o2 = simulate(B["tm"], B["durm"], limit, w=B["wm"])
    cnt = np.isfinite(B["t"]) & (B["t"] >= 0)
    r = {"single_rate": single_rate, "burst_rate": burst_rate, "size": size, "limit": limit,
         "group_share_pct": burst_rate * size / (single_rate + burst_rate * size) * 100,
         "n_per_scene": float(o1["n"].mean()), "n_w_per_scene": float(o2["n_w"].mean()),
         "merged_events_per_scene": float(o2["n"].mean()), "dur_mean": float(B["dur"][cnt].mean()),
         "unmerged_lost_per_scene": float(o1["lost"].mean()), "unmerged_loss_pct": float(loss_pct(o1)),
         "merged_lost_w_per_scene": float(o2["lost_w"].mean()), "merged_loss_pct": float(o2["lost_w"].sum() / o2["n_w"].sum() * 100),
         "merged_lost_count_per_scene": float(o2["lost"].mean()),
         "reduction_pct": float((1 - o2["lost_w"].sum() / o1["lost"].sum()) * 100),
         "reduction_count_pct": float((1 - o2["lost"].sum() / o1["lost"].sum()) * 100)}
    r["formula_pct"] = loss_formula(limit, (single_rate + burst_rate * size) * r["dur_mean"]) * 100
    if keep:
        return r, o1, o2
    del B
    return r


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rand = {}
    for K in (24, 32, 40):
        o = simulate(F["t"], F["dur"], K)
        rand[K] = float(loss_pct(o))
    del F
    print("field", round(time.time() - t0, 1))

    m, o1, o2 = pair(keep=True)
    m["random_field_loss_pct"] = rand[32]
    out["main"] = m
    with open(DATA / "scene_lost.csv", "w", encoding="utf-8") as f:
        f.write("scene,n,unmerged_lost,merged_lost_w,merged_lost_count\n")
        for s in range(len(o1["n"])):
            f.write(f"{s + 1},{int(o1['n'][s])},{int(o1['lost'][s])},{int(o2['lost_w'][s])},{int(o2['lost'][s])}\n")
    del o1, o2
    print("main", round(time.time() - t0, 1))

    rob = [dict(variant="主な比べ（10個・1秒に1・上限32）", **m)]
    # まとめて来る音の割合を変える（1秒の音の数40 のまま）
    share = []
    for sr, br in ((35.0, 0.5), (30.0, 1.0), (20.0, 2.0), (10.0, 3.0)):
        r = m if (sr, br) == (30.0, 1.0) else pair(sr, br)
        share.append(r)
        if r is not m:
            rob.append(dict(variant=f"まとめて来る出来事 1秒に{br:g}（ひとつずつ1秒に{sr:g}）", **r))
        print("share", br, round(time.time() - t0, 1))
    # 10個を5個・20個に（1秒の音の数40 のまま）
    for size, br in ((5, 2.0), (20, 0.5)):
        rob.append(dict(variant=f"{size}個ずつ（出来事 1秒に{br:g}）", **pair(30.0, br, size)))
        print("size", size, round(time.time() - t0, 1))
    # 上限24・40
    for K in (24, 40):
        r = pair(limit=K)
        r["random_field_loss_pct"] = rand[K]
        rob.append(dict(variant=f"上限{K}", **r))
        print("K", K, round(time.time() - t0, 1))
    out["robust"] = rob
    out["random_field_loss_pct"] = {str(k): v for k, v in rand.items()}

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = ["variant", "single_rate", "burst_rate", "size", "limit", "group_share_pct", "n_per_scene", "unmerged_lost_per_scene", "unmerged_loss_pct",
          "merged_lost_w_per_scene", "merged_loss_pct", "merged_lost_count_per_scene", "reduction_pct", "reduction_count_pct", "formula_pct"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    # ---- 図1：まとめない・まとめる・でたらめに来る場 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = [rand[32], m["unmerged_loss_pct"], m["merged_loss_pct"]]
    labs = ["でたらめに来る場\n（共通の場）", "同じ音が10個ずつ来る\nまとめない", "同じ音が10個ずつ来る\n1つにまとめる"]
    ax.bar(range(3), v, color=[GRAY, BLUE, ORANGE], width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.4, f"{vv:.3f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("鳴らずに消えた音の割合（%、もとの音の数で）"); ax.set_ylim(0, max(v) * 1.2)
    ax.set_title(f"まとめると、消える音は{m['reduction_pct']:.3f}%減る（上限32）")
    save(fig, f"a{NO}_merge_main.png", SRC + "。どれも1秒に平均40の音・上限32・新しい音を鳴らさない決まり・10,000場面")

    # ---- 図2：まとめて来る音の割合ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [r["group_share_pct"] for r in share]
    ax.plot(xs, [r["unmerged_loss_pct"] for r in share], "o-", color=BLUE, label="まとめない")
    ax.plot(xs, [r["merged_loss_pct"] for r in share], "s-", color=ORANGE, label="1つにまとめる")
    ax.axhline(rand[32], color=GRAY, ls=":", lw=1.2)
    ax.text(xs[0], rand[32] + 0.8, f"でたらめに来る場 {rand[32]:.3f}%", color=GRAY, fontsize=9)
    for r in share:
        ax.text(r["group_share_pct"], r["unmerged_loss_pct"] + 1.0, f"{r['reduction_pct']:.1f}%減", ha="center", fontsize=9)
    ax.set_xticks(xs); ax.set_xticklabels([f"{x:.1f}%" for x in xs])
    ax.set_xlabel("音のうち、同じ音が10個ずつ同じ瞬間に来る分の割合（作成者が置いた値）")
    ax.set_ylabel("鳴らずに消えた音の割合（%）"); ax.set_ylim(0, max(r["unmerged_loss_pct"] for r in share) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("何%減るかは、同じ瞬間に来る音の割合の置き方で大きく変わる")
    save(fig, f"a{NO}_by_group_share.png", SRC + "。1秒に平均40の音・上限32。主な比べは25.0%")

    # ---- 図3：まとめる個数・上限 ----
    vs = [r for r in rob if r["variant"].startswith(("5個", "20個", "上限"))]
    vs = [vs[0], rob[0], vs[1], vs[2], vs[3]]
    labs = ["5個ずつ", "10個ずつ\n（主な比べ）", "20個ずつ", "上限24", "上限40"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    xx = np.arange(len(vs))
    ax.bar(xx - 0.18, [r["unmerged_loss_pct"] for r in vs], width=0.36, color=BLUE, label="まとめない")
    ax.bar(xx + 0.18, [r["merged_loss_pct"] for r in vs], width=0.36, color=ORANGE, label="1つにまとめる")
    for i, r in enumerate(vs):
        ax.text(i, max(r["unmerged_loss_pct"], r["merged_loss_pct"]) + 1.0, f"{r['reduction_pct']:.1f}%減", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("鳴らずに消えた音の割合（%）"); ax.set_ylim(0, max(r["unmerged_loss_pct"] for r in vs) * 1.2)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("まとめる個数と上限を変えた確かめ")
    save(fig, f"a{NO}_by_size_limit.png", SRC + "。1秒に平均40の音。個数を変えても、同じ瞬間に来る分は音の25%のまま")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
