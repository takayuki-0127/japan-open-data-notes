"""2425 向きを4秒ごとに90度ずつ変える見張りは、止まった見張りより見つかる割合が何%上がるのか、下がるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、既定の3人（G1〜G3、90度・距離5）を当てる。
止まり（最初の向きのまま）と、4秒ごとに90度ずつ反時計回りに向きを変える決まりを比べる。比べに既定の5秒ごと。
確かめ：見張り1人ずつ（G1・G2・G3）、2・3・6・8・10秒ごと、距離10、通る人を作り直す（make_walkers(seed=242501〜242505)）、
見張りごとに止まった向きを4通り（最初の向き＋0・90・180・270度）にした場合。
この場面は場面の乱数を使わない（通る人の作り直しだけ seed=2425×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, seen_points, any_by_walker, field_check, FIELD_EXPECTED,
                    DEFAULT_GUARDS, GUARDS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2425
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。見張りの視界の共通の場（通る人10,000人、乱数 seed 2421）"
INTERVALS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def by_guard(pts, gs):
    """見張りごとに、その見張りの見える所に1点でも入った人（一瞬の決まり）"""
    return np.array([any_by_walker(seen_points(pts, g), pts) for g in gs])


def rates(pts, turn, rng_=5.0):
    b = by_guard(pts, [guard(n, turn=turn, rng_=rng_) for n in DEFAULT_GUARDS])
    return {"found": float(b.any(axis=0).mean()), "by": b.mean(axis=1).tolist()}


def comp(st, t4):
    return {"static": st, "turn4": t4, "diff_pt": t4 - st, "ratio": t4 / st, "ratio_minus1": t4 / st - 1}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    wk = make_walkers()
    pts = walker_points(wk)

    # ---- 主な比べ：止まり・4秒ごと・5秒ごと（3人） ----
    r_st = rates(pts, None); r4 = rates(pts, 4.0); r5 = rates(pts, 5.0)
    out["main"] = {"static": r_st, "turn4": r4, "turn5": r5,
                   "three": comp(r_st["found"], r4["found"]),
                   "turn5_vs_static": comp(r_st["found"], r5["found"]),
                   "per_guard_alone": {n: comp(r_st["by"][i], r4["by"][i]) for i, n in enumerate(DEFAULT_GUARDS)}}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：間隔 2〜10秒（距離5 と距離10） ----
    by_int = []
    for rg in (5.0, 10.0):
        st = r_st if rg == 5.0 else rates(pts, None, rg)
        by_int.append({"range": rg, "interval": "止まり", "found": st["found"], "by": st["by"]})
        for iv in INTERVALS:
            r = (r4 if iv == 4.0 else r5 if iv == 5.0 else rates(pts, iv)) if rg == 5.0 else rates(pts, iv, rg)
            by_int.append({"range": rg, "interval": iv, "found": r["found"], "by": r["by"]})
    out["by_interval"] = by_int
    d10 = [x for x in by_int if x["range"] == 10.0]
    out["range10"] = comp(d10[0]["found"], [x for x in d10 if x["interval"] == 4.0][0]["found"])
    print("interval", round(time.time() - t0, 1))

    # ---- 確かめ2：見張りごとに止まった向き4通り（距離5） ----
    faces = []
    for n in DEFAULT_GUARDS:
        f0 = GUARDS[n][2]
        for k in range(4):
            g = guard(n, turn=None, face=(f0 + 90 * k) % 360)
            r = float(any_by_walker(seen_points(pts, g), pts).mean())
            faces.append({"guard": n, "face": (f0 + 90 * k) % 360, "is_first": k == 0, "found": r})
    out["faces"] = faces
    out["faces_summary"] = {}
    for i, n in enumerate(DEFAULT_GUARDS):
        fs = [x for x in faces if x["guard"] == n]
        v = [x["found"] for x in fs]
        out["faces_summary"][n] = {"first_face": fs[0]["found"], "mean4": float(np.mean(v)),
                                   "rank_of_first": int(1 + sum(x > fs[0]["found"] for x in v)),
                                   "turn4_alone": r4["by"][i]}
    print("faces", round(time.time() - t0, 1))
    del pts

    # ---- 確かめ3：通る人を作り直す ----
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        p = walker_points(make_walkers(seed=sd))
        a, b = rates(p, None)["found"], rates(p, 4.0)["found"]
        seeds.append(dict(seed=sd, **comp(a, b)))
        del p
    out["by_seed"] = seeds
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    m = out["main"]
    wcsv(RES / "main_static_vs_turn.csv",
         [dict(case="3人", static=m["static"]["found"], turn4=m["turn4"]["found"], turn5=m["turn5"]["found"])]
         + [dict(case=f"{n}だけ", static=m["static"]["by"][i], turn4=m["turn4"]["by"][i], turn5=m["turn5"]["by"][i])
            for i, n in enumerate(DEFAULT_GUARDS)])
    wcsv(RES / "robust.csv",
         [dict(variant="共通の場（距離5、seed 2421）", **out["main"]["three"]), dict(variant="距離10", **out["range10"])]
         + [dict(variant=f"通る人の種{x['seed']}", **{k: v for k, v in x.items() if k != "seed"}) for x in seeds])
    wcsv(DATA / "found_by_interval.csv",
         [{"range": x["range"], "interval": str(x["interval"]), "found": x["found"],
           "G1": x["by"][0], "G2": x["by"][1], "G3": x["by"][2]} for x in by_int])
    wcsv(DATA / "found_by_static_face.csv", [dict(x, is_first=str(x["is_first"])) for x in faces])

    # ---- 図1：止まり・4秒・5秒（3人と1人ずつ） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    cases = ["3人（G1〜G3）"] + [f"{n}だけ" for n in DEFAULT_GUARDS]
    vals = [[m["static"]["found"]] + m["static"]["by"], [m["turn4"]["found"]] + m["turn4"]["by"],
            [m["turn5"]["found"]] + m["turn5"]["by"]]
    labs = ["止まり（最初の向き）", "4秒ごとに90度", "5秒ごとに90度（既定）"]
    cols = [GRAY, BLUE, LIGHT]
    x = np.arange(4); w = 0.27
    for j, (v, lb, c) in enumerate(zip(vals, labs, cols)):
        xx = x + (j - 1) * w
        ax.bar(xx, np.array(v) * 100, w, color=c, label=lb)
        for xi, vi in zip(xx, v):
            ax.text(xi, vi * 100 + 1, f"{vi * 100:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(cases)
    ax.set_ylim(0, 100); ax.set_ylabel("見つかる割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("置いた向きでは、4秒ごとに回すと3人で見つかる割合は下がった（1人ずつでは G1 だけ上がる）")
    save(fig, f"a{NO}_static_vs_turn.png", SRC + "。90度・距離5、一瞬入れば見つかる決まり")

    # ---- 図2：向きを変える間隔（距離5・10） ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, rg in zip(axs, (5.0, 10.0)):
        rows = [x for x in by_int if x["range"] == rg]
        st = rows[0]["found"] * 100
        iv = [x["interval"] for x in rows[1:]]; v = [x["found"] * 100 for x in rows[1:]]
        ax.plot(iv, v, "o-", color=BLUE, label="間隔ごとに90度回す")
        ax.axhline(st, color=ORANGE, lw=1.4, ls="--", label=f"止まり {st:.2f}%")
        for a, b in zip(iv, v):
            ax.text(a + 0.15, b + (0.12 if rg == 5.0 else 0.06), f"{b:.2f}", ha="left", va="bottom", fontsize=8)
        ax.set_xticks(iv); ax.set_xticklabels([f"{int(a)}" for a in iv])
        ax.set_xlabel("向きを変える間隔（秒）"); ax.set_ylabel("見つかる割合（%）")
        lo = min(v + [st]); hi = max(v + [st])
        ax.set_ylim(lo - 1.5, hi + 1.0)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_title(f"距離{int(rg)}（3人・90度）", fontsize=11)
    fig.suptitle("距離5 では2秒ごとだけ止まりより高く、距離10 ではどの間隔でも止まりより高い", y=1.02)
    save(fig, f"a{NO}_by_interval.png", SRC + "。一瞬入れば見つかる決まり", y=-0.03)

    # ---- 図3：止まった向き4通り（見張り1人ずつ） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    dirname = {0: "右", 90: "上", 180: "左", 270: "下"}
    for i, n in enumerate(DEFAULT_GUARDS):
        fs = sorted([x for x in faces if x["guard"] == n], key=lambda z: z["face"])
        xx = i * 5 + np.arange(4)
        cs = [ORANGE if x["is_first"] else LIGHT for x in fs]
        ax.bar(xx, [x["found"] * 100 for x in fs], 0.8, color=cs)
        for xi, x0 in zip(xx, fs):
            ax.text(xi, x0["found"] * 100 + 0.6, f"{x0['found'] * 100:.1f}", ha="center", va="bottom", fontsize=8)
        tv = r4["by"][i] * 100
        ax.hlines(tv, xx[0] - 0.45, xx[-1] + 0.45, color=BLUE, lw=1.6, label="4秒ごとに回す（1人）" if i == 0 else None)
    ax.set_xticks([i * 5 + k for i in range(3) for k in range(4)])
    ax.set_xticklabels([f"{dirname[f]}" for _ in DEFAULT_GUARDS for f in (0, 90, 180, 270)], fontsize=9)
    for i, n in enumerate(DEFAULT_GUARDS):
        ax.text(i * 5 + 1.5, -7.5, n, ha="center", va="top", fontsize=10, transform=ax.transData)
    ax.bar([np.nan], [np.nan], color=ORANGE, label="止まり：最初の向き")
    ax.bar([np.nan], [np.nan], color=LIGHT, label="止まり：ほかの向き")
    ax.set_ylim(0, 50); ax.set_ylabel("1人で見つける割合（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)
    ax.set_title("G2・G3 は最初の向きが4つの中でいちばん高く、G1 は左向きのほうが高い", pad=10)
    save(fig, f"a{NO}_static_faces.png", SRC + "。見張り1人だけ、90度・距離5、止まった向きは右・上・左・下", y=-0.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
