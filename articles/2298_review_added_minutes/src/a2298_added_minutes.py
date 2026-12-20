"""2298 見直し1回に2分かかると、1試合は平均何分延び、当たれば回数が残る決まりではどうなるのか？（判定の見直し）

企画125の共通の場（場の種2289、1,000シーズン）で、既定の見直しの決まり（1試合1チーム2回まで・q≥0.5・
当たっても回数は減る・見直す人1人）と、当たれば回数が残る決まり（覆ったら回数を減らさない）を同じ場に当てる。
延びる時間＝1試合の求めた数（両チーム合わせて）×2分（作りどおり）。新しく数えるのは、延びの分布
（0分の試合・8分以上の試合の割合、90%点、いちばん多い試合）。
確かめ：1回1分・3分（比例する作りどおり）、q の線0.7、当たれば残る決まりに1チーム1試合の合計の上限
（3・4・5回まで）を足した置き方、場の種 229801〜229805（200シーズン）。
この場面は場面の乱数を使わない（場面の種2298は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (iter_field, review, field_check, q_inv, FIELD_EXPECTED, LATE_T,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2298
MIN_PER = 2.0
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画125の共通の場（乱数 seed 2289、1,000シーズン）"


def review_cap(F, limit=2, threshold=0.5, cap=None):
    """当たれば回数が残る決まり（common.review の keep_on_success=True と同じ進め方）に、
    1チーム1試合で求められる合計の上限 cap を足したもの。cap=None なら上限なし（common.review と同じ）。
    返り値：試合ごとの求めた数（両チーム合わせて）"""
    G, S = F["q"].shape
    left_h = np.full(G, limit, dtype=np.int64); left_a = left_h.copy()
    used_h = np.zeros(G, dtype=np.int64); used_a = used_h.copy()
    big = np.iinfo(np.int64).max if cap is None else cap
    verdict = (F["wrong"][..., None] ^ F["rev_err"][..., :1]).sum(axis=2) * 2 > 1
    want = F["q"] >= threshold
    n_chal = np.zeros(G, dtype=np.int64)
    for j in range(S):
        ah = F["against_is_home"][:, j]
        left = np.where(ah, left_h, left_a); used = np.where(ah, used_h, used_a)
        ch = want[:, j] & (left > 0) & (used < big)
        ov = ch & verdict[:, j]
        spend = ch & ~ov
        left_h = left_h - (spend & ah); left_a = left_a - (spend & ~ah)
        used_h = used_h + (ch & ah); used_a = used_a + (ch & ~ah)
        n_chal += ch
    return n_chal


def summ_minutes(n_chal, per=MIN_PER):
    m = n_chal * per
    mx = int(n_chal.max())
    return {"mean_min": float(m.mean()), "mean_chal": float(n_chal.mean()),
            "zero_min_pct": float(100 * np.mean(n_chal == 0)),
            "ge8_min_pct": float(100 * np.mean(m >= 8)),
            "q50_min": float(q_inv(m, 0.5)), "q90_min": float(q_inv(m, 0.9)), "q99_min": float(q_inv(m, 0.99)),
            "max_min": float(m.max()),
            "hist_chal": [int(x) for x in np.bincount(n_chal, minlength=mx + 1)]}


def collect(seed=common.FIELD_SEED, seasons=common.SEASONS, rules=None):
    """rules：名前→(関数)。試合ごとの求めた数をつなげて返す"""
    out = {k: [] for k in rules}
    check_equal = True
    for F in iter_field(seed=seed, seasons=seasons):
        cache = {}
        for k, fn in rules.items():
            out[k].append(fn(F, cache))
        if "keep" in cache and "keep_capnone" in cache:
            check_equal &= bool(np.array_equal(cache["keep"], cache["keep_capnone"]))
    return {k: np.concatenate(v) for k, v in out.items()}, check_equal


def r_default(F, cache, **kw):
    n = review(F, **kw)["chal"].sum(axis=1)
    return n


def r_keep(F, cache, **kw):
    n = review(F, keep_on_success=True, **kw)["chal"].sum(axis=1)
    if not kw:
        cache["keep"] = n
    return n


def r_keepcap(cap):
    def f(F, cache):
        n = review_cap(F, cap=cap)
        if cap is None:
            cache["keep_capnone"] = n
        return n
    return f


def main():
    t0 = time.time()
    got = field_check()
    res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    rules = {"default": r_default, "keep": r_keep,
             "default_q07": lambda F, c: r_default(F, c, threshold=0.7),
             "keep_q07": lambda F, c: r_keep(F, c, threshold=0.7),
             "keep_capnone": r_keepcap(None), "keep_cap3": r_keepcap(3), "keep_cap4": r_keepcap(4),
             "keep_cap5": r_keepcap(5)}
    n, eq = collect(rules=rules)
    print("collect", round(time.time() - t0, 1))
    d, k = summ_minutes(n["default"]), summ_minutes(n["keep"])
    res["main"] = {"min_per_review": MIN_PER, "default": d, "keep_on_success": k,
                   "diff_mean_min": k["mean_min"] - d["mean_min"],
                   "ratio_mean_min": k["mean_min"] / d["mean_min"],
                   "review_cap_none_equals_common_review": eq}
    # 1チームあたりの求めた数（両チーム合わせた数÷2）
    res["main"]["default"]["mean_chal_per_team"] = d["mean_chal"] / 2
    res["main"]["keep_on_success"]["mean_chal_per_team"] = k["mean_chal"] / 2

    rob = []
    def add(name, key, per=MIN_PER, seed=2289, seasons=1000, arr=None):
        s = summ_minutes(n[key] if arr is None else arr, per)
        rob.append({"variant": name, "min_per_review": per, "seed": seed, "seasons": seasons,
                    "mean_chal": s["mean_chal"], "mean_min": s["mean_min"], "zero_min_pct": s["zero_min_pct"],
                    "ge8_min_pct": s["ge8_min_pct"], "q90_min": s["q90_min"], "max_min": s["max_min"]})
    add("既定（2回まで、主な比べ）", "default")
    add("当たれば回数が残る（主な比べ）", "keep")
    add("既定・1回1分", "default", per=1.0)
    add("既定・1回3分", "default", per=3.0)
    add("当たれば残る・1回1分", "keep", per=1.0)
    add("当たれば残る・1回3分", "keep", per=3.0)
    add("既定・q の線0.7", "default_q07")
    add("当たれば残る・q の線0.7", "keep_q07")
    add("当たれば残る・1チーム合計3回まで", "keep_cap3")
    add("当たれば残る・1チーム合計4回まで", "keep_cap4")
    add("当たれば残る・1チーム合計5回まで", "keep_cap5")
    for kk in range(1, 6):
        sd = NO * 100 + kk
        m, _ = collect(seed=sd, seasons=200, rules={"default": r_default, "keep": r_keep})
        add(f"既定・場の種{sd}（200シーズン）", None, seed=sd, seasons=200, arr=m["default"])
        add(f"当たれば残る・場の種{sd}（200シーズン）", None, seed=sd, seasons=200, arr=m["keep"])
        print(sd, round(time.time() - t0, 1))
    res["robust"] = rob
    sd_d = [r["mean_min"] for r in rob if r["seasons"] == 200 and r["variant"].startswith("既定")]
    sd_k = [r["mean_min"] for r in rob if r["seasons"] == 200 and r["variant"].startswith("当たれば")]
    res["robust_seed_range"] = {"default_min": min(sd_d), "default_max": max(sd_d),
                                "keep_min": min(sd_k), "keep_max": max(sd_k)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[kk]:.6f}" if isinstance(x[kk], float) else str(x[kk]) for kk in ks) + "\n")
    hd, hk = d["hist_chal"], k["hist_chal"]
    L = max(len(hd), len(hk))
    with open(DATA / "minutes_hist.csv", "w", encoding="utf-8") as f:
        f.write("n_reviews,minutes,games_default,games_keep_on_success\n")
        for i in range(L):
            f.write(f"{i},{i * MIN_PER:.0f},{hd[i] if i < len(hd) else 0},{hk[i] if i < len(hk) else 0}\n")

    # ---- 図1：1試合の延びの分布 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    xs = np.arange(L)
    ng = len(n["default"])
    pd_ = np.array([hd[i] if i < len(hd) else 0 for i in xs]) / ng * 100
    pk_ = np.array([hk[i] if i < len(hk) else 0 for i in xs]) / ng * 100
    ax.bar(xs - 0.2, pd_, width=0.4, color=BLUE, label=f"既定（2回まで、平均{d['mean_min']:.3f}分）")
    ax.bar(xs + 0.2, pk_, width=0.4, color=ORANGE, label=f"当たれば回数が残る（平均{k['mean_min']:.3f}分）")
    ax.set_xticks(xs); ax.set_xticklabels([f"{int(i * MIN_PER)}" for i in xs])
    ax.set_xlabel("1試合で延びる時間（分、見直し1回2分）"); ax.set_ylabel("試合の割合（%、90,000試合）")
    ax.set_title("1試合の延びの分布（両チーム合わせて）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_minutes_hist.png", SRC)

    # ---- 図2：平均・90%点・8分以上の割合 ----
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.0))
    lab = ["既定", "当たれば\n回数が残る"]
    for ax, key, tt, fmt in [(axes[0], "mean_min", "延びの平均（分）", "{:.3f}"),
                             (axes[1], "q90_min", "延びの90%点（分）", "{:.0f}"),
                             (axes[2], "ge8_min_pct", "8分以上延びる試合（%）", "{:.2f}")]:
        v = [d[key], k[key]]
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.2); ax.set_title(tt, fontsize=11)
    fig.suptitle("見直し1回2分としたときの1試合の延び（90,000試合）", y=1.03)
    save(fig, f"a{NO}_mean_q90_ge8.png", SRC)

    # ---- 図3：確かめ（シーズン1,000の置き方だけ） ----
    sel = [r for r in rob if r["seasons"] == 1000]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    y = np.arange(len(sel))[::-1]
    cols = [BLUE if r["variant"].startswith("既定") else ORANGE for r in sel]
    ax.barh(y, [r["mean_min"] for r in sel], color=cols, height=0.6)
    for yy, r in zip(y, sel):
        ax.text(r["mean_min"] + 0.15, yy, f"{r['mean_min']:.3f}分", va="center", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels([r["variant"] for r in sel], fontsize=8.5)
    ax.set_xlim(0, max(r["mean_min"] for r in sel) * 1.18)
    ax.set_xlabel("1試合の延びの平均（分）"); ax.set_title("置き方を変えた確かめ（1,000シーズン）")
    save(fig, f"a{NO}_checks.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
