"""2654 通報の数を1時間ごとに確かめる決まりにすると、届いたらすぐ隠す決まりより、
決まりに外れる投稿が隠されるまでに見られる回数は何回増えるのか？（通報の数）

企画155の共通の場（場の種2649）。線3件。確かめは暦の毎正時（0日0時から1時間ごと）で、
n 件目の通報の暦の時刻（出した時刻 s＋出してからの時刻 t）のあとの最初の正時に隠す。
そのときまでに見られた数＝max(j, V×F(正時−s))（出してから30日を超えるなら30日）。増えた回数＝それ−j。
外れる投稿で隠した投稿で平均する。確かめ：6時間ごと、線10件、中央値と最大、見られる数の帯ごと。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, frac_viewed, field_check, FIELD_EXPECTED, round_half_up, q_inv,
                    DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 2654
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の投稿のできる場（場の種2649）"
BANDS = [(0, 1_000, "〜1,000回"), (1_000, 10_000, "1,000〜1万回"), (10_000, 10**7, "1万回超")]


def extra_views(F, n, step_h):
    """線 n 件・step_h 時間ごとの確かめで、外れる投稿で隠した投稿ごとの、すぐ隠すときより増えた見られた回数"""
    V, bad, s = F["V"], F["bad"], F["s"]
    hid, j, t = hide_count(F, n)
    m = hid & bad
    cal = s[m] + t[m]                                   # n 件目の通報の暦の時刻（日）
    chk = np.ceil(cal * 24 / step_h) * step_h / 24       # そのあとの最初の確かめの時刻（暦）
    tchk = np.minimum(chk - s[m], DAYS)                  # 出してからの時刻（30日で打ち切り）
    vchk = np.maximum(V[m] * frac_viewed(tchk), j[m])    # 確かめのときまでに見られた数
    extra = vchk - j[m]
    return {"idx": np.flatnonzero(m), "j": j[m], "V": V[m], "t": t[m], "wait_h": (chk - cal) * 24, "extra": extra}


def summ(E):
    x, j = E["extra"], E["j"]
    return {"posts": int(len(x)), "mean_extra": float(x.mean()), "median_extra": float(np.median(x)),
            "q90_extra": float(q_inv(x, 0.9)), "max_extra": float(x.max()), "sum_extra": float(x.sum()),
            "mean_j": float(j.mean()), "median_j": float(np.median(j)), "sum_j": int(j.sum()),
            "ratio_pct": float(x.sum() / j.sum() * 100), "mean_wait_h": float(E["wait_h"].mean()),
            "share_hidden_within_1day_pct": float((E["t"] < 1).mean() * 100)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    E = {}
    for n in (3, 10):
        for h in (1, 6):
            E[(n, h)] = extra_views(F, n, h)
    out["main"] = summ(E[(3, 1)])
    out["robust"] = [{"line": n, "step_h": h, **summ(E[(n, h)])} for n in (3, 10) for h in (1, 6)]

    # 見られる数の帯ごと（線3件・1時間ごと）
    e = E[(3, 1)]
    band = []
    for lo, hi, name in BANDS:
        m = (e["V"] > lo) & (e["V"] <= hi)
        band.append({"band": name, "v_lo": lo, "v_hi": hi, "posts": int(m.sum()),
                     "mean_extra": float(e["extra"][m].mean()), "median_extra": float(np.median(e["extra"][m])),
                     "mean_j": float(e["j"][m].mean())})
    out["by_band"] = band
    # 出してから隠すまでの時刻ごと（線3件・1時間ごと）
    tb = []
    for lo, hi, name in [(0, 0.25, "6時間まで"), (0.25, 1, "6時間〜1日"), (1, 3, "1〜3日"), (3, 30.01, "3日より後")]:
        m = (e["t"] >= lo) & (e["t"] < hi)
        tb.append({"t_band": name, "t_lo_day": lo, "t_hi_day": min(hi, 30), "posts": int(m.sum()),
                   "mean_extra": float(e["extra"][m].mean()) if m.any() else 0.0,
                   "median_extra": float(np.median(e["extra"][m])) if m.any() else 0.0})
    out["by_time_to_hide"] = tb

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rs):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rs[0].keys()); f.write(",".join(ks) + "\n")
            for x in rs:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", out["robust"])
    wcsv(RES / "by_band.csv", band)
    wcsv(RES / "by_time_to_hide.csv", tb)
    wcsv(DATA / "posts_extra_n3_1h.csv",
         [{"post": int(i) + 1, "V": int(v), "j": int(jj), "t_day": float(tt), "wait_h": float(w), "extra": float(x)}
          for i, v, jj, tt, w, x in zip(e["idx"], e["V"], e["j"], e["t"], e["wait_h"], e["extra"])])

    # ---- 図1：平均と中央値（1時間ごと・6時間ごと、線3件） ----
    a, b = summ(E[(3, 1)]), summ(E[(3, 6)])
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    x = np.arange(2); w = 0.36
    ax.bar(x - w / 2, [a["mean_extra"], b["mean_extra"]], w, color=BLUE, label="平均")
    ax.bar(x + w / 2, [a["median_extra"], b["median_extra"]], w, color=LIGHT, label="中央値")
    for i, (mv, md) in enumerate([(a["mean_extra"], a["median_extra"]), (b["mean_extra"], b["median_extra"])]):
        ax.text(i - w / 2, mv + 12, f"{round_half_up(mv, 3):,.3f}回", ha="center", fontsize=9)
        ax.text(i + w / 2, md + 12, f"{round_half_up(md, 3):,.3f}回", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["1時間ごとに確かめる", "6時間ごとに確かめる"])
    ax.set_ylim(0, b["mean_extra"] * 1.15)
    ax.set_ylabel("すぐ隠すときより増えた見られた回数（1件あたり）")
    ax.set_title(f"線3件・外れる投稿で隠した{a['posts']}件（すぐ隠すときの平均{round_half_up(a['mean_j'], 3):,.3f}回）", fontsize=11.5)
    ax.legend(frameon=False)
    save(fig, f"a{NO}_mean_median.png", SRC)

    # ---- 図2：1件ごとの増えた回数の分布（対数の幅） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xx = np.maximum(e["extra"], 0.01)
    bins = np.logspace(-2, 4, 37)
    ax.hist(xx, bins=bins, color=BLUE, alpha=0.85)
    ax.set_xscale("log")
    ax.axvline(a["median_extra"], color=INK, lw=1, ls="--")
    ax.axvline(a["mean_extra"], color=ORANGE, lw=1.2, ls="-")
    ax.text(a["median_extra"] * 0.85, ax.get_ylim()[1] * 0.92, f"中央値 {round_half_up(a['median_extra'], 3):.3f}回",
            ha="right", fontsize=9)
    ax.text(a["mean_extra"] * 1.15, ax.get_ylim()[1] * 0.80, f"平均 {round_half_up(a['mean_extra'], 3):.3f}回",
            ha="left", fontsize=9, color=ORANGE)
    ax.set_xlabel("すぐ隠すときより増えた見られた回数（対数の目盛り。0.01回未満は0.01回に入れた）")
    ax.set_ylabel("投稿の数")
    ax.set_title("1時間ごとに確かめるとき、増えた回数は投稿ごとに大きく違う（右に長い）", fontsize=11.5)
    save(fig, f"a{NO}_extra_hist.png", SRC + "。線3件・1時間ごと、外れる投稿で隠した投稿")

    # ---- 図3：出してから隠すまでの時刻ごとの平均 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    names = [r["t_band"] for r in tb]
    ax.bar(range(len(tb)), [r["mean_extra"] for r in tb], color=BLUE, width=0.55)
    top = max(r["mean_extra"] for r in tb)
    for i, r in enumerate(tb):
        ax.text(i, r["mean_extra"] + top * 0.02, f"{round_half_up(r['mean_extra'], 3):,.3f}回\n（{r['posts']}件）",
                ha="center", fontsize=9)
    ax.set_xticks(range(len(tb))); ax.set_xticklabels(names)
    ax.set_ylim(0, top * 1.25)
    ax.set_xlabel("出してから3件目の通報が来るまでの時間")
    ax.set_ylabel("増えた見られた回数の平均")
    ax.set_title("出してすぐ線に届いた投稿ほど、待つ間に多く見られる", fontsize=12)
    save(fig, f"a{NO}_by_time_to_hide.png", SRC + "。線3件・1時間ごと")
    print(json.dumps({"main": out["main"], "robust": out["robust"], "band": band, "tb": tb}, ensure_ascii=False))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 2))


if __name__ == "__main__":
    main()
