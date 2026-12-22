"""2855 よく使う物が途中で入れかわると、前へ戻す並べ方と使った回数の順の並べ方とで、入れかわってから1,000回の探す回数は何倍違うのか？（前に戻す並べ方）

50,001回目から、多い順の1〜10番目と51〜60番目の物の使われ方を入れかえる。乱数は共通の場（種 2853）のまま。"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *


def R6(o):
    """書き出すとき、小数を6桁に四捨五入する"""
    if isinstance(o, dict):
        return {str(k): R6(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [R6(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    return round_half_up(o, 6) if isinstance(o, (float, np.floating)) else o


def band(v):
    """回ごとの値の平均と幅"""
    return dict(zip(("mean", "lo", "hi"), mean_band(v)))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in R6(r)) + "\n")


def f_(x, nd):
    return f"{round_half_up(x, nd):,.{nd}f}"


def checked():
    got = field_check()
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def ratio_band(a, b):
    """平均の比 a÷b と、回を束にして引き直した1,000回の2.5〜97.5%"""
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(1)
    i = g.integers(0, len(a), (1000, len(a))); r = a[i].mean(1) / b[i].mean(1)
    return {"ratio": a.mean() / b.mean(), "lo": np.quantile(r, .025), "hi": np.quantile(r, .975)}


def cross(d, every):
    """平均の差 d（時点×回、d[i] は i×every 回の時点）が、最後に正から0以下になる時点。回を束にして引き直した500回の幅つき"""
    def one(c):
        w = np.where(c > 0)[0]
        return int(w[-1] + 1) * every if len(w) else 0
    g = np.random.default_rng(2); n = d.shape[1]
    b = [one(d[:, g.integers(0, n, n)].mean(1)) for _ in range(500)]
    return {"at": one(d.mean(1)), "lo": int(np.quantile(b, .025)), "hi": int(np.quantile(b, .975))}


SRC = "出典：作成者が置いた架空の一覧（物100、乱数の種 2853）"
RULES = ("front", "swap", "count")
WINS = ((0, 100), (100, 1000), (0, 1000), (1000, 2000), (5000, 6000), (10_000, 11_000), (12_000, 13_000), (13_000, 14_000), (20_000, 21_000), (49_000, 50_000))


def shift_field(m=10, to=50, at=SETTLED):
    """at 回目までは共通の場のまま、その後は多い順の1〜m番目と to+1〜to+m 番目の物の使われ方を入れかえる"""
    F = make_field(); mp = np.arange(100, dtype=np.int16); mp[:m] = np.arange(to, to + m); mp[to:to + m] = np.arange(m)
    F["x"][at:] = mp[F["x"][at:]]
    return F


def main():
    t0 = time.time(); out = {"field_check": checked(), "settings": {}}
    sets = [("main", 10, 50_000), ("items5", 5, 50_000)] + [(f"before{a}", 10, a) for a in (20_000, 10_000, 5000, 1000)]
    for name, m, at in sets:
        F = shift_field(m=m, at=at); k = {r: run_rule(F, r) for r in RULES}; w = {r: k[r][at:at + 1000].mean(0) for r in RULES}
        blk = (k["count"][at:].astype(np.int64) - k["front"][at:]); nb = len(blk) // 1000
        blk = blk[:nb * 1000].reshape(nb, 1000, -1).mean(1); c = cross(blk, 1000)
        d = {"items": m, "before": at, "first1000": {r: band(w[r]) for r in RULES}, "count_over_front": ratio_band(w["count"], w["front"]),
             "count_minus_front": band(w["count"] - w["front"]), "swap_over_front": ratio_band(w["swap"], w["front"]),
             "before_last1000": {r: band(k[r][at - 1000:at].mean(0)) for r in RULES}, "runs_count_more": int((w["count"] > w["front"]).sum()),
             "windows": {f"{a + 1}-{b}": {r: k[r][at + a:at + b].mean() for r in RULES} for a, b in WINS}, "count_catches_up_after": c}
        if name == "main":
            x = F["x"][at:at + 1000]; new = (x >= 50) & (x < 60); old = x < 10
            d["who_first1000"] = {g: {"use_pct": h.mean() * 100, **{r: k[r][at:at + 1000][h].mean() for r in RULES}} for g, h in
                                  (("became_popular", new), ("became_rare", old), ("others", ~new & ~old))}
            line = {r: k[r].reshape(100, 1000, RUNS).mean((1, 2)) for r in RULES}; fine = {r: k[r][at - 500:at + 1500].reshape(40, 50, RUNS).mean((1, 2)) for r in RULES}
            runs = w
        out["settings"][name] = d; del F, k; print(name, round(time.time() - t0, 1), flush=True)
    S = out["settings"]
    (RES / "a2855_main.json").write_text(json.dumps(R6(out), ensure_ascii=False, indent=1), encoding="utf-8")
    wcsv(RES / "by_setting.csv", ["setting", "items", "before_uses", "front_first1000", "count_first1000", "ratio", "ratio_lo", "ratio_hi", "catch_up_after", "catch_lo", "catch_hi"],
         [[n, d["items"], d["before"], d["first1000"]["front"]["mean"], d["first1000"]["count"]["mean"], *d["count_over_front"].values(), *d["count_catches_up_after"].values()] for n, d in S.items()])
    wcsv(RES / "windows_1000.csv", ["uses_from", "uses_to", "front", "swap", "count"], [[i * 1000 + 1, (i + 1) * 1000, *(line[r][i] for r in RULES)] for i in range(100)])
    wcsv(DATA / "runs_first1000.csv", ["run", "front", "swap", "count"], [[i + 1, *(runs[r][i] for r in RULES)] for i in range(RUNS)])

    names = {"front": ("前へ戻す", ORANGE), "count": ("使った回数の順", BLUE), "swap": ("1つ前と入れかえる", GRAY)}
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); t = np.arange(45, 75)
    for r, (lb, col) in names.items():
        ax.plot(t - 50 + .5, line[r][t], "-o", ms=3, color=col, lw=2, label=lb)
    ax.axvline(0, color=INK, lw=1, ls="--"); ax.text(-.2, 45, "入れかわる", ha="right", fontsize=10)
    cu = S["main"]["count_catches_up_after"]["at"] // 1000; ax.axvline(cu, color=GRAY, lw=1, ls=":"); ax.text(cu + .3, 31, f"{cu},000回後から\n使った回数の順が\n前へ戻す以下になる", fontsize=9.5, va="center")
    ax.set_ylim(0, 48); ax.set_xlim(-5.2, 25.2); ax.set_xlabel("入れかわってからの回数（千回）"); ax.set_ylabel("探す回数の平均（番目）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("入れかわった直後は順が逆になり、追いつくのは13,000回後")
    save(fig, "a2855_time.png", SRC + "。1,000回ごとの平均（100回のくり返し）", y=-.03)

    fig, ax = plt.subplots(figsize=(8.4, 4.4)); t = np.arange(40) * 50 - 500 + 25
    for r, (lb, col) in names.items():
        ax.plot(t, fine[r], color=col, lw=2, label=lb)
    ax.axvline(0, color=INK, lw=1, ls="--"); ax.axvspan(0, 1000, color=LIGHT, alpha=.25, lw=0); ax.text(500, 3, "主に数えた1,000回", ha="center", fontsize=9.5)
    ax.set_ylim(0, 60); ax.set_xlim(-500, 1500); ax.set_xlabel("入れかわってからの回数（回）"); ax.set_ylabel("探す回数の平均（番目）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); ax.set_title("前へ戻す並べ方の乱れは、最初の100回ほどで収まる")
    save(fig, "a2855_first1000.png", SRC + "。50回ごとの平均（100回のくり返し）", y=-.03)

    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ks = ["before1000", "before5000", "before10000", "before20000", "main", "items5"]
    v = [S[a]["count_over_front"] for a in ks]; y = [a["ratio"] for a in v]
    ax.bar(range(6), y, color=[LIGHT] * 4 + [BLUE, GRAY], width=.6, yerr=[[a["ratio"] - a["lo"] for a in v], [a["hi"] - a["ratio"] for a in v]], ecolor=INK, capsize=3)
    for i, a in enumerate(v):
        ax.text(i, a["hi"] + .03, f"{f_(a['ratio'], 2)}倍", ha="center", fontsize=10)
    ax.axhline(1, color=INK, lw=1, ls="--"); ax.set_ylim(0, 2); ax.set_ylabel("入れかわってから1,000回の比\n（使った回数の順÷前へ戻す、倍）", linespacing=1.6)
    ax.set_xticks(range(6)); ax.set_xticklabels(["1,000回", "5,000回", "1万回", "2万回", "5万回\n（主）", "5万回\n入れかわり5個"], fontsize=9.5); ax.set_xlabel("入れかわる前に数えていた長さ")
    ax.set_title("前に長く数えたほど、入れかわった直後の開きが大きい")
    save(fig, "a2855_ratio_by_before.png", SRC + "。細い線は引き直しの幅、点線は1倍（差なし）", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
