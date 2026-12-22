"""2983 来る時刻の山の30分だけ頭の音の区切りを下1桁の区切りに切りかえると、待ちの最大はどれだけ縮むのか？（受付の窓口）

共通の場（場の種2973、催し1,000回、窓口10）。開始の30分前から後に来た人だけ、受付番号の下1桁の窓口に並ぶ。
その前から並んでいる人は動かさない。どの窓口でも、だれの受付でもできると置く。
切りかえの時刻・来方・従わない人の割合を変えて、待ちの最大の縮み方と、だれの待ちが延びるかを数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2983
SRC = "出典：作成者が置いた架空の場（記事2983、乱数の種 2973・2983）"
MINUTES = (60, 40, 30, 25, 20, 15, 10)      # 切りかえを開始の何分前にするか
REMAKE = (297301, 297302, 297303)          # 場を作り直す確かめの種
MIN = 60.0


def m3(v):
    """催しごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、催しを束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の催しの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def wmean(w):
    """催しごとの待ちの平均（分）"""
    return w.mean(1) / MIN


def wmax(w):
    """催しごとの待ちの最大（分）"""
    return w.max(1) / MIN


def part(w, who):
    """催しごとの、who に入る人だけの待ちの平均（分）"""
    return (w * who).sum(1) / np.maximum(who.sum(1), 1) / MIN


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """棒や折れ線に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def switch(F, before=30, stay=None):
    """開始の before 分前から後に来た人を下1桁の窓口へ。stay が真の人は従わず、頭の音の窓口へ行く"""
    go = F["arr"] >= OPEN_SEC - before * MIN
    if stay is not None: go &= ~stay
    return serve_lines(F["arr"], np.where(go, F["num"] % 10, F["row"]), F["svc"], 10)[0]


def names(F):
    return serve_lines(F["arr"], F["row"], F["svc"], 10)[0]


def pack(w0, w):
    """ずっと頭の音 w0 と比べた、待ちの最大と平均"""
    return {"max": m3(wmax(w)), "max_cut": m3(wmax(w0) - wmax(w)), "max_cut_swing": swing(wmax(w0) - wmax(w)), "mean": m3(wmean(w)), "mean_cut": m3(wmean(w0) - wmean(w))}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); w0 = names(F); wd = serve_lines(F["arr"], F["num"] % 10, F["svc"], 10)[0]; one = serve_one(F["arr"], F["svc"], 10)[0]; w = switch(F)
    res["always"] = {"name": {"max": m3(wmax(w0)), "mean": m3(wmean(w0))}, "digit": {"max": m3(wmax(wd)), "mean": m3(wmean(wd))}, "one": {"max": m3(wmax(one)), "mean": m3(wmean(one))}}
    late = F["arr"] >= OPEN_SEC - PEAK_SEC; d = w - w0
    res["main"] = {**pack(w0, w), "max_minus_always_digit": m3(wmax(w) - wmax(wd)), "mean_minus_always_digit": m3(wmean(w) - wmean(wd)),
                   "longer_people_pct": m3(100 * (d > 1e-9).mean(1)), "shorter_people_pct": m3(100 * (d < -1e-9).mean(1)), "same_people_pct": m3(100 * (abs(d) <= 1e-9).mean(1)),
                   "longer_of_late_pct": b3(lambda x, y: 100 * x / y, (d > 1e-9).sum(1), late.sum(1)),
                   "longer_by_min": b3(lambda x, y: x / y, np.where(d > 1e-9, d, 0).sum(1) / MIN, (d > 1e-9).sum(1)),
                   "shorter_by_min": b3(lambda x, y: x / y, np.where(d < -1e-9, -d, 0).sum(1) / MIN, (d < -1e-9).sum(1)),
                   "max_cut_all_events": float((wmax(w0) - wmax(w)).min())}
    rows = []
    for r in range(10):
        who = F["row"] == r; a, b = part(w0, who), part(w, who)
        rows.append({"row": r + 1, "share_pct": float(100 * SHARES[r]), "name": m3(a), "switch": m3(b), "change": m3(b - a)})
    res["by_row"] = rows
    res["by_minutes"] = [{"minutes_before": k, **pack(w0, x), "max_minus_always_digit": m3(wmax(x) - wmax(wd))} for k in MINUTES for x in (switch(F, k),)]
    # 切りかえの時刻に、頭の音のいちばん長い窓口ではあと何分ぶんの仕事が残っているか
    left = []
    for k in MINUTES:
        t = OPEN_SEC - k * MIN; m = F["arr"] < t; e = serve_lines(np.where(m, F["arr"], 0.), F["row"], np.where(m, F["svc"], 0.), 10)[1]
        left.append({"minutes_before": k, "longest_left_min": m3(np.maximum(e.max(1) - t, 0) / MIN)})
    res["left_at_switch"] = left
    st = []
    for q in (.4, .7):
        G = make_field(peak_share=q); st.append({"name": f"最後の30分に{round(q*10)}割", "name_max": m3(wmax(names(G))), **pack(names(G), switch(G))})
    v = np.random.default_rng([NO, 4]).random(F["u"].shape)
    for q in (.1, .3): st.append({"name": f"従わない人が{round(q*10)}割", "name_max": m3(wmax(w0)), **pack(w0, switch(F, 30, v < q))})
    res["settings"] = st
    res["remake"] = []
    for sd in REMAKE:
        H = make_field(sd); a, b = names(H), switch(H); c = serve_lines(H["arr"], H["num"] % 10, H["svc"], 10)[0]
        res["remake"].append({"seed": sd, "name_max": m3(wmax(a)), "switch_max": m3(wmax(b)), "max_cut": m3(wmax(a) - wmax(b)), "max_minus_always_digit": m3(wmax(b) - wmax(c))})

    json.dump(res, open(RES / "a2983_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_minutes.csv", [{**r, "longest_left_min": l["longest_left_min"]} for r, l in zip(res["by_minutes"], left)]); write_csv(RES / "settings.csv", st); write_csv(DATA / "by_row.csv", rows)

    # 図1：4つの決まりの待ちの最大
    fig, ax = plt.subplots(figsize=(8, 4.3)); al = res["always"]
    s = [("ずっと頭の音", al["name"]["max"], BLUE, ""), ("最後の30分だけ\n下1桁", res["main"]["max"], PURPLE, "//"), ("ずっと下1桁", al["digit"]["max"], GREEN, ""), ("ずっと1列", al["one"]["max"], ORANGE, "")]
    for i, (n, z, c, h) in enumerate(s):
        ax.bar(i, z[0], .6, yerr=[[z[0] - z[1]], [z[2] - z[0]]], color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=n.replace("\n", "")); ax.text(i, z[0] + .6, t2(z[0]) + "分", ha="center")
    ax.set_xticks(range(4)); ax.set_xticklabels([z[0] for z in s]); ax.set_ylim(0, 32); ax.set_ylabel("待ちの最大（分、1,000回の平均）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("山の30分だけ切りかえても、ずっと下1桁とほとんど同じ")
    save(fig, "a2983_max_wait.png", SRC + "。待ちの最大は、1回の催しでいちばん待った人の待ち")

    # 図2：切りかえの時刻
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = [r["minutes_before"] for r in res["by_minutes"]]; y, e = err(res["by_minutes"], "max")
    ax.axhline(al["name"]["max"][0], color=BLUE, lw=1.8, label="ずっと頭の音"); ax.errorbar(x, y, yerr=e, color=PURPLE, ls="--", marker="o", ecolor=INK, elinewidth=1, label="途中から下1桁に切りかえ"); ax.axhline(al["digit"]["max"][0], color=GREEN, lw=1.8, label="ずっと下1桁")
    for a, b in zip(x, y): ax.annotate(t2(b), (a, b), xytext=(-15 if a in (30, 15) else 0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    ax.axvline(30, color=INK, ls=":", lw=1.2); ax.text(30.6, 1.2, "山の始まり（30分前）", ha="right", fontsize=9.5)
    ax.set_xlim(63, 6); ax.set_xticks(x); ax.set_ylim(0, 32); ax.set_xlabel("切りかえる時刻（開始の何分前か）"); ax.set_ylabel("待ちの最大（分、1,000回の平均）"); ax.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(0, .62)); ax.set_title("山が始まってからの切りかえは、遅れるほど効きが減る")
    save(fig, "a2983_by_minutes.png", SRC + "。縦の細い線は1,000回の平均の幅")

    # 図3：行ごとの待ち
    fig, ax = plt.subplots(figsize=(9.4, 4.4)); p = np.arange(10)
    for dx, key, c, h, lb in ((-.2, "name", BLUE, "", "ずっと頭の音"), (.2, "switch", PURPLE, "//", "最後の30分だけ下1桁")):
        y, e = err(rows, key); ax.bar(p + dx, y, .38, yerr=e, color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=lb)
        for i, v2 in zip(p, y): ax.text(i + dx, v2 + .12, t2(v2, 1), ha="center", fontsize=8.5)
    ax.set_xticks(p); ax.set_xticklabels([f"行{r['row']}\n{round(r['share_pct'])}%" for r in rows]); ax.set_xlabel("頭の音の行と、置いた割合"); ax.set_ylabel("待ちの平均（分）"); ax.set_ylim(0, 8.4); ax.legend(frameon=False); ax.set_title("人数の多い行は短くなり、少ない行は長くなる")
    save(fig, "a2983_by_row.png", SRC + "。棒の先の細い線は1,000回の平均の幅", y=-.07)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
