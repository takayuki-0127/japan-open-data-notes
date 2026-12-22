"""2981 名簿にない人（受付60秒）を1つの窓口にまとめるのと、どの窓口でも受けるのとで、待ちの平均はどちらが何分短いのか？（受付の窓口）

共通の場（場の種2973、催し1,000回）。来る人の5%を名簿にない人とし、受付の時間を3倍（平均60秒）にする。
窓口は合わせて10のまま、①どの窓口でも受ける、②1つを名簿にない人だけの窓口にして残り9つを頭の音で分け直す、を同じ人どうしで比べる。
名簿にない人の割合・窓口の数・頭の音の偏りを変えて、短い方が入れかわる所を探す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2981
SRC = "出典：作成者が置いた架空の場（記事2981、乱数の種 2973・2981）"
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


def load(share, sec, q_all=1.0, peak=PEAK_SHARE):
    """最後の30分に1つの窓口へ来る仕事÷窓口の時間（置いた値からの式）"""
    return float(PEOPLE * peak * share * q_all * sec / PEAK_SEC)


def compare(F, V, K=10, q=.05, mult=3., extra=False, even=None, peak=PEAK_SHARE):
    """どの窓口でも受ける（any）と、1つにまとめる（one）。even を渡すと、頭の音の代わりにその値で窓口をどれも同じ割合で選ぶ"""
    out = V < q; svc = np.where(out, F["svc"] * mult, F["svc"]); k1 = K if extra else K - 1
    if even is None:
        a, c = best_cut(K)[F["row"]], best_cut(k1)[F["row"]]
        top_a, top_c = cut_loads(best_cut(K)[None], SHARES).max(), cut_loads(best_cut(k1)[None], SHARES).max()
    else:
        a, c, top_a, top_c = (even * K).astype(int), (even * k1).astype(int), 1 / K, 1 / k1
    wa = serve_lines(F["arr"], a, svc, K)[0]; wc = serve_lines(F["arr"], np.where(out, k1, c), svc, k1 + 1)[0]
    d = wmean(wc) - wmean(wa); s = SVC_MEAN
    r = {"split": "頭の音" if even is None else "偏りなし", "windows": K, "extra_window": int(extra), "not_on_list_pct": round(100 * q, 6), "not_on_list_sec": mult * s,
         "any": m3(wmean(wa)), "one": m3(wmean(wc)), "one_minus_any": m3(d), "diff_swing": swing(d), "one_shorter_events_pct": m3(100. * (d < 0)),
         "off_any": m3(part(wa, out)), "off_one": m3(part(wc, out)), "on_any": m3(part(wa, ~out)), "on_one": m3(part(wc, ~out)),
         "max_any": m3(wmax(wa)), "max_one": m3(wmax(wc)),
         "top_share_any": float(top_a), "top_share_one": float(top_c),
         "load_top_any": load(top_a, s * (1 + q * (mult - 1)), 1., peak), "load_top_one": load(top_c, s, 1 - q, peak), "load_off_one": load(q, s * mult, 1., peak)}
    lo, hi = r["one_minus_any"][1:]
    r["shorter"] = "まとめる" if hi < 0 else "どの窓口でも" if lo > 0 else "差があるとは言えない"
    return r, wa, wc, out


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); V = np.random.default_rng([NO, 4]).random(F["u"].shape); U = np.random.default_rng([NO, 5]).random(V.shape)
    base, wa, wc, out = compare(F, V); base["not_on_list_people"] = m3(out.sum(1)); base["cut_one"] = cut_text(best_cut(9))
    base["off_total_gain"] = m3(((wc - wa) * out).sum(1) / PEOPLE / MIN); base["on_total_gain"] = m3(((wc - wa) * ~out).sum(1) / PEOPLE / MIN)
    res["main"] = base
    rows = []
    for r in range(10):
        who = (F["row"] == r) & ~out
        rows.append({"row": r + 1, "share_pct": float(100 * SHARES[r]), "any": m3(part(wa, who)), "one": m3(part(wc, who)), "one_minus_any": m3(part(wc, who) - part(wa, who))})
    res["on_list_by_row"] = rows
    del wa, wc

    # 名簿にない人の割合×窓口の数（頭の音で分けた場・偏りのない分け方）
    grid = [compare(F, V, K, q, even=e)[0] for e in (None, U) for K in (5, 6, 8, 10) for q in (.02, .03, .05, .10)]
    res["grid"] = grid
    sweep = [compare(F, V, K, q / 100)[0] for K in (10, 6) for q in range(1, 13)]
    res["sweep"] = sweep
    G = make_field(peak_share=.25)
    other = [("主な置き方", base)] + [(n, compare(f, V, **kw)[0]) for n, f, kw in (
        ("窓口10に、まとめる窓口を1つ足す（11）", F, {"extra": True}), ("窓口6に、まとめる窓口を1つ足す（7）", F, {"K": 6, "extra": True}),
        ("名簿にない人の受付40秒", F, {"mult": 2.}), ("2時間に均した来方", G, {"peak": .25}))]
    res["settings"] = [{"name": n, **{k: v for k, v in r.items() if k not in ("not_on_list_people", "cut_one", "off_total_gain", "on_total_gain")}} for n, r in other]
    res["remake"] = []
    for sd in REMAKE:
        H = make_field(sd)
        res["remake"].append({"seed": sd, **{k: v for k, v in compare(H, V)[0].items() if k in ("any", "one", "one_minus_any")},
                              "one_minus_any_10pct": compare(H, V, q=.1)[0]["one_minus_any"], "one_minus_any_5windows": compare(H, V, K=5)[0]["one_minus_any"]})

    json.dump(res, open(RES / "a2981_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "grid.csv", grid); write_csv(RES / "settings.csv", res["settings"]); write_csv(RES / "on_list_by_row.csv", rows)
    write_csv(DATA / "sweep_share.csv", sweep)

    # 図1：割合を動かす
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5))
    for ax, K, top in ((axes[0], 10, 9), (axes[1], 6, 24)):
        s = [r for r in sweep if r["windows"] == K]; x = [r["not_on_list_pct"] for r in s]
        for key, c, ls, mk, lb in (("any", BLUE, "-", "o", "どの窓口でも受ける"), ("one", PURPLE, "--", "s", "1つの窓口にまとめる")):
            y, e = err(s, key); ax.errorbar(x, y, yerr=e, color=c, ls=ls, marker=mk, ms=5, ecolor=INK, elinewidth=1, label=lb)
        ax.axvline(5, color=INK, ls=":", lw=1.1); ax.text(5.15, top * .03, "主な場（5%）" if K == 10 else "5%", fontsize=9)
        ax.set_title(f"窓口{K}（まとめるときは{K-1}つ＋1つ）", fontsize=12); ax.set_xlabel("名簿にない人の割合（%）"); ax.set_ylim(0, top); ax.set_xticks(range(0, 13, 2)); ax.set_xlim(0, 12.6)
    axes[0].set_ylabel("待ちの平均（分）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("名簿にない人の割合で、短い方が入れかわる", fontsize=13); fig.tight_layout()
    save(fig, "a2981_by_share.png", SRC + "。縦の細い線は1,000回の平均の幅。左右で縦の目盛りが違う")

    # 図2：窓口の数と頭の音の偏り
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, sp, tt in ((axes[0], "頭の音", "頭の音で分ける（主な場）"), (axes[1], "偏りなし", "どの窓口も同じ割合で選ぶ")):
        s = [r for r in grid if r["split"] == sp and r["not_on_list_pct"] == 5]; y, e = err(s, "one_minus_any"); x = np.arange(4)
        ax.bar(x, y, yerr=e, color=PURPLE, hatch="//", edgecolor="white", width=.6, error_kw={"ecolor": INK, "elinewidth": 1}, label="まとめたときの待ちの変化")
        for i, v in zip(x, y): ax.text(i, v + (.1 if v > 0 else -.1), ("+" if v > 0 else "−") + t2(abs(v)), ha="center", va="bottom" if v > 0 else "top", fontsize=10)
        ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(x); ax.set_xticklabels([f"窓口{r['windows']}" for r in s]); ax.set_title(tt, fontsize=12); ax.set_ylim(-2, 2.6)
    axes[0].set_ylabel("待ちの平均の差（分）\nまとめる − どの窓口でも", linespacing=1.6); axes[1].legend(frameon=False, fontsize=9.5, loc="lower right")
    axes[0].text(3.4, 2.35, "0より上＝まとめる方が長い", ha="right", fontsize=9)
    fig.suptitle("名簿にない人が5%でも、窓口の数と偏りで向きが変わる", fontsize=13); fig.tight_layout()
    save(fig, "a2981_by_windows.png", SRC + "。棒の先の細い線は1,000回の平均の幅")

    # 図3：だれの待ちが動くか
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(3)
    for dx, c, h, ks, lb in ((-.2, BLUE, "", ("any", "on_any", "off_any"), "どの窓口でも受ける"), (.2, PURPLE, "//", ("one", "on_one", "off_one"), "1つの窓口にまとめる")):
        y, e = err([{"v": base[k]} for k in ks], "v"); ax.bar(x + dx, y, .38, yerr=e, color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=lb)
        for i, v in zip(x, y): ax.text(i + dx, v + .19, t2(v), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["来た人の全部", "名簿にある人", "名簿にない人"]); ax.set_ylim(0, 7); ax.set_ylabel("待ちの平均（分）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("まとめると、名簿にある人は短く、名簿にない人は長くなる")
    save(fig, "a2981_who.png", SRC + "。窓口10・名簿にない人5%。棒の先の細い線は1,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
