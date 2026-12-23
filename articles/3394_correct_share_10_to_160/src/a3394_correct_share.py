"""3394 直す割合を10%・40%・100%・160%と上げると、最初と最後の音の差はどこまで縮み、どこから広がりに変わるのか？（合奏のそろい）

共通の場（場の種3393）を使う。場面の乱数は使わない。全員の平均に合わせるときの差は式で決まる。数えた値はその確かめ。
ぶれが次の拍へ残るかどうかで、いちばん縮む割合が動くことも、式と数えた値で並べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の合奏（乱数の種 3393）"
REMAKES = (339301, 339302, 339303, 339304, 339305)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def G(z, *a, **k): return gap(play(z, *a, **k))
MAIN = (.1, .4, 1., 1.6)
FINE = [g / 20 for g in range(1, 40)]          # 5%きざみで5〜195%
FEW = 1000                                      # 5%きざみで比べるときの回の数


def rule(g, stay=10., gone=0., n=PEOPLE):
    """差の式。stay：次の拍へ残るぶれ、gone：その拍の音だけに付くぶれ（どちらも標準偏差、ミリ秒）"""
    return float(np.sqrt(gone ** 2 + (stay ** 2 + (g * gone) ** 2) / (g * (2 - g))) * normal_range(n))


def best_rule(stay, gone):
    """差がいちばん縮む割合の式（残るぶれ÷残らないぶれ＝m のとき (√(m⁴＋4m²)−m²)÷2。残らないぶれが0なら100%）"""
    if gone == 0: return 1.
    m = stay / gone; return float((np.sqrt(m ** 4 + 4 * m * m) - m * m) / 2)


def sweep(fn):
    """5%きざみの平均。広がり続ける所は大きい数のまま残す"""
    r = {g: float(fn(g).mean()) for g in FINE}; m = min(r, key=r.get)
    return {"best_share": m, "best_gap": r[m], "gap": {str(g): v for g, v in r.items()}}


def main():
    out = checked(); z = make_noise()
    grid = sorted({.1, .2, .4, .6, .8, .9, 1., 1.1, 1.2, 1.4, 1.6, 1.8, 1.9}); a = {g: G(z, share=g) for g in grid}
    out["by_share"] = {str(g): {"rule": gap_by_rule(12, g), "counted": mean_band(a[g]), "times_of_10pct": ratio_band(a[g], a[.1]), "rule_times_of_10pct": gap_by_rule(12, g) / gap_by_rule(12, .1)} for g in grid}
    out["main"] = {"times_160_over_40": ratio_band(a[1.6], a[.4]), "times_160_over_100": ratio_band(a[1.6], a[1.]), "times_40_over_100": ratio_band(a[.4], a[1.]), "times_90_over_110": ratio_band(a[.9], a[1.1])}
    flat = [g / 100 for g in range(1, 200) if gap_by_rule(12, g / 100) <= 1.1 * gap_by_rule(12, 1)]
    out["rule"] = {"within_1_1_times": [flat[0], flat[-1]], "gap_1pct_steps_best": min(range(1, 200), key=lambda g: gap_by_rule(12, g / 100)) / 100}
    out["not_settling"] = {str(g): float(G(z, share=g).mean()) for g in (0, 2, 2.1)}
    out["side_change_pct"] = {}
    for g in MAIN:
        x = play(z, share=g)[FIRST:]; d = x - x.mean(1, keepdims=True); out["side_change_pct"][str(g)] = [100 * v for v in mean_band(((d[1:] * d[:-1]) < 0).mean((0, 1)))]
    x = d = None
    # ぶれが次の拍へ残るかどうか（残るぶれ・その拍の音だけのぶれ）
    q = z[:, :, :FEW]; H = make_noise(part=1)[:, :, :FEW]; out["stay_or_gone"] = {}
    for stay, gone in ((10, 0), (10, 5), (10, 10), (10, 20), (10, 50), (0, 10)):
        s = np.full(PEOPLE, stay / SHAKE); h = H * gone if gone else None
        r = sweep(lambda g: gap(play(q, share=g, scale=s, hand=h))); r["rule_best_share"] = best_rule(stay, gone) if stay else 0.
        r["gap_no_correction"] = float(gap(play(q, share=0, scale=s, hand=h)).mean()); r["rule_gap"] = {str(g): rule(g, stay, gone) for g in FINE}
        r["largest_miss_from_rule_pct_10_to_190"] = max(abs(r["gap"][str(g)] / r["rule_gap"][str(g)] - 1) * 100 for g in FINE if .1 <= g <= 1.9)
        if stay == 0:
            if r["gap_no_correction"] < r["best_gap"]: r["best_share"], r["best_gap"] = 0., r["gap_no_correction"]      # 直さないのがいちばん縮む
            u, v = gap(play(q, share=1., scale=s, hand=h)), gap(play(q, share=0, scale=s, hand=h)); r["full_over_none"] = ratio_band(u, v)
        out["stay_or_gone"][f"{stay}_{gone}"] = r
    out["partners"] = {to: sweep(lambda g: G(q, to, share=g)) for to in ("others", "front", "ring")}
    out["shapes"] = {}
    for s in ("flat", "tails", "alike", "shared"):
        y = make_noise(shape=s, runs=FEW); out["shapes"][s] = sweep(lambda g: G(y, share=g))
    y = None; out["remake"] = {}
    for s in REMAKES:
        y = make_noise(s); out["remake"][str(s)] = {str(g): mean_band(G(y, share=g)) for g in MAIN}
    y = None
    dump(out, "a3394_main.json")
    write(RES / "by_share.csv", [{"share_pct": round(100 * float(g)), "rule_gap": v["rule"], "gap": v["counted"][0], "gap_low": v["counted"][1], "gap_high": v["counted"][2], "times_of_10pct": v["times_of_10pct"][0]} for g, v in out["by_share"].items()])
    names = {"10_0": "残るぶれ10だけ（主）", "10_5": "その拍だけのぶれ5も足す", "10_10": "その拍だけのぶれ10も足す", "10_20": "その拍だけのぶれ20も足す", "10_50": "その拍だけのぶれ50も足す", "0_10": "その拍だけのぶれ10だけ",
             "others": "自分を除いた平均", "front": "隣の1人へ順に", "ring": "両隣の2人", "flat": "均しいぶれ", "tails": "時々大きいぶれ", "alike": "前の拍と似るぶれ", "shared": "ほかの人と似るぶれ"}
    every = {**out["stay_or_gone"], **out["partners"], **out["shapes"]}
    write(RES / "best_share.csv", [{"setting": names[k], "best_share_pct": round(100 * v["best_share"]), "best_gap": v["best_gap"], "gap_40": v["gap"]["0.4"], "gap_100": v["gap"]["1.0"], "gap_160": v["gap"]["1.6"]} for k, v in every.items()])
    write(DATA / "sweep_5pct.csv", [{"share_pct": round(100 * g), **{names[k]: v["gap"][str(g)] for k, v in every.items()}} for g in FINE])

    # 図1：直す割合ごとの差
    g = np.arange(5, 196) / 100; fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(100 * g, [gap_by_rule(12, v) for v in g], color=GRAY, lw=2, label="式の値", zorder=1)
    rest = [v for v in grid if v not in MAIN]; ax.plot([100 * v for v in rest], [a[v].mean() for v in rest], "o", mfc="white", mec=BLUE, mew=1.6, ms=6, label="数えた値（ほかの割合）", zorder=3)
    ax.plot([100 * v for v in MAIN], [a[v].mean() for v in MAIN], "o", color=BLUE, ms=9, label="数えた値（問いの4つの割合）", zorder=4)
    for v, dx, dy, ha in ((.1, 4, 1, "left"), (.4, 2, 3, "left"), (1., 0, -6, "center"), (1.6, -2, 3, "right")): ax.text(100 * v + dx, a[v].mean() + dy, f"{round(100 * v)}%：{t(a[v].mean())}", ha=ha, fontsize=11)
    ax.plot([100, 100], [36, 76], color=INK, lw=.8, ls=":", zorder=0); ax.set(xlim=(0, 200), ylim=(0, 110), xlabel="直す割合（1拍に、平均とのずれの何%を直すか）", ylabel="最初と最後の音の差（ミリ秒）"); ax.set_xticks(range(0, 201, 20)); ax.legend(frameon=False, loc="upper center")
    ax.set_title("ぶれが次の拍へ残る場では、100%で差がいちばん縮む"); save(fig, "a3394_by_share.png", SRC + "。12人が全員の平均に合わせる。101〜300拍の平均、4,000回")

    # 図2：ぶれが残るかどうか
    fig, axs = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, k, nm in zip(axs.flat, ("10_0", "10_10", "10_50", "0_10"), ("残るぶれ10だけ（主な場）", "残るぶれ10＋残らないぶれ10", "残るぶれ10＋残らないぶれ50", "残らないぶれ10だけ")):
        r = out["stay_or_gone"][k]; stay, gone = map(float, k.split("_")); g = np.arange(4 if stay else 0, 181) / 100
        ax.plot(100 * g, [rule(v, stay, gone) if v else gone * normal_range(12) for v in g], color=GRAY, lw=2, label="式の値"); f_ = [v for v in FINE if v <= 1.8]
        ax.plot([100 * v for v in f_], [r["gap"][str(v)] for v in f_], "o", mfc=BLUE if gone == 0 else "white", mec=BLUE, ms=5, label="数えた値（5%きざみ）")
        if stay == 0: ax.plot(0, r["gap_no_correction"], "o", mfc="white", mec=BLUE, ms=5)
        b = r["best_share"] if stay else 0; low = r["best_gap"] if stay else r["gap_no_correction"]; ax.axvline(100 * b, ymax=.72, color=INK, lw=1, ls=":")
        ax.set_title(nm, fontsize=11.5); top = {"10_0": 115, "10_10": 130, "10_50": 480, "0_10": 95}[k]; ax.set(xlim=(-4, 184), ylim=(0, top))
        ax.text(100 * b + 3, top * .08, f"いちばん縮むのは{round(100 * b)}%" if stay else "いちばん縮むのは0%（直さない）", fontsize=10.5)
    axs[0, 0].legend(frameon=False, fontsize=9.5, loc="upper center")
    for ax in axs[1]: ax.set_xlabel("直す割合（%）")
    for ax in axs[:, 0]: ax.set_ylabel("最初と最後の音の差（ミリ秒）")
    fig.suptitle("次の拍へ残らないぶれが多いほど、いちばん縮む割合は小さくなる", fontsize=13.5); fig.tight_layout()
    save(fig, "a3394_stay_or_gone.png", SRC + "。12人が全員の平均に合わせる。1,000回。縦軸の目盛りは枠ごとに違う。ぶれの数字は標準偏差（ミリ秒）。いちばん縮む割合は5%きざみで比べたもの")

    # 図3：1人の動き方
    fig, axs = plt.subplots(4, 1, figsize=(9, 7.6), sharex=True, sharey=True); k = np.arange(101, 141); rows = {int(v): {"beat": int(v)} for v in k}
    for ax, v in zip(axs, MAIN):
        x = play(z[:, :, :1], share=v)[:, :, 0]; d = (x - x.mean(1, keepdims=True))[k, 0]; ax.axhline(0, color=INK, lw=.8, ls=":"); ax.plot(k, d, "o-", color=BLUE, ms=4, lw=1.4)
        ax.set_title(f"直す割合{round(100 * v)}%：全員の回で、平均の反対側へ移るのは1拍に{t(out['side_change_pct'][str(v)][0])}%", fontsize=11, loc="left"); ax.set_ylim(-50, 50)
        for b, e in zip(k, d): rows[int(b)][f"person1_from_mean_share{round(100 * v)}"] = float(e)
    write(DATA / "first_run_person1.csv", list(rows.values())); axs[-1].set_xlabel("拍"); fig.supylabel("全員の平均からのずれ（ミリ秒。＋は遅い）", fontsize=11)
    fig.suptitle("40%と160%は差が同じでも、動き方は違う", fontsize=13.5); fig.tight_layout(); save(fig, "a3394_one_person.png", SRC + "。1回目の1人目、101〜140拍")


if __name__ == "__main__":
    main()
