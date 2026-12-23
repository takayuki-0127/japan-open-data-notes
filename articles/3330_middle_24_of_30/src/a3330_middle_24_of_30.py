"""3330 30枚から重さの真ん中に近い24枚を選んで似た2枚を向かい合わせに付けると、選ばずに付けるより、かたよりは何分の1になるのか？（羽根の並べ順）

共通の場（場の種3321）を使う。真ん中は30枚の真ん中の値。選ばない方は、同じ30枚の頭の24枚。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

SRC = "出典：作成者が置いた架空の羽根（乱数の種 3321）"
REMAKES = (332101, 332102, 332103, 332104, 332105)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def ends(v): return [float(x) for x in np.quantile(v, (.1, .5, .9))]


def bars(ax, x, bands, **k):
    """平均の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


def alike(W, seed=FIELD_SEED): return offset(alike_groups(W, 2, seed))


def choose(W, have, n=BLADES, how="near"):
    """頭の have 枚から n 枚を選ぶ。near＝真ん中の値に近い順、heavy＝重い方から、ends＝軽い方と重い方から半分ずつ。並びはもとの番号の順"""
    X = W[:, :have]
    if how == "near": o = np.argsort(np.abs(X - np.median(X, 1)[:, None]), 1)[:, :n]
    elif how == "heavy": o = np.argsort(-X, 1)[:, :n]
    else: o = np.concatenate([np.argsort(X, 1)[:, :n // 2], np.argsort(-X, 1)[:, :n // 2]], 1)
    return np.take_along_axis(X, np.sort(o, 1), 1)


def pair(a, b): return {"head": mean_band(a), "chosen": mean_band(b), "one_over": ratio_band(a, b)}


def inside(W):
    """2枚組の中の重さの差：12組の平均、2乗の合計の平均の平方根、両端の2組が占める割合"""
    D = np.sort(W, 1).reshape(len(W), -1, 2); d = D[:, :, 1] - D[:, :, 0]; e = d ** 2
    return {"gap_mean": d.mean(0).tolist(), "root_formula": math.sqrt(e.sum(1).mean()), "end_two_share_pct": float(100 * e[:, [0, -1]].sum() / e.sum())}


def main():
    out = checked(); W = make_blades(); A = W[:, :BLADES]; S = choose(W, 30); a, b = alike(A), alike(S)
    out["main"] = {**pair(a, b), "head_10_50_90": ends(a), "chosen_10_50_90": ends(b), "chosen_larger_pct": mean_band(100. * (b > a)), "sd_head": float(A.std(1).mean()), "sd_chosen": float(S.std(1).mean()),
                   "inside_head": inside(A), "inside_chosen": inside(S), "root_counted_head": math.sqrt((a ** 2).mean()), "root_counted_chosen": math.sqrt((b ** 2).mean())}
    out["by_way"] = {"似た2枚": pair(a, b), "重い順": pair(offset(heavy_first(A)), offset(heavy_first(S))), "でたらめ": pair(offset(A), offset(S))}
    out["by_have"] = {str(h): pair(a, b if h == 30 else alike(choose(W, h))) for h in (25, 26, 28, 30, 36, 48)}
    out["by_choice"] = {nm: pair(a, alike(choose(W, 30, how=k))) for nm, k in (("真ん中に近い24枚", "near"), ("重い方から24枚", "heavy"), ("軽い12枚と重い12枚", "ends"))}
    out["by_shape"] = {s: (lambda V: {**pair(alike(V[:, :BLADES]), alike(choose(V, 30)))})(make_blades(shape=s)) for s in ("flat", "tail")}
    out["by_blades"] = {f"{h}枚から{n}枚": pair(alike(W[:, :n]), alike(choose(W, h, n))) for h, n in ((12, 6), (15, 12), (18, 12))}
    out["remake"] = []
    for s in REMAKES:
        V = make_blades(s); c = alike(V[:, :BLADES], s); out["remake"].append({"seed": s, **pair(c, alike(choose(V, 30), s)), "ends": pair(c, alike(choose(V, 30, how="ends"), s)), "heavy": pair(c, alike(choose(V, 30, how="heavy"), s))})
    dump(out, "a3330_main.json")
    write(RES / "sweeps.csv", [{"changed": nm, "value": k, "head": v["head"][0], "chosen": v["chosen"][0], "one_over": v["one_over"][0], "low": v["one_over"][1], "high": v["one_over"][2]}
                               for nm, key in (("付け方", "by_way"), ("用意する枚数", "by_have"), ("選び方", "by_choice"), ("重さの形", "by_shape"), ("付ける枚数", "by_blades")) for k, v in out[key].items()])
    m = out["main"]; write(DATA / "gap_in_pairs.csv", [{"pair_from_light": i + 1, "head": p, "chosen": q} for i, (p, q) in enumerate(zip(m["inside_head"]["gap_mean"], m["inside_chosen"]["gap_mean"]))])

    # 図1：付け方ごと
    ks = ["似た2枚", "重い順", "でたらめ"]; col = [BLUE, PURPLE, ORANGE]; z = out["by_way"]; x = np.arange(3); fig, ax = plt.subplots(figsize=(8, 4.5))
    bars(ax, x - .2, [z[k]["head"] for k in ks], width=.38, color=col); bars(ax, x + .2, [z[k]["chosen"] for k in ks], width=.38, color="white", edgecolor=col, linewidth=1.8)
    for i, k in enumerate(ks): label(ax, i - .2, z[k]["head"][2] + .05, f"{z[k]['head'][0]:.2f}"); label(ax, i + .2, z[k]["chosen"][2] + .05, f"{z[k]['chosen'][0]:.2f}\n（{z[k]['one_over'][0]:.2f}分の1）")
    ax.legend(handles=[Patch(fc=GRAY, label="選ばない（塗りつぶし）"), Patch(fc="white", ec=GRAY, lw=1.8, label="30枚から真ん中に近い24枚を選ぶ（白抜き）")], frameon=False, fontsize=9, loc="upper left")
    ax.set_xticks(x, ["似た2枚を\n向かい合わせ", "重い順\n（重い方は同じ側）", "でたらめ"]); ax.set(ylabel="かたよりの平均", ylim=(0, 5.2)); ax.set_title("同じ24枚を選んでも、効き目は付け方で違う"); save(fig, "a3330_by_way.png", SRC + "。20,000組の平均")

    # 図2：2枚組の中の差
    x = np.arange(12); fig, ax = plt.subplots(figsize=(8.6, 4.4)); p, q = m["inside_head"]["gap_mean"], m["inside_chosen"]["gap_mean"]
    ax.bar(x - .2, p, width=.38, color=BLUE, label="選ばない"); ax.bar(x + .2, q, width=.38, color="white", edgecolor=BLUE, linewidth=1.6, label="30枚から真ん中に近い24枚を選ぶ")
    for i in (0, 11): label(ax, i - .2, p[i] + .006, f"{p[i]:.2f}"); label(ax, i + .3, q[i] + .006, f"{q[i]:.2f}")
    ax.set_xticks(x, [str(i + 1) for i in range(12)]); ax.set(xlabel="2枚組の番号（軽い組から）", ylabel="組の中の2枚の重さの差（平均）", ylim=(0, .52)); ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("選ぶと大きく縮むのは、いちばん軽い組と重い組の中の差"); save(fig, "a3330_gap_in_pairs.png", SRC + "。24枚を重さの順に2枚ずつ12組にした。20,000組の平均")

    # 図3：選び方と、用意する枚数
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True); H = [("24", {"chosen": m["head"]})] + list(out["by_have"].items())
    for ax, L, names, t in ((axs[0], H, [k for k, _ in H], "用意する枚数（真ん中に近い24枚を選ぶ）"), (axs[1], [("", {"chosen": m["head"]})] + list(out["by_choice"].items()), ["選ばない", "真ん中に\n近い24枚", "重い方から\n24枚", "軽い12枚と\n重い12枚"], "30枚からの選び方")):
        bars(ax, [0], [L[0][1]["chosen"]], width=.62, color=BLUE); bars(ax, np.arange(1, len(L)), [v["chosen"] for _, v in L[1:]], width=.62, color="white", edgecolor=BLUE, linewidth=1.6)
        for i, (_, v) in enumerate(L): label(ax, i, v["chosen"][2] + .012, f"{v['chosen'][0]:.2f}")
        ax.set_xticks(range(len(L)), names); ax.set_xlabel(t); ax.set_ylim(0, 1.08)
    axs[0].set_ylabel("かたよりの平均"); axs[0].legend(handles=[Patch(fc=BLUE, label="選ばない"), Patch(fc="white", ec=BLUE, lw=1.6, label="選んだ")], frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("同じ30枚から24枚でも、両端を残す選び方ではほとんど縮まない", fontsize=13); save(fig, "a3330_by_choice.png", SRC + "。似た2枚を向かい合わせ、24枚、20,000組の平均")


if __name__ == "__main__":
    main()
