"""3329 24枚のうち1枚だけが8重いとき、似た2枚を向かい合わせにする付け方では、かたよりはいつもの何倍残るのか？（羽根の並べ順）

共通の場（場の種3321）を使う。場の24枚の1枚目に8を足し、足さない同じ24枚と比べる。場面の乱数は使わない。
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


def alike(W, size=2, seed=FIELD_SEED): return offset(alike_groups(W, size, seed))


def added(A, d, k=1):
    """頭の k 枚に d を足す"""
    B = A.copy(); B[:, :k] += d; return B


def top_of(n):
    """別々に決まる n 枚のうち、いちばん重い羽根の平均との差の平均（左右対称の山の形・散らばり1。細かく刻んで足す）"""
    x = np.linspace(-9, 9, 36001); F = np.array([.5 * (1 + math.erf(t / math.sqrt(2))) for t in x])
    G = F ** n; return float(9 - ((G[1:] + G[:-1]) / 2).sum() * (x[1] - x[0]))


def pair(a, b): return {"usual": mean_band(a), "after": mean_band(b), "times": ratio_band(b, a)}


def main():
    out = checked(); A = make_blades()[:, :BLADES]; B = added(A, 8); a, b = alike(A), alike(B); D = -np.sort(-B, 1); gap = D[:, 0] - D[:, 1]
    out["main"] = {**pair(a, b), "usual_10_50_90": ends(a), "after_10_50_90": ends(b), "gap_first_second": mean_band(gap), "gap_formula": 8 - top_of(BLADES - 1),
                   "heavy_one_is_heaviest_pct": float(100 * (B[:, 0] == D[:, 0]).mean()), "after_smaller_than_usual_pct": float(100 * (b < a).mean()),
                   "close_to_gap_corr": float(np.corrcoef(gap, b)[0, 1])}
    out["by_added"] = {str(d): pair(a, b if d == 8 else alike(added(A, d))) for d in (1, 2, 4, 8, 16, -8)}
    out["by_how_many"] = {str(k): pair(a, b if k == 1 else alike(added(A, 8, k))) for k in (1, 2, 3, 4)}
    H = {"重い順・同じ側": lambda W: offset(heavy_first(W)), "重い順・1組ごとに逆の側": lambda W: offset(heavy_first(W, None, True)), "でたらめ": offset,
         "似た2枚": alike, "3枚組": lambda W: alike(W, 3), "4枚組": lambda W: alike(W, 4)}
    out["by_way"] = {k: pair(f(A), f(B)) for k, f in H.items()}
    out["mixed_over_alike"] = {"usual": ratio_band(offset(A), a), "after": ratio_band(offset(B), b)}
    out["swapped"] = pair(swap_down(A)[1], swap_down(B)[1])
    W = make_blades(); out["by_blades"] = {str(n): pair(alike(W[:, :n]), alike(added(W[:, :n], 8))) for n in (6, 12, 24, 48)}
    out["by_shape"] = {s: (lambda C: pair(alike(C), alike(added(C, 8))))(make_blades(shape=s)[:, :BLADES]) for s in ("flat", "tail")}
    out["remake"] = []
    for s in REMAKES:
        C = make_blades(s)[:, :BLADES]; c = alike(C, 2, s); out["remake"].append({"seed": s, **pair(c, alike(added(C, 8), 2, s)), "two_heavier": pair(c, alike(added(C, 8, 2), 2, s)), "one_more_1": pair(c, alike(added(C, 1), 2, s))})
    dump(out, "a3329_main.json")
    rows = lambda key, nm: [{"changed": nm, "value": k, "usual": v["usual"][0], "after": v["after"][0], "times": v["times"][0], "times_low": v["times"][1], "times_high": v["times"][2]} for k, v in out[key].items()]
    write(RES / "sweeps.csv", rows("by_added", "足した重さ") + rows("by_how_many", "8重い羽根の枚数") + rows("by_way", "付け方") + rows("by_blades", "羽根の枚数") + rows("by_shape", "重さの形"))
    write(DATA / "first_200_sets.csv", [{"set": i + 1, "usual": float(a[i]), "one_8_heavier": float(b[i]), "gap_first_second": float(gap[i])} for i in range(200)])

    # 図1：付け方ごと
    ks = ["似た2枚", "3枚組", "4枚組", "重い順・同じ側", "でたらめ"]; col = [BLUE, GREEN, GREEN, PURPLE, ORANGE]; x = np.arange(5); z = out["by_way"]; fig, ax = plt.subplots(figsize=(8.6, 4.6))
    bars(ax, x - .2, [z[k]["usual"] for k in ks], width=.38, color=col); bars(ax, x + .2, [z[k]["after"] for k in ks], width=.38, color="white", edgecolor=col, hatch="///")
    for i, k in enumerate(ks): label(ax, i - .2, z[k]["usual"][2] + .1, f"{z[k]['usual'][0]:.2f}"); label(ax, i + .2, z[k]["after"][2] + .1, f"{z[k]['after'][0]:.2f}\n（{z[k]['times'][0]:.2f}倍）")
    ax.legend(handles=[Patch(fc=GRAY, label="いつも（塗りつぶし）"), Patch(fc="white", ec=GRAY, hatch="///", label="1枚だけ8重い（斜線。かっこの中はいつもの何倍か）")], frameon=False, fontsize=9, loc="upper left")
    ax.set_xticks(x, ["似た2枚を\n向かい合わせ", "3枚組", "4枚組", "重い順\n（重い方は同じ側）", "でたらめ"]); ax.set(ylabel="かたよりの平均", ylim=(0, 12)); ax.set_title("倍だけ見ると順が変わる：残る大きさは、いつもの値と並べて読む")
    save(fig, "a3329_by_way.png", SRC + "。24枚、20,000組の平均")

    # 図2：足した重さ
    ds = ["1", "2", "4", "8", "16"]; z = out["by_added"]; fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(6)
    bars(ax, [0], [out["main"]["usual"]], width=.6, color=BLUE, label="いつも"); bars(ax, x[1:], [z[d]["after"] for d in ds], width=.6, color="white", edgecolor=BLUE, hatch="///", label="1枚だけ重い")
    label(ax, 0, .95, f"{out['main']['usual'][0]:.2f}")
    for i, d in enumerate(ds): label(ax, i + 1, z[d]["after"][2] + .15, f"{z[d]['after'][0]:.2f}\n（{z[d]['times'][0]:.2f}倍）")
    ax.set_xticks(x, ["0\n（いつも）"] + ds); ax.set(xlabel="1枚だけに足した重さ（1枚の散らばりが1）", ylabel="かたよりの平均", ylim=(0, 17)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1重いだけなら、この場ではいつもとほとんど変わらない"); save(fig, "a3329_by_added.png", SRC + "。似た2枚を向かい合わせ、24枚、20,000組の平均。かっこの中はいつもの何倍か", y=-.07)

    # 図3：8重い羽根の枚数
    ks = ["1", "2", "3", "4"]; z = out["by_how_many"]; fig, ax = plt.subplots(figsize=(7.4, 4.4)); x = np.arange(5)
    bars(ax, [0], [out["main"]["usual"]], width=.6, color=BLUE, label="いつも"); bars(ax, x[1:], [z[k]["after"] for k in ks], width=.6, color="white", edgecolor=BLUE, hatch="///", label="8重い羽根がある")
    label(ax, 0, .95, f"{out['main']['usual'][0]:.2f}")
    for i, k in enumerate(ks): label(ax, i + 1, z[k]["after"][2] + .08, f"{z[k]['after'][0]:.2f}\n（{z[k]['times'][0]:.2f}倍）")
    ax.set_xticks(x, ["0枚\n（いつも）", "1枚", "2枚", "3枚", "4枚"]); ax.set(xlabel="24枚のうち、8重い羽根の枚数", ylabel="かたよりの平均", ylim=(0, 8.2)); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("この場では、8重い羽根が2枚なら1枚のときより小さい"); save(fig, "a3329_by_how_many.png", SRC + "。似た2枚を向かい合わせ、24枚、20,000組の平均。かっこの中はいつもの何倍か", y=-.07)


if __name__ == "__main__":
    main()
