"""3199 次の3枚の中から列の高さがそろう枠を選んで先に入れると、列の差は減るのか、増えるのか、並びの順はどれだけ乱れるのか？（段違いに並べる画面）

共通の場（場の種3189）の20,000通り×100枚を3列に置く。まだ入れていない枠の頭から3枚を見て1枚を選び、いちばん低い列へ入れる。
選び方は、そろえる・いちばん高い列に合わせる・高い枠を先に、の3つ。選ばない（並びの順に入れる）と比べる。
場面の種（3199）は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, by_low, stack, gap, mean_band, boot_band, q_inv, field_check, rounded, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, GRAY, INK, PURPLE)

SRC = "出典：作成者が置いた架空の場（段違いに並べる画面、乱数の種 3189）"
HOW = ("even", "match", "tall")
JP = {"none": "選ばない", "even": "そろえる", "match": "いちばん高い列に合わせる", "tall": "高い枠を先に"}
STYLE = {"none": dict(fc=BLUE, ec=BLUE), "even": dict(fc=PURPLE, ec=PURPLE), "match": dict(fc="white", ec=PURPLE, hatch="///"), "tall": dict(fc="white", ec=PURPLE, lw=1.8)}
REMAKE = tuple(range(318901, 318906))


def look(H, w=3, how="even", c=3, limit=None, at=None):
    """頭から w 枚の中で1枚を選び、いちばん低い列へ入れる（同じなら先の枠）。返すのは入れた順・列の高さ・at 枚を入れた所の列の差。
    even＝入れた後の列の差がいちばん小さい枠、match＝入れた後のその列がいちばん高い列にいちばん近い枠、tall＝いちばん高い枠。
    limit 回見送った頭の枠は必ず入れる"""
    N, n = H.shape; r = np.arange(N); s = np.zeros((N, c), np.int64); buf = np.tile(np.arange(w), (N, 1)); nxt = np.full(N, w)
    wait = np.zeros((N, w), np.int64); order = np.empty((N, n), np.int64); HH = np.concatenate([H, np.zeros((N, w + 1), np.int64)], 1); mid = None
    for i in range(n):
        j = s.argmin(1); h = HH[r[:, None], buf]; new = s[r, j][:, None] + h; top = s.max(1)[:, None]
        if how == "even":
            t = s.copy(); t[r, j] = 10 ** 9; v = np.maximum(top, new) - np.minimum(t.min(1)[:, None], new)
        elif how == "match":
            v = np.abs(new - top)
        else:
            v = -h
        v = np.where(buf < n, v, 10 ** 9)
        if limit is not None: v[:, 0] = np.where(wait[:, 0] >= limit, -10 ** 9, v[:, 0])
        q = v.argmin(1); f = buf[r, q]; order[:, i] = f; s[r, j] += H[r, f]
        for a in range(w - 1):
            k = a >= q; buf[:, a] = np.where(k, buf[:, a + 1], buf[:, a]); wait[:, a] = np.where(k, wait[:, a + 1], wait[:, a] + 1)
        buf[:, w - 1] = nxt; wait[:, w - 1] = 0; nxt += 1
        if at == i + 1: mid = gap(s)
    return order, s, mid


def disorder(o):
    """並びごとの、前の枠を追いこした枠の割合・後の枠に追いこされた枠の割合（%）と、いちばん遅れた枠が何枚ぶん後ろへ回ったか"""
    n = o.shape[1]; over = np.minimum.accumulate(o[:, ::-1], 1)[:, ::-1] < o; passed = o < np.maximum.accumulate(o, 1)
    return 100 * over.mean(1), 100 * passed.mean(1), (np.argsort(o, 1) - np.arange(n)).max(1)


def base(H, c=3):
    return gap(stack(H, by_low(H, c), c)[1])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["%.6f" % v if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H = make_field(); g0 = base(H); div = lambda a, b: list(boot_band(lambda x, y: x / y, a, b))
    r = {"none": {"gap": mean_band(g0), "gap_q10_q50_q90": [int(q_inv(g0, q)) for q in (.1, .5, .9)], "gap_at90": mean_band(base(H[:, :90])), "last2_height": [float(H[:, i].mean()) for i in (98, 99)]}}
    per10 = [dict({"choice": JP["none"]}, **{"p%d" % (i + 1): float(H[:, i * 10:i * 10 + 10].mean()) for i in range(10)})]; keep = [g0]
    for how in HOW:
        o, s, mid = look(H, 3, how, at=90); g = gap(s); a, b, late = disorder(o); q = np.take_along_axis(H, o, 1); keep.append(g)
        r[how] = {"gap": mean_band(g), "gap_minus_none": mean_band(g - g0), "times": div(g, g0), "gap_q10_q50_q90": [int(q_inv(g, z)) for z in (.1, .5, .9)],
                  "wider_sets_pct": [100 * z for z in mean_band(g > g0)], "overtook_pct": mean_band(a), "overtaken_pct": mean_band(b), "latest": mean_band(late),
                  "gap_at90": mean_band(mid), "last2_height": [float(q[:, i].mean()) for i in (98, 99)]}
        per10.append(dict({"choice": JP[how]}, **{"p%d" % (i + 1): float(q[:, i * 10:i * 10 + 10].mean()) for i in range(10)}))
    out["main"] = r

    # ---- 確かめ ----
    var = []
    def add(name, h, g, how, w=3, c=3, limit=None):
        o, s, _ = look(h, w, how, c, limit); d = gap(s); a, b, late = disorder(o); t = div(d, g)
        var.append({"variant": name, "choice": JP[how], "gap_none": float(g.mean()), "gap": float(d.mean()), "times": t[0], "times_lo": t[1], "times_hi": t[2],
                    "overtook_pct": float(a.mean()), "overtaken_pct": float(b.mean()), "latest": float(late.mean()), "latest_max": int(late.max())})
    for how in HOW: add("主：次の3枚・100枚・3列", H, g0, how)
    for w in (2, 5, 10, 20):
        for how in HOW: add("次の%d枚" % w, H, g0, how, w)
    for l in (3, 10):
        for how in HOW: add("頭を%d回見送ったら入れる" % l, H, g0, how, limit=l)
    for n in (10, 30):
        for how in HOW: add("%d枚" % n, H[:, :n], base(H[:, :n]), how)
    for c in (2, 4, 6):
        for how in HOW: add("%d列" % c, H, base(H, c), how, c=c)
    B = make_field(bend=2.0); b0 = base(B)
    for how in HOW: add("低い枠が多い", B, b0, how)
    out["variants"] = var

    re = []
    for s in REMAKE:
        h = make_field(s); g = base(h); re.append(dict({"seed": s, "none": float(g.mean())}, **{how + "_times": float(gap(look(h, 3, how)[1]).mean() / g.mean()) for how in HOW}))
    out["remake"] = re
    with open(RES / "a3199_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", var); wcsv(RES / "remake.csv", re); wcsv(RES / "height_by_order.csv", per10)
    wcsv(DATA / "first1000_sets.csv", [dict({"set": i + 1}, **{"gap_" + k: int(x[i]) for k, x in zip(("none",) + HOW, keep)}) for i in range(1000)])

    ALL = ("none",) + HOW; lab = ["選ばない\n（並びの順）", "そろえる", "いちばん高い\n列に合わせる", "高い枠を\n先に"]
    # ---- 図1：列の差 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, k in enumerate(ALL):
        m = r[k]["gap"]; ax.bar(i, m[0], width=.58, **STYLE[k]); ax.errorbar(i, m[0], yerr=[[m[0] - m[1]], [m[2] - m[0]]], color=INK, lw=1, capsize=3)
        ax.text(i, m[0] + 9, "%.1f" % m[0] + ("" if k == "none" else "（%.2f倍）" % r[k]["times"][0]), ha="center", fontsize=10)
    ax.axhline(r["none"]["gap"][0], color=INK, ls=":", lw=1.2, zorder=0); ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_ylim(0, 345); ax.set_ylabel("列の差の平均（いちばん高い列−いちばん低い列）")
    ax.set_title("次の3枚から選ぶと、選び方しだいで列の差は増えも減りもする")
    save(fig, "a3199_gap_by_choice.png", SRC + "。3列、100枚、20,000通り。点線は選ばないときの値、縦の細い線は平均の幅")

    # ---- 図2：順の乱れ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, key, yl, fm, top in ((axes[0], "overtook_pct", "前の枠を追いこした枠（%）", "%.1f%%", 112), (axes[1], "latest", "いちばん遅れた枠が後ろへ回った数（枚）", "%.1f枚", 86)):
        for i, k in enumerate(ALL):
            v = 0.0 if k == "none" else r[k][key][0]; ax.bar(i, v, width=.58, **STYLE[k]); ax.text(i, v + top * .015, "0" if k == "none" else fm % v, ha="center", fontsize=10)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, top); ax.set_ylabel(yl)
    fig.suptitle("列の差が減る選び方でも、並びの順は同じくらい乱れる", y=1.0); fig.tight_layout()
    save(fig, "a3199_disorder.png", SRC + "。3列、100枚、20,000通りの平均。並びの順に入れれば乱れは0")

    # ---- 図3：入れた順の10枚ずつの高さ ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); x = np.arange(10)
    for d, k, st in zip(per10, ALL, (dict(color=BLUE, ls="-", marker="o"), dict(color=PURPLE, ls="-", marker="s"), dict(color=PURPLE, ls="--", marker="^"), dict(color=PURPLE, ls=":", marker="o", mfc="white"))):
        ax.plot(x, [d["p%d" % (i + 1)] for i in range(10)], label=JP[k], **st)
    ax.set_xticks(x); ax.set_xticklabels(["%d〜%d" % (i * 10 + 1, i * 10 + 10) for i in range(10)], fontsize=9); ax.set_xlabel("何番目に入れた枠か"); ax.set_ylabel("枠の高さの平均"); ax.set_ylim(200, 300)
    ax.legend(frameon=False, loc="upper center", ncols=2); ax.set_title("そろえる選び方では、高い枠が最後に残る")
    save(fig, "a3199_height_by_order.png", SRC + "。3列、100枚、20,000通りの平均。縦の軸は200から")

    # ---- 図4：見る枚数 ----
    fig, ax = plt.subplots(figsize=(8, 4.3)); W = (2, 3, 5, 10, 20); T = {(d["variant"], d["choice"]): d["times"] for d in var}
    for k, st in zip(HOW, (dict(ls="-", marker="s"), dict(ls="--", marker="^"), dict(ls=":", marker="o", mfc="white"))):
        ax.plot(range(5), [T[("主：次の3枚・100枚・3列" if w == 3 else "次の%d枚" % w, JP[k])] for w in W], color=PURPLE, label=JP[k], **st)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(4.15, 1.02, "選ばない＝1倍", ha="right", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels(["次の%d枚" % w for w in W]); ax.set_ylim(0, 2.1); ax.set_ylabel("列の差（選ばないときの何倍か）"); ax.legend(frameon=False, loc="upper right", ncols=3, fontsize=9)
    ax.set_title("見る枚数を変えたときの列の差（3列、100枚）"); save(fig, "a3199_window.png", SRC + "。20,000通り")


if __name__ == "__main__":
    main()
