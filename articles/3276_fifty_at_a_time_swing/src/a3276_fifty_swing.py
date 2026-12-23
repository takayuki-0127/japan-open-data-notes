"""3276 1度に組む数を1,000個から50個に減らすと、10組に分けたときに残る部品の割合の回ごとの振れは、何ポイントの幅から何ポイントの幅に広がるのか？（部品の相手選び）

共通の場（場の種3273）の1,000個ずつを、前から同じ数ずつに切り分けて組む。振れは、回ごとの残る割合の低い方から5%の値と95%の値の開き。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, by_rank, counts, pair_up, left_pct, gap_sums, sd_of, mean_band, boot_band, below, round_half_up,
                    field_check, rounded, FIELD_EXPECTED, SD_HOLE, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def checked():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def sd(P):
    """全部の回の組んだ対をまとめた、すき間の散らばり"""
    return sd_of(*[x.sum() for x in gap_sums(P)])


def slices(cuts, s, mean=0.0):
    """式：区切りごとの、入る割合・平均・分散（左右対称の山の形を区切ったもの）"""
    dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    z = [-math.inf] + [(x - mean) / s for x in cuts] + [math.inf]; out = []
    for lo, hi in zip(z[:-1], z[1:]):
        p = below(hi) - below(lo); a, b = dens(lo), dens(hi); m = (a - b) / p
        q = 1 + ((lo * a if a else 0) - (hi * b if b else 0)) / p
        out.append((p, mean + s * m, s * s * (q - m * m)))
    return np.array(out)


def formula(h, a):
    """式：個数がとても多いときの、残る割合（%）・すき間の散らばり・すき間の平均。h と a は組む相手の順に並べた区切り（slices の行）"""
    w = np.minimum(h[:, 0], a[:, 0]); m = h[:, 1] - a[:, 1]; c = (w * m).sum() / w.sum()
    return {"left_pct": float(100 * (1 - w.sum())), "sd": float(math.sqrt((w * (h[:, 2] + a[:, 2] + (m - c) ** 2)).sum() / w.sum())), "mean_gap": float(c)}


SIZES = (1000, 500, 200, 100, 50, 20)


def left(H, A, n, g=10, reach=2.0):
    """n 個ずつに切り分けたときの、残る割合（%、回ごと）"""
    c = even_cuts(g, reach); h, a = H.reshape(-1, n), A.reshape(-1, n)
    return 100 * np.maximum(counts(by_cuts(h, c), g).astype(int) - counts(by_cuts(a, c), g), 0).sum(1) / n


def ends(v):
    return float(np.quantile(v, .05)), float(np.quantile(v, .95))


def width_band(v, reps=1000):
    """振れの幅と、回を選び直した幅の幅（はじめの1,000個ずつの単位で選び直す）"""
    n = len(v) // 4000; w = v.reshape(4000, n); g = np.random.default_rng(1); q = []
    for _ in range(reps):
        a, b = ends(w[g.integers(0, 4000, 4000)].ravel()); q.append(b - a)
    a, b = ends(v); return b - a, float(np.quantile(q, .025)), float(np.quantile(q, .975))


def swing(v):
    a, b = ends(v); return {"mean": float(v.mean()), "low5": a, "high95": b, "width": b - a, "sd": float(v.std())}


def rule(g=10, reach=2.0, q=SD_SHAFT):
    c = even_cuts(g, reach); return formula(slices(c, SD_HOLE), slices(c, q))["left_pct"]


def main():
    out = {"field_check": checked()}; H, A = make_field(); v = {n: left(H, A, n) for n in SIZES}; a, b = v[1000], v[50]
    P = pair_up(H.reshape(-1, 50), A.reshape(-1, 50), by_cuts(H.reshape(-1, 50), even_cuts(10)), by_cuts(A.reshape(-1, 50), even_cuts(10)), 10); assert np.allclose(left_pct(P), b)
    Q = pair_up(H, A, by_cuts(H, even_cuts(10)), by_cuts(A, even_cuts(10)), 10); assert np.allclose(left_pct(Q), a); lots = b.reshape(4000, 20)
    out["main"] = {"by_1000": swing(a), "by_50": swing(b), "width_1000": width_band(a), "width_50": width_band(b), "times_width": swing(b)["width"] / swing(a)["width"], "times_sd": float(b.std() / a.std()), "root20": math.sqrt(20),
                   "mean_1000": mean_band(a), "mean_50": mean_band(lots.mean(1)), "rule_left_pct": rule(), "gap_sd_1000": sd(Q), "gap_sd_50": sd(P), "min_max_1000": [float(a.min()), float(a.max())], "min_max_50": [float(b.min()), float(b.max())],
                   "over30_pct_by_50": float(100 * (b > 30).mean()), "over20_pct_by_1000": float(100 * (a > 20).mean()), "under_1000mean_pct_by_50": float(100 * (b < a.mean()).mean())}
    P = Q = None; twenty = lots.mean(1); out["twenty_lots_together"] = {**swing(twenty), "note": "50個ずつの20回の残りを合わせ、1,000個に対する割合にしたもの"}
    rows = [{"parts": n, "lots": len(v[n]), **swing(v[n]), "times_width": swing(v[n])["width"] / swing(a)["width"], "times_sd": float(v[n].std() / a.std()), "root_guess": math.sqrt(1000 / n), "step_pct": 100 / n} for n in SIZES]
    out["by_parts"] = rows; write(RES / "by_parts.csv", rows)
    rows = []

    def add(name, B, g, T, q):
        x, y = swing(left(H, B, 1000, g, T)), swing(left(H, B, 50, g, T))
        rows.append({"setting": name, **{k + "_1000": z for k, z in x.items()}, **{k + "_50": z for k, z in y.items()}, "times_width": y["width"] / x["width"], "times_sd": y["sd"] / x["sd"], "rule_left_pct": rule(g, T, q)})
    add("±2を10等分（主）", A, 10, 2.0, SD_SHAFT)
    for g in (5, 3): add("±2を%d等分" % g, A, g, 2.0, SD_SHAFT)
    for T in (1.5, 3.0): add("±%gを10等分" % T, A, 10, T, SD_SHAFT)
    add("±2を10等分・軸の散らばり1.0", A / SD_SHAFT, 10, 2.0, 1.0); out["by_setting"] = rows; write(RES / "by_setting.csv", rows); H = A = None
    out["remake"] = []
    for s in REMAKES:
        H, A = make_field(s); x, y = swing(left(H, A, 1000)), swing(left(H, A, 50)); out["remake"].append({"seed": s, "low5_1000": x["low5"], "high95_1000": x["high95"], "width_1000": x["width"], "low5_50": y["low5"], "high95_50": y["high95"], "width_50": y["width"], "times_width": y["width"] / x["width"], "times_sd": y["sd"] / x["sd"], "mean_50": y["mean"]}); H = A = None
    json.dump(out, open(RES / "a3276_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    k, m = np.unique(np.rint(b / 2).astype(int), return_counts=True); write(DATA / "share_by_50.csv", [{"left_pct": int(2 * i), "lots": int(j), "share_pct": float(100 * j / len(b))} for i, j in zip(k, m)])
    e = np.arange(0, 62, 2) - 1; ha = np.histogram(a, e)[0] / len(a) * 100; hb = np.histogram(b, e)[0] / len(b) * 100

    fig, ax = plt.subplots(2, 1, figsize=(8.6, 6.2), sharex=True)
    for q, h, z, t in ((ax[0], ha, out["main"]["by_1000"], "1,000個ずつ（4,000回）"), (ax[1], hb, out["main"]["by_50"], "50個ずつ（80,000回）")):
        q.bar(e[:-1] + 1, h, 1.7, color="white", edgecolor=BLUE, lw=1.4); top = h.max(); q.axvline(z["low5"], color=INK, ls=":"); q.axvline(z["high95"], color=INK, ls=":"); q.annotate("", (z["low5"], top * 1.14), (z["high95"], top * 1.14), arrowprops=dict(arrowstyle="<->", color=INK))
        q.text(z["high95"] + .8, top * 1.1, "5%%〜95%%：%g〜%g%%（幅%gポイント）" % (round_half_up(z["low5"], 3), round_half_up(z["high95"], 3), round_half_up(z["width"], 3)), fontsize=10); q.plot(z["mean"], top * 1.02, marker="v", ms=9, color=BLUE); q.text(z["high95"] + .8, top * .9, "▼は平均 %s%%" % say(z["mean"], 2), fontsize=10); q.set(ylim=(0, top * 1.28), ylabel="回の割合（%）"); q.set_title(t)
    ax[1].set(xlabel="相手がなくて残る割合（%）", xlim=(0, 60)); fig.tight_layout(); save(fig, "a3276_two_shapes.png", SRC + "。−2〜+2を等分した10組。棒は2ポイントごと", y=-.01)

    r = out["by_parts"]; x = np.arange(len(r)); fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.6)); lo, hi, me = [np.array([z[k] for z in r]) for k in ("low5", "high95", "mean")]
    ax[0].bar(x, hi - lo, .5, bottom=lo, color="white", edgecolor=BLUE, lw=1.6, label="回ごとの5%〜95%"); ax[0].plot(x, me, ls="none", marker="o", color=BLUE, label="平均"); ax[0].axhline(out["main"]["rule_left_pct"], color=GRAY, lw=1.6, label="式の残り（個数がとても多いとき）")
    for i in range(len(r)): ax[0].text(i, hi[i] + 1, "幅" + ("%g" % round_half_up(hi[i] - lo[i], 3)), ha="center", fontsize=10)
    ax[0].set(ylim=(0, 62), ylabel="相手がなくて残る割合（%）"); ax[0].legend(frameon=False, loc="upper left"); ax[0].set_title("回ごとの振れ")
    ax[1].plot(x, [z["times_sd"] for z in r], color=BLUE, marker="o", lw=2, label="標準偏差で"); ax[1].plot(x, [z["times_width"] for z in r], color=BLUE, marker="s", mfc="white", ls="--", label="5%〜95%の幅で"); ax[1].plot(x, [z["root_guess"] for z in r], color=GRAY, marker="D", ms=5, lw=1.6, label="個数の減り方の√倍という見込み")
    ax[1].set(ylim=(0, 7.8), ylabel="1,000個ずつのときの何倍か"); ax[1].legend(frameon=False, loc="upper left"); ax[1].set_title("√倍の見込みほどは広がらない")
    for q in ax: q.set_xticks(x, ["{:,}個".format(z["parts"]) for z in r]); q.set_xlabel("1度に組む数")
    fig.tight_layout(); save(fig, "a3276_by_parts.png", SRC + "。−2〜+2を等分した10組")

    r = out["by_setting"]; y = np.arange(len(r))[::-1]; fig, ax = plt.subplots(figsize=(9.6, 5.2))
    for q, z in zip(y, r):
        for n, o, f in ((1000, .19, BLUE), (50, -.19, "white")):
            a0, b0 = z["low5_%d" % n], z["high95_%d" % n]; ax.barh(q + o, b0 - a0, .32, left=a0, color="white", edgecolor=BLUE, lw=1.8 if n == 1000 else 1.4, ls="-" if n == 1000 else "--", label=("1,000個ずつ" if n == 1000 else "50個ずつ") if q == y[0] else None); ax.plot(z["mean_%d" % n], q + o, marker="o" if n == 1000 else "s", color=BLUE, ms=5)
            ax.text(b0 + .6, q + o, "幅%g" % round_half_up(b0 - a0, 3), va="center", fontsize=9.5)
    ax.set_yticks(y, [z["setting"] for z in r]); ax.set(xlim=(0, 52), xlabel="相手がなくて残る割合（%）　枠は回ごとの5%〜95%、印は平均"); ax.legend(frameon=False, loc="lower right"); ax.set_title("試した6つの置き方では、50個ずつの方が振れは大きい"); save(fig, "a3276_by_setting.png", SRC)


if __name__ == "__main__":
    main()
