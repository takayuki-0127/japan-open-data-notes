"""3284 等しい個数の区切りをはじめの30個ずつの記録で決めると、1,000個で残る部品の割合は、区切りごとに何%から何%まで振れるのか？（部品の相手選び）

共通の場（場の種3273）を使う。穴の区切りは穴の記録、軸の区切りは軸の記録から別々に決める。
記録は1つ前の回の頭の部品（1回目は最後の回のもの）で、組む1,000個には入らない。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, pair_up, left_pct, gap_sums, sd_of, mean_band, boot_band, field_check, rounded,
                    FIELD_EXPECTED, SD_HOLE, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)
RECORDS = (30, 60, 100, 300, 1000)
FIFTHS = np.array([-.8416212335729143, -.2533471031357997, .2533471031357997, .8416212335729143])   # 5等分になる値（散らばり1のとき）
CDF_X = np.linspace(-9, 9, 36001); CDF_Y = np.array([.5 * (1 + math.erf(v / math.sqrt(2))) for v in CDF_X])


def rec_cuts(x, g, n):
    """記録 n 個から等しい個数の区切り：小さい順の k×n÷g 番目と次の値の真ん中［回×(g−1)］"""
    s = np.sort(x[:, :n], 1); k = np.arange(1, g) * n // g; return (s[:, k - 1] + s[:, k]) / 2


def cuts_of(H, A, n, g=5, same=False):
    """1つ前の回の頭の n 個ずつの記録で決めた、穴の区切りと軸の区切り。same は2つの記録をまとめて1組だけ決める"""
    h, a = np.roll(H, 1, 0)[:, :n], np.roll(A, 1, 0)[:, :n]
    if same:
        c = rec_cuts(np.concatenate([h, a], 1), g, 2 * n); return c, c
    return rec_cuts(h, g, n), rec_cuts(a, g, n)


def pairs(H, A, ch, ca, g=5):
    return pair_up(H, A, by_cuts(H, ch), by_cuts(A, ca), g)


def from_cuts_only(ch, ca):
    """区切りのずれだけで決まる残り（%、式）：その区切りで個数がとても多いとき［回］"""
    def share(c, sd):
        f = np.interp(c / sd, CDF_X, CDF_Y); z = np.zeros((len(f), 1)); return np.diff(np.concatenate([z, f, z + 1], 1), axis=1)
    return 100 * np.maximum(share(ch, SD_HOLE) - share(ca, SD_SHAFT), 0).sum(1)


def swing(v):
    return [float(np.quantile(v, .05)), float(np.quantile(v, .95))]


def swing_band(v, reps=1000):
    """5%と95%の値の幅（回を選び直す）"""
    g = np.random.default_rng(1); q = np.array([np.quantile(v[g.integers(0, len(v), len(v))], [.05, .95]) for _ in range(reps)])
    return np.quantile(q, [.025, .975], axis=0).T.tolist()


def summary(P):
    v = left_pct(P); s = swing(v); return {"mean": mean_band(v), "low5": s[0], "high95": s[1], "gap_sd": sd_of(*[x.sum() for x in gap_sums(P)])}


def flat(first, r):
    return {**first, "mean": r["mean"][0], "mean_low": r["mean"][1], "mean_high": r["mean"][2], "low5": r["low5"], "high95": r["high95"], "gap_sd": r["gap_sd"]}


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, A = make_field(); ch, ca = cuts_of(H, A, 30); P = pairs(H, A, ch, ca); v = left_pct(P)
    c = even_cuts(); E = pairs(H, A, c, c); ev = left_pct(E); only = from_cuts_only(ch, ca); more = 100.0 * (v > ev.mean())
    out["main"] = {**summary(P), "low5_band": swing_band(v)[0], "high95_band": swing_band(v)[1], "min": float(v.min()), "max": float(v.max()),
                   "median": float(np.median(v)), "even5_left_pct": float(ev.mean()), "even5_low5_high95": swing(ev), "even5_gap_sd": sd_of(*[x.sum() for x in gap_sums(E)]),
                   "more_than_even5_pct": mean_band(more), "neighbour_lots_correlation": float(np.corrcoef(v[1:], v[:-1])[0, 1]),
                   "hole_cut_sd": ch.std(0).tolist(), "shaft_cut_sd": ca.std(0).tolist(), "correlation_with_cuts_only": float(np.corrcoef(v, only)[0, 1])}
    T = pairs(H, A, FIFTHS * SD_HOLE, FIFTHS * SD_SHAFT); out["true_cuts"] = summary(T)

    rows, sames, gaps = [], [], []
    for n in RECORDS:
        a, b = cuts_of(H, A, n); Q = pairs(H, A, a, b); r = summary(Q); r["cuts_only"] = float(from_cuts_only(a, b).mean()); w = left_pct(Q)
        a, _ = cuts_of(H, A, n, same=True); S = pairs(H, A, a, a); t = summary(S); t["cuts_only"] = float(from_cuts_only(a, a).mean())
        d = mean_band(w - left_pct(S)); out.setdefault("by_records", {})[str(n)] = {"separate": r, "same": t, "separate_minus_same": d}
        rows += [{**flat({"records": n, "cuts": k}, z), "cuts_only": z["cuts_only"]} for k, z in (("別々", r), ("同じ値", t))]
    write(RES / "by_records.csv", rows)

    out["by_groups"] = {}
    for g in (3, 5, 10):
        a, b = cuts_of(H, A, 30, g); out["by_groups"][str(g)] = summary(P if g == 5 else pairs(H, A, a, b, g))
    write(RES / "by_groups.csv", [flat({"groups": int(g)}, r) for g, r in out["by_groups"].items()])
    B = A / SD_SHAFT; a, b = cuts_of(H, B, 30); s, _ = cuts_of(H, B, 30, same=True)
    out["same_spread"] = {"separate": summary(pairs(H, B, a, b)), "same": summary(pairs(H, B, s, s)), "even5": summary(pairs(H, B, c, c))}

    out["remake"] = []
    for sd in REMAKES:
        h, a = make_field(sd); r = summary(pairs(h, a, *cuts_of(h, a, 30))); t = summary(pairs(h, a, *cuts_of(h, a, 30, same=True)))
        out["remake"].append({"seed": sd, "mean": r["mean"][0], "low5": r["low5"], "high95": r["high95"], "same_mean": t["mean"][0]})
    json.dump(out, open(RES / "a3284_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(DATA / "left_by_lot.csv", [{"lot": i + 1, "left_pct": float(v[i]), "cuts_only_pct": float(only[i])} for i in range(len(v))])

    # 図
    fig, ax = plt.subplots(figsize=(8, 4.4)); m = out["main"]
    ax.hist(v, bins=np.arange(0, 52, 2), color=ORANGE, edgecolor="white", label="30個ずつの記録で決めた区切り"); ax.axvline(m["even5_left_pct"], ymax=.8, color=BLUE, lw=2, label="±2を等しい幅で5等分したとき（平均12.7%）")
    for z in (m["low5"], m["high95"]): ax.axvline(z, ymax=.8, color=INK, ls=":", lw=1.4)
    top = ax.get_ylim()[1] * 1.3; ax.set_ylim(0, top); ax.text(m["low5"] - .5, top * .78, f"5%の値\n{m['low5']:.1f}%", ha="right", va="top", fontsize=9); ax.text(m["high95"] + .5, top * .55, f"95%の値\n{m['high95']:.1f}%", va="top", fontsize=9)
    ax.set(xlabel="残る部品の割合（%）", ylabel="回の数（4,000回のうち）", xlim=(0, 50)); ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("30個ずつの記録で決めると、残る割合は回ごとに大きく振れる"); save(fig, "a3284_left_by_lot.png", SRC + "。5組・1,000個ずつ")

    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(len(RECORDS))
    for k, dx, fc, lab in (("separate", -.13, ORANGE, "穴と軸で別々に決める"), ("same", .13, "white", "まとめて決めた同じ値を両方に使う")):
        z = [out["by_records"][str(n)][k] for n in RECORDS]; ax.vlines(x + dx, [r["low5"] for r in z], [r["high95"] for r in z], color=INK, lw=1.4)
        ax.plot(x + dx, [r["mean"][0] for r in z], "o", ms=9, mfc=fc, mec=ORANGE, mew=1.8, label=lab)
        for i, r in enumerate(z): ax.text(i + dx * 1.7, r["mean"][0], f"{r['mean'][0]:.1f}", ha="right" if dx < 0 else "left", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.8))
    ax.axhline(m["even5_left_pct"], color=BLUE, lw=1.4, label="等しい幅の5組（平均12.7%）", zorder=0); ax.set_xticks(x, [f"{n:,}個ずつ" for n in RECORDS])
    ax.set(xlabel="区切りを決める記録の数", ylabel="残る部品の割合（%）", ylim=(0, 36), xlim=(-.6, 4.6)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("30個ずつなら同じ値を両方に使う方が少なく、100個ずつで入れかわる", fontsize=12); save(fig, "a3284_by_records.png", SRC + "。印は平均、縦の線は回ごとの値の5%〜95%")

    fig, ax = plt.subplots(figsize=(8, 4.4)); z = [out["by_records"][str(n)]["separate"] for n in RECORDS]; a = np.array([r["cuts_only"] for r in z]); b = np.array([r["mean"][0] for r in z])
    ax.bar(x, a, color=ORANGE, width=.6, label="区切りのずれだけで残る分（式）"); ax.bar(x, b - a, bottom=a, color="white", edgecolor=ORANGE, hatch="//", width=.6, label="1,000個ずつの偶然の食い違いで増える分")
    ax.axhline(out["true_cuts"]["mean"][0], color=INK, ls=":", label="置いた分布の本当の区切りを使ったとき（平均3.6%）")
    for i in x: ax.text(i, b[i] + .4, f"{b[i]:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [f"{n:,}個ずつ" for n in RECORDS]); ax.set(xlabel="区切りを決める記録の数", ylabel="残る部品の割合の平均（%）", ylim=(0, 23)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("記録が少ないときの残りは、ほとんどが区切りのずれから出る"); save(fig, "a3284_cuts_or_chance.png", SRC + "。穴と軸で別々に決めた区切り、5組")


if __name__ == "__main__":
    main()
