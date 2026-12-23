"""3275 軸の寸法の平均が1だけ大きい方へずれたとき、軸を1つ上の組から取って組むと、5組に分けて残る部品は何ポイント減り、すき間の平均はいくつ動くのか？（部品の相手選び）

共通の場（場の種3273）の軸をずらし、区切りは−2〜+2の等分のまま、同じ番号の組どうしと、軸だけ1つ上の組から取る組み方とを、同じ部品で比べる。場面の乱数は使わない。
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


def take(H, A, g=5, step=0, reach=2.0):
    """穴の組 k と軸の組 k+step を組む。相手の番号がない組は全部残る"""
    c = even_cuts(g, reach); gh = by_cuts(H, c)
    if not step: return pair_up(H, A, gh, by_cuts(A, c), g)
    ga = by_cuts(A, c).astype(int) - step; return pair_up(H, A, gh, np.where(ga < 0, g + step - 1, ga).astype(np.uint8), g + step)


def rule(shift=1.0, g=5, step=0, reach=2.0, q=SD_SHAFT):
    c = even_cuts(g, reach); h, a = slices(c, SD_HOLE), slices(c, q, shift); return formula(h[:g - step], a[step:])


def small(P):
    return gap_sums(P), left_pct(P)


def mean_gap(S):
    return boot_band(lambda n, s: s / n, *S[0][:2])


def whole(S):
    return sd_of(*[x.sum() for x in S[0]])


def pair_row(S, N):
    """同じ番号 S と1つ上 N の、残り・すき間の平均・散らばり"""
    m = mean_band(S[1] - N[1]); f = lambda X: float(X[0][1].sum() / X[0][0].sum())
    return {"left_same": float(S[1].mean()), "left_next": float(N[1].mean()), "left_down": m[0], "left_down_low": m[1], "left_down_high": m[2], "gap_same": f(S), "gap_next": f(N), "sd_same": whole(S), "sd_next": whole(N)}


def border(**k):
    """式で、2つの組み方の残りが同じになるずれ"""
    lo, hi = 0.0, 4.0
    for _ in range(60):
        m = (lo + hi) / 2; lo, hi = (m, hi) if rule(m, **k)["left_pct"] < rule(m, step=1, **k)["left_pct"] else (lo, m)
    return (lo + hi) / 2


def main():
    out = {"field_check": checked()}; H, A = make_field(); O = small(take(H, A)); A += 1; P = take(H, A); S = small(P); hp = P["nh"].mean(0), P["na"].mean(0), P["made"].mean(0); P = take(H, A, step=1); N = small(P); np_ = P["made"].mean(0)[:4]; P = None
    move = boot_band(lambda n, s, m, t: t / m - s / n, *S[0][:2], *N[0][:2])
    out["main"] = {"left_same": mean_band(S[1]), "left_next": mean_band(N[1]), "left_down": mean_band(S[1] - N[1]), "gap_same": mean_gap(S), "gap_next": mean_gap(N), "gap_move": move, "sd_same": boot_band(sd_of, *S[0]), "sd_next": boot_band(sd_of, *N[0]),
                   "left_no_shift": float(O[1].mean()), "sd_no_shift": whole(O), "times_no_shift": float(S[1].mean() / O[1].mean()), "rule_same": rule(), "rule_next": rule(step=1), "rule_border_shift": border(), "lots_next_less_pct": float(100 * (N[1] < S[1]).mean())}
    g = [{"group": k + 1, "holes": float(hp[0][k]), "shafts": float(hp[1][k]), "pairs_same": float(hp[2][k]), "pairs_next": float(np_[k]) if k < 4 else 0.0} for k in range(5)]
    out["by_group"] = g; write(DATA / "by_group.csv", g)
    c = even_cuts(); Q = small(pair_up(H, A, by_cuts(H, c), by_cuts(A, c + 1))); out["cuts_moved_too"] = {"left_pct": float(Q[1].mean()), "sd": whole(Q), "gap": float(Q[0][1].sum() / Q[0][0].sum())}

    rows = []
    for d in (0, .2, .4, .5, .6, .8, 1, 1.2, 1.6):
        B = make_field()[1] + d; r = pair_row(small(take(H, B)), small(take(H, B, step=1))); rows.append({"shift": float(d), **r, "rule_same": rule(d)["left_pct"], "rule_next": rule(d, step=1)["left_pct"]})
    B = None; out["by_shift"] = rows; write(RES / "by_shift.csv", rows)

    rows = []
    for T in (1.5, 2.0, 2.5, 3.0): rows.append({"setting": "±%gを5等分" % T, **pair_row(small(take(H, A, reach=T)), small(take(H, A, step=1, reach=T))), "rule_border_shift": border(reach=T)})
    B = (A - 1) / SD_SHAFT + 1; rows.append({"setting": "±2を5等分・軸の散らばり1.0", **pair_row(small(take(H, B)), small(take(H, B, step=1))), "rule_border_shift": border(q=1.0)}); B = None
    out["by_setting"] = rows; write(RES / "by_setting.csv", rows)
    rows = []
    for g_ in (3, 5, 10):
        for st in range(4 if g_ > 3 else 3):
            X = small(take(H, A, g_, st)); m = mean_band(X[1]); rows.append({"groups": g_, "up": st, "left_pct": m[0], "left_low": m[1], "left_high": m[2], "gap": float(X[0][1].sum() / X[0][0].sum()), "sd": whole(X), "rule_left_pct": rule(g=g_, step=st)["left_pct"]})
    out["how_far_up"] = rows; write(RES / "how_far_up.csv", rows)

    out["remake"] = []
    for s in REMAKES:
        H = A = None; H, A = make_field(s); A += 1; a, b = small(take(H, A)), small(take(H, A, step=1)); out["remake"].append({"seed": s, **pair_row(a, b)}); out["remake"][-1]["gap_move"] = out["remake"][-1]["gap_next"] - out["remake"][-1]["gap_same"]
    H = A = None; json.dump(out, open(RES / "a3275_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    r = out["by_shift"]; x = [z["shift"] for z in r]; fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.8)); kw = dict(color=LIGHT, lw=2.6, marker="s", ms=8, mec=INK, mew=.9)
    ax[0].plot(x, [z["left_same"] for z in r], color=BLUE, lw=2, marker="o", ms=7, label="同じ番号の組から"); ax[0].plot(x, [z["left_next"] for z in r], label="軸を1つ上の組から", **kw)
    b = out["main"]["rule_border_shift"]; ax[0].plot([b, b], [0, 40], color=INK, ls=":", lw=1.2); ax[0].text(b + .03, 2, "式の境 " + say(b, 2), fontsize=10)
    ax[0].set(ylim=(0, 56), xlabel="軸の平均のずれ（目盛り）", ylabel="相手がなくて残る割合（%）"); ax[0].set_title("残り：ずれが小さいと、1つ上の方が多い"); ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.62, 1), framealpha=1)
    ax[1].plot(x, [z["gap_same"] for z in r], color=BLUE, lw=2, marker="o", ms=7, label="同じ番号の組から"); ax[1].plot(x, [z["gap_next"] for z in r], label="軸を1つ上の組から", **kw); ax[1].axhline(0, color=INK, lw=.8)
    ax[1].set(ylim=(-1.4, .2), xlabel="軸の平均のずれ（目盛り）", ylabel="すき間の平均（基準との差、目盛り）"); ax[1].set_title("すき間の平均：1つ上なら狭い方へ動く"); ax[1].legend(frameon=False, loc="center right"); fig.tight_layout(); save(fig, "a3275_by_shift.png", SRC + "。−2〜+2を等分した5組。区切りは動かさない")

    fig, ax = plt.subplots(1, 2, figsize=(11.4, 4.8), sharey=True); p = np.arange(5)
    for q, (st, t) in zip(ax, ((0, "同じ番号の組から"), (1, "軸を1つ上の組から"))):
        h = np.array([z["holes"] for z in g] + [0] * st); a = np.array([0] * 0 + [z["shafts"] for z in g]); m = np.array([z["pairs_same" if st == 0 else "pairs_next"] for z in g])
        a2 = a if st == 0 else np.r_[a[1:], 0]; p = np.arange(5); fill = dict(color=BLUE) if st == 0 else dict(color=LIGHT, edgecolor=INK, hatch="//", lw=.6); ec = BLUE if st == 0 else INK
        q.bar(p - .2, m, .36, label="組めた分", **fill); q.bar(p + .2, m, .36, **fill)
        q.bar(p - .2, h[:5] - m, .36, bottom=m, color="white", edgecolor=ec, lw=1.2, label="残る分"); q.bar(p + .2, a2 - m, .36, bottom=m, color="white", edgecolor=ec, lw=1.2)
        lab = ["穴%d|軸%d" % (k + 1, k + 1 + st) if k + 1 + st < 6 else "穴5|相手なし" for k in range(5)]
        if st: q.bar(5, a[0], .36, color="white", edgecolor=ec, lw=1.2); lab.append("軸1\n相手なし")
        q.set_xticks(range(len(lab)), [z.replace("|", "\n") for z in lab], fontsize=9.5); q.set_title("%s：残り %s%%" % (t, say(out["main"]["left_same" if st == 0 else "left_next"][0], 2))); q.legend(frameon=False, loc="upper left"); q.set_ylim(0, 480)
    ax[0].set_ylabel("1回あたりの個数（左の棒が穴、右の棒が軸）"); fig.tight_layout(); save(fig, "a3275_who_meets_whom.png", SRC + "。軸の平均を1だけ大きくした場。−2〜+2を等分した5組")

    r = out["by_setting"]; y = np.arange(len(r)); fig, ax = plt.subplots(figsize=(9.6, 4.8))
    b = ax.bar(y - .2, [z["left_same"] for z in r], .38, color="white", edgecolor=BLUE, lw=1.6, label="同じ番号の組から"); ax.bar_label(b, [say(z["left_same"], 1) for z in r], padding=2, fontsize=10)
    v = [z["left_next"] for z in r]; ax.bar(y + .2, v, .38, color="white", edgecolor=LIGHT, hatch="//", lw=0); b = ax.bar(y + .2, v, .38, color="none", edgecolor=INK, lw=1)
    ax.bar_label(b, [say(z, 1) for z in v], padding=2, fontsize=10); ax.bar(0, 0, color="white", edgecolor=INK, hatch="//", lw=1, label="軸を1つ上の組から")
    ax.set_xticks(y, [z["setting"].replace("・", "\n") for z in r]); ax.set(ylim=(0, 52), ylabel="相手がなくて残る割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper center"); ax.set_title("平均のずれが1でも、±1.5の等分では1つ上の方が多く残る"); save(fig, "a3275_by_setting.png", SRC + "。軸の平均を1だけ大きくした場")


if __name__ == "__main__":
    main()
