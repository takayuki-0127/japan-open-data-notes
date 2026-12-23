"""3403 直す割合が10〜90%と人によって違う12人は、全員が50%で直す12人より、最初と最後の音の差が何%広いのか？（合奏のそろい）

共通の場（場の種3393）を使う。1人目10%から12人目90%まで同じ幅で並べ、全員の平均に合わせる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, play, gap, mean_band, ratio_band, cov_by_rule, gap_by_rule, field_check, rounded, FIELD_EXPECTED,
                    FIRST, RUNS, RES, DATA, save, BLUE, PURPLE, GRAY, INK)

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
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

MIX = np.linspace(.1, .9, 12)                # 1人目10%〜12人目90%（平均50%）


def G(z, *a, **k):
    return gap(play(z, *a, **k))


def per_person(z, share):
    """人ごとの、全員の平均からの散らばり（ミリ秒）と、最初か最後の音を出す割合（%）"""
    x = play(z, share=share)[FIRST:]; hi, lo = x.argmax(1), x.argmin(1); g = gap(x, 0); x -= x.mean(1, keepdims=True)
    return g, [float(np.sqrt((x[:, i] ** 2).mean())) for i in range(12)], [float(((hi == i) | (lo == i)).mean() * 100) for i in range(12)]


def sd_rule(share):
    """式：人ごとの、全員の平均からの散らばり"""
    M = np.eye(12) - 1 / 12; return np.sqrt(np.diag(M @ cov_by_rule("all", share=share, beats=300) @ M.T)).tolist()


def main():
    out = checked(); z = make_noise(); M, sm, em = per_person(z, MIX); A, sa, ea = per_person(z, .5); R = lambda *a, **k: ratio_band(G(z, *a, **k), A)
    out["main"] = {"gap_mixed": mean_band(M), "gap_same50": mean_band(A), "times": ratio_band(M, A), "rule_same50": gap_by_rule(share=.5), "wider_runs_pct": float((M > A).mean() * 100)}
    out["per_person"] = {"share": MIX.tolist(), "mixed_sd": sm, "mixed_sd_rule": sd_rule(MIX), "same50_sd": sa, "same50_sd_rule": sd_rule(.5)[0], "mixed_edge_pct": em, "same50_edge_pct": ea}
    same = {g: G(z, share=g) for g in (.3, .35)}; out["against_same"] = {str(g): {"gap": mean_band(v), "times": ratio_band(M, v)} for g, v in same.items()}
    out["by_spread"] = {f"{round(100 * a)}〜{round(100 * b)}%": R(share=np.linspace(a, b, 12)) for a, b in ((.4, .6), (.3, .7), (.2, .8), (.05, .95))}
    out["by_spread"]["10%と90%の半々"] = R(share=np.repeat([.1, .9], 6))
    out["one_person"] = {k: R(share=np.r_[g, np.full(11, .5)]) for k, g in (("0%", 0.0), ("10%", .1), ("90%", .9))}
    out["all_at_mean_of_one90_rule"] = gap_by_rule(share=(.9 + 11 * .5) / 12) / gap_by_rule(share=.5)
    out["around100"] = ratio_band(G(z, share=MIX + .5), G(z, share=1.0))
    out["people"] = {str(n): ratio_band(G(z, share=np.linspace(.1, .9, n), people=n), G(z, share=.5, people=n)) for n in (2, 4)}
    s = np.sqrt(MIX * (2 - MIX)); s = s / np.sqrt((s ** 2).mean())
    out["shake_with_share"] = {"scale": s.tolist(), "small_share_small_shake": R(share=MIX, scale=s), "small_share_large_shake": R(share=MIX, scale=s[::-1])}
    F, B = G(z, "front", .5), G(z, "ring", .5)
    out["other_rules"] = {"front_small_first": ratio_band(G(z, "front", MIX), F), "front_large_first": ratio_band(G(z, "front", MIX[::-1]), F), "ring": ratio_band(G(z, "ring", MIX), B)}
    f4 = lambda e, g: ratio_band(G(z, "front", e, people=4), G(z, "front", g, people=4)); a, b = np.linspace(.1, .9, 4), np.linspace(.1, .5, 4)
    out["front4"] = {"10〜90%・少ない人から": f4(a, .5), "10〜90%・多い人から": f4(a[::-1], .5), "10〜50%・少ない人から": f4(b, .3), "10〜50%・多い人から": f4(b[::-1], .3)}
    # 隣へ順の1人目はだれにも合わせないので、その割合は使われない。使われる3人の割合の平均（%）
    out["front4_used_share_mean_pct"] = {"10〜90%・少ない人から": float(a[1:].mean() * 100), "10〜90%・多い人から": float(a[:-1].mean() * 100), "10〜50%・少ない人から": float(b[1:].mean() * 100), "10〜50%・多い人から": float(b[:-1].mean() * 100)}
    H = make_noise(part=1); out["hand"] = {str(h): ratio_band(G(z, share=MIX, hand=h * H), G(z, share=.5, hand=h * H)) for h in (10, 20)}
    del H, z
    def pair(q): return ratio_band(G(q, share=MIX), G(q, share=.5))
    out["noise_shape"] = {q: pair(make_noise(shape=q)) for q in ("flat", "tails", "alike", "shared")}
    out["remake"] = []
    for q in REMAKES:
        y = make_noise(q); a = G(y, share=.5)
        out["remake"].append({"seed": q, "times": ratio_band(G(y, share=MIX), a), "one90": ratio_band(G(y, share=np.r_[.9, np.full(11, .5)]), a),
                              "front4_small_first": ratio_band(G(y, "front", np.linspace(.1, .9, 4), people=4), G(y, "front", .5, people=4)),
                              "front4_10to50_small_first": ratio_band(G(y, "front", b, people=4), G(y, "front", .3, people=4))})
    dump(out, "a3403_main.json")
    write(RES / "by_person.csv", [{"person": i + 1, "share": float(MIX[i]), "sd_mixed": sm[i], "sd_mixed_rule": out["per_person"]["mixed_sd_rule"][i], "sd_same50": sa[i], "edge_pct_mixed": em[i], "edge_pct_same50": ea[i]} for i in range(12)])
    write(DATA / "runs.csv", [{"run": i + 1, "gap_mixed": float(M[i]), "gap_same50": float(A[i])} for i in range(RUNS)])

    # 図
    m = out["main"]; ag = out["against_same"]; fig, ax = plt.subplots(figsize=(8.4, 4.3)); v = [m["gap_same50"], m["gap_mixed"], ag["0.35"]["gap"], ag["0.3"]["gap"]]
    ax.bar(range(4), [q[0] for q in v], .6, color=[BLUE, PURPLE, BLUE, BLUE]); ax.vlines(range(4), [q[1] for q in v], [q[2] for q in v], color=INK, lw=1.4)
    for i, q in enumerate(v): ax.text(i, q[2] + .8, f"{q[0]:.2f}", ha="center")
    ax.set_xticks(range(4), ["全員50%", "人で違う\n10〜90%（平均50%）", "全員35%", "全員30%"]); ax.set(ylabel="最初と最後の音の差（ミリ秒）", ylim=(0, 58))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=PURPLE)], labels=["全員が同じ割合で直す", "直す割合が人で違う"], frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("平均は50%でも、差は全員30%と35%の間になる"); save(fig, "a3403_gap_bars.png", SRC + "。12人が全員の平均に合わせる。細い線は95%の幅")

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4)); i = np.arange(12); pc = [f"{100 * g:.0f}" for g in MIX]
    axs[0].plot(i, out["per_person"]["mixed_sd_rule"], color=GRAY, lw=4, alpha=.7, label="式の値"); axs[0].plot(i, sm, "o", color=PURPLE, label="人で違う12人"); axs[0].plot(i, sa, "o", color=BLUE, ms=5, label="全員50%の12人（同じ番号の人）")
    axs[0].set(ylabel="全員の平均からの散らばり（標準偏差、ミリ秒）", ylim=(0, 23)); axs[0].set_title("少なく直す側で大きく増える")
    axs[1].bar(i, em, .7, color=PURPLE, label="人で違う12人"); axs[1].plot(i, ea, "o", color=BLUE, ms=5, label="全員50%の12人（同じ番号の人）"); axs[1].set(ylabel="最初か最後の音を出した拍の割合（%）", ylim=(0, 46)); axs[1].set_title("端の音も、少なく直す人から出やすい")
    for ax in axs: ax.set_xticks(i, pc); ax.set_xlabel("人で違う12人での、その人の直す割合（%）"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3403_by_person.png", SRC + "。左から1人目、右端が12人目")

    rows = [("主：10〜90%に散らばる", m["times"]), ("10%と90%の半々", out["by_spread"]["10%と90%の半々"]), ("1人だけ0%、11人は50%", out["one_person"]["0%"]), ("割合の少ない人ほどぶれが大きい", out["shake_with_share"]["small_share_large_shake"]),
            ("1人だけ10%、11人は50%", out["one_person"]["10%"]), ("割合の少ない人ほどぶれが小さい", out["shake_with_share"]["small_share_small_shake"]), ("40〜60%に散らばる", out["by_spread"]["40〜60%"]),
            ("2人（10%と90%）", out["people"]["2"]), ("1人だけ90%、11人は50%", out["one_person"]["90%"])]
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); y = np.arange(len(rows))[::-1]
    ax.axvline(1, color=INK, ls=":", lw=1); ax.hlines(y, [r[1][1] for r in rows], [r[1][2] for r in rows], color=INK, lw=1.4)
    ax.plot([r[1][0] for r in rows], y, "o", mfc="white", mec=INK, ms=8, label="数えた倍（95%の幅は印より狭い）")
    for b, r in zip(y, rows): ax.text(r[1][0] + .02, b, f"{r[1][0]:.3f}倍", va="center", fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set(xlabel="全員が50%で直すときの差の何倍か", xlim=(.9, 1.7)); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("散らばり方しだいで、同じにも、少し狭くもなる"); save(fig, "a3403_cases.png", SRC + "。全員の平均に合わせる。「2人」の行のほかは12人")


if __name__ == "__main__":
    main()
