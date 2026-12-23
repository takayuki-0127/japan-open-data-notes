"""3359 切る最短の長さを0.2秒から0.5秒に延ばすと、切れる無音の合計は何%減り、切る回数は何%減るのか？（無音の切り取り）

共通の場（場の種3357）の同じ録音で、切る最短の長さだけを動かして比べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の録音（乱数の種 3357）"
REMAKES = (335701, 335702, 335703, 335704, 335705)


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


def pc(b): return [100 * float(v) for v in b]


def span(rows, key): v = [r[key] for r in rows]; return [min(v), max(v)]


def num(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def bars(ax, x, bands, **k):
    """値の棒と、幅の細い線"""
    v = np.array(bands); b = ax.bar(x, v[:, 0], **k); ax.vlines(x, v[:, 1], v[:, 2], color=INK, lw=1.2); return b


def label(ax, x, y, t, **k): ax.text(x, y, t, ha="center", va="bottom", fontsize=k.pop("fontsize", 9), **k)


def places(F):
    """確かめの置き方。名前・場・音量の置き方"""
    yield "主な場", F, {}
    for nm, kw in (("雑音が隣とつながる（0.9）", dict(noise_tie=.9)), ("無音が短い（真ん中の値0.3秒）", dict(rest_mid=.3)), ("無音が長い（真ん中の値1秒）", dict(rest_mid=1.)),
                   ("無音の長さがほぼ同じ（0.62秒）", dict(rest_mid=.62, rest_sig=.1)), ("話が短い（真ん中の値1秒）", dict(talk_mid=1.)),
                   ("話の波のつながり0.8", dict(wave_tie=.8)), ("話の波のつながり0.98", dict(wave_tie=.98))):
        yield nm, make_field(**kw), {}
    for nm, kw in (("終わり0.05秒・始め0.15秒", dict(fall=5, rise=15)), ("終わり0.3秒", dict(fall=30)), ("終わり0.05秒", dict(fall=5)), ("話の波の散らばり8", dict(wave_sd=8)),
                   ("雑音のばらつき1", dict(noise_sd=1)), ("雑音のばらつき5", dict(noise_sd=5)), ("雑音の平均−50", dict(noise=-50)), ("雑音の平均−60", dict(noise=-60))):
        yield nm, F, kw


def fall_pct(a, b): return 100 * (1 - b / a)


def drop(F, x, m=50, line=LINE, band=True):
    """最短0.2秒から m 点に延ばしたときの減り（%）。無音の合計、切る回数、切る所の長さの合計（話の分も含む）と、無音の区間の長さだけからの見込み"""
    A, B = cut(F, x, line), cut(F, x, line, m); a, b = tally(F, A), tally(F, B); r = F["size"][:, 1::2]; g = boot_band if band else (lambda f, p, q: [float(f(p.sum(), q.sum()))])
    return {"rest_total": list(g(fall_pct, a["rest_cut"], b["rest_cut"])), "times": list(g(fall_pct, a["times"], b["times"])),
            "all_cut_total": float(fall_pct(A["mask"].sum(), B["mask"].sum())), "short_rest_by_number": float(100 * (r < m).mean()), "short_rest_by_time": float(100 * r[r < m].sum() / r.sum()),
            "rest_pct": [float(100 * t["rest_cut"].sum() / t["rest"].sum()) for t in (a, b)], "talk_pct": [float(100 * t["talk_cut"].sum() / t["talk"].sum()) for t in (a, b)], "times_count": [int(t["times"].sum()) for t in (a, b)]}


def cut_in_rest(F, C):
    M = np.cumsum(np.pad(C["mask"], ((0, 0), (1, 0))), 1); i = np.arange(RECS)[:, None]
    return M[i, F["stop"][:, 1::2]] - M[i, F["begin"][:, 1::2]]


def main():
    out = checked(); F = make_field(); x = level(F); r = F["size"][:, 1::2]; A, B = cut(F, x), cut(F, x, shortest=50)
    out["main"] = drop(F, x); T = [tally(F, C) for C in (A, B)]
    out["main_bands"] = {"rest_pct": [pc(ratio_band(t["rest_cut"], t["rest"])) for t in T], "talk_pct": [pc(ratio_band(t["talk_cut"], t["talk"])) for t in T], "rest_sec_per_rec": [list(mean_band(t["rest_cut"] / 100)) for t in T], "times_per_rec": [list(mean_band(t["times"])) for t in T]}
    out["gap_times_minus_total"] = list(boot_band(lambda a, b, c, d: fall_pct(c, d) - fall_pct(a, b), T[0]["rest_cut"], T[1]["rest_cut"], T[0]["times"], T[1]["times"]))
    e, s = edges(F, A); out["edge_sec"] = {"ending": float(e.mean() / 100), "beginning": float(s.mean() / 100), "both": float((e + s).mean() / 100)}
    n = cut_in_rest(F, B) > 0; short = r < 50
    out["short_rest"] = {"count": int(short.sum()), "cut_at_half_sec": int((n & short).sum()), "cut_pct": pc(ratio_band((n & short).sum(1), short.sum(1)))}
    out["by_rest_length"] = {}
    for lo, hi in ((5, 20), (20, 30), (30, 40), (40, 45), (45, 50), (50, 60), (60, 10 ** 6)):
        k = (r >= lo) & (r < hi); out["by_rest_length"][f"{lo}_{hi - 1}" if hi < 10 ** 6 else f"{lo}_"] = {"count": int(k.sum()), "cut_pct": pc(ratio_band((n & k).sum(1), k.sum(1)))}
    by = lambda ms: {str(m): {**{q: pc(ratio_band(t[q + "_cut"], t[q])) for q in ("rest", "talk")}, "times": int(t["times"].sum())} for m in ms for t in [tally(F, cut(F, x, shortest=m))]}
    out["by_shortest"] = by((20, 30, 40, 50, 60, 70, 80, 100))
    out["by_line"] = {str(l): drop(F, x, line=l) for l in (-50, -45, -40, -35)}
    out["by_place"] = {nm: drop(G, level(G, **kw)) for nm, G, kw in places(F)}
    out["no_edges"] = drop(F, level(F, fall=0, rise=0))
    out["remake"] = []
    for sd in REMAKES: G = make_field(sd); q = drop(G, level(G), band=False); out["remake"].append({"seed": sd, "rest_total": q["rest_total"][0], "times": q["times"][0], "short_rest_by_number": q["short_rest_by_number"], "short_rest_by_time": q["short_rest_by_time"]})
    out["remake_range"] = {k: span(out["remake"], k) for k in out["remake"][0] if k != "seed"}
    dump(out, "a3359_main.json")
    row = lambda nm, q: {"place": nm, "rest_total_drop": q["rest_total"][0], "total_low": q["rest_total"][1], "total_high": q["rest_total"][2], "times_drop": q["times"][0], "times_low": q["times"][1], "times_high": q["times"][2], "all_cut_drop": q["all_cut_total"], "short_rest_by_number": q["short_rest_by_number"], "short_rest_by_time": q["short_rest_by_time"]}
    write(RES / "by_place.csv", [row(k, q) for k, q in out["by_place"].items()] + [row(f"線{l}", q) for l, q in out["by_line"].items() if l != "-45"] + [row("話の始めと終わりが小さくならない", out["no_edges"])])
    write(DATA / "rest_lengths.csv", [{"recording": i + 1, "rest_no": j + 1, "rest_sec": float(r[i, j] / 100), "cut_at_half_sec": int(n[i, j])} for i in range(20) for j in range(TALKS - 1)])

    # 図1：置き方ごとの減り
    P = [("主な場", out["main"]), ("無音が短い\n（真ん中の値0.3秒）", out["by_place"]["無音が短い（真ん中の値0.3秒）"]), ("無音が長い\n（真ん中の値1秒）", out["by_place"]["無音が長い（真ん中の値1秒）"]), ("長さがほぼ同じ\n（0.62秒）", out["by_place"]["無音の長さがほぼ同じ（0.62秒）"]), ("線を−50に", out["by_line"]["-50"])]
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); i = np.arange(len(P))
    bars(ax, i - .2, [q["rest_total"] for _, q in P], width=.38, color=BLUE, label="切れる無音の合計"); bars(ax, i + .2, [q["times"] for _, q in P], width=.38, color=GREEN, label="切る回数")
    ax.plot(i + .2, [q["short_rest_by_number"] for _, q in P], ls="none", marker="D", ms=7, mfc="white", mec=INK, label="0.5秒未満の無音の区間の割合（数）")
    for j, (_, q) in enumerate(P):
        label(ax, j - .2, q["rest_total"][2] + 1, num(q["rest_total"][0])); t = max(q["times"][2], q["short_rest_by_number"] + 2 if abs(q["short_rest_by_number"] - q["times"][2]) < 6 else 0); label(ax, j + .2, t + 1, num(q["times"][0]))
    ax.set_xticks(i, [n_ for n_, _ in P]); ax.set(ylabel="減り（%）", ylim=(0, 108)); ax.legend(frameon=False, fontsize=9, loc="upper center"); ax.set_title("0.5秒に延ばしたときの減りは、無音の長さと線の高さで大きく変わる"); save(fig, "a3359_by_place.png", SRC + "。切る最短を0.2秒から0.5秒に延ばしたとき。断りのない所は線−45", y=-.06)

    # 図2：最短の長さを動かす
    z = out["by_shortest"]; m = [int(k) for k in z]; fig, ax = plt.subplots(1, 2, figsize=(10, 4.3)); b = np.array([z[str(k)]["rest"] for k in m]); X = np.array(m) / 100
    ax[0].plot(X, b[:, 0], color=BLUE, marker="o", label="切れる無音の割合"); ax[0].vlines(X, b[:, 1], b[:, 2], color=INK, lw=1.2); t = [z[str(k)]["times"] for k in m]; ax[1].plot(X, t, color=GREEN, marker="o", label="切る回数")
    for k, u, w in zip(m, b[:, 0], t):
        if k in (20, 50, 100): ax[0].annotate(num(u) + "%", (k / 100, u), xytext=(4, 9), textcoords="offset points", fontsize=9); ax[1].annotate(f"{w:,}回", (k / 100, w), xytext=(6, 7), textcoords="offset points", fontsize=9)
    ax[0].set(ylim=(0, 112), xlim=(.15, 1.12), xlabel="切る最短の長さ（秒）", title="切れる無音の割合（%）"); ax[1].set(ylim=(0, 5700), xlim=(.15, 1.12), xlabel="切る最短の長さ（秒）", title="切る回数（200本の合計）")
    for a in ax: a.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("回数は、切れる無音の時間より先に大きく減る（主な場・線−45）", y=1.02); fig.tight_layout(); save(fig, "a3359_by_shortest.png", SRC)

    # 図3：無音の長さごとの、最短0.5秒で切れる割合
    z = out["by_rest_length"]; nm = ["0.05〜\n0.19秒", "0.2〜\n0.29秒", "0.3〜\n0.39秒", "0.4〜\n0.44秒", "0.45〜\n0.49秒", "0.5〜\n0.59秒", "0.6秒\n以上"]; b = [q["cut_pct"] for q in z.values()]; i = np.arange(7); fig, ax = plt.subplots(figsize=(8.8, 4.5))
    bars(ax, i, b, width=.65, color=BLUE, label="最短0.5秒で切れた無音の割合（数）"); ax.axvline(4.5, color=INK, ls=":", lw=1); ax.text(4.44, 111, "0.5秒未満", ha="right", fontsize=9); ax.text(4.56, 111, "0.5秒以上", ha="left", fontsize=9)
    for j, (k, q) in enumerate(z.items()): label(ax, j, q["cut_pct"][2] + 1, num(q["cut_pct"][0]) + "%")
    ax.set_xticks(i, [f"{a}\n（{q['count']:,}）" for a, q in zip(nm, z.values())]); ax.set(ylabel="切れた割合（%）", ylim=(0, 119), xlabel="無音の区間の長さ（かっこの中は区間の数）"); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .93)); ax.set_title("0.5秒に少し足りない無音も、話の端が足されて切れる"); save(fig, "a3359_by_rest_length.png", SRC + "。線−45", y=-.1)


if __name__ == "__main__":
    main()
