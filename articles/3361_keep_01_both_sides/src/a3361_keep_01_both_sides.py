"""3361 切る所の前後に0.1秒ずつ残すと、終わりを切られる話は何%に減り、その引きかえに切れる無音は何%減るのか？（無音の切り取り）

共通の場（場の種3357）を使う。線−45・最短0.2秒。残す長さだけを変え、同じ録音で対にして比べる。場面の乱数は使わない。
"""
import csv, json
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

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
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pc(band):
    """割合を%にする。0より下と100より上は止める"""
    return [min(max(100 * v, 0.0), 100.0) for v in band]


def pt(band): return [100 * v for v in band]


def share(F, C, key="rest"):
    """切れた無音の割合（rest）・話を切る割合（talk）と幅。%"""
    T = tally(F, C); return pc(ratio_band(T[key + "_cut"], T[key]))


def differ(F, C, D, key="rest"):
    """C の割合 − D の割合と幅。ポイント"""
    a, b = tally(F, C), tally(F, D); return pt(gap_band(a[key + "_cut"], a[key], b[key + "_cut"], b[key]))


def both(F, C): return {"rest": share(F, C), "talk": share(F, C, "talk"), "times": int(C["times"].sum())}


def span(rows, key):
    v = [r[key] for r in rows]; return [min(v), max(v)]


def band_lines(ax, x, B, across=False):
    B = np.array(B); (ax.hlines if across else ax.vlines)(x, B[:, 1], B[:, 2], color=INK, lw=1.1, zorder=5)


def talk_ground(ax, F, r, lo, hi):
    """見本図の背景：話の区間をうすい青で塗る"""
    for g in range(0, F["size"].shape[1], 2):
        a, b = max(F["begin"][r, g], lo), min(F["stop"][r, g], hi)
        if a < b: ax.axvspan(a / 100, b / 100, color=LIGHT, alpha=.45, lw=0)


def cut_ribbon(ax, F, C, r, lo, hi, y, h):
    """切る所の帯：無音は青、話は橙"""
    m, k = C["mask"][r, lo:hi], F["kind"][r, lo:hi]
    for on, col in ((m & (k == 2), BLUE), (m & (k == 1), ORANGE)):
        d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)): ax.add_patch(plt.Rectangle(((lo + a) / 100, y), (b - a) / 100, h, color=col, lw=0))


SAMPLE = [Line2D([], [], color=INK, lw=.9, label="音量"), Line2D([], [], color=INK, ls=":", label="線"), Patch(fc=LIGHT, alpha=.45, label="話の区間"), Patch(fc=BLUE, label="切れた無音"), Patch(fc=ORANGE, label="切られた話")]

KEEP = 10


def keep(F, x, p, **k): return cut(F, x, after_talk=p, before_talk=p, **k)


def ends_cut(F, C, side=0):
    """終わり（side＝0）か始め（1）を切られる話の割合と幅。%"""
    return pc(ratio_band((edges(F, C)[side] > 0).sum(1), np.full(len(F["kind"]), TALKS - 1)))


def less(a, b): return 100 * (1 - b / a)


def compare(F, x, **k):
    A, B = keep(F, x, 0, **k), keep(F, x, KEEP, **k); a, b = tally(F, A)["rest_cut"], tally(F, B)["rest_cut"]
    return {"end_none": ends_cut(F, A), "end_keep": ends_cut(F, B), "rest_none": share(F, A), "rest_keep": share(F, B), "rest_less": list(boot_band(less, a, b))}


def main():
    out = checked(); F = make_field(); x = level(F); A, B = keep(F, x, 0), keep(F, x, KEEP)
    n = np.full(RECS, TALKS - 1); h = [(edges(F, C)[0] > 0).sum(1) for C in (A, B)]
    back = A["mask"] & ~B["mask"]; L = A["b"] - A["a"]
    out["main"] = {**compare(F, x), "end_count_none": int(h[0].sum()), "end_count_keep": int(h[1].sum()), "ends": int(n.sum()), "end_diff": pt(gap_band(h[1], n, h[0], n)), "rest_diff": differ(F, B, A),
                   "start_none": ends_cut(F, A, 1), "start_keep": ends_cut(F, B, 1), "talk_none": share(F, A, "talk"), "talk_keep": share(F, B, "talk"), "times_none": int(A["times"].sum()), "times_keep": int(B["times"].sum())}
    out["given_back"] = {"if_all_rest_pct": float(100 * 2 * KEEP * len(L) / (F["kind"] == 2).sum()), "points": int(back.sum()), "rest_points": int((back & (F["kind"] == 2)).sum()), "talk_points": int((back & (F["kind"] == 1)).sum()),
                         "talk_share_pct": float(100 * (back & (F["kind"] == 1)).sum() / back.sum()), "rest_pct": float(100 * (back & (F["kind"] == 2)).sum() / (F["kind"] == 2).sum()), "places_gone": int((L <= 2 * KEEP).sum())}
    S = []
    for p in (0, 2, 5, 8, 10, 12, 15, 20):
        C = keep(F, x, p); S.append({"keep_sec": p / 100, "end": ends_cut(F, C), "talk": share(F, C, "talk"), "rest": share(F, C), "times": int(C["times"].sum())})
    out["by_keep"] = S
    P = {"主": compare(F, x)}
    for nm, kw in (("終わり0.05秒", dict(fall=5)), ("終わり0.3秒", dict(fall=30)), ("波の標準偏差8", dict(wave_sd=8)), ("雑音のばらつき1", dict(noise_sd=1)), ("雑音のばらつき5", dict(noise_sd=5)), ("雑音−50", dict(noise=-50)), ("雑音−60", dict(noise=-60))):
        P[nm] = compare(F, level(F, **kw))
    for ln in (-50, -40, -35): P[f"線−{-ln}"] = compare(F, x, line=ln)
    P["最短0.5秒"] = compare(F, x, shortest=50)
    for nm, kw in (("無音が短い（0.3秒）", dict(rest_mid=.3)), ("無音が長い（1秒）", dict(rest_mid=1.)), ("雑音がつながる0.9", dict(noise_tie=.9))):
        G = make_field(**kw); P[nm] = compare(G, level(G))
    out["by_place"] = P; out["remake"] = []
    for s in REMAKES:
        G = make_field(s); out["remake"].append({"seed": s, **{k: v[0] for k, v in compare(G, level(G)).items()}})
    out["remake_span"] = {k: span(out["remake"], k) for k in ("end_none", "end_keep", "rest_none", "rest_keep", "rest_less")}
    dump(out, "a3361_main.json")
    write(RES / "by_place.csv", [{"place": nm, **{f"{k}_{t}": v[i] for k, v in r.items() for i, t in enumerate(("value", "low", "high"))}} for nm, r in P.items()])
    write(DATA / "by_keep.csv", [{"keep_sec": r["keep_sec"], "end_cut_pct": r["end"][0], "talk_cut_pct": r["talk"][0], "rest_cut_pct": r["rest"][0], "times": r["times"]} for r in S])

    # 図1：残す長さごと
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4)); X = np.arange(len(S)); nm = [f"{r['keep_sec']:g}" for r in S]
    for ax, k, col, t in ((axs[0], "end", ORANGE, "終わりを切られる話（%）"), (axs[1], "rest", BLUE, "切れた無音（時間の割合、%）")):
        ax.bar(X[:1], [S[0][k][0]], color=col, width=.66, label="残さない"); ax.bar(X[1:], [r[k][0] for r in S[1:]], color="white", edgecolor=col, hatch="///", width=.66, label="前後に残す"); band_lines(ax, X, [r[k] for r in S])
        for i, r in enumerate(S): ax.text(i, r[k][2] + 1.5, f"{round_half_up(r[k][0], 2):g}", ha="center", fontsize=9)
        ax.set_xticks(X, nm); ax.set(xlabel="前後に残す長さ（秒ずつ）", ylabel=t, ylim=(0, 118)); ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("0.1秒ずつ残した所で、終わりを切られる話はほぼなくなり、その先は切れる無音だけが減る", fontsize=13); save(fig, "a3361_by_keep.png", SRC + "。録音200本、線−45、最短0.2秒。細い線は95%の幅")

    # 図2：見本
    r = 0; lo, hi = int(F["stop"][r, 0]) - 60, int(F["stop"][r, 0]) + 120; fig, ax = plt.subplots(figsize=(9.4, 4.4)); t = np.arange(lo, hi)
    talk_ground(ax, F, r, lo, hi); ax.plot(t / 100, x[r, lo:hi], color=INK, lw=.9); ax.axhline(LINE, color=INK, ls=":")
    for C, y, s in ((A, -76, "残さない"), (B, -83, "0.1秒ずつ残す")): cut_ribbon(ax, F, C, r, lo, hi, y, 4.5); ax.text(lo / 100 + .02, y + 2.2, s, va="center", fontsize=9)
    ax.set(xlim=(lo / 100, (hi - 1) / 100), ylim=(-86, 0), xlabel="録音の頭からの時間（秒）", ylabel="音量（デシベル）"); ax.legend(handles=SAMPLE, frameon=False, fontsize=9, ncol=5, loc="upper center")
    ax.set_title("残した0.1秒は、話の終わりを戻し、無音も少し戻す"); save(fig, "a3361_sample.png", SRC + "。1本目の、はじめの無音のまわり")

    # 図3：置き方ごと
    ks = ["主", "終わり0.05秒", "終わり0.3秒", "波の標準偏差8", "線−40", "線−35", "線−50", "雑音−50", "無音が短い（0.3秒）", "無音が長い（1秒）"]; Y = np.arange(len(ks))[::-1]; fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    axs[0].barh(Y + .2, [P[k]["end_none"][0] for k in ks], height=.38, color=ORANGE, label="残さない"); axs[0].barh(Y - .2, [P[k]["end_keep"][0] for k in ks], height=.38, color="white", edgecolor=ORANGE, hatch="///", label="0.1秒ずつ残す")
    band_lines(axs[0], Y + .2, [P[k]["end_none"] for k in ks], True); band_lines(axs[0], Y - .2, [P[k]["end_keep"] for k in ks], True)
    axs[1].barh(Y, [P[k]["rest_less"][0] for k in ks], height=.6, color=BLUE, label="残すことで減った分"); band_lines(axs[1], Y, [P[k]["rest_less"] for k in ks], True)
    for y, k in zip(Y, ks):
        axs[0].text(P[k]["end_none"][2] + 1.5, y + .2, f"{round_half_up(P[k]['end_none'][0], 2):g}", va="center", fontsize=8.5); axs[0].text(P[k]["end_keep"][2] + 1.5, y - .2, f"{round_half_up(P[k]['end_keep'][0], 2):g}", va="center", fontsize=8.5)
        axs[1].text(P[k]["rest_less"][2] + 1, y, f"{round_half_up(P[k]['rest_less'][0], 2):g}", va="center", fontsize=8.5)
    axs[0].set_yticks(Y, ks); axs[0].set(xlabel="終わりを切られる話（%）", xlim=(0, 115)); axs[1].set(xlabel="切れる無音の減り（残さないときに対して、%）", xlim=(0, 72))
    for ax in axs: ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    fig.suptitle("同じ0.1秒でも、足りるかどうかと引きかえの大きさは置き方で変わる", fontsize=13, y=1.03); save(fig, "a3361_by_place.png", SRC + "。録音200本。書いていないものは線−45、最短0.2秒")


if __name__ == "__main__":
    main()
