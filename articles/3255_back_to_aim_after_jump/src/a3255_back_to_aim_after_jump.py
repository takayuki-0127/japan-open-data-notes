"""3255 狙いが急に2だけずれた機械で、毎回2割直す決まりと、±3を越えたら全部直す決まりとで、狙いの±0.5の中へ戻るまでの個数は何倍違うのか？（設定の直しすぎ）

共通の場（場の種3249）と同じ乱数の列を1個ずつ引き、500個より先もその続きを使う。全部の回が戻るまで流し、途中で打ち切らない。
場面の種は使わない。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3249）"
SEEDS = [324901, 324902, 324903, 324904, 324905]


def L3(t, k=1):
    """（値・幅の下・幅の上）を k 倍した列にする"""
    return [float(k * v) for v in t]


def flat_row(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


FIFTH, ALL3, HALF3 = dict(share=.2), dict(share=1, line=3), dict(share=.5, line=3)
FAR = 10 ** 9                            # 上限まで流しても戻らなかった回を、並べるときにいちばん後ろへ置く


def back(rule, seed=FIELD_SEED, size=JUMP, near=.5, limit=30000, shape="hill", start=False):
    """101個目から急に size だけずれた後、101個目から数えて、狙いの外れの大きさが near 以下になるまでに作った個数［回］。
    101個目ですでに中なら0。limit 個作っても戻らなければ FAR。記録を持たずに流す。
    start=True なら、ずれた後の最初の直しまでに作った個数と、その直しのすぐ後の狙いの外れ、直す前にまだ戻っていなかったかも返す（一度も直さなかった回は −1）"""
    g = np.random.default_rng([seed, 2 if shape == "flat" else 0]); wide = np.random.default_rng([seed, 3]) if shape == "tails" else None
    share, line, at = rule["share"], rule.get("line", 0), JUMP_AT - 1
    u, got, when, first, out = np.zeros(RUNS), np.full(RUNS, FAR), np.full(RUNS, -1), np.full(RUNS, np.nan), np.zeros(RUNS, bool)
    for t in range(at + limit + 1):
        aim = u + (size if t >= at else 0.0)
        if t >= at:
            got[(got == FAR) & (np.abs(aim) <= near)] = t - at
            if (got < FAR).all():
                break
        z = (g.random(RUNS) * 2 - 1) * np.sqrt(3) if shape == "flat" else g.standard_normal(RUNS)
        if wide is not None:
            z = z * np.where(wide.random(RUNS) < .1, 3, 1) / np.sqrt(1.8)
        y = aim + z; hit = np.abs(y) > line; u = np.where(hit, u - share * y, u)
        if start and t >= at:
            new = hit & (when < 0); when[new] = t - at + 1; first[new] = (u + size)[new]; out[new] = (got == FAR)[new]
    return (got, when, first, out) if start else got


def summary(c):
    ok = c < FAR; f = lambda q: int(q_inv(c, q)) if q_inv(c, q) < FAR else None
    return {"q10": f(.1), "q50": f(.5), "q90": f(.9), "mean_returned": L3(mean_band(c[ok])) if ok.sum() > 1 else [None] * 3, "largest": int(c[ok].max()) if ok.any() else None,
            "not_returned": int((~ok).sum()), "over_400_pct": L3(mean_band(c >= 400), 100), "already_in_pct": float(100 * (c == 0).mean())}


def main():
    out = {"field_check": checked()}
    A = back(FIFTH); B, when, first, not_yet = back(ALL3, start=True); H = back(HALF3)
    mid = lambda a, c: q_inv(c, .5) / q_inv(a, .5); avg = lambda a, c: c.mean() / a.mean()
    out["main"] = {"fifth": summary(A), "line3": summary(B), "median_ratio": L3(boot_band(mid, A, B)), "mean_ratio": L3(boot_band(avg, A, B)),
                   "line3_earlier_pct": L3(mean_band(B < A), 100), "same_pct": L3(mean_band(B == A), 100)}
    k = when > 0
    fix = lambda k: {"runs": int(k.sum()), "pieces_q50": int(q_inv(when[k], .5)), "pieces_mean": L3(mean_band(when[k])), "aim_mean": L3(mean_band(first[k])),
                        "in_half_pct": L3(mean_band(np.abs(first[k]) <= .5), 100), "opposite_pct": L3(mean_band(first[k] < -.5), 100), "same_side_pct": L3(mean_band(first[k] > .5), 100)}
    out["first_fix"], out["first_fix_not_yet"] = fix(k), fix(k & not_yet)   # 全部の回と、直す前にもう戻っていた回を除いたもの
    # 共通の場の作り（500個）で出した狙いの外れから数えた値と、400個目までに戻った回で比べる
    z = make_noise(); same = {}
    for nm, r, c in (("fifth", FIFTH, A), ("line3", ALL3, B), ("half3", HALF3, H)):
        ok = np.abs(make(z, jump(), **r)["aim"][JUMP_AT - 1:]) <= .5; d = np.where(ok.any(0), ok.argmax(0), FAR)
        same[nm] = {"runs_compared": int((c < 400).sum()), "equal": bool((np.where(c < 400, c, FAR) == d).all())}
    out["same_as_common"] = same; del z
    # ---- 決まりを変える ----
    C = {"毎回5%": back(dict(share=.05)), "毎回10%": back(dict(share=.1)), "毎回2割": A, "毎回半分": back(dict(share=.5)), "毎回全部": back(dict(share=1))}
    for l in (1, 1.5, 2, 2.5):
        C[f"線±{l:g}で全部"] = back(dict(share=1, line=l))
    C["線±3で全部"] = B; C["線±3で半分"] = H
    out["rules"] = [flat_row(n, summary(c)) for n, c in C.items()]; wcsv(RES / "rules.csv", out["rules"])
    # ---- 中の幅・ずれの大きさ・ばらつきの形（6,000個まで） ----
    rows = []
    for nm, kw in [(f"狙いの±{n:g}の中", dict(near=n)) for n in (.25, 1)] + [(f"ずれ{s:g}", dict(size=float(s))) for s in (1, 3, 4, 6)] + [("均しいばらつき", dict(shape="flat")), ("時々大きいばらつき", dict(shape="tails"))]:
        for rn, r in (("毎回2割", FIFTH), ("線±3で全部", ALL3)):
            rows.append(flat_row(nm + "・" + rn, summary(back(r, limit=6000, **kw))))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    out["remake"] = []
    for s in SEEDS:
        a, b = back(FIFTH, s), back(ALL3, s); o = {"fifth_q50": int(q_inv(a, .5)), "line3_q50": int(q_inv(b, .5)), "median_ratio": float(mid(a, b)), "mean_ratio": float(avg(a, b))}
        for nm, r in (("line1", dict(share=1, line=1)), ("line1.5", dict(share=1, line=1.5)), ("half3", HALF3)):
            c = back(r, s); o[nm + "_q50"] = int(q_inv(c, .5)); o[nm + "_mean"] = float(c.mean())
        out["remake"].append(flat_row(str(s), o))
    dump("a3255_main.json", out)

    # ---- 図1：何個作るまでに戻ったか ----
    xs = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 444, 700, 1000, 1500, 2000, 3000, 6000]
    sets = (("毎回2割直す", A, BLUE, "-"), ("線±3を越えたら全部直す", B, GREEN, "-"), ("線±1を越えたら全部直す", C["線±1で全部"], GREEN, "--"), ("線±3を越えたら半分だけ直す", H, PURPLE, "-"))
    wcsv(DATA / "returned_by.csv", [{"pieces": x, **{n: float(100 * (c <= x).mean()) for n, c, _, _ in sets}} for x in xs])
    x = np.unique(np.round(np.logspace(0, np.log10(6000), 220)).astype(int)); fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for n, c, col, ls in sets:
        s = np.sort(c); ax.plot(x, 100 * np.searchsorted(s, x, side="right") / RUNS, ls, color=col, lw=2.2, drawstyle="steps-post", label=f"{n}（真ん中 {int(q_inv(c, .5))}個）")
    ax.axhline(50, color=INK, ls=":", lw=1); ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100, 300, 1000, 3000]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1,000", "3,000"]); ax.minorticks_off()
    ax.set_xlim(1, 6000); ax.set_ylim(0, 103); ax.set_xlabel("ずれてから作った個数（目盛りは比でそろえた）"); ax.set_ylabel("狙いの±0.5の中へ戻った回（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2); fig.suptitle("線±3で全部直すと戻るまでが長い。線や直す量を変えると早い", fontsize=12, y=1.04)
    save(fig, "a3255_returned_by.png", SRC + "。101個目から急に2ずれる機械、10,000回")

    # ---- 図2：最初の直しのすぐ後 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.3)); f = first[k]; bins = np.arange(-4.5, 6.01, .1); hs = np.histogram(f, bins)[0]
    wcsv(DATA / "after_first_fix.csv", [{"from": round(float(p), 1), "to": round(float(q), 1), "runs": int(h)} for p, q, h in zip(bins[:-1], bins[1:], hs)])
    ax.bar(bins[:-1], hs, .1, align="edge", color=GREEN, label="線±3を越えて、初めて全部直したすぐ後")
    ax.axvline(-.5, color=INK, ls=":", lw=1.3); ax.axvline(.5, color=INK, ls=":", lw=1.3); q = out["first_fix"]; top = hs.max()
    ax.axvline(2, color=BROWN, ls="--", lw=1.5, label="急なずれの大きさ（2）")
    ax.set_ylim(0, top * 1.35); ax.set_xlim(-4.5, 4.5)
    ax.text(0, top * 1.05, f"±0.5の中\n{lab(q['in_half_pct'][0])}%", ha="center", fontsize=9.5); ax.text(-2.9, top * .82, f"反対側へ0.5より外\n{lab(q['opposite_pct'][0])}%", ha="center", fontsize=9.5)
    ax.set_xlabel("狙いの外れ"); ax.set_ylabel("回の数（0.1刻み）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("線を越えた品の外れで全部直すと、多くは反対側へ行きすぎる", fontsize=12)
    save(fig, "a3255_after_first_fix.png", SRC + f"。101個目から急に2ずれる機械、ずれた後に直した{q['runs']:,}回")

    # ---- 図3：決まりごとの真ん中と平均 ----
    R = out["rules"]; fig, ax = plt.subplots(figsize=(8.8, 5)); n = len(R)
    for j, r in enumerate(R):
        y = n - 1 - j; c = ORANGE if r["case"] == "毎回全部" else BLUE if r["case"].startswith("毎回") else PURPLE if "半分" in r["case"] else GREEN
        ax.plot([r["q50"], r["mean_returned"]], [y, y], "-", color=c, lw=1.2, alpha=.6); ax.plot([r["q50"]], [y], "o", color=c, ms=8.5); ax.plot([r["mean_returned"]], [y], "D", color="white", mec=c, mew=1.6, ms=7)
        ax.text(max(r["q50"], r["mean_returned"]) * 1.2, y, f"{r['q50']}個・平均{lab(r['mean_returned'])}個", va="center", fontsize=9)
    ax.plot([], [], "o", color=INK, label="真ん中の値"); ax.plot([], [], "D", color="white", mec=INK, label="平均"); ax.legend(frameon=False, fontsize=9.5, loc="lower center", ncol=2, bbox_to_anchor=(.5, .99))
    ax.set_yticks(range(n)); ax.set_yticklabels([r["case"] for r in R][::-1]); ax.set_xscale("log"); ax.set_xlim(1, 4000); ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"])
    ax.set_xlabel("狙いの±0.5の中へ戻るまでの個数（目盛りは比でそろえた）"); fig.suptitle("戻るまでの個数は、線の幅と直す割合で大きく変わる", fontsize=12, y=1.0)
    save(fig, "a3255_by_rule.png", SRC + "。101個目から急に2ずれる機械、10,000回")


if __name__ == "__main__":
    main()
