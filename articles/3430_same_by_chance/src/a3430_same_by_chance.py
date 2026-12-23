"""3430 手本を作ったのと同じ決まりで新しく作った曲にも、手本20曲と偶然に同じ8音の続きは何%あり、直前の2音を見て作った旋律ではその何倍になるのか？（自動の旋律）

共通の場（場の種3429）を使う。新しく作った曲と、2音を見て作った旋律を、同じ手本と比べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(342901 + i for i in range(5))
COLOR = {2: BLUE, 3: ORANGE, 4: GREEN}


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


def pct(t):
    """割合の組（値・幅の下・幅の上）を%にする。幅の下は0で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), 100 * t[2]]


def pts(t):
    return [100 * x for x in t]


def hit(hand, mel, run=RUN):
    """組ごとの、手本と同じ続きの数と、続きの数"""
    return per_set(*same_run(hand, mel, run))


def by_set(v):
    """旋律ごとの印［組×本］の割合（%）と幅。組を単位にする"""
    return pct(mean_band(np.asarray(v, float).reshape(len(v), -1).mean(1)))


def times(a, b, c, d):
    """（a÷b）は（c÷d）の何倍か"""
    return list(boot_band(lambda p, q, r, s: (p / q) / (r / s), a, b, c, d))


def edge(ax, x, t, **k):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5, **k)


def bound(bias=MAIN, songs=SONGS):
    """式：新しい曲の1つの続きと、手本の1つずつの続きが同じになる割合を、手本の続きの数だけ足した値（%。上限）"""
    f = note_share(LEN, bias); Q = next_share(bias) ** 2; v = np.ones(NOTES)
    for _ in range(RUN - 1):
        v = Q @ v
    n = LEN - RUN + 1
    return float(100 * songs * np.einsum("ia,ja,a->", f[:n], f[:n], v) / n)


def compare(hand, other, u, songs, looks=(2,), few=20):
    """新しい曲（組ごとに100曲）と、旋律を、手本 songs 曲と比べる。few_ で始まる値は、新しい曲を組ごとに few 曲（100曲の頭）に減らした確かめ"""
    h, o = hand[:, :songs], other[:, :songs]; c = hit(h, other); w = hit(h, other[:, :few])
    r = {"songs": songs, "new_songs_per_set": other.shape[1], "new_pct": pct(ratio_band(*c)), "few_songs_per_set": few, "few_pct": pct(ratio_band(*w)), "looks": {}}; n = {}
    for k in looks:
        m = grow(h, u, k); a, z = hit(h, m), hit(o, m); n[k] = a
        r["looks"][str(k)] = {"same_pct": pct(ratio_band(*a)), "unseen_pct": pct(ratio_band(*z)), "times": times(*a, *c), "gap_points": pts(gap_band(*a, *c)), "few_times": times(*a, *w), "few_gap_points": pts(gap_band(*a, *w))}
    return r, c, n


def main():
    out = checked(); f = make_field(); r, c, n = compare(*f, SONGS, (1, 2, 3)); r["bound_pct"] = bound(); out["main"] = r
    a = n[2]; d = a[0] / a[1] - c[0] / c[1]
    out["by_set"] = {"melody_more_pct": by_set(d > 0), "same_pct": by_set(d == 0), "melody_less_pct": by_set(d < 0), "runs_new": float(c[1].mean()), "runs_melody": float(a[1].mean())}
    out["songs"] = {"5": compare(*f, 5, few=5)[0], "100": compare(*f, 100)[0]}
    out["bias"] = {}
    for nm, b in (BIAS[0], BIAS[2]):
        out["bias"][nm] = compare(*make_field(bias=b), SONGS)[0]; out["bias"][nm]["bound_pct"] = bound(b)
    out["remake"] = [{"seed": q, **compare(*make_field(q), SONGS)[0]} for q in REMAKES]
    dump(out, "a3430_main.json")
    cases = [("弱い偏り・手本20曲", out["bias"]["弱い"]), ("主の偏り・手本5曲", out["songs"]["5"]), ("主の偏り・手本20曲", r), ("強い偏り・手本20曲", out["bias"]["強い"]), ("主の偏り・手本100曲", out["songs"]["100"])]
    write(RES / "a3430_cases.csv", [{"case": nm, "new_pct": v["new_pct"][0], "melody2_pct": v["looks"]["2"]["same_pct"][0], "gap_points": v["looks"]["2"]["gap_points"][0], "times": v["looks"]["2"]["times"][0], "times_low": v["looks"]["2"]["times"][1], "times_high": v["looks"]["2"]["times"][2]} for nm, v in cases])
    write(DATA / "a3430_sets.csv", [{"set": s + 1, "new_same": int(c[0][s]), "new_runs": int(c[1][s]), "melody2_same": int(a[0][s]), "melody2_runs": int(a[1][s])} for s in range(SETS)])

    # 図1
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4))
    for ax, (nm, v) in zip(axs, (("弱い", out["bias"]["弱い"]), ("主", r), ("強い", out["bias"]["強い"]))):
        q = [v["new_pct"], v["looks"]["2"]["same_pct"]]; ax.bar((0, 1), [t[0] for t in q], .58, color=[GRAY, BLUE])
        for i, t in enumerate(q): edge(ax, i, t); ax.text(i, t[2] + .02 * q[1][2], f"{round_half_up(t[0], 4)}%", ha="center", fontsize=10)
        ax.set_xticks((0, 1), ["新しい曲\n（偶然）", "2音を見て\n作った旋律"]); ax.set_ylim(0, q[1][2] * 1.17); ax.set_title(f"偏り：{nm}（約{round_half_up(v['looks']['2']['times'][0], 1)}倍）", fontsize=12)
    axs[0].set_ylabel("手本と同じ8音の続きの割合（%）")
    fig.suptitle("偏りが強いほど偶然の割合が増え、倍率は1に近づく（縦の目盛りは3つで違う）", fontsize=13); fig.tight_layout()
    save(fig, "a3430_by_bias.png", SRC + "。手本20曲。細い線は95%の幅")

    # 図2
    fig, ax = plt.subplots(figsize=(8.8, 4.2)); y = np.arange(5)[::-1]; ax.axvline(1, color=INK, ls=":", lw=1.2, label="1倍（新しい曲と同じ）")
    t = [v["looks"]["2"]["times"] for _, v in cases]; ax.hlines(y, [q[1] for q in t], [q[2] for q in t], color=INK, lw=1.3); ax.plot([q[0] for q in t], y, "o", color=BLUE, ms=8, label="直前の2音を見て作った旋律")
    for b, q in zip(y, t): ax.text(q[2] * 1.07, b, f"{round_half_up(q[0], 2)}倍", va="center", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks((1, 2, 5, 10, 20, 40), ["1", "2", "5", "10", "20", "40"]); ax.minorticks_off(); ax.set_yticks(y, [nm for nm, _ in cases]); ax.set(xlabel="新しい曲の割合の何倍か（目盛りは等しい倍ごと）", xlim=(.9, 75), ylim=(-.6, 4.6)); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("同じ2音の決まりでも、倍率は偏りと手本の数で大きく変わる"); save(fig, "a3430_times.png", SRC + "。細い線は95%の幅")

    # 図3
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); e = np.arange(-3, 6.01, .5); g = 100 * d; ax.hist(np.clip(g, -2.99, 5.99), e, color=BLUE, ec="white", lw=.6, label="1,000組（1組ごとに旋律20本と新しい曲100曲）")
    ax.axvline(0, color=INK, ls=":", lw=1.3, label="差が0"); ax.axvline(100 * d.mean(), color=INK, lw=1.3, label=f"1,000組の平均（{round_half_up(100 * d.mean(), 2)}ポイント）")
    ax.set(xlabel="2音の旋律の割合 − 新しい曲の割合（ポイント）", ylabel="組の数"); ax.legend(frameon=False, fontsize=9); ax.set_title("平均では旋律の方が多いが、逆の組もある")
    out_n = int((g > 6).sum() + (g < -3).sum()); save(fig, "a3430_by_set.png", SRC + f"。主の偏り、手本20曲。差がちょうど0の{int((d == 0).sum())}組は0のすぐ右の棒に入れた" + (f"。横軸の外の{out_n}組は端の棒" if out_n else ""))


if __name__ == "__main__":
    main()
