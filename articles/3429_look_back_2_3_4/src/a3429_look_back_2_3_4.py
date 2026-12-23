"""3429 手本20曲で直前に見る音を2音から3音、4音に増やすと、手本と同じ8音の続きは、作った旋律の何%から何%に増えるのか？（自動の旋律）

共通の場（場の種3429）を使う。直前の2・3・4音を見て作った旋律を、手本20曲・見ていない手本20曲と比べる。場面の乱数は使わない。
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


def lab(x, nd):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):.{nd}f}"


def edge(ax, x, t, **k):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5, **k)


def one(hand, other, u, k):
    """直前 k 音を見て作った旋律と、手本・見ていない手本との同じ8音の続き"""
    m = grow(hand, u, k); a, c = hit(hand, m), hit(other, m); s = same_run(hand, m)[0].any(-1)
    return m, a, c, {"same_pct": pct(ratio_band(*a)), "unseen_pct": pct(ratio_band(*c)), "rest_points": pts(gap_band(*a, *c)),
                     "any_same_melody_pct": by_set(s), "stop_pct": by_set(lengths(m) < LEN)}


def main():
    out = checked(); out["by_bias"] = {}; data = []; keep = {}
    for nm, b in BIAS:
        hand, other, u = make_field(bias=b); h, o = hand[:, :SONGS], other[:, :SONGS]; r = {}; n = {}
        for k in (1, 2, 3, 4):
            m, a, c, r[str(k)] = one(h, o, u, k); n[k] = a
            for s in range(SETS):
                data.append({"bias": b, "look_back": k, "set": s + 1, "same_runs": int(a[0][s]), "same_runs_unseen": int(c[0][s]), "runs": int(a[1][s])})
            if b == MAIN and k > 1:
                hh, ok = same_run(h, m); full = (lengths(m) == LEN)[..., None]; keep[k] = (m[0, :3], hh[0, :3])
                r[str(k)]["without_borrowed_pct"] = pct(ratio_band(*per_set(hh[..., k:], ok[..., k:])))
                r[str(k)]["only_32_notes_pct"] = pct(ratio_band(*per_set(hh & full, ok & full)))
                r[str(k)]["whole_song_same_pct"] = by_set((m[:, :, None, :] == h[:, None]).all(-1).any(-1))
                r[str(k)]["by_run"] = {str(z): {"same_pct": pct(ratio_band(*hit(h, m, z))), "unseen_pct": pct(ratio_band(*hit(o, m, z)))} for z in (6, 8, 10, 12)}
        r["times_3_over_2"] = times(*n[3], *n[2]); r["times_4_over_3"] = times(*n[4], *n[3])
        out["by_bias"][nm] = r
    out["remake"] = []
    for q in REMAKES:
        hand, other, u = make_field(q); h, o = hand[:, :SONGS], other[:, :SONGS]
        out["remake"].append({"seed": q, **{str(k): one(h, o, u, k)[3] for k in (2, 3, 4)}})
    dump(out, "a3429_main.json")
    write(RES / "a3429_by_bias.csv", [{"bias": nm, "look_back": k, **{c: out["by_bias"][nm][str(k)][c][0] for c in ("same_pct", "unseen_pct", "rest_points", "any_same_melody_pct", "stop_pct")}} for nm, _ in BIAS for k in (1, 2, 3, 4)])
    write(DATA / "a3429_sets.csv", data)

    # 図1：偏りごとの割合
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.5), sharey=True)
    for ax, (nm, _) in zip(axs, BIAS):
        for i, k in enumerate((2, 3, 4)):
            r = out["by_bias"][nm][str(k)]; a, c = r["same_pct"], r["unseen_pct"]
            ax.bar(i - .2, a[0], .38, color=COLOR[k]); ax.bar(i + .2, c[0], .38, color=GRAY); edge(ax, i - .2, a); edge(ax, i + .2, c)
            ax.text(i - .2, a[2] + 1.2, lab(a[0], 1), ha="center", fontsize=10); ax.text(i + .2, c[2] + 1.2, lab(c[0], 2), ha="center", fontsize=8.5)
        ax.set_xticks(range(3), ["2音", "3音", "4音"]); ax.set_xlabel("直前に見る音の数"); ax.set_title(f"偏り：{nm}", fontsize=12); ax.set_ylim(0, 90)
    axs[0].set_ylabel("同じ8音の続きの割合（%）")
    axs[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLOR[k]) for k in (2, 3, 4)] + [plt.Rectangle((0, 0), 1, 1, fc=GRAY)],
                  labels=["手本と同じ（2音を見る）", "手本と同じ（3音を見る）", "手本と同じ（4音を見る）", "見ていない手本と同じ（偶然）"], frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("見る音を増やすと手本と同じ続きは増え、偶然の割合はほぼ動かない", fontsize=13); fig.tight_layout()
    save(fig, "a3429_by_bias.png", SRC + "。手本20曲、旋律は偏りごとに20,000本。細い線は95%の幅")

    # 図2：続きの音の数
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); x = np.arange(4); zs = ("6", "8", "10", "12"); R = out["by_bias"]["主"]
    for k, mk in ((4, "^"), (3, "s"), (2, "o")):
        y = [R[str(k)]["by_run"][z]["same_pct"][0] for z in zs]; ax.plot(x, y, "-" + mk, color=COLOR[k], label=f"直前の{k}音を見る：手本と同じ")
        for i, v in enumerate(y):
            if v >= 1:                       # 1%より小さい2音の値は重なるので図に書かない（表にある）
                ax.text(i + .06, v + 1.6, lab(v, 1), fontsize=9, color=INK)
    ax.plot(x, [R["3"]["by_run"][z]["unseen_pct"][0] for z in zs], "--D", color=GRAY, ms=4, label="見ていない手本と同じ（直前の3音。偶然）")
    ax.set_xticks(x, [f"{z}音" for z in zs]); ax.set(xlabel="「同じ続き」と数える音の数", ylabel="同じ続きの割合（%）", ylim=(0, 92), xlim=(-.15, 3.35)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("何音そろえば「同じ」と数えるかで、割合は大きく動く"); save(fig, "a3429_by_run.png", SRC + "。主の偏り、手本20曲、旋律20,000本")

    # 図3：旋律の例（1組目の始めの3本）
    fig, ax = plt.subplots(figsize=(11, 4.5)); row = 0; ys, lb = [], []
    for k in (2, 3, 4):
        for i in range(3):
            m, s = keep[k][0][i], keep[k][1][i]; on = np.zeros(LEN, bool)
            for j in np.flatnonzero(s): on[j:j + RUN] = True
            for j in range(LEN):
                if m[j] >= 0:
                    ax.add_patch(plt.Rectangle((j + .55, row - .4), .9, .8, fc=COLOR[k] if on[j] else "white", ec=INK, lw=.6)); ax.text(j + 1, row, str(m[j]), ha="center", va="center", fontsize=8, color="white" if on[j] else INK)
            ys.append(row); lb.append(f"{k}音を見る {i + 1}本目"); row += 1
        row += .5
    ax.set(xlim=(.3, 32.7), ylim=(row - .3, -.7), xlabel="何音目か（中の数字は音の番号）"); ax.set_yticks(ys, lb); ax.set_xticks((1, 8, 16, 24, 32)); ax.tick_params(length=0)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLOR[k], ec=INK) for k in (2, 3, 4)] + [plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK)], labels=["手本と同じ8音の続きに入る音（2音）", "同じ（3音）", "同じ（4音）", "入らない音"], frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(.5, -.13))
    ax.set_title("1組目の始めの3本：塗った所が、手本と同じ8音の続きに入る音"); save(fig, "a3429_examples.png", SRC + "。主の偏り、手本20曲。途中で終わる行は、次の音が見つからず止まった旋律。塗った所には偶然の分も入る", y=-.1)


if __name__ == "__main__":
    main()
