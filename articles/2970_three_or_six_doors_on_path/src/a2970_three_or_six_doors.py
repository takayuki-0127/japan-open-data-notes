"""2970 出口までに必ず通る扉の数が3の面と6の面とで、詰む面の割合は何倍違うのか？（鍵と扉）

必ず通る扉が6枚の面は少ないので、別の種で100,000枚の場をいくつも作って集める。
扉の合計を8枚にそろえた比べ（主な比べ）と、寄り道の扉の数をそろえた比べの両方を数える。
"""
import json
import numpy as np
from common import *

GROUPS = (297_000, 2970_100, 2970_200, 2970_300)     # 種の組。1つ目が主な組、残りの3つは種を変えた確かめ
SETS = 20                                            # 1組で作る場の数（1つの場は100,000枚）
SRC = "出典：作成者が置いた架空の場（乱数の種 297000〜297019"


def pc(b, s=100):
    """幅つきの値 (平均, 下, 上) を s 倍する"""
    return [float(x) * s for x in b]


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    return dict(expected=FIELD_EXPECTED, got=got, all_equal=got == FIELD_EXPECTED)


def field(play=False, **k):
    """面を作り、全部の開け方を調べる。最後の値は「面」の印"""
    L = make_levels(**k); R = solve(L, False, play)
    return L, R, usable(L, R)


def collect(seed0, need, doors, sets, **k):
    """必ず通る扉が need 枚で、出口に着ける開け方がある面を、sets 個の場から全部集める。
    返り値：詰む面かどうかの並びと、集めた面の数（着けない面も入る）"""
    x, raw = [], 0
    for j in range(sets):
        L = make_levels(seed=seed0 + j, doors=doors, **{"keys": doors, **k}); L = take(L, L["need"] == need)
        raw += len(L["exit"]); R = solve(L, False, False); x.append(R["trap"][R["ok"]])
    return np.concatenate(x), raw


def pair(a3, a6):
    return dict(need3=pc(mean_band(a3)), n3=len(a3), need6=pc(mean_band(a6)), n6=len(a6),
                ratio_3_over_6=pc(ratio_band(a3, a6), 1), ratio_6_over_3=pc(ratio_band(a6, a3), 1), diff_6_minus_3=pc(diff_band(a6, a3)))


def flat(r):
    o = {}
    for k, v in r.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def main():
    out = dict(field_check=check())
    # ---- 扉の合計を8枚にそろえる（主な比べと、種を変えた3組） ----
    six, three, raw = [], [], []
    for g in GROUPS:
        a, ra = collect(g, 3, 8, 2); b, rb = collect(g, 6, 8, SETS); three.append(a); six.append(b); raw.append((ra, rb))
    out["main"] = pair(three[0], six[0]); out["main"].update(raw3=raw[0][0], raw6=raw[0][1], made_levels_for_6=SETS * LEVELS)
    out["other_seeds"] = [dict(first_seed=g, **pair(a, b)) for g, a, b in zip(GROUPS[1:], three[1:], six[1:])]
    out["pooled_total8"] = pair(np.concatenate(three), np.concatenate(six))

    # ---- 寄り道の扉の数をそろえる ----
    det, det_groups = [], []
    for d in (2, 3, 4, 5):
        A, B = [], []
        for i, g in enumerate(GROUPS):
            a = three[i] if d == 5 else collect(g, 3, 3 + d, 1)[0]
            b = six[i] if d == 2 else collect(g, 6, 6 + d, 5)[0]
            A.append(a); B.append(b); det_groups.append(dict(detour=d, first_seed=g, **pair(a, b)))
        det.append(dict(detour=d, doors3=3 + d, doors6=6 + d, **pair(np.concatenate(A), np.concatenate(B))))
    out["same_detour"] = det; out["same_detour_by_seed"] = det_groups
    z = collect(GROUPS[0], 3, 3, 1)[0]; out["no_detour_need3"] = dict(n=len(z), n_trap=int(z.sum()))

    # ---- 必ず通る扉の数ごと（共通の場） ----
    L, R, u = field(); by = []
    for q in range(1, 7):
        m = u & (L["need"] == q); b = pc(mean_band(R["trap"][m]))
        by.append(dict(need=q, n=int(m.sum()), trap_pct=b[0], low=b[1], high=b[2]))
    out["by_need_common_field"] = by; out["use_share"] = dict(n_use=int(u.sum()), n_levels=len(u)); del L, R

    # ---- 置き方を変える ----
    var = []
    for name, k in (("手前に置く決まり", dict(place="front")), ("鍵9本", dict(keys=9)), ("部屋30", dict(rooms=30)), ("出口でたらめ", dict(exit_rule="any"))):
        a, _ = collect(GROUPS[0], 3, 8, 1, **k); b, _ = collect(GROUPS[0], 6, 8, 8, **k); var.append(dict(name=name, **pair(a, b)))
    out["variants"] = var

    with open(RES / "a2970_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "same_detour.csv", [flat(r) for r in det]); wcsv(RES / "same_detour_by_seed.csv", [flat(r) for r in det_groups])
    wcsv(RES / "variants.csv", [flat(r) for r in var])
    groups = [pair(a, b) for a, b in zip(three, six)]
    wcsv(RES / "total8_by_seed.csv", [flat(dict(first_seed=g, raw3=w[0], raw6=w[1], **r)) for g, w, r in zip(GROUPS, raw, groups)])
    wcsv(DATA / "by_need_common_field.csv", by)

    # ---- 図1：そろえ方で向きが変わる ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), sharey=True)
    for ax, r, lab, tt in ((axes[0], out["main"], ("必ず3枚\n＋寄り道5枚", "必ず6枚\n＋寄り道2枚"), "扉の合計を8枚にそろえる"),
                           (axes[1], det[0], ("必ず3枚\n＋寄り道2枚", "必ず6枚\n＋寄り道2枚"), "寄り道の扉を2枚にそろえる")):
        b = [r["need3"], r["need6"]]; v = [x[0] for x in b]
        ax.bar([0, 1], v, width=.55, color=C_TRAP, label="詰む面の割合")
        ax.errorbar([0, 1], v, yerr=[[x[0] - x[1] for x in b], [x[2] - x[0] for x in b]], fmt="none", ecolor=INK, capsize=4, lw=1.1, label="散らばりの幅")
        for i, x in enumerate(b):
            ax.text(i, x[2] + 1.5, f"{round_half_up(x[0], 2)}%", ha="center", fontsize=10.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab); ax.set_ylim(0, 92); ax.set_xlim(-.6, 1.6); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("面のうち、詰む面の割合（%）"); axes[1].legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.suptitle("何をそろえるかで、多く詰む側が入れかわる", y=1.02, fontsize=13)
    save(fig, "a2970_direction_flips.png", SRC + "、右はほかの3組も合わせた）。鍵は扉の合計と同じ本数。輪のない面", y=-0.03)
    # ---- 図2：寄り道の数ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = [r["detour"] for r in det]
    for key, st, mk, nm in (("need3", "-", "o", "必ず通る扉が3枚"), ("need6", ":", "s", "必ず通る扉が6枚")):
        v = [r[key] for r in det]
        ax.errorbar(x, [b[0] for b in v], yerr=[[b[0] - b[1] for b in v], [b[2] - b[0] for b in v]], color=C_TRAP, ls=st, marker=mk, ms=7, lw=2, ecolor=INK, elinewidth=1, capsize=3, label=nm)
        for a, b in zip(x, v):
            ax.text(a, b[0] + (4 if key == "need6" else -7.5), f"{round_half_up(b[0], 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}枚\n（扉{d + 3}と扉{d + 6}）" for d in x]); ax.set_xlim(1.6, 5.4); ax.set_ylim(0, 100)
    ax.set_xlabel("寄り道の扉の数（かっこは扉の合計、鍵も同じ本数）"); ax.set_ylabel("面のうち、詰む面の割合（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("寄り道の扉が増えるほど、詰む面が多い")
    save(fig, "a2970_by_detour_doors.png", SRC + " とほかの3組）。黒い線は散らばりの幅。輪のない面", y=-0.07)
    # ---- 図3：必ず通る扉の数ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); g = by[:5]; b6 = out["main"]["need6"]
    v = [r["trap_pct"] for r in g] + [b6[0]]; lo = [r["low"] for r in g] + [b6[1]]; hi = [r["high"] for r in g] + [b6[2]]; xx = np.arange(1, 7)
    ax.bar(xx, v, color=C_TRAP, width=.6, label="詰む面の割合")
    ax.errorbar(xx, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt="none", ecolor=INK, capsize=4, lw=1.1, label="散らばりの幅")
    for a, b, h in zip(xx, v, hi):
        ax.text(a, h + 1.3, f"{round_half_up(b, 1)}%", ha="center", fontsize=9.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"{q}枚\n（寄り道{8 - q}枚）" for q in xx]); ax.set_ylim(0, 95); ax.set_xlabel("出口までに必ず通る扉の数（扉の合計は8枚）")
    ax.set_ylabel("面のうち、詰む面の割合（%）"); ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5)
    ax.set_title("扉の合計が8枚なら、いちばん高いのは2枚の面")
    save(fig, "a2970_by_need.png", "出典：作成者が置いた架空の場（1〜5枚は乱数の種 2961、6枚は種 297000〜297019）。輪のない面", y=-0.07)
    print("一致", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
