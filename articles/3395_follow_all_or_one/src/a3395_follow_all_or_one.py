"""3395 全員の平均に合わせるのと、直さない先頭の1人に合わせるのとで、そろい方は同じなのに、200拍後の本来の時刻からのずれは何倍違うのか？（合奏のそろい）

共通の場（場の種3393）を使う。場面の乱数は使わない。どちらの決まりのずれも式で決まる。数えた値はその確かめ。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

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
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def t(v, nd=1): return f"{round_half_up(v, nd):.{nd}f}"


def G(z, *a, **k): return gap(play(z, *a, **k))
LAST = 200


def off(x, k=LAST):
    """k拍後の、全員の時刻の平均の2乗［回］"""
    return x[k].mean(0) ** 2


def root(p): return np.sqrt(p.mean())


def times(p, q): return np.sqrt(p.mean() / q.mean())


def rule(to, n=PEOPLE, g=SHARE, k=LAST, s=None): return float(np.sqrt(cov_by_rule(to, n, g, k, s).mean()))


def pair(**k):
    a, b = rule("all", **k), rule("lead", **k); return {"all": a, "lead": b, "times": b / a}


def lead_scale(v): s = np.ones(PEOPLE); s[0] = v; return s


def main():
    out = checked(); z = make_noise(); A, L = play(z), play(z, "lead"); a, b = off(A), off(L); ma, ml = np.abs(A[LAST].mean(0)), np.abs(L[LAST].mean(0))
    out["rule"] = {**pair(), "lead_person_alone": float(np.sqrt(cov_by_rule("lead")[0, 0])), "root_12": float(np.sqrt(12))}
    out["main"] = {"all": boot_band(root, a), "lead": boot_band(root, b), "times": boot_band(times, b, a), "gap_all": mean_band(gap(A)), "gap_lead": mean_band(gap(L)),
                   "gap_same_within": bool(np.abs(width(A) - width(L)).max() < 1e-9), "lead_smaller_pct": mean_band((b < a) * 100.), "over_50ms_pct": {"all": mean_band((ma > 50) * 100.), "lead": mean_band((ml > 50) * 100.)}}
    out["by_beats"] = {str(k): pair(k=k) for k in (10, 50, 100, 200, 400, 1000)}
    out["by_people"] = {str(n): pair(n=n) for n in (2, 4, 12, 24)}
    out["by_share"] = {str(g): pair(g=g) for g in (.1, .4, 1., 1.6)}
    out["by_lead_shake"] = {}
    for v in (1, .5, .3, .25, .1, 0):
        s = lead_scale(v); p, q = play(z, scale=s), play(z, "lead", scale=s)
        out["by_lead_shake"][str(v)] = {**pair(s=s), "counted_times": boot_band(times, off(q), off(p)), "gap_all": mean_band(gap(p)), "gap_lead": mean_band(gap(q)), "gap_same_within": bool(np.abs(width(p) - width(q)).max() < 1e-9)}
    lo, hi = .25, .3
    for _ in range(40):
        m = (lo + hi) / 2; lo, hi = (m, hi) if pair(s=lead_scale(m))["times"] < 1 else (lo, m)
    out["lead_shake_border_rule"] = hi; out["shapes"] = {}; p = q = None
    for s in ("flat", "tails", "alike", "shared"):
        y = make_noise(shape=s); p, q = off(play(y, beats=LAST)), off(play(y, "lead", beats=LAST)); out["shapes"][s] = {"all": boot_band(root, p), "lead": boot_band(root, q), "times": boot_band(times, q, p)}
    out["remake"] = {}
    for s in REMAKES:
        y = make_noise(s); p, q = off(play(y, beats=LAST)), off(play(y, "lead", beats=LAST)); out["remake"][str(s)] = {"all": boot_band(root, p), "lead": boot_band(root, q), "times": boot_band(times, q, p)}
    y = None
    dump(out, "a3395_main.json")
    write(RES / "by_setting.csv", [{"changed": nm, "value": k, "rule_all": v["all"], "rule_lead": v["lead"], "rule_times": v["times"]} for nm, key in (("拍の数", "by_beats"), ("人数", "by_people"), ("直す割合", "by_share"), ("先頭のぶれは、ほかの人の何倍か", "by_lead_shake")) for k, v in out[key].items()])
    write(DATA / "off_after_200.csv", [{"run": r + 1, "all_mean_time": float(A[LAST][:, r].mean()), "lead_mean_time": float(L[LAST][:, r].mean())} for r in range(RUNS)])

    # 図1：そろい方は同じ、ずれは違う
    m = out["main"]; fig, axs = plt.subplots(1, 2, figsize=(10, 4.8)); nm = ["全員の平均に\n合わせる", "直さない先頭の\n1人に合わせる"]
    for ax, v, ru, ti, yl, top in ((axs[0], (m["gap_all"], m["gap_lead"]), [gap_by_rule()] * 2, "そろい方：最初と最後の音の差", "ミリ秒（101〜300拍の平均）", 50), (axs[1], (m["all"], m["lead"]), [out["rule"]["all"], out["rule"]["lead"]], "200拍後の、本来の時刻からのずれ", "ミリ秒（2乗の平均の平方根）", 175)):
        ax.bar([0, 1], [q[0] for q in v], width=.55, color=[BLUE, BROWN]); ax.vlines([0, 1], [q[1] for q in v], [q[2] for q in v], color=INK, lw=1.4)
        ax.plot([0, 1], ru, "D", color=GRAY, mec=INK, ms=7, label="式の値", zorder=4)
        for i, q in enumerate(v): ax.text(i, max(q[2], ru[i]) + top * .035, t(q[0]), ha="center", fontsize=12)
        ax.set_xticks([0, 1], nm); ax.set(ylim=(0, top), xlim=(-.6, 1.6), ylabel=yl); ax.set_title(ti, fontsize=12); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.suptitle("そろい方は同じでも、全体の時刻のずれは約3.4倍違う", fontsize=13.5); fig.tight_layout(); save(fig, "a3395_same_gap.png", SRC + "。12人、直す割合4割、4,000回。縦の細い線は95%の幅")

    # 図2：全体の時刻の流れ
    k = np.arange(LAST + 1); fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, x, to, c, ti in ((axs[0], A, "all", BLUE, "全員の平均に合わせる"), (axs[1], L, "lead", BROWN, "直さない先頭の1人に合わせる")):
        ax.plot(k, x[:LAST + 1, :, :30].mean(1), color=c, lw=.8, alpha=.65); r = np.array([0] + [rule(to, k=int(j)) for j in range(5, LAST + 1, 5)]); j = np.arange(0, LAST + 1, 5)
        ax.plot(j, r, color=INK, lw=1.4, ls="--"); ax.plot(j, -r, color=INK, lw=1.4, ls="--", label="ずれの大きさ（式）"); ax.axhline(0, color=INK, lw=.8, ls=":")
        ax.set_title(ti, fontsize=12); ax.set(xlabel="拍", xlim=(0, LAST), ylim=(-420, 420)); ax.plot([], [], color=c, lw=1.2, label="12人の時刻の平均（30回分）"); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    axs[0].set_ylabel("本来の時刻からのずれ（ミリ秒。＋は遅い）"); fig.suptitle("どちらも、拍を重ねるほど本来の時刻から離れていく", fontsize=13.5); fig.tight_layout(); save(fig, "a3395_drift.png", SRC + "。1〜30回目。12人、直す割合4割")

    # 図3：先頭のぶれを変える
    v = np.arange(0, 101) / 100; r = [pair(s=lead_scale(q)) for q in v]; write(DATA / "rule_by_lead_shake.csv", [{"lead_shake_times": float(q), "rule_all": p["all"], "rule_lead": p["lead"], "rule_times": p["times"]} for q, p in zip(v, r)])
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(v, [p["lead"] for p in r], color=BROWN, lw=2.2, label="直さない先頭の1人に合わせる"); ax.plot(v, [p["all"] for p in r], color=BLUE, lw=2.2, label="全員の平均に合わせる")
    ax.axvline(out["lead_shake_border_rule"], ymax=.78, color=INK, lw=1, ls=":"); ax.text(out["lead_shake_border_rule"] + .015, 8, f"約{t(out['lead_shake_border_rule'], 2)}倍で入れかわる", fontsize=11)
    ax.set(xlim=(0, 1), ylim=(0, 155), xlabel="先頭の人のぶれは、ほかの人の何倍か", ylabel="200拍後の、本来の時刻からのずれ（ミリ秒）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("先頭の人のぶれが十分に小さければ、先頭に合わせる方がずれない")
    save(fig, "a3395_lead_shake.png", SRC.replace("（乱数の種 3393）", "") + "。式の値。12人、直す割合4割")


if __name__ == "__main__":
    main()
