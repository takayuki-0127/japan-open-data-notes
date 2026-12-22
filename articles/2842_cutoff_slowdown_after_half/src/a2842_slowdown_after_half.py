"""2842 後半に遅くなる人が2割いると、前半の関門は通れたのにゴールに間に合わない人は何人出るのか？（関門の時刻）

前半の関門（関門1〜3、20km まで）を全部通り、関門4・5で止められたか、ゴールに遅れた人を数える。
同じ乱数で、遅くなる人を0にした場と比べる。
"""
import json
import time
from math import erf, exp, log, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

NO = 2842
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の場の乱数の種 2841、催し200回"
N, EV = c.N_ENTRY, c.N_EVENT
POS, CLOSE = c.base_setting()
R = lambda x, n=4: c.round_half_up(x, n)
F = lambda x, n: format(R(x, n), f".{n}f")   # 図に書く数字（四捨五入）


def ms(x):
    """催しごとの値の平均、平均の標準誤差、催しごとの10%点と90%点"""
    x = np.asarray(x, dtype=float)
    return {"mean": R(x.mean()), "se": R(x.std(ddof=1) / sqrt(len(x))), "q10": R(c.q_inv(x, .1)), "q90": R(c.q_inv(x, .9))}


def ratio(a, b, k=100.0):
    """割合＝a の合計÷b の合計（×k）。標準誤差は催しごとの a−割合×b の散らばりから、10%点・90%点は催しごとの割合から"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    q = a.sum() / b.sum()
    e = a / b * k
    return {"pct": R(q * k), "se": R((a - q * b).std(ddof=1) / sqrt(len(a)) / b.mean() * k), "q10": R(c.q_inv(e, .1)), "q90": R(c.q_inv(e, .9))}


def n_slower(minute, sig=c.PACE_SIG):
    """式：1kmの時間が minute 分より長い人の数（5,000人のうち）"""
    x = (log(minute / c.PACE_MEAN) + sig ** 2 / 2) / sig
    return N * .5 * (1 - erf(x / sqrt(2)))


def setting(n=5, limit=c.LIMIT_MIN):
    pos = np.append(c.even_gates(n), c.DIST)
    return pos, c.flat_close(pos, limit_min=limit)


def run(sets, seed=c.FIELD_SEED, ev=EV):
    """sets：名前→(位置, 締め時刻, 進み方の引数)。同じ乱数で全部の置き方を流し、催しごとの人数（関門…・遅れ・間に合った）を返す"""
    out = {k: [] for k in sets}
    for r in range(ev):
        d = c.draw(r, seed=seed)
        for k, (pos, close, kw) in sets.items():
            out[k].append(np.bincount(c.judge(c.pass_times(d, pos, **kw), close), minlength=len(pos) + 1))
    return {k: np.array(v) for k, v in out.items()}


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def formula_fail(share=c.SLOW_SHARE, lo=c.SLOW_LO, hi=c.SLOW_HI, nd=2000, nm=400):
    """式：1kmごとの上下を0と置いたとき、もとの1kmの時間が9.0分以下（前半の関門を全部通る）で、遅くなって
    ゴールが360分を過ぎる人の数。遅くなり始める所と倍率を細かく刻んで足す（乱数は使わない）"""
    lam = -log(1 - share) / 20.0
    x = (np.arange(nd) + .5) * 20.0 / nd
    w = lam * np.exp(-lam * x) * 20.0 / nd
    m = lo + (hi - lo) * (np.arange(nm) + .5) / nm
    n9 = n_slower(9.0)
    tot = 0.0
    for xi, wi in zip(x, w):
        d = 20.0 + xi
        tot += wi * np.mean([n_slower(360.0 / (d + mm * (40.0 - d))) - n9 for mm in m])
    return tot


BANDS = [(20, 24), (24, 28), (28, 32), (32, 36), (36, 40)]


def main():
    t0 = time.time()
    out = {"field_check": check()}
    # 主な場：人ごとに、遅くなる人0の場と並べる
    A = []; B = []
    for r in range(EV):
        d = c.draw(r)
        T, D, m, p = c.pass_times(d, POS, detail=True); s = c.judge(T, CLOSE)
        s0 = c.judge(c.pass_times(d, POS, slow_share=0), CLOSE)
        sl = D < c.DIST; f = (s >= 3) & (s <= 5); f0 = (s0 >= 3) & (s0 <= 5)
        A.append([(s == 3).sum(), (s == 4).sum(), (s == 5).sum(), f.sum(), f0.sum(), (f & sl).sum(), (f & ~sl).sum(), (sl & (s >= 3)).sum(), sl.sum(),
                  (f & sl & ~f0).sum(), (f & sl & f0).sum(), (f0 & ~f).sum(), (s < 3).sum(), ((s < 3) != (s0 < 3)).sum(), (~sl & (s >= 3)).sum(), (s >= 3).sum()])
        B.append([[(sl & (s >= 3) & (D >= a) & (D < b)).sum(), (f & sl & (D >= a) & (D < b)).sum()] for a, b in BANDS])
    A = np.array(A); B = np.array(B)
    f1 = formula_fail()
    out["formula"] = {"slowed_share_pct": 20.0, "slower_than_9min": R(n_slower(9.0)), "fail_after_half_no_walk": R(f1),
                      "limit_pace_if_slow_from_20_x1.6": R(360 / (20 + 1.6 * 20)), "limit_pace_if_slow_from_20_x1.2": R(360 / (20 + 1.2 * 20))}
    out["main"] = {"fail": ms(A[:, 3]), "gate4": ms(A[:, 0]), "gate5": ms(A[:, 1]), "late_goal": ms(A[:, 2]), "fail_slow0": ms(A[:, 4]), "increase": ms(A[:, 3] - A[:, 4]),
                   "fail_slowed": ms(A[:, 5]), "fail_notslowed": ms(A[:, 6]), "slowed_passed_half": ms(A[:, 7]), "slowed_all": ms(A[:, 8]),
                   "slowed_fail_pct": ratio(A[:, 5], A[:, 7]), "notslowed_fail_pct": ratio(A[:, 6], A[:, 14]), "fail_pct_of_passed_half": ratio(A[:, 3], A[:, 15]),
                   "slowed_fail_new": ms(A[:, 9]), "slowed_fail_even_if_not_slowed": ms(A[:, 10]), "fail_only_in_slow0": int(A[:, 11].sum()),
                   "passed_half": ms(A[:, 15]), "stopped_gate1to3": ms(A[:, 12]), "people_gate1to3_changed_by_slow": int(A[:, 13].sum())}
    band = [{"slow_from_km": f"{a}-{b}", "passed_half": R(B[:, k, 0].mean()), "fail": R(B[:, k, 1].mean()),
             **{n: ratio(B[:, k, 1], B[:, k, 0])[n] for n in ("pct", "se")}} for k, (a, b) in enumerate(BANDS)]
    out["by_slow_start"] = band
    wcsv(RES / "by_slow_start.csv", band)
    print("main", round(time.time() - t0, 1))

    sets = {"遅くなる人0": {"slow_share": 0}, "遅くなる人1割": {"slow_share": .1}, "遅くなる人2割（主な値）": {}, "遅くなる人3割": {"slow_share": .3}, "遅くなる人4割": {"slow_share": .4},
            "倍率1.1〜1.3": {"slow_lo": 1.1, "slow_hi": 1.3}, "倍率1.4〜1.8": {"slow_lo": 1.4, "slow_hi": 1.8}, "上下0・遅くなる人2割": {"walk_sd": 0}, "上下0・遅くなる人0": {"walk_sd": 0, "slow_share": 0}}
    form = {"遅くなる人1割": formula_fail(.1), "遅くなる人2割（主な値）": f1, "遅くなる人3割": formula_fail(.3), "遅くなる人4割": formula_fail(.4),
            "倍率1.1〜1.3": formula_fail(lo=1.1, hi=1.3), "倍率1.4〜1.8": formula_fail(lo=1.4, hi=1.8), "上下0・遅くなる人2割": f1}
    q = run({k: (POS, CLOSE, v) for k, v in sets.items()})
    zero = q["遅くなる人0"][:, 3:6].sum(axis=1); zero_w0 = q["上下0・遅くなる人0"][:, 3:6].sum(axis=1)
    rob = []

    def add(name, C, seed, z):
        x = C[:, 3:6].sum(axis=1); a, b = ms(x), ms(x - z)
        rob.append({"variant": name, "seed": seed, "events": len(C), "fail": a["mean"], "fail_se": a["se"], "increase": b["mean"], "increase_se": b["se"], "formula_no_walk": R(form.get(name, f1 if seed != 2841 else 0.0)),
                    "gate4": R(C[:, 3].mean()), "gate5": R(C[:, 4].mean()), "late_goal": R(C[:, 5].mean()), "stopped_gate1to3": R(C[:, :3].sum(axis=1).mean())})
    for k, C in q.items():
        add(k, C, 2841, zero_w0 if k.startswith("上下0") else zero)
    for k in (1, 2, 3):
        w = run({"m": (POS, CLOSE, {}), "z": (POS, CLOSE, {"slow_share": 0})}, seed=NO * 100 + k, ev=100)
        add(f"作り直し{k}", w["m"], NO * 100 + k, w["z"][:, 3:6].sum(axis=1))
    out["robust"] = rob
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "events_after_half.csv", [{"event": r + 1, "gate4": A[r, 0], "gate5": A[r, 1], "late_goal": A[r, 2], "fail": A[r, 3], "fail_slow0": A[r, 4], "fail_slowed": A[r, 5], "slowed_passed_half": A[r, 7]} for r in range(EV)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：遅くなる人0と2割で、間に合わない人の内わけ
    fig, ax = plt.subplots(figsize=(8, 4.5)); rr = rob[:5]; bot = np.zeros(5)
    for key, col, nm in (("gate4", BLUE, "関門4で止められた"), ("gate5", LIGHT, "関門5で止められた"), ("late_goal", ORANGE, "ゴールに遅れた")):
        v = np.array([b[key] for b in rr]); ax.bar(range(5), v, bottom=bot, color=col, width=.6, label=nm); bot += v
    ax.errorbar(range(5), bot, yerr=[1.96 * b["fail_se"] for b in rr], fmt="none", ecolor=INK, capsize=4, lw=1)
    for k, b in enumerate(rr):
        ax.text(k, bot[k] + 7, f"{F(b['fail'], 2)}人", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["0", "1割", "2割\n（主な値）", "3割", "4割"]); ax.set_xlabel("20〜40km のどこかで遅くなる人の割合")
    ax.set_ylabel("間に合わない人（1回平均、人）"); ax.set_ylim(0, 300); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("遅くなる人がいなくても31人いて、2割いると140人になる")
    save(fig, f"a{NO}_by_share.png", SRC + "。前半の関門を通った人だけを数えた。棒の上の線は標準誤差の1.96倍", y=-.06)

    # 図2：催しごとの人数
    fig, ax = plt.subplots(figsize=(8, 4)); bins = np.arange(10, 185, 5)
    ax.hist(A[:, 4], bins=bins, color=GRAY, edgecolor="white", label="遅くなる人0"); ax.hist(A[:, 3], bins=bins, color=BLUE, edgecolor="white", label="遅くなる人2割")
    ax.set_xlim(0, 185); ax.set_xlabel("前半の関門を通って間に合わない人（人、催しごと）"); ax.set_ylabel("催しの数（200回のうち）"); ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("催しごとに見ても、2つの場の人数は重ならない" if A[:, 4].max() < A[:, 3].min() else "催しごとに見た人数")
    save(fig, f"a{NO}_per_event.png", SRC)

    # 図3：遅くなり始める所ごとの、間に合わない割合
    fig, ax = plt.subplots(figsize=(8, 4)); v = [b["pct"] for b in band]
    ax.bar(range(5), v, color=ORANGE, width=.6); ax.errorbar(range(5), v, yerr=[1.96 * b["se"] for b in band], fmt="none", ecolor=INK, capsize=4, lw=1)
    for k, b in enumerate(band):
        ax.text(k, v[k] + 1.2, f"{F(b['pct'], 2)}%", ha="center", fontsize=9.5, zorder=5, bbox=dict(fc="white", ec="none", pad=1))
    p = out["main"]["slowed_fail_pct"]["pct"]; ax.axhline(p, color=GRAY, ls="--", lw=1); ax.text(4.42, p + .4, f"遅くなった人の全体 {F(p, 2)}%", ha="right", fontsize=9)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{a}〜{b}km" for a, b in BANDS]); ax.set_xlabel("遅くなり始めた所"); ax.set_ylabel("間に合わない割合（%）"); ax.set_ylim(0, max(v) * 1.2)
    ax.set_title("遅くなっても、前半の関門を通った人の多くは間に合う")
    save(fig, f"a{NO}_by_slow_start.png", SRC + "。棒の上の線は標準誤差の1.96倍")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
