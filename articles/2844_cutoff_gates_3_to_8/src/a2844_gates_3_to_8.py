"""2844 関門を3か所から8か所に増やすと、途中で止められる人の合計は増えるのか、
止められる場所が前へ動くだけなのか？（関門の時刻）

関門 n か所を n+1 等分の所に置き、締め時刻は一定の速さ。同じ人を3か所と8か所で並べる。
"""
import json
import time
from math import erf, exp, log, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

NO = 2844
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


NS = (1, 2, 3, 4, 5, 6, 7, 8)


def per(a, b):
    """1人あたりの平均（km）＝a の合計÷b の合計"""
    x = ratio(a, b, 1.0)
    return {"mean": x["pct"], "se": x["se"], "q10": x["q10"], "q90": x["q90"]}


def main():
    t0 = time.time()
    out = {"field_check": check()}
    P10 = np.append(np.linspace(10, 30, 8), 40.0)
    st = {f"{n}か所": setting(n) for n in NS}
    st["8か所を10〜30kmの間に"] = (P10, c.flat_close(P10))
    cnt = {k: [] for k in st}; km = {k: [] for k in st}; ok = {k: [] for k in st}; pair = []; first = []
    for r in range(EV):
        T8, D, m, p = c.pass_times(c.draw(r), np.concatenate([v[0] for v in st.values()]), detail=True)
        i = 0; S = {}
        for k, (pos, cl) in st.items():
            T = T8[i:i + len(pos)]; i += len(pos); s = c.judge(T, cl); n = len(pos) - 1; S[k] = (s, pos)
            cnt[k].append(np.bincount(s, minlength=n + 2)); km[k].append(pos[s[s < n]].mean()); ok[k].append(((s < n) & (T[-1] <= cl[-1])).sum())
        (a, pa), (b, pb) = S["3か所"], S["8か所"]
        x, y = a < 3, b < 8; xa, yb = pa[np.minimum(a, 3)], pb[np.minimum(b, 8)]; both = x & y
        pair.append([both.sum(), (both & (yb < xa)).sum(), (both & (yb == xa)).sum(), (both & (yb > xa)).sum(), (x & ~y).sum(), (x & (b == 8)).sum(), (x & (b == 9)).sum(),
                     (y & ~x).sum(), (y & (a == 3)).sum(), (y & (a == 4)).sum(), (x & (p > 540)).sum(), (y & (p > 540)).sum(), (y & ~x & (b == 7)).sum()])
        first.append([(xa - yb)[both].sum(), yb[y & ~x].sum(), xa[x & ~y].sum()])
    A = np.array(pair); W = np.array(first)
    cnt = {k: np.array(v) for k, v in cnt.items()}
    tot = lambda C: C[:, :-2].sum(axis=1)
    n9 = n_slower(9.0)
    by = []
    for k, C in cnt.items():
        a, d, g = ms(tot(C)), ms(km[k]), ms(ok[k]); nf = ms(N - C[:, -1])
        by.append({"gates": k, "first_gate_km": R(st[k][0][0]), "last_gate_km": R(st[k][0][-2]), "stopped": a["mean"], "stopped_se": a["se"], "stop_km": d["mean"], "stop_km_se": d["se"], "stop_km_q10": d["q10"], "stop_km_q90": d["q90"],
                   "late_goal": R(C[:, -2].mean()), "not_finish": nf["mean"], "not_finish_se": nf["se"], "stopped_but_could_finish": g["mean"], "stopped_but_could_finish_se": g["se"],
                   "first_gate": R(C[:, 0].mean()), "last_gate": R(C[:, -3].mean()), "diff_from_3": ms(tot(C) - tot(cnt["3か所"]))["mean"], "diff_from_3_se": ms(tot(C) - tot(cnt["3か所"]))["se"]})
    out["by_number"] = by
    wcsv(RES / "by_number.csv", by)
    a, b = cnt["3か所"], cnt["8か所"]
    out["formula"] = {"slower_than_9min": R(n9), "first_gate_km_3": 10.0, "first_gate_km_8": R(40 / 9), "first_gate_forward_km": R(10 - 40 / 9)}
    out["main"] = {"stopped_3": ms(tot(a)), "stopped_8": ms(tot(b)), "stopped_up": ms(tot(b) - tot(a)), "stopped_up_pct": ratio(tot(b) - tot(a), tot(a)), "stop_km_3": ms(km["3か所"]), "stop_km_8": ms(km["8か所"]),
                   "km_forward": ms(np.array(km["3か所"]) - np.array(km["8か所"])), "late_3": ms(a[:, -2]), "late_8": ms(b[:, -2]), "late_down": ms(a[:, -2] - b[:, -2]),
                   "not_finish_3": ms(N - a[:, -1]), "not_finish_8": ms(N - b[:, -1]), "not_finish_up": ms(a[:, -1] - b[:, -1]),
                   "could_finish_3": ms(ok["3か所"]), "could_finish_5": ms(ok["5か所"]), "could_finish_8": ms(ok["8か所"]),
                   "gates_3": [R(x) for x in a[:, :-2].mean(axis=0)], "gates_8": [R(x) for x in b[:, :-2].mean(axis=0)], "gates_3_km": [R(x) for x in st["3か所"][0][:-1]], "gates_8_km": [R(x) for x in st["8か所"][0][:-1]]}
    names = ["stopped_both", "both_earlier", "both_same_place", "both_later", "only_3", "only_3_late_at_8", "only_3_finish_at_8", "only_8", "only_8_late_at_3", "only_8_finish_at_3", "slower9_stopped_3", "slower9_stopped_8", "only_8_at_last_gate"]
    out["same_people"] = {n: ms(A[:, i]) for i, n in enumerate(names)} | {"both_forward_km": per(W[:, 0], A[:, 0]), "only_8_mean_km": per(W[:, 1], A[:, 7]), "both_earlier_pct": ratio(A[:, 1], A[:, 0]), "only_8_late_at_3_pct": ratio(A[:, 8], A[:, 7])}
    print("main", round(time.time() - t0, 1))

    kw = {"3か所・8か所（主な値）": {}, "1kmごとの上下0": {"walk_sd": 0}, "1kmごとの上下2%": {"walk_sd": .02}, "遅くなる人0": {"slow_share": 0}, "遅くなる人4割": {"slow_share": .4}, "遅くなる人0・上下0": {"slow_share": 0, "walk_sd": 0}}
    q = run({(k, n): (*setting(n), v) for k, v in kw.items() for n in (3, 8)})
    rob = []

    def add(name, a, b, seed):
        up, nf = ms(tot(b) - tot(a)), ms(a[:, -1] - b[:, -1]); w = lambda C, n: R((C[:, :-2] * setting(n)[0][:-1]).sum() / C[:, :-2].sum())
        fw = ms((a[:, :-2] * setting(3)[0][:-1]).sum(axis=1) / tot(a) - (b[:, :-2] * setting(8)[0][:-1]).sum(axis=1) / tot(b))
        rob.append({"variant": name, "seed": seed, "events": len(a), "stopped_3": R(tot(a).mean()), "stopped_8": R(tot(b).mean()), "stopped_up": up["mean"], "stopped_up_se": up["se"],
                    "not_finish_up": nf["mean"], "not_finish_up_se": nf["se"], "km_forward": fw["mean"], "km_forward_se": fw["se"]})
    for k in kw:
        add(k, q[(k, 3)], q[(k, 8)], 2841)
    for k in (1, 2, 3):
        w = run({3: (*setting(3), {}), 8: (*setting(8), {})}, seed=NO * 100 + k, ev=100)
        add(f"作り直し{k}", w[3], w[8], NO * 100 + k)
    out["robust"] = rob
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "events_3_vs_8.csv", [{"event": r + 1, "stopped_3": tot(a)[r], "stopped_8": tot(b)[r], "late_3": a[r, -2], "late_8": b[r, -2], "finish_3": a[r, -1], "finish_8": b[r, -1], "stop_km_3": R(km["3か所"][r]), "stop_km_8": R(km["8か所"][r])} for r in range(EV)])
    wcsv(DATA / "by_place.csv", [{"gates": n, "km": R(p), "stopped": R(v)} for n, C in ((3, a), (8, b)) for p, v in zip(setting(n)[0][:-1], C[:, :-2].mean(axis=0))])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：関門の数ごとの、止められた人と遅れた人
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); rr = by[:8]; x = np.arange(8)
    v = np.array([z["stopped"] for z in rr]); l = np.array([z["late_goal"] for z in rr])
    ax.bar(x, v, color=[BLUE if n in (3, 8) else LIGHT for n in NS], width=.65); ax.bar(x, l, bottom=v, color=ORANGE, width=.65, alpha=.85)
    for k in range(8):
        ax.text(k, v[k] / 2, f"{F(v[k], 1)}", ha="center", va="center", fontsize=9, color="white" if NS[k] in (3, 8) else INK); ax.text(k, v[k] + l[k] / 2, f"{F(l[k], 1)}", ha="center", va="center", fontsize=9, color=INK)
        ax.text(k, v[k] + l[k] + 7, f"{R(v[k] + l[k], 1)}", ha="center", fontsize=9)
    ax.bar([0], [0], color=BLUE, label="途中で止められた人（青）"); ax.bar([0], [0], color=ORANGE, alpha=.85, label="ゴールに遅れた人")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}か所" for n in NS]); ax.set_xlabel("関門の数（等間隔。増やすほど、最後の関門がゴールに近づく）"); ax.set_ylim(0, 640); ax.set_ylabel("間に合わなかった人（1回平均、人）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    ax.set_title("等間隔で増やすと止められる人は増えるが、多くはもともとゴールに遅れた人")
    save(fig, f"a{NO}_by_number.png", SRC)

    # 図2：止められた場所
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for ax, n, C, mk in ((axes[0], 3, a, out["main"]["stop_km_3"]), (axes[1], 8, b, out["main"]["stop_km_8"])):
        p = setting(n)[0][:-1]; h = C[:, :-2].mean(axis=0); ax.bar(p, h, width=1.3, color=BLUE)
        for u, w in zip(p, h):
            ax.text(u, w + 8, f"{F(w, 1)}", ha="center", fontsize=8.5)
        ax.axvline(mk["mean"], color=ORANGE, lw=1.5, ls="--"); ax.text(mk["mean"] + .4, 300, f"止められた場所の平均 {F(mk['mean'], 2)}km", color=ORANGE, fontsize=9)
        ax.set_ylim(0, 420); ax.set_ylabel("止められた人（人）", fontsize=9.5); ax.set_title(f"関門{n}か所", fontsize=11, loc="left")
    axes[1].set_xlim(0, 40); axes[1].set_xlabel("関門の位置（km）"); fig.suptitle("どちらも最初の関門に集まり、その関門が10kmから4.4kmへ動く"); fig.tight_layout()
    save(fig, f"a{NO}_place.png", SRC)

    # 図3：3か所から8か所で増えた分の内わけ
    s = out["same_people"]; fig, ax = plt.subplots(figsize=(8.5, 3.6))
    lab = ["8か所で新しく止められた\n（3か所ではゴールに遅れた人）", "8か所で新しく止められた\n（3か所では間に合った人）", "8か所では止められない\n（ゴールに遅れた人）", "8か所では止められない\n（間に合った人）"]
    v = [s["only_8_late_at_3"]["mean"], s["only_8_finish_at_3"]["mean"], -s["only_3_late_at_8"]["mean"], -s["only_3_finish_at_8"]["mean"]]
    y = np.arange(4)[::-1]; ax.barh(y, v, color=[ORANGE, BLUE, GRAY, GRAY], height=.55); ax.axvline(0, color=INK, lw=.8)
    for u, w in zip(y, v):
        ax.text(w + (1 if w >= 0 else -1), u, f"{'+' if w >= 0 else '−'}{F(abs(w), 2)}人", va="center", ha="left" if w >= 0 else "right", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels(lab, fontsize=9); ax.set_xlim(min(v) * 1.2 - 12, max(v) * 1.25); ax.set_xlabel("1回平均の人数（人）")
    ax.set_title(f"増えた{F(out['main']['stopped_up']['mean'], 2)}人の内わけ")
    save(fig, f"a{NO}_who_added.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
