"""2944 定員20人で締め切った回の申し込みの数から見込みを読むと、定員で断った人の分で、見込みを何人少なく見るのか？（開く人数の下限）

共通の場の置き方（場の種2937、200回×2,000期）で、見込みの平均だけを20人にする。記録は定員の20人で止まる。
満席の回について、断った人も数えた申し込みの平均と、置いた見込みの平均を、記録の20人と比べる。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事2944、乱数の種 2937）"
REMAKE = (293701, 293702, 293703)          # 場を作り直す確かめの種


def ratio(a, b, k=1.0):
    """期ごとの合計どうしの割り算と、期を束にした引き直しの幅。k=100 なら%"""
    return [k * x for x in boot_band(lambda x, y: x / y, a, b)]


def mean3(v, k=1.0):
    return [k * x for x in mean_band(v)]


def swing(v):
    """1期ごとの値の10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(row):
    """幅つきの値（平均・下・上）を3列に広げる"""
    out = {}
    for k, v in row.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


MAIN_MEAN = 20


def formula(mean, spread, cap):
    """満席の回の、断った人の平均と見込みの平均。全部の回の、断った人の平均（場の置き方から出す）"""
    p = exact_counts(mean, spread); n = np.arange(len(p)); full = p[cap:].sum(); over = float((p[cap:] * (n[cap:] - cap)).sum()); k = 1 / spread ** 2
    # n 人来た回の見込みの平均＝(k＋n)÷(k÷平均＋1)
    r = float((p[cap:] * (k + n[cap:]) / (k / mean + 1)).sum() / full)
    return over / full, r, over


def count(mean=MAIN_MEAN, cap=CAPACITY, spread=SPREAD, seed=FIELD_SEED):
    F = make_field(mean, spread, seed=seed); n, r = F["apply"].astype(np.int64), F["rate"]; x = n >= cap; o = np.maximum(n - cap, 0); f = x.sum(1); t = np.full(len(n), PER_TERM)
    nf, rf, of = (n * x).sum(1), (r * x).sum(1), o.sum(1); out_n, out_c = (n * ~x).sum(1), (~x).sum(1)
    b = lambda fn, *k: list(boot_band(fn, *k)); f1, f2, f3 = formula(mean, spread, cap)
    R = {"mean": float(mean), "spread": float(spread), "capacity": cap, "full_pct": mean3(f / PER_TERM, 100),
         "full_apply": ratio(nf, f), "full_refused": ratio(of, f), "full_refused_formula": f1,
         "full_rate": ratio(rf, f), "full_rate_formula": f2, "full_rate_minus_cap": b(lambda a, c: a / c - cap, rf, f), "full_chance": b(lambda a, r, c: (a - r) / c, nf, rf, f),
         "full_exact_pct": ratio((n == cap).sum(1), f, 100), "full_rate_below_cap_pct": ratio((x & (r < cap)).sum(1), f, 100),
         "full_apply_q50": int(q_inv(n[x], .5)), "full_apply_q90": int(q_inv(n[x], .9)),
         "record_mean": mean3(np.minimum(n, cap).mean(1)), "apply_mean": mean3(n.mean(1)), "rate_mean": mean3(r.mean(1)), "all_refused": mean3(o.mean(1)), "all_refused_formula": f3,
         "without_full_mean": ratio(out_n, out_c), "without_full_gap": b(lambda n, t, a, c: n / t - a / c, n.sum(1), t, out_n, out_c)}
    return R, n, r, x


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    base, n, r, x = count(); o = np.maximum(n - CAPACITY, 0)
    f = x.sum(1); base["full_per_term"] = mean3(f); base["full_per_term_swing"] = swing(f)
    base["full_refused_swing"] = swing(o.sum(1) / f); base["full_rate_minus_cap_swing"] = swing((r * x).sum(1) / f - CAPACITY); base["all_refused_swing"] = swing(o.mean(1))
    base["stop_pct"] = mean3((n < MINIMUM).mean(1), 100)
    out["main"] = base
    st = [("主な置き方（平均20人）", base)]
    for name, kw in [("平均10人", {"mean": 10}), ("平均12人", {"mean": 12}), ("平均14人", {"mean": 14}), ("平均16人", {"mean": 16}),
                     ("ばらつき0.1", {"spread": .1}), ("ばらつき0.5", {"spread": .5}), ("定員25人", {"cap": 25})]:
        st.append((name, count(**kw)[0]))
    out["settings"] = [{"name": a, **{k: v for k, v in b.items() if not k.endswith("_swing") and k not in ("full_per_term", "stop_pct")}} for a, b in st]
    out["remake"] = [{"seed": s, **{k: v for k, v in count(seed=s)[0].items() if k in ("full_refused", "full_rate_minus_cap", "all_refused")}} for s in REMAKE]
    json.dump(out, open(RES / "a2944_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", [flat(r_) for r_ in out["settings"]])
    cnt = np.bincount(n.ravel()); hist = [{"apply": k, "rounds_per_term": float(v / TERMS)} for k, v in enumerate(cnt)]
    write_csv(DATA / "apply_people.csv", hist)

    src = SRC; rr = lambda v, k=1: round_half_up(v, k)
    # 図1：申し込みの数と満席の回
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); ks = np.arange(46); v = np.array([cnt[k] / TERMS if k < len(cnt) else 0 for k in ks])
    for m, col, lab in [(ks < 8, ORANGE, "中止になった回"), ((ks >= 8) & (ks < 20), BLUE, "開いた回（満席でない）"), (ks >= 20, GRAY, "満席の回（記録はどれも20人）")]: ax.bar(ks[m], v[m], color=col, width=.8, label=lab)
    top = 15.6
    for val, lab, y in [(20, "記録\n20人", 11.7), (base["full_rate"][0], f"満席の回の\n見込み {rr(base['full_rate'][0])}人", 13.4), (base["full_apply"][0], f"満席の回の\n申し込み {rr(base['full_apply'][0])}人", 11.7)]:
        ax.plot([val, val], [0, y], color=INK, lw=1.2); ax.text(val + (.2 if val > 20 else -.2), y, lab, ha="left" if val > 20 else "right", va="center", fontsize=9)
    ax.axvline(7.5, color=INK, ls=":", lw=1.2, label="下限（8人）の境", ymax=.4); ax.set_ylim(0, top); ax.set_xlim(-.6, 45.6); ax.set_xlabel("申し込みの数（人。断った人も入れる）"); ax.set_ylabel("1期（200回）あたりの回数")
    ax.legend(frameon=False, fontsize=9, loc="center right"); ax.set_title("満席の回の記録は20人で止まり、来た申し込みはその先まで広がる")
    save(fig, "a2944_apply_people.png", src + "。見込みの平均20人・定員20人、2,000期の平均。46人以上はわずかなので省いた")

    # 図2：見込みの平均を変える
    pick = {s["mean"]: s for s in out["settings"] if s["spread"] == SPREAD and s["capacity"] == 20}; ms = sorted(pick); X = np.arange(len(ms)); w = .36
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); a = [pick[m]["full_refused"][0] for m in ms]; b = [pick[m]["full_rate_minus_cap"][0] for m in ms]
    ax.bar(X - w / 2, a, w, color=GRAY, label="断った人の分（申し込みの平均−20人）"); ax.bar(X + w / 2, b, w, color=BLUE, label="見込みとの差（見込みの平均−20人）"); ax.axhline(0, color=INK, lw=1)
    for i, p, q in zip(X, a, b): ax.text(i - w / 2, p + .12, f"{rr(p)}", ha="center", fontsize=9); ax.text(i + w / 2, q + (.12 if q > 0 else -.45), f"{rr(q)}".replace("-", "−"), ha="center", fontsize=9)
    ax.set_xticks(X); ax.set_xticklabels([f"平均{m:g}人" for m in ms]); ax.set_ylim(-5, 8.6); ax.set_ylabel("記録の20人との差（人）"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("平均が低い講座では、満席の回の見込みは20人より少ない")
    save(fig, "a2944_by_mean.png", src + "。満席の回だけの平均。0より下は、20人と読むと見込みを多く見る")

    # 図3：全部の回での読み方
    fig, ax = plt.subplots(figsize=(8.8, 3.4)); L = [("断った人も数えた\n申し込みの平均", base["apply_mean"][0]), ("記録（20人で止まる）\nの平均", base["record_mean"][0]), ("満席の回を除いた\n記録の平均", base["without_full_mean"][0])]
    for i, (nm, val) in enumerate(L):
        ax.barh(2 - i, val, color=BLUE, height=.55, label="平均に出る人数" if i == 0 else None)
        if i: ax.barh(2 - i, L[0][1] - val, left=val, color=GRAY, height=.55, label="少なく見える分" if i == 1 else None); ax.text((val + L[0][1]) / 2, 2 - i, f"−{rr(L[0][1] - val)}人", ha="center", va="center", fontsize=9)
        ax.text(val / 2, 2 - i, f"{rr(val)}人", ha="center", va="center", color="white")
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([a_ for a_, _ in L]); ax.set_xlim(0, 21); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("1回あたり（人）"); ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(.45, 1.16)); fig.suptitle("満席の回を除いて平均すると、もっと少なく見える", y=1.05, fontsize=13)
    save(fig, "a2944_all_rounds.png", src + "。見込みの平均20人・定員20人", y=-.06)
    print("秒 %.1f" % (time.time() - t0))


if __name__ == "__main__":
    main()
