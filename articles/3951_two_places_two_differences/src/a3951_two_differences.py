"""3951 2か所の風向きの差を、1日の平均の向きどうしで出すのと、毎回の差の大きさの平均で出すのとでは、本当の差が20度のとき何度違うのか？（風の来る向き）

A と B の主な向きを20度違うと置き、どちらも標準偏差30度でゆらす。1日144回の読みから、2つの出し方で差を出す。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from common import (field, one_way, gap, add_arrows, wave, mean_ci, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, KEEP, RES, DATA, save, BLUE, GRAY, GREEN, INK, LIGHT, PURPLE)

ART = 3951
SRC = "出典：作成者が置いた架空のデータ（記事3951）。乱数の種 3945・3951"

r4 = lambda v: round_half_up(v, 4)


def av(x):
    """[平均, 1.96×標準誤差]（1日を1つの単位にする）"""
    m, e = mean_ci(x)
    return [r4(m), r4(e)]


def pc(x):
    return av(np.asarray(x) * 100.0)


def span(rows):
    """作り直しの [いちばん小さい値, いちばん大きい値] を列ごとに"""
    R = np.array(rows)
    return [[r4(a), r4(b)] for a, b in zip(R.min(0), R.max(0))]


def q90(x, q=0.9):
    return r4(np.quantile(x, q, method="inverted_cdf"))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1, path


def start():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def second(f, seed, keep=KEEP):
    """B だけに使うゆれ（A と関わりなし）"""
    return wave(np.random.default_rng([seed, 1]).standard_normal(f["wobble"].shape), f["step"], keep)


def two(f, e, true=20, sd=30, same=0.0):
    """返り値：平均どうしの差（B−A、符号つき）、毎回の差の大きさの1日平均、毎回の差が負の割合"""
    a = one_way(f, sd)
    b = (f["main"][:, None] + true + sd * (same * f["wobble"] + np.sqrt(1 - same ** 2) * e)) % 360
    dm = gap(add_arrows(b)[0], add_arrows(a)[0])
    ev = gap(b, a)
    return dm, np.abs(ev).mean(1), (ev < 0).mean(1)


def formula(true=20, sd=30, same=0.0):
    """毎回の差の大きさの平均の式。差が左右対称の山の形で散らばるとき（1回りの端の折り返しは入れない）"""
    s = sd * math.sqrt(2 * (1 - same))
    if s == 0:
        return float(true)
    return s * math.sqrt(2 / math.pi) * math.exp(-true ** 2 / 2 / s ** 2) + true * math.erf(true / s / math.sqrt(2))


def trio(z):
    return [av(z[0]), av(np.abs(z[0])), av(z[1])]


def main():
    out = start()
    f = field()
    e = second(f, ART)
    dm, ev, neg = two(f, e)
    t = trio((dm, ev))
    five = [[z[0].mean(), np.abs(z[0]).mean(), z[1].mean(), (z[1] - z[0]).mean(), (z[1] - np.abs(z[0])).mean()]
            for z in (two(g, second(g, s)) for s, g in ((s, field(s)) for s in range(ART * 100 + 1, ART * 100 + 6)))]
    sp = span(five)
    names = ["1日の平均の向きどうしの差（符号つき）", "同じ差の1日ごとの大きさ", "毎回の差の大きさの平均", "開き（毎回−符号つき）", "開き（毎回−大きさ）"]
    vals = t + [av(ev - dm), av(ev - np.abs(dm))]
    H = ["way", "deg", "plus_minus", "remake_min", "remake_max", "main_in_range"]
    rows = [[n, *v, *s, "中" if s[0] <= v[0] <= s[1] else "外"] for n, v, s in zip(names, vals, sp)]
    wcsv(RES / "two_ways.csv", H, rows)
    out["main"] = [dict(zip(H, r)) for r in rows]
    out["main_more"] = {"signed_p10_p90": [q90(dm, .1), q90(dm)], "every_p10_p90": [q90(ev, .1), q90(ev)],
                        "every_formula": r4(formula()), "reversed_reads_pct": pc(neg), "signed_negative_days_pct": pc(dm < 0),
                        "every_larger_than_size_days_pct": pc(ev > np.abs(dm))}

    st = [["主な場（本当の差20度・ゆれ30度・似方0）", *t, r4(formula())]]
    add = lambda n, z, fm: st.append([n, *trio(z), fm])
    for s in (5, 15, 45, 60):
        add(f"ゆれ{s}度", two(f, e, sd=s), r4(formula(sd=s)))
    for s in (.5, .8, .95):
        add(f"2か所のゆれの似方{s}", two(f, e, same=s), r4(formula(same=s)))
    for s in (0, 10, 40, 60, 90):
        add(f"本当の差{s}度", two(f, e, true=s), r4(formula(true=s)))
    for kp, n in ((30, "30分で薄れる"), (360, "6時間で薄れる")):
        g = field(keep=kp)
        add(n, two(g, second(g, ART, kp)), r4(formula()))
    for sp_, d, n in ((5, 20000, "5分おきに読む（20,000日）"), (2, 5000, "2分おきに読む（5,000日）")):
        g = field(step=sp_, days=d)
        add(n, two(g, second(g, ART)), r4(formula()))
    HS = ["setting", "signed_deg", "signed_plus_minus", "size_deg", "size_plus_minus", "every_deg", "every_plus_minus", "every_formula_deg"]
    wcsv(RES / "settings.csv", HS, [[r[0], *r[1], *r[2], *r[3], r[4]] for r in st])
    out["settings"] = {r[0]: {"signed": r[1], "size": r[2], "every": r[3], "formula": r[4]} for r in st}

    same = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1]
    S = []
    for s in same:
        z = two(f, e, same=s)
        S.append([s, *av(z[0]), av(np.abs(z[0]))[0], *av(z[1]), r4(formula(same=s))])
    HL = ["alike", "signed_deg", "signed_plus_minus", "size_deg", "every_deg", "every_plus_minus", "every_formula_deg"]
    wcsv(DATA / "by_alike.csv", HL, S)
    T = []
    for s in range(0, 181, 10):
        z = two(f, e, true=s)
        T.append([s, *av(gap(z[0] - s) + s), *av(np.abs(z[0])), *av(z[1])])
    wcsv(DATA / "by_true_gap.csv", ["true_deg", "signed_deg", "signed_plus_minus", "size_deg", "size_plus_minus", "every_deg", "every_plus_minus"], T)
    out["by_alike"] = [dict(zip(HL, r)) for r in S]
    out["by_true_gap"] = [dict(zip(["true", "signed", "size", "every"], [r[0], r[1], r[3], r[5]])) for r in T]
    finish("a3951_main.json", out)

    # ---- 図1：1日の例 ----
    day = int(np.argmin(np.abs(dm - dm.mean()) / dm.std() + np.abs(ev - ev.mean()) / ev.std()))
    a = one_way(f, 30)[day]
    b = (f["main"][day] + 20 + 30 * e[day]) % 360
    ma = add_arrows(a[None])[0][0]
    hr = np.arange(144) / 6
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    axes[0].plot(hr, gap(a, ma), color=BLUE, lw=1.6, label="A の向き")
    axes[0].plot(hr, gap(b, ma), color=INK, lw=1.6, ls="--", label="B の向き")
    axes[0].axhline(0, color=GREEN, lw=1.4)
    axes[0].axhline(dm[day], color=GREEN, lw=1.4, ls="--", label=f"1日の平均の向き（差 {r1(dm[day])}度）")
    axes[0].set_ylabel("A の平均からの差（度）")
    axes[0].set_ylim(-110, 140)
    axes[0].legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center")
    axes[1].fill_between(hr, np.abs(gap(b, a)), color=PURPLE, alpha=.35, lw=0, label="その時の差の大きさ")
    axes[1].axhline(ev[day], color=PURPLE, lw=2, label=f"その1日の平均 {r1(ev[day])}度")
    axes[1].set_ylabel("差の大きさ（度）")
    axes[1].set_ylim(0, 150)
    axes[1].set_xlim(0, 24)
    axes[1].set_xticks(range(0, 25, 4))
    axes[1].set_xlabel("時刻（時）")
    axes[1].legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center")
    fig.suptitle("1日の例：平均の向きどうしの差と、毎回の差", y=.95)
    save(fig, "a3951_one_day.png", SRC + "。描いた日：2つの出し方の値が、どちらも2万日の平均に近い日", y=.02)

    # ---- 図2：1日ずつの散らばり ----
    ed = np.arange(-60, 101, 2.5)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    H1, H2 = (np.histogram(v, ed)[0] / len(v) * 100 for v in (dm, ev))
    wcsv(DATA / "per_day_histogram.csv", ["from_deg", "to_deg", "signed_pct", "every_pct"], [[ed[i], ed[i + 1], r4(H1[i]), r4(H2[i])] for i in range(len(H1))])
    ax.stairs(H1, ed, color=GREEN, fill=True, alpha=.45, label="平均の向きどうしの差（符号つき）")
    ax.stairs(H2, ed, color=PURPLE, fill=True, alpha=.45, label="毎回の差の大きさの平均")
    ax.axvline(20, color=INK, ls=":", lw=1.2)
    ax.text(19, H2.max() * 1.05, "本当の差 20度", fontsize=9.5, ha="right")
    ax.set_ylim(0, H2.max() * 1.35)
    ax.set_xlim(-50, 90)
    ax.set_xlabel("1日ごとに出した差（度）")
    ax.set_ylabel("日の割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("毎回の差は20度より大きい側に寄る")
    save(fig, "a3951_per_day.png", SRC + "。20,000日、2.5度刻み")

    # ---- 図3：似方と、本当の差 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    S_ = np.array(S)
    T_ = np.array(T)
    k = T_[:, 0] <= 120
    axes[0].plot(S_[:, 0], S_[:, 1], "o-", color=GREEN, ms=4)
    axes[0].plot(S_[:, 0], S_[:, 4], "o-", color=PURPLE, ms=4)
    axes[0].plot(S_[:, 0], S_[:, 6], ":", color=INK)
    axes[0].set_xlabel("2か所のゆれの似方（1で同じゆれ）")
    axes[0].set_ylim(0, 45)
    axes[0].set_title("2か所のゆれが似るほど近づく（本当の差20度）", fontsize=11.5)
    axes[1].plot(T_[k, 0], T_[k, 1], "o-", color=GREEN, ms=4, label="平均の向きどうしの差（符号つき）")
    axes[1].plot(T_[k, 0], T_[k, 5], "o-", color=PURPLE, ms=4, label="毎回の差の大きさの平均")
    axes[1].plot(T_[k, 0], [formula(true=v) for v in T_[k, 0]], ":", color=INK, label="毎回の差の式")
    axes[1].set_xlabel("本当の差（度）")
    axes[1].set_ylim(-5, 130)
    axes[1].set_xticks(range(0, 121, 20))
    axes[1].set_title("差が大きいほど近づき、90度を超えると逆（似方0）", fontsize=11.5)
    for ax in axes:
        ax.set_ylabel("出した差（度）")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.07))
    fig.tight_layout()
    save(fig, "a3951_when_it_closes.png", SRC + "。どちらの場所もゆれ30度、20,000日", y=-.08)


r1 = lambda v: f"{round_half_up(v, 1):.1f}"

if __name__ == "__main__":
    main()
