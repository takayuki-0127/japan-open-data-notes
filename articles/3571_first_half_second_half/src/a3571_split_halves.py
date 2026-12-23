"""3571 80回の記録を前半と後半に分けて別々に探すと、前後の答えが合う割合は何%で、合った答えの何%が違う周期か（周期探し）

共通の場（場の種3561）の乱数で、前半50日と後半50日に40回ずつの記録を作る。周期のある記録とない記録、
ばらばらの時刻と毎晩同じ時刻のそれぞれで、前後の答えが合う割合と、合った答えが違う周期である割合を数える。
"""
import csv, json, time
from common import *

REMAKE = [356101, 356102, 356103, 356104, 356105]    # 場を作り直す5通りの種
LONG, FINE = trial_freq(329), trial_freq(1599, .001)  # 周期1.5日からだけ試す・刻みを半分にする
CASES = [("主な置き方", {}), ("本当の周期2.3日", dict(period=2.3)), ("本当の周期7.3日", dict(period=7.3)), ("振れ0.7", dict(amp=.7)), ("振れ1.5", dict(amp=1.5)),
         ("合うとみなす幅1%", dict(tol=.01)), ("合うとみなす幅5%", dict(tol=.05)), ("正しいとみなす幅5%", dict(right=.05)), ("試す周期を1.5日から", dict(freq=LONG)), ("試す刻みを半分", dict(freq=FINE))]
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561）"


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r.values()])


def flat(d):
    """3つ並んだ値（値・幅の下・幅の上）を csv の列に開く"""
    out = {}
    for k, v in d.items():
        out |= {f"{k}{s}": x for s, x in zip(("", "_low", "_high"), v)} if isinstance(v, list) else {k: v}
    return out


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def naive(t, y):
    """別の作り：1つの周期ずつ、最小二乗の関数で当てはめる"""
    best = (-1, 0.)
    for f in trial_freq():
        X = np.stack([np.ones(len(t)), np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], 1)
        r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; v = 1 - (r @ r) / ((y - y.mean()) ** 2).sum()
        if v > best[0]:
            best = (v, 1 / f)
    return best[1]


def halves(d, n=80, night=False, amp=AMP, period=PERIOD, trend=0.):
    """前半50日と後半50日に n÷2 回ずつの記録。trend は100日で上がる大きさ"""
    h = n // 2
    if night:
        o = np.take_along_axis(d["night"], np.argsort(d["night"] >= 50, 1, kind="stable"), 1)      # 並べかえの順のまま、0〜49日目を先に集める
        t = np.concatenate([o[:, :h], o[:, 50:50 + h]], 1) + (2 * d["shift"][:, :n] - 1) * NIGHT_MIN / 1440
    else:
        t = 50 * d["u"][:, :n] + 50 * (np.arange(n) >= h)
    return t, values(t, d, period, amp) + trend * t / 100


def found(d, freq=None, whole=True, **kw):
    """前半・後半・まとめて、それぞれ選んだ周期"""
    t, y = halves(d, **kw); h = t.shape[1] // 2
    return search(t[:, :h], y[:, :h], freq)[0], search(t[:, h:], y[:, h:], freq)[0], search(t, y, freq)[0] if whole else None


p, q = lambda a: list(pct_band(a)), lambda a, b: list(diff_band(a, b))


def judge(f, period=PERIOD, tol=TOL, right=TOL):
    """合う＝2つの周期の差が長いほうの tol 以内。違う＝合ったが、前後のどちらかが本当の周期の right 以内にない"""
    a, b, w = f; agree = np.abs(a - b) <= tol * np.maximum(a, b); good = near(a, period, right) & near(b, period, right); n = int(agree.sum()); k = int((agree & ~good).sum())
    v = 100 * (~good[agree]).astype(float); m = float(v.mean()) if n else 0.; s = 1.96 * float(v.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.
    out = dict(agree=p(agree), agree_count=n, wrong_count=k, wrong_of_agree=[m, m - s, m + s], agree_right=p(agree & good), agree_wrong=p(agree & ~good))
    if w is not None:
        out["whole_right"] = p(near(w, period, right))
    return out, agree


def compare(d, tol=TOL, right=TOL, period=PERIOD, whole=("cycle", "night_cycle"), night=True, **kw):
    """周期あり・なし（ばらばら）と、毎晩の周期あり・なし。whole に入れた記録は、まとめて探した答えも出す"""
    out, ok = {}, {}
    for k, a in (("cycle", {}), ("none", dict(amp=0.)), ("night_cycle", dict(night=True)), ("night_none", dict(night=True, amp=0.))):
        if night or k in ("cycle", "none"):
            out[k], ok[k] = judge(found(d, whole=k in whole, **{"period": period, **kw, **a}), period, tol, right)
    out["cycle_minus_none"] = q(ok["cycle"], ok["none"])
    if night:
        out["night_cycle_minus_none"] = q(ok["night_cycle"], ok["night_none"])
    return out


def row(name, c):
    r = dict(name=name)
    for k in ("cycle", "none", "night_cycle", "night_none"):
        if k in c:
            r |= {f"{k}_agree": c[k]["agree"], f"{k}_agree_count": c[k]["agree_count"]}
            if "cycle" in k:
                r |= {f"{k}_wrong_of_agree": c[k]["wrong_of_agree"], f"{k}_wrong_count": c[k]["wrong_count"]}
            if "whole_right" in c[k]:
                r[f"{k}_whole_right"] = c[k]["whole_right"]
    return r


def main():
    out = {"field_check": check()}; d = draws(); m = compare(d); cases = [(k, compare(d, whole=(), **kw) if kw else m) for k, kw in CASES]; out["main"] = m
    nights, rand = found(d, night=True), found(d)
    g = judge(nights)[1]; al = look_alikes(); s = [near(nights[0], x) & near(nights[1], x) & g for x in [PERIOD] + al]
    out["night_agreed_periods"] = {"count": int(g.sum()), "3.7日": int(s[0].sum()), "1.3704日": int(s[1].sum()), "0.7872日": int(s[2].sum()), "ほか": int((g & ~np.any(s, 0)).sum())}
    out["night_agreed_periods_pct"] = {k: 100 * v / int(g.sum()) for k, v in out["night_agreed_periods"].items() if k != "count"}
    g2 = judge(rand)[1]; split = near(rand[2]) & ~g2; out["random_not_agree"] = {"pct": p(~g2), "whole_right_among_not_agree_pct": float(100 * split.sum() / (~g2).sum()), "one_half_right_pct": float(100 * ((near(rand[0]) | near(rand[1])) & ~g2).sum() / (~g2).sum())}
    counts = [dict(records=n, **{k: v for k, v in row("", compare(d, n=n, whole=("cycle",), night=False) if n != 80 else m).items() if k != "name" and "night" not in k}) for n in (40, 60, 80, 120, 160)]
    night_counts = []
    for n in (40, 60, 80, 100):                                  # 毎晩では、前半・後半とも50回までしか記録できない
        r = judge(found(d, night=True, n=n, whole=False))[0] if n != 80 else m["night_cycle"]; night_counts.append(dict(records=n, agree=r["agree"], agree_count=r["agree_count"], wrong_of_agree=r["wrong_of_agree"], wrong_count=r["wrong_count"]))
    trends = [dict(trend=x, agree=judge(found(d, amp=0., trend=x, whole=False))[0]["agree"]) for x in (0., 1., 2., 3., 4.)]
    out.update(counts=counts, night_counts=night_counts, trends=trends, cases=[row(k, c) for k, c in cases])
    rows = []
    for sd in REMAKE:
        c = compare(draws(sd), whole=("cycle",)); rows.append(dict(seed=sd, **{k: c[k]["agree"][0] for k in ("cycle", "none", "night_cycle", "night_none")}, cycle_minus_none=c["cycle_minus_none"][0], night_cycle_minus_none=c["night_cycle_minus_none"][0],
                    wrong=c["cycle"]["wrong_of_agree"][0], night_wrong=c["night_cycle"]["wrong_of_agree"][0], whole=c["cycle"]["whole_right"][0]))
    out["remake"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    t, y = halves(d, night=True); out["naive_first10_equal"] = [[naive(t[i, :40], y[i, :40]), naive(t[i, 40:], y[i, 40:])] for i in range(10)] == [[float(a), float(b)] for a, b in zip(nights[0][:10], nights[1][:10])]
    out["days_check"] = bool((t[:, :40].max() < 50) and (t[:, 40:].min() > 49))
    with open(RES / "a3571_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    drop = lambda r: {k: v for k, v in r.items() if "whole" not in k}
    write_csv(RES / "cases.csv", [flat(drop(r)) for r in out["cases"]]); write_csv(DATA / "by_records_night.csv", [flat(r) for r in night_counts]); write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "by_records.csv", [flat(r) for r in counts]); write_csv(DATA / "slow_rise.csv", [flat(r) for r in trends])
    write_csv(DATA / "found_periods.csv", [dict(run=i + 1, random_first=float(rand[0][i]), random_second=float(rand[1][i]), night_first=float(nights[0][i]), night_second=float(nights[1][i])) for i in range(RUNS)])

    # 図1：合う割合と、その中の違う周期
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); keys = ("cycle", "night_cycle", "none", "night_none")
    for i, (k, c) in enumerate(zip(keys, (BLUE, ORANGE, PURPLE, PURPLE))):
        v = m[k]
        if i < 2:
            a, b = v["agree_right"][0], v["agree_wrong"][0]; ax.bar(i, a, .58, color=c, label=("ばらばらの時刻：合って、正しい周期", "毎晩同じ時刻：合って、正しい周期")[i]); ax.bar(i, b, .58, bottom=a, color=BROWN, label="合ったが、違う周期" if i == 0 else None)
            tx = f"合う {round_half_up(v['agree'][0], 3):g}%\n（その{round_half_up(v['wrong_of_agree'][0], 4):g}%が違う周期）"
        else:
            ax.bar(i, v["agree"][0], .58, color=c if i == 2 else "white", edgecolor=c, lw=2, label=("周期のない記録・ばらばら", "周期のない記録・毎晩")[i - 2]); tx = f"合う {round_half_up(v['agree'][0], 3):g}%"
        ax.text(i, v["agree"][0] + 1.5, tx, ha="center", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["周期あり\nばらばらの時刻", "周期あり\n毎晩同じ時刻", "周期なし\nばらばらの時刻", "周期なし\n毎晩同じ時刻"]); ax.set_ylim(0, 74); ax.set_ylabel("前半と後半の答えが合う割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("前後の答えが合っても、毎晩同じ時刻の記録ではほとんどが違う周期", fontsize=12.5)
    save(fig, "a3571_agree_but_wrong.png", SRC + "。4,000通り、前半50日と後半50日に40回ずつ、振れとばらつきは1：1、本当の周期3.7日")

    # 図2：前半の答えと後半の答え
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2), sharey=True)
    for ax, f, c, title in ((axes[0], rand, BLUE, "ばらばらの時刻"), (axes[1], nights, ORANGE, "毎晩同じ時刻（前後10分）")):
        ax.scatter(f[0], f[1], s=9, color=c, alpha=.18, lw=0, label="記録のまとまり1つ")
        for x, mk, lb in ((PERIOD, "o", "本当の周期3.7日"), (al[0], "s", "1.3704日"), (al[1], "D", "0.7872日")):
            ax.scatter([x], [x], marker=mk, s=150, facecolor="none", edgecolor=INK, lw=1.4, label=lb)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(.58, 110); ax.set_ylim(.58, 110); tk = [.7, 1, 2, 3.7, 10, 30, 100]
        ax.set_xticks(tk); ax.set_yticks(tk); ax.set_xticklabels([f"{x:g}" for x in tk]); ax.set_yticklabels([f"{x:g}" for x in tk]); ax.minorticks_off(); ax.set_xlabel("前半で選んだ周期（日）"); ax.set_title(title, fontsize=11.5)
        lg = ax.legend(frameon=False, fontsize=9, loc="upper left")
        for hd in lg.legend_handles:
            hd.set_alpha(1); hd.set_sizes([40])
    axes[0].set_ylabel("後半で選んだ周期（日）"); fig.suptitle("前半と後半がそろって同じ所に集まるが、毎晩では3.7日ではない所", fontsize=12.5); fig.tight_layout()
    save(fig, "a3571_first_vs_second.png", SRC + "。4,000通り、目もりは倍々の間隔。集まりの濃い所ほど、まとまりが多い")

    # 図3：回数と、ゆっくり上がる値
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5)); ax = axes[0]; x = [r["records"] for r in counts]
    ax.plot(x, [r["cycle_whole_right"][0] for r in counts], color=BLUE, ls="--", marker="o", mfc="white", lw=1.8, label="分けずに探して正しい（ばらばら）"); ax.plot(x, [r["cycle_agree"][0] for r in counts], color=BLUE, marker="o", lw=2, label="前後が合う（周期あり・ばらばら）")

    ax.plot(x, [r["none_agree"][0] for r in counts], color=PURPLE, marker="o", lw=2, label="前後が合う（周期なし・ばらばら）"); ax.set_ylim(-2, 142); ax.set_yticks(range(0, 101, 20)); ax.set_xticks(x); ax.set_xlabel("前半と後半を合わせた記録の回数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("回数を増やす", fontsize=11.5)
    ax = axes[1]
    for i, r in enumerate(trends):
        ax.bar(i, r["agree"][0], .6, color=PURPLE if i < len(trends) - 1 else BROWN, label={0: "周期のない記録", len(trends) - 1: "上がり方が大きいとき（逆の例）"}.get(i)); ax.text(i, r["agree"][0] + .4, f"{round_half_up(r['agree'][0], 3):g}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(trends))); ax.set_xticklabels([f"{r['trend']:g}" for r in trends]); ax.set_ylim(0, 18); ax.set_xlabel("100日で値が上がる大きさ（ばらつきを1として）"); ax.set_ylabel("前後の答えが合う割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("周期がなく、値がゆっくり上がる記録", fontsize=11.5); fig.tight_layout()
    save(fig, "a3571_records_and_rise.png", SRC + "。4,000通り。左右で縦の目もりが違う")


if __name__ == "__main__":
    t0 = time.process_time(); main(); print("CPU", round(time.process_time() - t0, 1), "秒")
