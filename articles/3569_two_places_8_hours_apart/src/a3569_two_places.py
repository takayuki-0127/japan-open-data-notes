"""3569 1か所で毎晩同じ時刻に40回記録するのと、8時間ずれた2か所で20回ずつ記録するのとで、正しい周期を選べる割合は何ポイント違うか（周期探し）

共通の場（場の種3561）の記録する日の始めの20日を1か所目、次の20日を2か所目の記録とし、2か所目の時刻だけを8時間あとにする。
2か所の値の土台（真ん中の高さ）がずれている記録と、場所ごとに平均をそろえてから探した値も出す。
"""
import csv, json, time
from common import *

REMAKE = [356101, 356102, 356103, 356104, 356105]    # 場を作り直す5通りの種
LONG, FINE = trial_freq(329), trial_freq(1599, .001)  # 周期1.5日からだけ試す・刻みを半分にする
CASES = [("主な置き方", {}), ("本当の周期2.3日", dict(period=2.3)), ("本当の周期7.3日", dict(period=7.3)), ("振れ0.7", dict(amp=.7)), ("振れ1.5", dict(amp=1.5)),
         ("正しいとみなす幅1%", dict(tol=.01)), ("正しいとみなす幅5%", dict(tol=.05)), ("試す周期を1.5日から", dict(freq=LONG)), ("試す刻みを半分", dict(freq=FINE))]
HOURS, GAPS = (1, 2, 4, 6, 8, 10, 12), (0., .5, 1., 1.5, 2., 3.)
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


def one_place(d, minutes=NIGHT_MIN, period=PERIOD, amp=AMP, freq=None):
    """1か所で40回記録して選んだ周期"""
    t = times_nightly(d, minutes=minutes)
    return search(t, values(t, d, period, amp), freq)[0]


def two_places(d, hours=8, gap=0., level=False, same_nights=False, second=20, period=PERIOD, amp=AMP, freq=None, give=False):
    """40回のうち終わりの second 回を、hours 時間あとの2か所目にする。gap は2か所目の土台のずれ、level は場所ごとに平均をそろえる"""
    j = (2 * d["shift"][:, :RECORDS] - 1) * NIGHT_MIN / 1440; night = d["night"][:, :RECORDS]
    if same_nights:
        night = np.concatenate([night[:, :20], night[:, :20]], 1)
    b = np.arange(RECORDS) >= RECORDS - second
    t = night + j + b * hours / 24; y = values(t, d, period, amp) + gap * b
    if level:
        y = y - np.where(b, y[:, b].mean(1, keepdims=True), y[:, ~b].mean(1, keepdims=True))
    return (t, y) if give else search(t, y, freq)[0]


def compare(d, period=PERIOD, amp=AMP, tol=TOL, freq=None):
    kw = dict(period=period, amp=amp, freq=freq); ok = lambda f: near(f, period, tol)
    one, two = ok(one_place(d, **kw)), ok(two_places(d, **kw)); tr = times_random(d); r = ok(search(tr, values(tr, d, period, amp), freq)[0])
    g, lv = ok(two_places(d, gap=3., **kw)), ok(two_places(d, gap=3., level=True, **kw))
    p = lambda a: list(pct_band(a)); q = lambda a, b: list(diff_band(a, b))
    return dict(one=p(one), two=p(two), two_minus_one=q(two, one), random=p(r), two_minus_random=q(two, r), gap3=p(g), gap3_minus_one=q(g, one), gap3_level=p(lv), gap3_level_minus_one=q(lv, one))


def exact(d):
    """前後のずれが0分の1か所：いちばん合う周期と同点になる周期を、試した800通りから全部並べ、その中からでたらめに1つ選ぶときに
    正しくなる見込み（%）。同点のどれが計算機の端数で先に選ばれても、この値は変わらない"""
    w, g = trial_freq(), 1 / one_place(d, minutes=0); away = lambda x: np.abs(x - np.round(x))
    tie = np.abs(away(w)[None] - away(g)[:, None]) < 1e-7; v = (tie * near(1 / w)).sum(1) / tie.sum(1)
    return {"right_in_tie": float(100 * (v > 0).mean()), "random_pick": float(100 * v.mean())}


def share(f):
    """選んだ周期の内わけ（%）"""
    s = {"3.7日": near(f), "1.3704日": near(f, look_alikes()[0]), "0.7872日": near(f, look_alikes()[1]), "1日の2%以内": near(f, 1.)}
    s["ほか"] = ~np.any(list(s.values()), 0)
    return {k: list(pct_band(v)) for k, v in s.items()}


def naive(t, y):
    """別の作り：1つの周期ずつ、最小二乗の関数で当てはめる"""
    best = (-1, 0.)
    for f in trial_freq():
        X = np.stack([np.ones(len(t)), np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], 1)
        r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]; v = 1 - (r @ r) / ((y - y.mean()) ** 2).sum()
        if v > best[0]:
            best = (v, 1 / f)
    return best[1]


def main():
    out = {"field_check": check()}; d = draws(); one = near(one_place(d)); p = lambda a: list(pct_band(a)); q = lambda a, b=one: list(diff_band(a, b))
    cases = [dict(name=k, **compare(d, **kw)) for k, kw in CASES]; out["main"] = {k: v for k, v in cases[0].items() if k != "name"}; out["cases"] = cases
    e = exact(d); e["two_minus_random_pick"] = out["main"]["two"][0] - e["random_pick"]; out["exact_same_time"] = e
    f2, f3 = two_places(d), two_places(d, gap=3.); out["share"] = {"one": share(one_place(d)), "two": share(f2), "two_gap3": share(f3)}
    hours = []
    for h in HOURS:
        a, b = near(two_places(d, h)), near(two_places(d, h, period=2.3), 2.3); hours.append(dict(hours=h, right=p(a), minus_one=q(a), right_period23=p(b)))
    gaps = []
    for g in GAPS:
        a, b = near(two_places(d, gap=g)), near(two_places(d, gap=g, level=True)); gaps.append(dict(gap=g, right=p(a), minus_one=q(a), leveled=p(b), leveled_minus_one=q(b)))
    second = []
    for k in (0, 2, 4, 8, 12, 20):
        a = near(two_places(d, second=k)) if k else one; second.append(dict(second=k, right=p(a), minus_one=q(a)))
    a = near(two_places(d, same_nights=True)); out["same_nights"] = dict(right=p(a), minus_one=q(a))
    out.update(hours=hours, gaps=gaps, second_place_records=second)
    rows = []
    for s in REMAKE:
        x = draws(s); c = compare(x); c = {k: v[0] for k, v in c.items()}; c["random_pick"] = exact(x)["random_pick"]; c["two_minus_random_pick"] = c["two"] - c["random_pick"]; rows.append(dict(seed=s, **c))
    out["remake"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    t, y = two_places(d, give=True); out["naive_first20_equal"] = [naive(t[i], y[i]) for i in range(20)] == f2[:20].tolist()
    with open(RES / "a3569_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", [flat(c) for c in cases]); write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "by_hours.csv", [flat(r) for r in hours]); write_csv(DATA / "by_level_gap.csv", [flat(r) for r in gaps]); write_csv(DATA / "by_second_place.csv", [flat(r) for r in second])

    # 図1：1か所と2か所、土台のずれ
    m = out["main"]; fig, ax = plt.subplots(figsize=(9.4, 4.7))
    bars = [("one", "1か所で40回", dict(color=ORANGE)), ("two", "2か所で20回ずつ\n（8時間ずれ）", dict(color=GREEN)), ("gap3", "2か所・土台が3ずれ\nそのまま探す", dict(color=BROWN)),
            ("gap3_level", "2か所・土台が3ずれ\n平均をそろえて探す", dict(color="white", edgecolor=GREEN, lw=2)), ("random", "ばらばらの時刻に\n40回", dict(color=BLUE))]
    leg = ["毎晩同じ時刻（前後10分）・1か所", "2か所", "2か所で土台がずれたまま（逆の例）", "2か所で平均をそろえたあと", "ばらばらの時刻"]
    for i, ((k, _, st), lb) in enumerate(zip(bars, leg)):
        v = m[k]; ax.bar(i, v[0], .6, label=lb, **st); ax.errorbar([i], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.text(i, v[0] + 2.5, f"{round_half_up(v[0], 3):g}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([b[1] for b in bars], fontsize=9.5); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("正しい周期を選べた割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left"); ax.set_title("2か所に分けると上がるが、土台がずれたままだと1か所より低い", fontsize=12.5)
    save(fig, "a3569_one_two_gap.png", SRC + "。4,000通り、本当の周期3.7日、振れとばらつきは1：1。細い線は幅")

    # 図2：土台のずれ
    fig, ax = plt.subplots(figsize=(8.6, 4.5)); x = [g["gap"] for g in gaps]
    ax.plot(x, [g["right"][0] for g in gaps], color=GREEN, marker="o", lw=2, label="2か所：そのまま探す"); ax.plot(x, [g["leveled"][0] for g in gaps], color=GREEN, marker="o", mfc="white", lw=2, ls="--", label="2か所：場所ごとに平均をそろえて探す")
    ax.axhline(m["one"][0], color=ORANGE, lw=1.8, label="1か所で40回")
    for g in gaps:
        if g["gap"] in (0, 1, 2, 3):
            dx, dy = {0: (.04, 4), 3: (.05, 6.5)}.get(g["gap"], (.05, 2.2)); ax.text(g["gap"] + dx, g["right"][0] + dy, f"{round_half_up(g['right'][0], 3):g}", fontsize=9.5)
    ax.set_xlim(-.1, 3.3); ax.set_ylim(-2, 104); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("2か所の値の土台のずれ（波の振れを1とした大きさ）"); ax.set_ylabel("正しい周期を選べた割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("土台のずれが振れの2〜3倍になると、2か所に分けた良さは消える", fontsize=12)
    save(fig, "a3569_level_gap.png", SRC + "。4,000通り、2か所の時刻のずれは8時間")

    # 図3：何時間ずらすか・2か所目の回数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); ax = axes[0]
    ax.plot(HOURS, [h["right"][0] for h in hours], color=GREEN, marker="o", lw=2, label="本当の周期3.7日"); ax.plot(HOURS, [h["right_period23"][0] for h in hours], color=BROWN, marker="s", lw=2, ls="--", label="本当の周期2.3日（逆の例）")
    ax.axhline(m["one"][0], color=ORANGE, lw=1.8, label="1か所で40回（3.7日）"); ax.set_xticks(HOURS); ax.set_xlabel("2か所の時刻のずれ（時間）"); ax.set_ylabel("正しい周期を選べた割合（%）"); ax.set_title("何時間ずらすか（20回ずつ）", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1]
    for i, r in enumerate(second):
        ax.bar(i, r["right"][0], .6, color=GREEN if r["second"] else ORANGE, label={0: "1か所だけ", 2: "2か所"}.get(r["second"])); ax.text(i, r["right"][0] + 2, f"{round_half_up(r['right'][0], 3):g}", ha="center", fontsize=9.5)
    ax.set_xticks(range(len(second))); ax.set_xticklabels([r["second"] for r in second]); ax.set_xlabel("40回のうち、8時間ずれた2か所目の回数"); ax.set_title("2か所目を何回にするか", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); fig.tight_layout()
    save(fig, "a3569_hours_and_count.png", SRC + "。4,000通り、土台のずれなし")
    return out


if __name__ == "__main__":
    t0 = time.process_time(); main(); print("CPU", round(time.process_time() - t0, 1), "秒")
