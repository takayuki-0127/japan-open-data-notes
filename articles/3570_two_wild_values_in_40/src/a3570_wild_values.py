"""3570 40回の記録に大きく外れた値が2回まざると、正しい周期を選べる割合は何ポイント下がるか（周期探し）

共通の場（場の種3561）のばらばらの時刻の記録の、始めの2回に、ばらつきの10倍を足すか引く（向きは場面の種3570で半々に決める）。
外れた値を真ん中の値に置きかえてから探した値も出す。
"""
import csv, json, time
from common import *

REMAKE = [356101, 356102, 356103, 356104, 356105]    # 場を作り直す5通りの種
LONG, FINE = trial_freq(329), trial_freq(1599, .001)  # 周期1.5日からだけ試す・刻みを半分にする
CASES = [("主な置き方", {}), ("本当の周期2.3日", dict(period=2.3)), ("本当の周期7.3日", dict(period=7.3)), ("振れ0.7", dict(amp=.7)), ("振れ1.5", dict(amp=1.5)),
         ("正しいとみなす幅1%", dict(tol=.01)), ("正しいとみなす幅5%", dict(tol=.05)), ("試す周期を1.5日から", dict(freq=LONG)), ("試す刻みを半分", dict(freq=FINE))]
SRC = "出典：作成者が置いた架空の記録（乱数の種 3561、外れた値の向き 3570）"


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


def signs(seed=3570):
    """外れた値の向き（足すか引くか、半々）"""
    return np.where(np.random.default_rng([seed, 0]).random((RUNS, 5)) < .5, -1., 1.)


def spoil(d, sg, n=RECORDS, size=10., count=2, one_way=False, night=False, period=PERIOD, amp=AMP):
    """始めの count 回に、ばらつきの size 倍を足すか引いた記録"""
    t = times_nightly(d, n) if night else times_random(d, n); y = values(t, d, period, amp).copy()
    if count:
        y[:, :count] += size * (sg[:, :1] if one_way else sg[:, :count])
    return t, y


def fix(y, how, times=5):
    """真ん中の値からの離れが、離れの真ん中の値の times 倍を超える値を、真ん中の値に置きかえる（mid）か、times 倍の所に丸める（clip）"""
    med = np.median(y, 1, keepdims=True); w = times * np.median(np.abs(y - med), 1, keepdims=True)
    return np.clip(y, med - w, med + w) if how == "clip" else np.where(np.abs(y - med) > w, med, y)


def ok(d, sg, how=None, tol=TOL, freq=None, times=5, **kw):
    t, y = spoil(d, sg, **kw); y = fix(y, how, times) if how else y
    return near(search(t, y, freq)[0], kw.get("period", PERIOD), tol)


p, q = lambda a: list(pct_band(a)), lambda a, b: list(diff_band(a, b))


def compare(d, sg, count=2, **kw):
    """外れた値なし・あり・置きかえたあとと、その差"""
    a, b, c = ok(d, sg, count=0, **kw), ok(d, sg, count=count, **kw), ok(d, sg, "mid", count=count, **kw)
    return dict(clean=p(a), wild=p(b), down=q(a, b), fixed=p(c), fixed_down=q(a, c), wild_only=float(100 * (b & ~a).mean()))


def main():
    out = {"field_check": check()}; d, sg = draws(), signs()
    cases = [dict(name=k, **compare(d, sg, **kw)) for k, kw in CASES]; main_ = cases[0]; out["main"] = {k: v for k, v in main_.items() if k != "name"}
    clean = ok(d, sg, count=0)
    sizes = []
    for s in (0, 1, 2, 3, 5, 10, 20):
        a, c = ok(d, sg, size=s), ok(d, sg, "mid", size=s); sizes.append(dict(size=s, wild=p(a), down=q(clean, a), fixed=p(c), fixed_down=q(clean, c)))
    counts = []
    for m in (0, 1, 2, 3, 4):
        a, c = ok(d, sg, count=m), ok(d, sg, "mid", count=m); counts.append(dict(count=m, wild=p(a), down=q(clean, a), fixed=p(c), fixed_down=q(clean, c)))
    a = ok(d, sg, one_way=True); out["same_way"] = dict(wild=p(a), down=q(clean, a))
    a = ok(d, sg, "clip"); out["clip"] = dict(fixed=p(a), fixed_down=q(clean, a))
    a = ok(d, sg, "mid", count=0); out["fix_without_wild"] = dict(fixed=p(a), fixed_down=q(clean, a))
    # 置きかえた値の内わけ
    out["replaced"] = []
    for amp in (1., 1.5, 3.):
        y = spoil(d, sg, amp=amp)[1]; r = fix(y, "mid") != y
        out["replaced"].append(dict(amp=amp, wild_replaced_pct=float(100 * r[:, :2].mean()), others_replaced_pct=float(100 * r[:, 2:].mean()), others_per_record=float(r[:, 2:].sum(1).mean())))
    lines = []
    for k in (3, 4, 5, 7, 10):
        a, b = ok(d, sg, "mid", times=k), ok(d, sg, "mid", times=k, amp=3.); lines.append(dict(times=k, fixed=p(a), fixed_down=q(clean, a), fixed_amp3=p(b)))
    out.update(sizes=sizes, counts=counts, line_place=lines)
    more = [dict(name=k, **compare(d, sg, **kw)) for k, kw in (("20回に1回", dict(n=20, count=1)), ("40回に2回", {}), ("100回に5回", dict(n=100, count=5)), ("振れ3", dict(amp=3.)),
            ("毎晩同じ時刻の40回", dict(night=True)), ("毎晩同じ時刻・試す周期を1.5日から", dict(night=True, freq=LONG)))]
    out["cases"] = cases + [r for r in more if r["name"] != "40回に2回"]; out["records"] = [more[0], more[1], more[2]]
    down = [("大きさ", r["size"], r["down"]) for r in sizes if r["size"]] + [("外れた値の数", r["count"], r["down"]) for r in counts if r["count"]] + [("置き方", r["name"], r["down"]) for r in out["cases"]] + [("向き", "2回とも同じ", out["same_way"]["down"])]
    out["down_all"] = {"placements": len(down), "smallest": min(v[0] for *_, v in down), "smallest_name": [f"{a} {b}" for a, b, v in down if v[0] == min(w[0] for *_, w in down)], "up": int(sum(v[0] < 0 for *_, v in down)), "band_with_zero": [f"{a} {b}" for a, b, v in down if v[1] <= 0 <= v[2]]}
    rows = []
    for s in REMAKE:
        x, g = draws(s), signs(s + 100); c = {k: v[0] for k, v in compare(x, g).items() if isinstance(v, list)}; o = ok(x, g, count=0); u = ok(x, g, count=1); z = ok(x, g, "clip")
        rows.append(dict(seed=s, **c, one_wild=p(u)[0], one_down=q(o, u)[0], clip=p(z)[0]))
    out["remake"] = {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0] if k != "seed"}
    # 別の作りとの照らし合わせ（始めの20のまとまり）
    t, y = spoil(d, sg); f = search(t, y)[0]; out["naive_first20_equal"] = [naive(t[i], y[i]) for i in range(20)] == f[:20].tolist()
    f0 = search(*spoil(d, sg, count=0))[0]; f2 = search(t, fix(y, "mid"))[0]; out["example"] = {"clean": float(f0[0]), "wild": float(f[0]), "fixed": float(f2[0])}
    with open(RES / "a3570_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", [flat(c) for c in out["cases"]]); write_csv(RES / "remake.csv", rows)
    write_csv(DATA / "by_size.csv", [flat(r) for r in sizes]); write_csv(DATA / "by_count.csv", [flat(r) for r in counts])
    write_csv(DATA / "example_record.csv", [dict(record=i + 1, day=float(t[0, i]), value=float(y[0, i]), fixed=float(fix(y, "mid")[0, i]), wild=int(i < 2)) for i in range(RECORDS)])

    WILD, FIXED = dict(color=BLUE, alpha=.45, hatch="//", edgecolor=BLUE), dict(color="white", edgecolor=BLUE, lw=2)
    def bar(ax, x, v, w=.6, label=None, **st):
        ax.bar(x, v[0], w, label=label, **st); ax.errorbar([x], [v[0]], [[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3); ax.text(x, v[0] + 2.5, f"{round_half_up(v[0], 3):g}", ha="center", fontsize=9.5)
    # 図1：主な比べ
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.8, 4.6)); one = counts[1]["wild"]
    bar(ax, 0, m["clean"], label="外れた値なし", color=BLUE); bar(ax, 1, one, label="外れた値あり", **WILD); bar(ax, 2, m["wild"], **WILD); bar(ax, 3, m["fixed"], label="外れた値を真ん中の値に置きかえたあと", **FIXED)
    ax.set_xticks(range(4)); ax.set_xticklabels(["なし", "40回に1回", "40回に2回", "40回に2回\n置きかえたあと"]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("正しい周期を選べた割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=3)
    ax.set_title("大きく外れた値が2回まざると、正しい周期を選べる割合は大きく下がる", fontsize=12.5)
    save(fig, "a3570_one_two_wild.png", SRC + "。4,000通り、ばらばらの時刻に40回、振れとばらつきは1：1、外れの大きさはばらつきの10倍。細い線は幅")

    # 図2：外れの大きさと、振れ・回数
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), sharey=True); ax = axes[0]; x = [r["size"] for r in sizes]
    ax.axhline(m["clean"][0], color=BLUE, lw=1.6, label="外れた値なし"); ax.plot(x, [r["wild"][0] for r in sizes], color=BLUE, ls="--", marker="o", lw=2, label="外れた値あり（2回）"); ax.plot(x, [r["fixed"][0] for r in sizes], color=BLUE, marker="o", mfc="white", lw=1.4, label="置きかえたあと")
    ax.set_xlabel("外れの大きさ（ばらつきの何倍か）"); ax.set_ylabel("正しい周期を選べた割合（%）"); ax.set_title("外れの大きさを変える（40回に2回）", fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=1); ax.set_xticks([0, 2, 3, 5, 10, 20])
    ax = axes[1]; C = {r["name"]: r for r in out["cases"]}; names = [("20回に1回", "20回に\n1回"), ("主な置き方", "40回に\n2回"), ("100回に5回", "100回に\n5回"), ("振れ3", "40回に2回\n振れ3")]
    for i, (k, _) in enumerate(names):
        for dx, key, st, lb in ((-.27, "clean", dict(color=BLUE), "外れた値なし"), (0, "wild", WILD, "外れた値あり"), (.27, "fixed", FIXED, "置きかえたあと")):
            v = C[k][key][0]; ax.bar(i + dx, v, .25, label=lb if i == 0 else None, **st); ax.text(i + dx, v + 1.5, f"{round_half_up(v, 1):g}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels([n[1] for n in names], fontsize=9.5); ax.set_title("記録の回数・波の振れを変える（大きさ10）", fontsize=11.5); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3, columnspacing=1); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); fig.tight_layout()
    save(fig, "a3570_size_and_records.png", SRC + "。4,000通り")

    # 図3：1つ目の記録
    fig, ax = plt.subplots(figsize=(9, 4.4)); fx = fix(y, "mid")[0]; r = fx != y[0]; med = float(np.median(y[0]))
    ax.scatter(t[0, 2:], y[0, 2:], color=LIGHT, edgecolor=BLUE, s=32, label="ふつうの記録（38回）", zorder=3); ax.scatter(t[0, :2], y[0, :2], color=BROWN, marker="D", s=52, label="大きく外れた値（2回）", zorder=3)
    ax.scatter(t[0][r], fx[r], facecolor="white", edgecolor=BLUE, s=60, lw=1.8, label="置きかえた先（真ん中の値）", zorder=4)
    w = 5 * float(np.median(np.abs(y[0] - med)))
    ax.axhline(med + w, color=INK, ls=":", lw=1.2, label="この線の外を置きかえる"); ax.axhline(med - w, color=INK, ls=":", lw=1.2)
    ax.set_xlabel("日"); ax.set_ylabel("記録の値"); ax.set_ylim(min(y[0].min(), med - w) - 2, max(y[0].max(), med + w) + 7); ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper left")
    e = out["example"]; ax.set_title(f"1つ目の記録（1回だけの例）。選んだ周期は、外れた値なしで{round_half_up(e['clean'], 2):g}日、ありで{round_half_up(e['wild'], 2):g}日、\n置きかえたあとで{round_half_up(e['fixed'], 2):g}日（本当は3.7日）", fontsize=11.5)
    save(fig, "a3570_example_record.png", SRC + "。1つ目のまとまり")


if __name__ == "__main__":
    t0 = time.process_time(); main(); print("CPU", round(time.process_time() - t0, 1), "秒")
