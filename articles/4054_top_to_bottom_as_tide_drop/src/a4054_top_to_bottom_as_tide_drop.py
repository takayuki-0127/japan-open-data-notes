"""4054 1時間に25cmずつ潮が下がる浜で、いちばん上の線といちばん下の線の高さの差を「潮が下がった分」と読むと、
下がり始めて1時間・3時間・5時間で、本当の何倍ずつになるのか？（波の跡の線）

共通の場（場の種4053）の潮を下げ、5時間（2,250波）まで見る。（いちばん上の線−いちばん下の線）÷本当に下がった cm を4,000回数え、
高さを細かく刻んで足し合わせた値とも並べる。
"""
import csv, json, time
from common import *
from common import _E, _Z

NO = 4054
SRC = "出典：作成者が置いた架空の砂の浜（記事4054。乱数の種 4054）"
HOURS = (1, 2, 3, 4, 5)
BIG = 40000                    # 回数を増やした確かめ（種 [4054, 2]）


SHAPE_LABEL = [("long", "右に長い形"), ("sym", "左右対称の形"), ("longer", "とくに右に長い形")]


def gen(seed=None, sub=1):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, sub])


def split(runs, size=1000):
    return [size] * (runs // size) + ([runs % size] if runs % size else [])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {k: tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def one_by_one(z):
    """照らし合わせ用の別の作り：波を1つずつ来させ、届いた線を一覧から消す。残った波の番号（0から）と、波ごとの線の数"""
    left, count = [], []
    for i, h in enumerate(z):
        while left and z[left[-1]] <= h:
            left.pop()
        left.append(i); count.append(len(left))
    return left, count


def cross_check(falls, runs=300):
    """別の作りと、残る波の番号が食い違った回の数（形3つ×潮）"""
    e = base_waves(gen(None, 9), runs, 900); bad = 0
    for s in SHAPES:
        for v in falls:
            z = reached(e, v, s); K = remains(z)
            bad += sum(one_by_one(z[i].tolist())[0] != np.flatnonzero(K[i]).tolist() for i in range(runs))
    return {"cases": len(SHAPES) * len(falls) * runs, "mismatch": bad}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def run(fn, waves, runs=RUNS, seed=None, sub=1, keep=0.0, **kw):
    """回ごとの値の表。決まりを変えても、同じ種の始めから引き直す"""
    r = gen(seed, sub)
    return np.concatenate([fn(base_waves(r, m, waves, keep), **kw) for m in split(runs)])


def summary(a):
    ok = [a[~np.isnan(a[:, j]), j] for j in range(a.shape[1])]
    return {"mean": [x.mean() for x in ok], "half_width": [half_width(x) for x in ok]}


def remake(fn, waves, **kw):
    s = np.array([summary(run(fn, waves, seed=q, **kw))["mean"] for q in range(1, 6)])
    return {"low": s.min(0), "high": s.max(0)}


def spread_cm(e, fall=25.0, per_hour=450, water=False, **k):
    """1〜5時間後の、いちばん上の線といちばん下の線（water なら今の水面）の高さの差（cm）"""
    z = reached(e, fall, per_hour=per_hour, **k); r = []
    for h in HOURS:
        n = h * per_hour
        r.append(z[:, :n].max(1) - (np.full(len(z), -fall * h) if water else z[:, n - 1]))
    return np.stack(r, 1)


def times(e, fall=25.0, **k):
    """本当の何倍か：1〜5時間、続けて1→3時間・1→5時間に開いた分"""
    d = spread_cm(e, fall, **k)
    return np.concatenate([d / (fall * np.array(HOURS)), ((d[:, 2] - d[:, 0]) / (2 * fall))[:, None], ((d[:, 4] - d[:, 0]) / (4 * fall))[:, None]], 1)


def share_below(x, shape, mean):
    """波の高さが x 以下の割合"""
    e = np.maximum(x, 0) / mean
    if shape == "long":
        return -np.expm1(-(e * math.sqrt(math.pi) / 2) ** 2)
    if shape == "longer":
        return -np.expm1(-e)
    return np.where(x < 0, 0.0, -np.expm1(-np.interp((x / mean - 1) / SYM_SD, _Z, _E)))


def added_up(shape="long", fall=25.0, mean=MEAN_CM, dx=0.05):
    """乱数を使わず、高さを dx cm ずつ刻んで足し合わせた値（ばらばらに来る波）。並びは times と同じ"""
    g = np.arange(-fall * 5 - 5, mean * 25, dx); t = fall * hours(2250); log_f = np.zeros(len(g)); top = []
    for i in range(2250):
        log_f += np.log(np.maximum(share_below(g + t[i], shape, mean), 1e-300))
        if (i + 1) % 450 == 0:
            f = np.exp(log_f); top.append(g[-1] - float(((f[1:] + f[:-1]) / 2).sum() * dx))
    h = np.arange(0, mean * 40, dx); f = share_below(h, shape, mean)
    one = h[-1] - float(((f[1:] + f[:-1]) / 2).sum() * dx)      # 1つの波の高さの平均
    d = np.array(top) - (one - fall * np.array(HOURS))
    return list(d / (fall * np.array(HOURS))) + [(d[2] - d[0]) / (2 * fall), (d[4] - d[0]) / (4 * fall)]


KEYS = ["1時間", "2時間", "3時間", "4時間", "5時間", "1→3時間に開いた分", "1→5時間に開いた分"]


def main():
    t0 = time.time(); out = {"field_check": check_field(), "columns": KEYS}
    a = run(times, 2250)
    out["fall25"] = {**summary(a), "remake": remake(times, 2250), "added_up": added_up(),
                     "runs_40000": summary(run(times, 2250, runs=BIG, sub=2))}
    out["shapes"] = {s: {**summary(run(times, 2250, shape=s)), "remake": remake(times, 2250, shape=s), "added_up": added_up(s)} for s in ("sym", "longer")}
    V = [("1時間に10cm下がる", dict(fall=10.)), ("1時間に50cm下がる", dict(fall=50.)), ("前の波に似る強さ0.7", dict(keep=.7)), ("前の波に似る強さ0.9", dict(keep=.9)),
         ("波の平均20cm", dict(mean=20.)), ("波の平均80cm", dict(mean=80.)), ("16秒に1つの波", dict(per_hour=225, waves=1125)), ("4秒に1つの波", dict(per_hour=900, waves=4500)),
         ("いちばん上の線から今の水面まで", dict(water=True))]
    out["variants"] = {}
    for name, kw in V:
        kw = dict(kw); w = kw.pop("waves", 2250); out["variants"][name] = summary(run(times, w, **kw))
    # 速さと形の組み合わせ（1→5時間に開いた分÷本当、足し合わせ）
    out["growth_by_speed_added_up"] = {s: {str(f): added_up(s, float(f))[6] for f in (10, 25, 50)} for s in SHAPES}
    # 1回ごとの読み：1〜5時間後の差の増え方で、潮の速さを読む
    out["per_run"] = {}
    for s in SHAPES:
        b = run(times, 2250, shape=s); x = b[:, 6]; d = run(spread_cm, 2250, shape=s); st = np.diff(d, axis=1) / 25
        out["per_run"][s] = {"q10_q50_q90": [float(v) for v in np.quantile(x, [.1, .5, .9], method="inverted_cdf")], "miss_mean_pct": 100 * np.abs(x - 1).mean(),
                             "within_10pct": 100 * (np.abs(x - 1) <= .1).mean(), "within_20pct": 100 * (np.abs(x - 1) <= .2).mean(), "below_half_or_over_1_5": 100 * (np.abs(x - 1) > .5).mean(),
                             "one_hour_step_miss_mean_pct": list(100 * np.abs(st - 1).mean(0)), "one_hour_step_mean": list(st.mean(0)), "one_hour_step_not_wider_pct": list(100 * (st <= 0).mean(0)),
                             "direct_5h_miss_mean_pct": 100 * np.abs(b[:, 4] - 1).mean(), "spread_cm_mean": list(d.mean(0))}
        if s == "long":
            keep_x, keep_d = x, d
    out["cross_check"] = cross_check((25.0,))
    e = base_waves(gen(), 1000, 2250); z = reached(e, 25.0)
    near = np.abs(keep_d[:1000] - keep_d.mean(0)).max(1); pick = int(near.argmin())
    out["one_run"] = {"run": pick + 1, "spread_cm": keep_d[pick], "times": a[pick]}
    dump(out)

    rows = [["25cm下がる（主）"] + list(out["fall25"]["mean"]), ["25cm下がる ±"] + list(out["fall25"]["half_width"]), ["25cm下がる 作り直し 小"] + list(out["fall25"]["remake"]["low"]),
            ["25cm下がる 作り直し 大"] + list(out["fall25"]["remake"]["high"]), ["25cm下がる 4万回"] + list(out["fall25"]["runs_40000"]["mean"]), ["25cm下がる 足し合わせ"] + out["fall25"]["added_up"]]
    for s in ("sym", "longer"):
        q = out["shapes"][s]; rows += [[SHAPE_NAMES[s]] + list(q["mean"]), [SHAPE_NAMES[s] + " 作り直し 小"] + list(q["remake"]["low"]), [SHAPE_NAMES[s] + " 作り直し 大"] + list(q["remake"]["high"]), [SHAPE_NAMES[s] + " 足し合わせ"] + q["added_up"]]
    rows += [[k] + list(q["mean"]) for k, q in out["variants"].items()]
    wcsv(RES / "times_by_setting.csv", ["置き方"] + [k + "（倍）" for k in KEYS], rows)
    wcsv(DATA / "spread_per_run.csv", ["回"] + [f"{h}時間後の上下の差_cm" for h in HOURS] + ["1→5時間に開いた分÷本当"], [[i + 1] + list(keep_d[i]) + [keep_x[i]] for i in range(len(keep_x))])
    K5 = remains(z[pick:pick + 1])[0]; K1 = np.zeros(2250, bool); K1[:450] = remains(z[pick:pick + 1, :450])[0]
    wcsv(DATA / "one_run.csv", ["波の番号", "時刻_時間", "水面_cm", "波の先_cm", "1時間後に残る", "5時間後に残る"], [[i + 1, (i + 1) / 450, -25 * (i + 1) / 450, z[pick, i], int(K1[i]), int(K5[i])] for i in range(2250)])

    t = np.arange(1, 2251) / 450
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for ax, h, K in ((axes[0], 1, K1), (axes[1], 5, K5)):
        n = 450 * h; w = h * 1.0
        ax.plot(t[:n], z[pick, :n], ".", color=LIGHT, ms=2.5); ax.plot([0, h], [0, -25 * h], color=INK, lw=1.3)
        for i in np.flatnonzero(K):
            ax.plot([t[i], w * 1.04], [z[pick, i]] * 2, color=ORANGE, lw=1.4)
        up, low = z[pick, :n].max(), z[pick, n - 1]
        ax.annotate("", (w * 1.12, up), (w * 1.12, low), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.6)); ax.text(w * 1.15, (up + low) / 2, f"線の差\n{up - low:.0f}cm", color=ORANGE, va="center", fontsize=10)
        ax.annotate("", (w * 1.42, 0), (w * 1.42, -25 * h), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.3)); ax.text(w * 1.45, -12.5 * h, f"潮の\n下がり\n{25 * h}cm", va="center", fontsize=10)
        ax.set_xlim(0, w * 1.72); ax.set_xticks(np.arange(0, h + .01, .25 if h == 1 else 1)); ax.set_xlabel("見始めてからの時刻（時間）"); ax.set_title(f"{h}時間後")
    axes[0].set_ylabel("高さ（cm、見始めの水面が0）")
    fig.suptitle("線の上下の差は、潮が下がった分より大きい（25cm下がる潮）", y=1.0)
    save(fig, "a4054_one_run_map.png", SRC + f"。点＝波の先、横線＝残る線、斜めの線＝水面。5時間の差の動きが平均にいちばん近い回（始めの1,000回から選んだ{pick + 1}回目）")

    fig, ax = plt.subplots(figsize=(9, 4.6)); lab = []
    for j, (s, name) in enumerate(SHAPE_LABEL):
        q = out["fall25"] if s == "long" else out["shapes"][s]
        for i, c in enumerate((0, 2, 4, 6)):
            x = j * 5 + i; v = q["mean"][c]
            ax.bar(x, v, .75, color=ORANGE, alpha=1 if i < 3 else .55); ax.plot([x - .4, x + .4], [q["added_up"][c]] * 2, ":", color=INK, lw=1.6)
            ax.text(x, max(v, q["added_up"][c]) + .15, f"{round_half_up(q['added_up'][c], 2):.2f}", ha="center", fontsize=9.5); lab.append((x, ("1時間", "3時間", "5時間", "増えた分\n1→5時間")[i]))
        ax.text(j * 5 + 1.5, 10.9, name, ha="center", fontsize=11.5)
    ax.axhline(1, color=INK, lw=1); ax.set_xlim(-1, 14.6); ax.text(14.55, 1.12, "1倍", ha="right", fontsize=9.5)
    ax.set_xticks([x for x, _ in lab]); ax.set_xticklabels([v for _, v in lab], fontsize=9); ax.set_ylim(0, 11.6); ax.set_ylabel("本当に下がった分の何倍か")
    ax.set_title("何倍に読むかは、波の高さの形で大きく動く（25cm下がる潮）", pad=12)
    save(fig, "a4054_times_by_shape.png", SRC + "。棒は4,000回の平均、点線と数字は足し合わせの値", y=-0.06)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), sharey=True)
    for ax, (s, name) in zip(axes, SHAPE_LABEL):
        ax.hist(out_x := run(times, 2250, shape=s)[:, 6], bins=np.arange(-6, 14.01, .1), color=ORANGE); ax.axvline(1, color=INK, lw=1.2)
        q = out["per_run"][s]; ax.set_xlim(-1.5, 4); ax.set_title(name, fontsize=12); ax.set_xlabel("増えた分÷本当に下がった分")
        ax.text(.97, .95, f"図の外：{int(((out_x < -1.5) | (out_x > 4)).sum())}回", transform=ax.transAxes, ha="right", va="top", fontsize=9)
    axes[0].set_ylabel("回の数（4,000回のうち）"); fig.suptitle("平均で合っても、1回ごとの読みは散らばる（1→5時間に開いた分）", y=1.02)
    save(fig, "a4054_growth_per_run.png", SRC + "。縦線は1倍", y=-0.07)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
