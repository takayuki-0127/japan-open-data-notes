"""3396 12人が隣の1人へ順に合わせていくと、最初と最後の音の差は全員の平均に合わせるときの何倍になり、4人のときの倍率とどれだけ違うのか？（合奏のそろい）

共通の場（場の種3393）を使う。場面の乱数は使わない。隣へ順に合わせるときの差は数えて出す。人ごとの時刻の散らばりは式で決まる。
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


def far(a, b, c, d): return a.mean() / b.mean() - c.mean() / d.mean()


def both(z, n, **k): return G(z, "front", people=n, **k), G(z, people=n, **k)


def main():
    out = checked(); z = make_noise(); v = {n: both(z, n) for n in (2, 3, 4, 6, 8, 12)}
    out["by_people"] = {str(n): {"front": mean_band(f), "all": mean_band(a), "times": ratio_band(f, a), "runs": RUNS} for n, (f, a) in v.items()}
    zz = np.concatenate([z[:, :, :2000], make_noise(part=2)[:, :, :2000]], 1)
    for n in (16, 24): f, a = both(zz, n); out["by_people"][str(n)] = {"front": mean_band(f), "all": mean_band(a), "times": ratio_band(f, a), "runs": 2000}
    zz = None
    out["main"] = {"times_12": out["by_people"]["12"]["times"], "times_4": out["by_people"]["4"]["times"], "times_apart": boot_band(far, *v[12], *v[4])}
    # 並びの場所（式）
    C = cov_by_rule("front", beats=300); d1 = np.sqrt(np.diag(C) + C[0, 0] - 2 * C[0]); st = np.array([np.sqrt(C[i, i] + C[i + 1, i + 1] - 2 * C[i, i + 1]) for i in range(11)]); K = cov_by_rule("all", beats=300)
    out["place_rule"] = {"from_first_person": d1.tolist(), "from_one_before": st.tolist(), "if_steps_unrelated": np.sqrt(np.cumsum(st ** 2)).tolist(), "all_any_two": float(np.sqrt(K[0, 0] + K[1, 1] - 2 * K[0, 1]))}
    x = play(z, "front"); y = x[FIRST:]; e = np.diff(y, axis=1); out["place_counted"] = {"from_first_person": [0.] + [float(np.sqrt(((y[:, i] - y[:, 0]) ** 2).mean())) for i in range(1, 12)], "from_one_before": [float(np.sqrt((e[:, i] ** 2).mean())) for i in range(11)]}; e = None
    hi, lo = y.argmax(1), y.argmin(1); pc = lambda m: [100 * q for q in mean_band(m.mean(0))]
    out["who_is_at_the_ends_pct"] = {"first_sound_from_3_at_either_end": pc((lo < 3) | (lo > 8)), "last_sound_from_3_at_either_end": pc((hi < 3) | (hi > 8)), "person1_and_12_are_both_ends": pc(((hi == 0) & (lo == 11)) | ((hi == 11) & (lo == 0))), "each_person_first_or_last": [float(((hi == i) | (lo == i)).mean() * 100) for i in range(12)]}
    w = {"front": width(x).mean(1), "all": width(play(z)).mean(1)}; out["by_beat"] = {to: {str(k): float(q[k]) for k in (1, 5, 10, 20, 30, 50, 100, 200, 300)} for to, q in w.items()}
    out["front_101_200_and_201_300"] = [float(w["front"][101:201].mean()), float(w["front"][201:].mean())]; hi = lo = None
    lines = {"front": x[101:161, :, 0].copy(), "all": play(z[:, :, :1])[101:161, :, 0]}; x = y = None
    L = make_noise(beats=600, runs=1000, part=4); q = width(play(L, "front", .1)).mean(1); out["share10_101_300_and_401_600"] = [float(q[101:301].mean()), float(q[401:].mean())]; L = None
    q = z[:, :, :1000]; out["by_share"] = {}
    for g in (.1, .2, .4, .7, 1., 1.1, 1.2): out["by_share"][str(g)] = {str(n): {"front": mean_band(f), "all": mean_band(a), "times": ratio_band(f, a)} for n in (4, 12) for f, a in (both(q, n, share=g),)}
    out["by_first_shake"] = {}
    for s in (0, .5, 1, 2):
        c = np.ones(12); c[0] = s; out["by_first_shake"][str(s)] = {str(n): {"times": ratio_band(*both(z, n, scale=c[:n]))} for n in (4, 12)}
    H = make_noise(part=1) * 10; out["with_one_beat_shake_10"] = {str(n): {"times": ratio_band(*both(z, n, hand=H))} for n in (4, 12)}
    H = H[:, :, :500] / 10; q = z[:, :, :500]; low = []
    for n in (4, 6, 8, 12):
        for g in (.1, .2, .4, .7, 1.):
            for h in (0, 10, 30):
                for s in (0, 1, 3):
                    c = np.ones(n); c[0] = s; f, a = both(q, n, share=g, scale=c, hand=h * H if h else None); low.append({"people": n, "share_pct": round(100 * g), "one_beat_shake": h, "first_person_shake_times": s, "times": float(f.mean() / a.mean())})
    low.sort(key=lambda r: r["times"]); H = None
    out["search"] = {"tried": len(low), "front_smaller": sum(r["times"] < 1 for r in low), "closest": low[:3], "farthest": low[-1]}; write(DATA / "search_180.csv", low)
    out["shapes"] = {}
    for s in ("flat", "tails", "alike", "shared"):
        y = make_noise(shape=s); out["shapes"][s] = {str(n): {"times": ratio_band(*both(y, n))} for n in (4, 12)}
    out["remake"] = {}
    for s in REMAKES:
        y = make_noise(s); p, r = both(y, 12), both(y, 4); out["remake"][str(s)] = {"times_12": ratio_band(*p), "times_4": ratio_band(*r), "times_apart": boot_band(far, *p, *r)}
    y = None
    dump(out, "a3396_main.json")
    write(RES / "by_people.csv", [{"people": int(n), "runs": r["runs"], **{f"{k}{e}": r[k][i] for k in ("front", "all", "times") for i, e in enumerate(("", "_low", "_high"))}} for n, r in out["by_people"].items()])
    write(RES / "by_place.csv", [{"person": i + 1, "from_first_person_rule": out["place_rule"]["from_first_person"][i], "from_first_person_counted": out["place_counted"]["from_first_person"][i],
                                  "from_one_before_rule": out["place_rule"]["from_one_before"][i - 1] if i else "", "from_one_before_counted": out["place_counted"]["from_one_before"][i - 1] if i else "", "first_or_last_sound_pct": out["who_is_at_the_ends_pct"]["each_person_first_or_last"][i]} for i in range(12)])
    write(DATA / "first_run_times.csv", [{"beat": 101 + b, "person": i + 1, "front_time_from_mean": float(lines["front"][b, i] - lines["front"][b].mean()), "all_time_from_mean": float(lines["all"][b, i] - lines["all"][b].mean())} for b in range(60) for i in range(12)])

    # 図1：人数ごとの差と倍率
    ns = [int(n) for n in out["by_people"]]; fig, ax = plt.subplots(figsize=(9, 5))
    for to, c, nm in (("front", ORANGE, "隣の1人へ順に合わせる"), ("all", BLUE, "全員の平均に合わせる")): ax.plot(ns, [out["by_people"][str(n)][to][0] for n in ns], "o-", color=c, lw=2, ms=7, label=nm)
    for n in (4, 12, 24): r = out["by_people"][str(n)]; ax.vlines(n, r["all"][0] + 1.5, r["front"][0] - 1.5, color=INK, lw=1, ls=":"); ax.text(n + .3, (r["all"][0] + r["front"][0]) / 2 if n > 4 else 19, t(r["times"][0], 2) + "倍", fontsize=11.5, va="center", ha="left")
    ax.set(xlim=(0, 26.5), ylim=(0, 130), xlabel="合奏の人数", ylabel="最初と最後の音の差（ミリ秒）"); ax.set_xticks(ns); ax.legend(frameon=False, loc="upper left"); ax.set_title("人数が増えるほど、隣へ順に合わせるときの差は離れていく")
    save(fig, "a3396_by_people.png", SRC + "。直す割合は4割。101〜300拍の平均。2〜12人は4,000回、16・24人は2,000回")

    # 図2：並びの場所
    fig, ax = plt.subplots(figsize=(9, 4.8)); i = np.arange(2, 13); ax.plot(i, d1[1:], "o-", color=ORANGE, lw=2, ms=7, label="1人目との差"); ax.plot(i, st, "o--", color=ORANGE, mfc="white", mew=1.6, lw=1.5, ms=7, label="1つ前の人との差")
    ax.axhline(out["place_rule"]["all_any_two"], color=BLUE, lw=1.6, ls="-", zorder=0, label="全員の平均に合わせるときの、どの2人の差も同じ値"); ax.set(ylim=(0, 65), xlim=(1.5, 12.5), xlabel="並びの何人目か", ylabel="時刻の差の散らばり（標準偏差、ミリ秒）"); ax.set_xticks(i)
    ax.legend(frameon=False, loc="upper left"); ax.set_title("1つ前の人とは離れないのに、1人目からは後ろの人ほど離れる"); save(fig, "a3396_by_place.png", SRC.replace("（乱数の種 3393）", "") + "。隣の1人へ順に合わせる12人。式の値（300拍目）")

    # 図3：1回目の12人の動き
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True); k = np.arange(101, 161)
    for ax, to, c, ti in ((axs[0], "all", BLUE, "全員の平均に合わせる"), (axs[1], "front", ORANGE, "隣の1人へ順に合わせる")):
        m = lines[to] - lines[to].mean(1, keepdims=True); ax.plot(k, m[:, 1:], color=c, lw=.9, alpha=.7); ax.plot(k, m[:, 0], color=c, lw=3); ax.plot([], [], color=c, lw=3, label="1人目"); ax.plot([], [], color=c, lw=.9, label="2〜12人目")
        ax.axhline(0, color=INK, lw=.8, ls=":"); ax.set_title(ti, fontsize=12); ax.set(xlabel="拍", xlim=(100, 161), ylim=(-95, 95)); ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=9.5)
    axs[0].set_ylabel("12人の平均からのずれ（ミリ秒。＋は遅い）"); fig.suptitle("同じぶれでも、隣へ順に合わせると12人の広がりが大きい", fontsize=13.5); fig.tight_layout(); save(fig, "a3396_first_run.png", SRC + "。1回目の101〜160拍。直す割合は4割")


if __name__ == "__main__":
    main()
