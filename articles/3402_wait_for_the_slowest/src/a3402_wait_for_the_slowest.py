"""3402 12人の合奏で、全員の平均ではなく、いちばん遅い人に合わせて4割直す決まりにすると、200拍の終わりは平均の場合より何秒遅れるのか？（合奏のそろい）

共通の場（場の種3393）を使う。0拍目から200拍後の、12人の時刻の平均を見る。場面の乱数は使わない。
"""
import csv, json
from functools import lru_cache
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, play, width, gap, mean_band, q_inv, normal_range, gap_by_rule, field_check, rounded, FIELD_EXPECTED,
                    SHARE, SHAKE, RUNS, RES, DATA, save, BLUE, PURPLE, GRAY, INK)

SRC = "出典：作成者が置いた架空の合奏（乱数の種 3393）"
REMAKES = (339301, 339302, 339303, 339304, 339305)
MORE = tuple(range(339306, 339326))          # 式が合っているかを確かめるために足した20通り


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

END = 200                                    # 何拍後を見るか
span = lru_cache(maxsize=None)(normal_range)


def drift_rule(n=12, g=SHARE, beats=END):
    """式：いちばん遅い人に合わせたときの、beats 拍後の12人の平均の時刻（秒）。
    1拍ごとに、直す割合×（いちばん遅い人と平均の差の平均）だけ遅れる。差の平均は、0拍目のそろった所から広がっていく"""
    r = 1 - g; return span(n) / 2 * sum(g * SHAKE * np.sqrt((1 - r ** (2 * k)) / (1 - r * r)) for k in range(1, beats)) / 1000


def end_time(z, to, **k):
    """200拍後の、全員の時刻の平均［回］（秒）"""
    return play(z, to, beats=END, **k)[END].mean(0) / 1000


def later(z, to="slow", **k):
    """全員の平均に合わせる場より何秒遅れるか［回］（同じ回で対にする）"""
    return end_time(z, to, **k) - end_time(z, "all", **k)


def second(z, g=SHARE):
    """2番目に遅い人に合わせたときの、200拍後の時刻の平均［回］（秒）"""
    x = np.zeros(z.shape[1:])
    for k in range(END):
        x = x + g * (np.sort(x, 0)[-2] - x) + SHAKE * z[k]
    return x.mean(0) / 1000


def rule_check(S, A):
    """式と数えた値を拍ごとに比べ、別の種20通りをまとめた値とも比べる"""
    f = lambda v, r: {"rule": r, "counted": mean_band(v), "off_in_standard_errors": float((v.mean() - r) / (v.std(ddof=1) / np.sqrt(len(v))))}
    wide = lambda k: span(12) / 2 * SHAKE * np.sqrt((1 - .6 ** (2 * k)) / (1 - .36))
    out = {"slowest_minus_mean_ms": {str(k): f(S[k].max(0) - S[k].mean(0), float(wide(k))) for k in (1, 2, 3, 5, 10, 50, 100, 200)},
           "later_ms": {str(k): f(S[k].mean(0) - A[k].mean(0), float(drift_rule(beats=k) * 1000)) for k in (2, 3, 5, 10, 20, 50, 100, 200)}}
    runs = [later(make_noise(q, beats=END)) for q in MORE]
    out["more_seeds"] = [{"seed": q, "later_sec": mean_band(v)} for q, v in zip(MORE, runs)]
    out["more_seeds_together_sec"] = f(np.concatenate(runs), float(drift_rule()))
    return out


def main():
    out = checked(); z = make_noise(); S, A = play(z, "slow"), play(z)
    s, a = S[END].mean(0) / 1000, A[END].mean(0) / 1000; ws, wa = width(S), width(A)
    lead = (S.max(1) - S.mean(1))[101:].mean(0); per = (S[300].mean(0) - S[100].mean(0) - A[300].mean(0) + A[100].mean(0)) / 200
    top = S[101:].argmax(1); d = s - a
    out["main"] = {"rule_sec": drift_rule(), "later_sec": mean_band(d), "end_all_sec": mean_band(a), "all_runs_later_pct": float((d > 0).mean() * 100),
                   "later_min_max": [float(d.min()), float(d.max())], "later_p10_p50_p90": [float(q_inv(d, q)) for q in (.1, .5, .9)],
                   "rule_slowest_minus_mean_ms": gap_by_rule() / 2, "slowest_minus_mean_ms": mean_band(lead), "rule_per_beat_ms": SHARE * gap_by_rule() / 2, "per_beat_ms": mean_band(per),
                   "gap_slow": mean_band(gap(S)), "gap_all": mean_band(gap(A)), "gap_same_every_beat": bool(np.abs(ws - wa).max() < 1e-9),
                   "slowest_changes_next_beat_pct": float((top[1:] != top[:-1]).mean() * 100), "slowest_share_by_person_pct": [float((top == i).mean() * 100) for i in range(12)]}
    out["rule_check"] = rule_check(S, A)
    beat = np.arange(0, END + 1, 10); line = {"slow": S[beat].mean((1, 2)) / 1000, "all": A[beat].mean((1, 2)) / 1000}; rl = [drift_rule(beats=int(b)) if b else 0.0 for b in beat]
    del S, A, ws, wa, top
    H = make_noise(part=1) * 10; one = np.ones(12); one[5] = 3
    out["other_partner"] = {"fast": mean_band(end_time(z, "fast") - a), "second": mean_band(second(z) - a)}
    out["setting"] = {"one_person_triple": mean_band(later(z, scale=one)), "hand10": mean_band(later(z, hand=H)), "two_beats_old": mean_band(later(z, back=2))}
    del H
    out["by_share"] = {str(g): {"rule_sec": drift_rule(g=g), "later_sec": mean_band(later(z, share=g)), "rule_gap": gap_by_rule(share=g)} for g in (.1, .2, .4, .7, 1.0, 1.6)}
    out["by_people"] = {str(n): {"rule_sec": drift_rule(n)} for n in (2, 4, 12, 24)}
    for n in (2, 4): out["by_people"][str(n)]["later_sec"] = mean_band(later(z, people=n))
    out["by_beats_rule"] = {str(b): drift_rule(beats=b) for b in (50, 100, 200, 400)}
    del z
    out["noise_shape"] = {q: mean_band(later(make_noise(shape=q))) for q in ("flat", "tails", "alike", "shared")}
    out["remake"] = [{"seed": q, "later_sec": mean_band(later(make_noise(q)))} for q in REMAKES]
    dump(out, "a3402_main.json")
    write(RES / "by_setting.csv", [{"changed": "直す割合", "value": k, "rule_sec": v["rule_sec"], "counted_sec": v["later_sec"][0]} for k, v in out["by_share"].items()]
          + [{"changed": "人数", "value": k, "rule_sec": v["rule_sec"], "counted_sec": v["later_sec"][0] if "later_sec" in v else ""} for k, v in out["by_people"].items()]
          + [{"changed": "拍の数", "value": k, "rule_sec": v, "counted_sec": ""} for k, v in out["by_beats_rule"].items()])
    write(DATA / "time_by_beat.csv", [{"beat": int(b), "slow_sec": float(line["slow"][i]), "all_sec": float(line["all"][i]), "rule_sec": float(rl[i])} for i, b in enumerate(beat)])
    write(DATA / "runs.csv", [{"run": i + 1, "slow_sec": float(s[i]), "all_sec": float(a[i])} for i in range(RUNS)])

    # 図
    m = out["main"]; fig, ax = plt.subplots(figsize=(8.4, 4.4)); ax.axhline(0, color=INK, ls=":", lw=1)
    ax.plot(beat, rl, "-", color=GRAY, lw=5, alpha=.7, label="いちばん遅い人に合わせる（式の値）")
    ax.plot(beat, line["slow"], "o", color=PURPLE, ms=5, label="いちばん遅い人に合わせる（数えた値）"); ax.plot(beat, line["all"], "o-", color=BLUE, ms=4, label="全員の平均に合わせる（数えた値）")
    ax.text(203, rl[-1], f"{rl[-1]:.2f}秒", va="center"); ax.set(xlabel="拍", ylabel="本来の時刻からの遅れ（秒）", xlim=(0, 222), ylim=(-.12, 1.85)); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("いちばん遅い人に合わせると、毎拍ほぼ同じ分だけ遅れていく"); save(fig, "a3402_time_by_beat.png", SRC + "。12人の時刻の平均を、4,000回で平均。12人・直す割合40%")

    fig, ax = plt.subplots(figsize=(8.4, 4.2)); o = out["other_partner"]; v = [m["later_sec"], o["second"], (0, 0, 0), o["fast"]]
    bars = ax.bar(range(4), [q[0] for q in v], .6, color=[PURPLE, PURPLE, BLUE, "white"], edgecolor=[PURPLE, PURPLE, BLUE, PURPLE]); bars[3].set_hatch("//")
    for i, q in enumerate(v): ax.text(i, q[0] + (.05 if q[0] >= 0 else -.05), f"{q[0]:+.2f}秒".replace("-", "−") if q[0] else "0（比べるもと）", ha="center", va="bottom" if q[0] >= 0 else "top")
    ax.axhline(0, color=INK, ls=":", lw=1); ax.set_xticks(range(4), ["いちばん遅い人", "2番目に遅い人", "全員の平均", "いちばん早い人"]); ax.set(xlabel="合わせる相手", ylabel="200拍後の遅れ（秒、下は早まる）", ylim=(-2, 2))
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=PURPLE), plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc="white", ec=PURPLE, hatch="//")], labels=["遅い側の1人に合わせる", "全員の平均に合わせる", "いちばん早い人に合わせる"], frameon=False, fontsize=9, loc="upper right")
    ax.set_title("いちばん早い人に合わせると、同じくらい早まる"); save(fig, "a3402_by_partner.png", SRC + "。12人・直す割合40%・4,000回の平均")

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.3)); g = np.arange(5, 176) / 100; pt = [float(k) for k in out["by_share"]]
    axs[0].plot(g * 100, [gap_by_rule_fast(q) for q in g], color=GRAY, lw=2, label="式の値（2つの決まりで同じ）"); axs[0].set(xlabel="直す割合（%）", ylabel="最初と最後の音の差（ミリ秒）", ylim=(0, 115)); axs[0].set_title("差は100%でいちばん縮む")
    axs[1].plot(g * 100, [drift_rule(g=q) for q in g], color=GRAY, lw=2, label="式の値"); axs[1].plot([q * 100 for q in pt], [v["later_sec"][0] for v in out["by_share"].values()], "o", color=PURPLE, label="数えた値")
    axs[1].set(xlabel="直す割合（%）", ylabel="200拍後の遅れ（秒）", ylim=(0, 9)); axs[1].set_title("いちばん遅い人に合わせる遅れは増え続ける")
    for ax in axs: ax.axvline(100, color=INK, ls=":", lw=1); ax.set_xlim(0, 180); ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3402_by_share.png", SRC + "。12人")


def gap_by_rule_fast(g):
    return SHAKE * (1 / (g * (2 - g))) ** .5 * span(12)


if __name__ == "__main__":
    main()
