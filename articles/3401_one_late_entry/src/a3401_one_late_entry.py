"""3401 並びの6人目が1拍だけ100ミリ秒遅れて入ると、差がふだんの1.1倍以内に戻るまでに、全員の平均に合わせる決まりでは何拍、隣の1人へ順に合わせる決まりでは何拍かかるのか？（合奏のそろい）

共通の場（場の種3393）を使う。150拍目に、1人の時刻へ遅れを足す。場面の乱数は使わない。
遅れの分は、どの回でも同じ形で人から人へ伝わる（次の時刻が、いまの時刻の足し引きだけで決まるため）。
そこで、遅れのない場を1回だけ流し、伝わる遅れの分を別に計算して足す（遅れを入れて流したものと同じになることを確かめる）。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, play, partner, width, gap, ratio_band, normal_range, gap_by_rule, field_check, rounded, FIELD_EXPECTED,
                    SHARE, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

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
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

AT, LATE, LINE, WHO = 150, 100.0, 1.1, 6       # 遅れる拍、遅れの大きさ（ミリ秒）、戻ったとみなす線（ふだんの何倍か）、遅れる人
NAMES = {"all": "全員の平均に合わせる", "front": "隣の1人へ順に合わせる"}


def usual(z, to, share=SHARE, people=12):
    """遅れのない場：150拍目からの時刻と、ふだんの差［回］（101〜300拍の平均）"""
    x = play(z, to, share, people); return {"x": x[AT:].copy(), "gap": gap(x), "to": to, "share": share, "n": people}


def carried(to, share, n, who, size, beats=150):
    """遅れた拍を0拍目として、遅れの分が人から人へ伝わる様子［拍＋1×人］（ミリ秒）"""
    d = np.zeros((beats + 1, n, 1)); d[0, who - 1] = size
    for k in range(beats):
        d[k + 1] = d[k] + share * (partner(d[k], to) - d[k])
    return d


def after(u, who=WHO, size=LATE):
    """遅れた拍からの、拍ごとの差［拍×回］"""
    return width(u["x"] + carried(u["to"], u["share"], u["n"], who, size))


def back(times, line=LINE):
    """ふだんの何倍か［拍］から、線の中に入ってその後ずっと出ない最初の拍"""
    over = np.where(times > line)[0]; return int(over[-1]) + 1 if len(over) else 0


def beats_to_back(u, who=WHO, size=LATE, line=LINE):
    return back(after(u, who, size).mean(1) / u["gap"].mean(), line)


def chosen_again(u, who=WHO, line=LINE, reps=1000, size=LATE):
    """回を選び直した1,000回で、戻るまでの拍数が何拍になったか（引き直しの種1）。拍ごとの差の表を使うので、流し直しは要らない"""
    w = after(u, who, size); g = np.random.default_rng(1); n = w.shape[1]
    pick = np.stack([np.bincount(g.integers(0, n, n), minlength=n) for _ in range(reps)], 1).astype(float) / n
    t = (w @ pick) / (u["gap"] @ pick); v, c = np.unique([back(t[:, j], line) for j in range(reps)], return_counts=True)
    return {str(a): int(b) for a, b in zip(v, c)}


def main():
    out = checked(); z = make_noise(); U = {t: usual(z, t) for t in NAMES}
    # 遅れの分を足したものと、遅れを入れて流したものの照らし合わせ
    out["same_as_direct"] = {t: float(np.abs(after(U[t]) - width(play(z, t, late=(AT, WHO, LATE))[AT:])).max()) < 1e-9 for t in NAMES}
    W = {t: after(U[t]) for t in NAMES}
    out["main"] = {t: {"beats": beats_to_back(U[t]), "usual_gap": float(U[t]["gap"].mean()), "chosen_again": chosen_again(U[t]),
                       "times_by_beat": [ratio_band(W[t][k], U[t]["gap"]) for k in range(13)]} for t in NAMES}
    rule = [normal_range(12, LATE * .6 ** k / 12.5) / normal_range(12) for k in range(13)]
    out["rule_all"] = {"times_by_beat": rule, "beats": back(np.array(rule)), "usual_gap": gap_by_rule(), "line_ms": LINE * gap_by_rule()}
    out["by_place"] = {t: [beats_to_back(U[t], who=p) for p in range(1, 13)] for t in NAMES}
    out["by_place_chosen_again"] = {str(p): chosen_again(U["front"], who=p) for p in (1, 6, 12)}
    LINES = (1.02, 1.05, 1.1, 1.2, 1.5); out["by_line"] = {str(q): {t: beats_to_back(U[t], line=q) for t in NAMES} for q in LINES}
    out["line_1.5_chosen_again"] = {t: chosen_again(U[t], line=1.5) for t in NAMES}
    SIZES = (30, 50, 70, 100, 200, 400); out["by_size"] = {str(s): {t: beats_to_back(U[t], size=float(s)) for t in NAMES} for s in SIZES}
    out["by_line_chosen_again"] = {str(q): {t: chosen_again(U[t], line=q) for t in NAMES} for q in LINES}
    out["by_size_chosen_again"] = {str(q): {t: chosen_again(U[t], size=float(q)) for t in NAMES} for q in SIZES}
    out["early_100ms"] = {t: beats_to_back(U[t], size=-LATE) for t in NAMES}
    out["left_in_whole_time_ms"] = {"all": float(carried("all", SHARE, 12, WHO, LATE)[-1].mean()), "front_1": float(carried("front", SHARE, 12, 1, LATE)[-1].mean()),
                                    "front_6": float(carried("front", SHARE, 12, WHO, LATE)[-1].mean())}
    del U
    SHARES = (.1, .2, .4, .7, 1.0); out["by_share"] = {}
    for g in SHARES:
        r = {}
        for t in NAMES:
            u = usual(z, t, g); r[t] = {"beats": beats_to_back(u), "usual_gap": float(u["gap"].mean())}
            r[t]["chosen_again"] = chosen_again(u)
        out["by_share"][str(g)] = r
    out["people4_second_late"] = {t: beats_to_back(usual(z, t, people=4), who=2) for t in NAMES}
    del z, u
    q = make_noise(shape="alike"); out["noise_alike"] = {t: beats_to_back(usual(q, t)) for t in NAMES}; del q
    out["remake"] = []
    for s in REMAKES:
        q = make_noise(s); r = {"seed": s}
        for t in NAMES:
            u = usual(q, t); r[t] = beats_to_back(u); r[t + "_line1.5"] = beats_to_back(u, line=1.5)
            if t == "front": r["front_1st_late"] = beats_to_back(u, who=1); r["front_12th_late"] = beats_to_back(u, who=12)
            r[t + "_share10"] = beats_to_back(usual(q, t, .1))
        out["remake"].append(r)
    dump(out, "a3401_main.json")
    rows = [{"changed": "遅れる人の場所", "value": p, "all": out["by_place"]["all"][p - 1], "front": out["by_place"]["front"][p - 1]} for p in range(1, 13)]
    rows += [{"changed": nm, "value": k, "all": v["all"], "front": v["front"]} for nm, key in (("線（ふだんの何倍）", "by_line"), ("遅れの大きさ（ミリ秒）", "by_size")) for k, v in out[key].items()]
    rows += [{"changed": "直す割合", "value": k, "all": v["all"]["beats"], "front": v["front"]["beats"]} for k, v in out["by_share"].items()]
    write(RES / "beats_to_back.csv", rows)
    m = out["main"]; write(DATA / "times_by_beat.csv", [{"beat_after": k, "all": m["all"]["times_by_beat"][k][0], "front": m["front"]["times_by_beat"][k][0], "rule_all": rule[k]} for k in range(13)])

    # 図
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); k = np.arange(11); ax.axhspan(0, LINE, color=LIGHT, alpha=.35, lw=0, label="ふだんの1.1倍まで"); ax.axhline(LINE, color=INK, ls=":", lw=1)
    ax.plot(k, rule[:11], "--", color=GRAY, lw=3, label="全員の平均の式の値")
    for t, c, mk in (("all", BLUE, "o"), ("front", ORANGE, "s")):
        v = [m[t]["times_by_beat"][i][0] for i in k]; ax.plot(k, v, "-", marker=mk, color=c, ms=6, label=NAMES[t]); b = m[t]["beats"]
        ax.annotate(f"{b}拍", (b, v[b]), xytext=(b, .62), ha="center", color=INK, fontsize=11, arrowprops=dict(arrowstyle="-", color=c))
    ax.set(xlabel="遅れた拍からの拍数", ylabel="最初と最後の音の差（ふだんの何倍か）", xlim=(-.3, 10.3), ylim=(0, 3.2), xticks=k); ax.legend(frameon=False, fontsize=9)
    ax.set_title("6人目が100ミリ秒遅れたあと、差がふだんへ戻るまで"); save(fig, "a3401_back_by_beat.png", SRC + "。12人・直す割合40%・4,000回の平均。隣へ順は、場を作り直すと7拍になることもある")

    fig, ax = plt.subplots(figsize=(8.4, 4.2)); p = np.arange(1, 13)
    for t, c, mk, dy in (("front", ORANGE, "s", 1.1), ("all", BLUE, "o", -2.1)):
        v = out["by_place"][t]; ax.plot(p, v, mk, color=c, ms=8, label=NAMES[t])
        for a, b in zip(p, v): ax.text(a, b + (dy if not (a == 12) else (-2.1 if t == "front" else 1.1)), str(b), ha="center", va="center" if dy < 0 else "bottom", fontsize=9)
    ax.set(xlabel="遅れる人の、並びの番号", ylabel="1.1倍以内に戻るまでの拍数", ylim=(0, 33), xticks=p); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("隣へ順の拍数は、だれが遅れるかで3拍から29拍まで動く"); save(fig, "a3401_by_place.png", SRC + "。12人・直す割合40%・遅れ100ミリ秒")

    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    P = (("戻ったとみなす線（ふだんの何倍か）", [f"{q}倍" for q in LINES], [out["by_line"][str(q)] for q in LINES], "線を変える"),
         ("遅れの大きさ（ミリ秒）", [str(s) for s in SIZES], [out["by_size"][str(s)] for s in SIZES], "遅れの大きさを変える"),
         ("直す割合", [f"{g * 100:.0f}%" for g in SHARES], [{t: out["by_share"][str(g)][t]["beats"] for t in NAMES} for g in SHARES], "直す割合を変える"))
    for ax, (xl, lab, v, ti) in zip(axs, P):
        i = np.arange(len(lab))
        for t, c, dx in (("all", BLUE, -.2), ("front", ORANGE, .2)):
            y = [r[t] for r in v]; ax.bar(i + dx, y, .38, color=c, label=NAMES[t])
            for a, b in zip(i, y): ax.text(a + dx, b + .3, str(b), ha="center", fontsize=9)
        ax.set_xticks(i, lab); ax.set(xlabel=xl, ylim=(0, 27)); ax.set_title(ti)
    axs[0].set_ylabel("戻るまでの拍数"); axs[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, "a3401_by_setting.png", SRC + "。6人目が遅れる。主な置き方は、線1.1倍・遅れ100ミリ秒・直す割合40%")


if __name__ == "__main__":
    main()
