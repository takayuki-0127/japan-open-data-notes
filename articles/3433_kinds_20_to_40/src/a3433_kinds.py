"""3433 手本を20曲から40曲に倍にすると、手本に出てくる3音の並びの種類は2倍になるのか、何倍なのか？（自動の旋律）

共通の場（場の種3429）の手本だけを使う。旋律は作らない。場面の乱数は使わない。
種類の数は、置いた次の音の割合の表から出す式の値と並べる。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の手本の曲（乱数の種 3429）"
REMAKES = (342901, 342902, 342903, 342904, 342905)
SONGS_AT = (5, 10, 20, 40, 80, 100)
PAIRS = ((5, 10), (10, 20), (20, 40), (40, 80), (20, 100))
NAMES = {"weak": WEAK, "main": MAIN, "strong": STRONG}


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


def t(v, nd=1): return f"{round_half_up(v, nd):,.{nd}f}"


def kinds_by_songs(h, k):
    """1曲目から n 曲目までに出た、続く k 音の並びの種類の数［組×曲の数］。次の音がない曲の終わりの並びも数える"""
    c = codes(h, k); per = c.shape[-1]; out = np.zeros((len(h), h.shape[1]), int)
    for s in range(len(h)):
        _, first = np.unique(c[s].ravel(), return_index=True)
        out[s] = np.cumsum(np.bincount(first // per, minlength=h.shape[1]))
    return out


def rule(n, k=3, bias=MAIN):
    """式：何音目から始まるかごとの並びの割合を平均し、1−（1回も出ない割合）を全部の並びで足す。続きどうしの関係は見ていない"""
    f = note_share(LEN, bias); P = next_share(bias); places = LEN - k + 1; p = f[:places].mean(0)
    for _ in range(k - 1):
        p = (p.reshape(-1, NOTES)[:, :, None] * P[None]).reshape(-1)
    return float((1 - (1 - p) ** (n * places)).sum())


def rule_even(n, k=3):
    """式：どの並びも同じ割合で出るとした種類の数"""
    m = NOTES ** k; return float(m * (1 - (1 - 1 / m) ** (n * (LEN - k + 1))))


def times(a, b): return boot_band(lambda x, y: x / y, a, b)


def main():
    out = checked(); hand = make_field()[0]; K = {k: kinds_by_songs(hand, k) for k in (2, 3, 4)}; m = K[3]
    out["main"] = {"kinds_20": mean_band(m[:, 19]), "kinds_40": mean_band(m[:, 39]), "times": times(m[:, 39], m[:, 19]),
                   "rule_20": rule(20), "rule_40": rule(40), "rule_times": rule(40) / rule(20), "all_orders": NOTES ** 3, "places_20": 20 * 30, "places_40": 40 * 30}
    r = m[:, 39] / m[:, 19]; out["times_by_set_min_10_50_90_max"] = [float(r.min())] + [float(q_inv(r, q)) for q in (.1, .5, .9)] + [float(r.max())]
    out["by_songs"] = {str(n): {"kinds": mean_band(m[:, n - 1]), "rule": rule(n), "even": rule_even(n)} for n in SONGS_AT}
    out["doubling"] = {f"{a}_to_{b}": {"times": times(m[:, b - 1], m[:, a - 1]), "rule": rule(b) / rule(a), "even": rule_even(b) / rule_even(a)} for a, b in PAIRS}
    mean = m.mean(0); out["songs_for_double_of_20"] = int(np.argmax(mean >= 2 * mean[19]) + 1)
    out["by_look"] = {str(k): {"all_orders": NOTES ** k, "kinds_20": mean_band(v[:, 19]), "kinds_40": mean_band(v[:, 39]), "times": times(v[:, 39], v[:, 19]), "rule_times": rule(40, k) / rule(20, k)} for k, v in K.items()}
    x = codes(hand[:, :SONGS], 3).reshape(SETS, -1); one = np.array([(np.unique(v, return_counts=True)[1] == 1).sum() for v in x])
    out["once_only_share_pct_20"] = [100 * v for v in ratio_band(one, m[:, 19])]
    out["rows_with_next_20"] = mean_band([len(np.unique(v)) for v in codes(hand[:, :SONGS], 3)[..., :-1].reshape(SETS, -1)])
    out["by_bias"] = {}; curve = {"main": mean}
    for nm, b in NAMES.items():
        v = m if nm == "main" else kinds_by_songs(make_field(bias=b)[0], 3); curve[nm] = v.mean(0)
        out["by_bias"][nm] = {"power": b, "kinds_20": mean_band(v[:, 19]), "kinds_40": mean_band(v[:, 39]), "times": times(v[:, 39], v[:, 19]), "rule_times": rule(40, 3, b) / rule(20, 3, b), "times_20_to_100": times(v[:, 99], v[:, 19])}
    out["remake"] = {}
    for s in REMAKES:
        v = kinds_by_songs(make_field(s)[0][:, :40], 3); out["remake"][str(s)] = {"kinds_20": mean_band(v[:, 19]), "kinds_40": mean_band(v[:, 39]), "times": times(v[:, 39], v[:, 19])}
    dump(out, "a3433_main.json")
    write(RES / "by_songs.csv", [{"songs": n, "places": n * 30, "kinds": d["kinds"][0], "kinds_low": d["kinds"][1], "kinds_high": d["kinds"][2], "rule": d["rule"], "even": d["even"]} for n, d in ((int(k), v) for k, v in out["by_songs"].items())])
    ns = np.arange(1, 101); rl = np.array([rule(int(n)) for n in ns])
    write(DATA / "kinds_1_to_100.csv", [{"songs": int(n), "kinds_weak": float(curve["weak"][n - 1]), "kinds_main": float(mean[n - 1]), "kinds_strong": float(curve["strong"][n - 1]), "rule_main": float(rl[n - 1])} for n in ns])

    # 図1：曲の数と種類の数
    fig, ax = plt.subplots(figsize=(9, 5)); ax.plot(ns, mean, color=ORANGE, lw=3.2, label="数えた種類（1,000組の平均）"); ax.plot(ns, rl, color=INK, lw=1.3, ls=":", label="式の値")
    ax.plot([0, 50], [0, 2.5 * mean[19]], color=INK, lw=.8, ls=(0, (6, 4)), label="20曲のときの種類に、曲の数の倍を掛けた線")
    ax.plot([20, 40], mean[[19, 39]], "o", color=ORANGE, ms=8)
    ax.text(21.5, mean[19] - 22, f"20曲：{t(mean[19])}種類", fontsize=11); ax.text(41, mean[39] - 26, f"40曲：{t(mean[39])}種類（{t(out['main']['times'][0], 2)}倍）", fontsize=11)
    ax.set(xlim=(0, 101), ylim=(0, 620), xlabel="手本の曲の数（1曲32音）", ylabel="手本に出てきた3音の並びの種類"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("この場では、曲を倍にしても並びの種類は1.4倍ほど"); save(fig, "a3433_by_songs.png", SRC + "。3音の並びは全部で1,728通り")

    # 図2：倍にするたびの伸び
    lab = [f"{a}曲→{b}曲" for a, b in PAIRS[:4]]; v = [out["doubling"][f"{a}_to_{b}"] for a, b in PAIRS[:4]]; fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, d in enumerate(v):
        q = d["times"]; ax.bar(i, q[0], width=.55, color=ORANGE, label="数えた値" if i == 0 else None); ax.vlines(i, q[1], q[2], color=INK, lw=1.4); ax.text(i, q[1] - .13, t(q[0], 2) + "倍", ha="center", fontsize=12)
        ax.hlines(d["even"], i - .36, i + .36, color=INK, ls=":", lw=1.6, label="どの並びも同じ割合で出るとした式" if i == 0 else None)
    ax.axhline(2, color=INK, lw=.8, ls=(0, (6, 4)), label="2倍の線"); ax.set_xticks(range(4), lab); ax.set(ylim=(0, 2.6), ylabel="3音の並びの種類は何倍か"); ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=9.5)
    ax.set_title("同じ「倍」でも、曲が多いほど種類の伸びは小さい"); save(fig, "a3433_each_doubling.png", SRC + "。棒の先の細い線は95%の幅（短いので、ほとんど見えない）")

    # 図3：見る音の数・偏りで変わる
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    for i, (k, c) in enumerate(((2, BLUE), (3, ORANGE), (4, GREEN))):
        q = out["by_look"][str(k)]["times"]; a1.bar(i, q[0], width=.55, color=c); a1.vlines(i, q[1], q[2], color=INK, lw=1.4); a1.text(i, q[2] + .04, t(q[0], 2) + "倍", ha="center", fontsize=11.5)
    a1.set_xticks(range(3), ["2音の並び\n（144通り）", "3音の並び\n（1,728通り）", "4音の並び\n（20,736通り）"]); a1.set_title("並びの長さを変える（主の偏り）", fontsize=11.5)
    for i, nm in enumerate(NAMES):
        q = out["by_bias"][nm]["times"]; a2.bar(i, q[0], width=.55, color=ORANGE); a2.vlines(i, q[1], q[2], color=INK, lw=1.4); a2.text(i, q[2] + .04, t(q[0], 2) + "倍", ha="center", fontsize=11.5)
    a2.set_xticks(range(3), ["弱い偏り", "主の偏り", "強い偏り"]); a2.set_title("偏りの強さを変える（3音の並び）", fontsize=11.5)
    for a in (a1, a2): a.axhline(2, color=INK, lw=.8, ls=(0, (6, 4)))
    a1.text(-.4, 2.03, "2倍の線", fontsize=9.5); a1.set(ylim=(0, 2.25), ylabel="40曲の種類は20曲の何倍か"); fig.suptitle("長い並びほど、偏りが弱いほど、2倍に近づく", fontsize=13); fig.tight_layout()
    save(fig, "a3433_look_and_bias.png", SRC + "。手本20曲から40曲へ。棒の先の細い線は95%の幅")


if __name__ == "__main__":
    main()
