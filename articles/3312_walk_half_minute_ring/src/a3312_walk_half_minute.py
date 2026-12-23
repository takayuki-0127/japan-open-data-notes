"""3312 隣の台へ歩くのに0.5分かかると、輪に並んだ10台の動く割合は何ポイント下がり、近い台から直す決まりでそのうち何割を取り戻せるのか？（機械の受け持ち）

歩く時間なし・歩く時間あり（止まった順）・歩く時間あり（近い台から）の3つを、同じ機械・同じ回の乱数で比べる。
取り戻した割合＝（近い台から−止まった順）÷（歩く時間なし−止まった順）。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の機械の持ち場（乱数の種 3309）"
REMAKE = tuple(330901 + i for i in range(5))


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")


def checked():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED, "共通の場の確かめの値と合わない"
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


N, WALK = 10, .5                         # 台の数と、隣の台まで歩く時間（分）
KEYS = ("none", "order", "near")
NAMES = {"none": "歩く時間なし", "order": "止まった順に直す", "near": "近い台から直す"}
COLORS = {"none": BLUE, "order": ORANGE, "near": GREEN}


def three(n=N, walk=WALK, **k):
    T, R = make_field(n, **k)
    return {"none": watch(T, R), "order": watch(T, R, walk=walk), "near": watch(T, R, walk=walk, rule="near")}


def compare(X):
    z, a, b = (running_pct(X[k]) for k in KEYS)
    return {"none": mean_band(z), "order": mean_band(a), "near": mean_band(b), "drop": mean_band(z - a), "back": mean_band(b - a),
            "back_share_pct": boot_band(lambda p, q, r: 100 * (r - q) / (p - q), z, a, b)}


def wait_of(W):
    m = (W["stop"] >= WARM) & (W["stop"] < END)
    return (W["begin"] - W["stop"])[m]


def choices(W):
    """手が空いて次の台へ向かうとき、止まっている台は何台あるか。平均の台数と、2台以上・3台以上の割合（%）"""
    j = np.arange(len(W["go"])); d = []
    for r in range(W["go"].shape[1]):
        g = W["go"][:, r]; m = (g >= WARM) & (g < END)
        d.append((np.searchsorted(np.sort(W["stop"][:, r]), g, side="right") - j)[m])
    d = np.concatenate(d)
    return {"waiting_mean": float(d.mean()), "two_or_more_pct": float(100 * (d >= 2).mean()), "three_or_more_pct": float(100 * (d >= 3).mean())}


def walk_mean(W):
    """1回に歩く時間の平均（分）。数える時間の中で止まった分だけ"""
    m = (W["stop"] >= WARM) & (W["stop"] < END)
    return float((W["begin"] - W["go"])[m].mean())


def tail(W):
    w = wait_of(W)
    return {"q50": float(q_inv(w, .5)), "q90": float(q_inv(w, .9)), "q99": float(q_inv(w, .99)), "over60_pct": float(100 * (w > 60).mean())}


def line(name, n, walk, X, c):
    o, q = tail(X["order"]), tail(X["near"]); p = choices(X["order"])
    r = {"way": name, "machines": n, "walk": walk}
    for k in ("none", "order", "near", "drop", "back", "back_share_pct"):
        r |= {k: c[k][0], k + "_low": c[k][1], k + "_high": c[k][2]}
    return r | {"walk_mean_order": walk_mean(X["order"]), "walk_mean_near": walk_mean(X["near"]), "waiting_mean_order": p["waiting_mean"], "two_or_more_pct_order": p["two_or_more_pct"],
                "q90_order": o["q90"], "q90_near": q["q90"], "q99_order": o["q99"], "q99_near": q["q99"]}


def main():
    out = {"field_check": checked()}
    X = three(); c = compare(X); f = lambda a, b: a / b
    out["main"] = {**c, "wait": {k: boot_band(f, *waits(X[k])) for k in KEYS}, "busy_pct": {k: mean_band(busy_pct(X[k])) for k in KEYS},
                   "walk_mean": {k: walk_mean(X[k]) for k in ("order", "near")}, "tail": {k: tail(X[k]) for k in KEYS}, "choices": {k: choices(X[k]) for k in KEYS},
                   "stops_per_day": {k: float(waits(X[k])[1].mean() / DAYS) for k in KEYS}}
    w = {k: wait_of(X[k]) for k in KEYS}; del X
    rows = []
    for n in (3, 5, 8, 10, 12, 15, 20):
        Y = three(n); rows.append(line("台の数", n, WALK, Y, compare(Y)))
    for v in (.1, .2, 1.0, 2.0):
        Y = three(walk=v); rows.append(line("歩く時間", N, v, Y, compare(Y)))
    for nm, k in (("直す時間 いつも6分", dict(fix_shape=always)), ("直す時間 2分と22分", dict(fix_shape=two_kinds)), ("動く時間 30〜90分のどこも同じ", dict(run_shape=even_half))):
        Y = three(**k); rows.append(line(nm, N, WALK, Y, compare(Y)))
    remake = []
    for s in REMAKE:
        Y = three(seed=s); remake.append({"seed": s, **{k: v for k, v in line("作り直し", N, WALK, Y, compare(Y)).items() if k not in ("way", "machines", "walk")}})
    out |= {"settings": rows, "remake": remake}
    json.dump(out, open(RES / "a3312_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", rows); write_csv(RES / "remake.csv", remake)
    e = np.arange(0, 121, 5.0); h = {k: [100 * float((w[k] > x).mean()) for x in e] for k in KEYS}
    write_csv(DATA / "waits_longer_than.csv", [{"minutes": float(x), **{k: h[k][i] for k in KEYS}} for i, x in enumerate(e)])

    # ---- 図1：動く割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, k in enumerate(KEYS):
        v = c[k]; ax.bar(i, v[0], color=COLORS[k], width=.56); ax.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor=INK, lw=1, capsize=3)
        ax.text(i, v[2] + 1, f"{round_half_up(v[0], 2):.2f}%", ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["歩く時間なし\n（止まった順）", "隣まで0.5分\n止まった順に直す", "隣まで0.5分\n近い台から直す"], fontsize=10); ax.set_ylim(0, 97); ax.set_ylabel("機械の動く割合（%）")
    ax.set_title(f"歩くと{round_half_up(c['drop'][0], 2):.2f}ポイント下がり、近い台からで{round_half_up(c['back'][0], 2):.2f}ポイント戻る")
    save(fig, "a3312_drop_and_back.png", SRC + "。輪に並んだ10台。平均60分動き、平均6分で直る。細い線は幅", y=-.01)

    # ---- 図2：台の数と歩く時間ごとの、取り戻した割合 ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    A = [r for r in rows if r["way"] == "台の数"]; B = sorted([r for r in rows if r["way"] == "歩く時間"] + [r for r in A if r["machines"] == N], key=lambda r: r["walk"])
    for x, q, lab, xl, tt in ((ax[0], A, [f"{r['machines']}台" for r in A], "受け持つ台の数", "台の数を変える（隣まで0.5分）"), (ax[1], B, [f"{r['walk']:g}分" for r in B], "隣の台まで歩く時間", "歩く時間を変える（10台）")):
        v = [r["back_share_pct"] for r in q]; p = np.arange(len(q)); x.bar(p, v, color=GREEN, width=.62)
        x.errorbar(p, v, yerr=[[r["back_share_pct"] - r["back_share_pct_low"] for r in q], [r["back_share_pct_high"] - r["back_share_pct"] for r in q]], fmt="none", ecolor=INK, lw=1, capsize=2)
        for i, r in enumerate(q): x.text(i, max(r["back_share_pct_high"], 0) + 1.2, f"{round_half_up(r['back_share_pct'], 1):.1f}%".replace("-", "−"), ha="center", fontsize=9)
        x.axhline(0, color=INK, lw=.8); x.set_xticks(p); x.set_xticklabels(lab); x.set_xlabel(xl); x.set_title(tt, fontsize=12)
    ax[0].set_ylabel("下がった分のうち、取り戻した割合（%）")
    fig.tight_layout(); save(fig, "a3312_share_by_setting.png", SRC + "。近い台から直す決まりが、止まった順より戻した分の割合。細い線は幅", y=-.01)

    # ---- 図3：長い待ち ----
    fig, ax = plt.subplots(figsize=(8, 4.5)); m = (e >= 0) & (e <= 100)
    for k, ls in (("none", "-"), ("order", "-"), ("near", "-")): ax.plot(e[m], np.array(h[k])[m], color=COLORS[k], ls=ls, lw=2, label=NAMES[k] + ("" if k == "none" else "（隣まで0.5分）"))
    ax.set_yscale("log"); ax.set_ylim(.05, 100); ax.set_yticks([.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"]); ax.set_xlim(0, 100)
    ax.axhline(1, color=INK, lw=.9, ls="--"); ax.text(1, 1.08, "長い方から1%", fontsize=9, va="bottom")
    ax.set_xlabel("直し待ち（分）"); ax.set_ylabel("それより長く待った止まりの割合（%）"); ax.set_title("10台・隣まで0.5分では、近い台からだと長い方の1%の待ちが延びる"); ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a3312_long_waits.png", SRC + "。輪に並んだ10台。縦の目盛りは10倍ごと", y=-.01)


if __name__ == "__main__":
    main()
