"""2729 偏ったデータで1台だけ使用の割合が95%のとき、連鎖の何%がその台から始まるのか？（止まる台の連鎖）

企画161の共通の場（場の種2721、台10・20,000回）で、台0 だけ使用の割合を95%に置き（台0 の v は使わない）、
ほかの9台は平均85%・±5ポイント（共通の場のとおり）。受け持たせ方は残り全部で均等。
最初に止まる台はどの台も同じ割合（共通の場の r）。「連鎖」＝最初の台のほかに1台以上止まった回。
数える量：連鎖が起きる回の割合、連鎖のうち95%の台が最初に止まった回の割合、最初に止まった台ごとの連鎖の割合、
何回り目に止まったか（95%の台が2番目に止まるか）。
確かめ：ほかの台の平均80〜90%（1ポイント刻み）、95%の台を2台（台0・台1）、場を作り直す（seed 2729×100＋1〜5。
企画の詳しい決まり の見込みと照らすため seed 2721×100＋1〜5 も）。
場面の乱数は使っていない（場の乱数に置き方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, loads, first_mask, cascade_equal, n_stopped, field_check, FIELD_EXPECTED,
                    round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2729
HOT = 0.95
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画161の共通の場、乱数 seed 2721"


def fmt(x, nd):
    return f"{round_half_up(round(float(x), 10), nd):.{nd}f}"


def equal_rounds(u, failed0, cap=1.0):
    """残り全部で均等（common.cascade_equal と同じ決まり）で、何回り目に止まったかを返す。
    0＝最初に止まった台、1以上＝その回りで止まった、−1＝止まらない"""
    u = np.asarray(u, float); dead = failed0.copy()
    rnd = np.where(failed0, 0, -1)
    tot = u.sum(1)
    k_round = 0
    while True:
        alive = ~dead
        k = alive.sum(1)
        S = tot - np.where(alive, u, 0).sum(1)
        L = u + np.where(k > 0, S / np.maximum(k, 1), 0)[:, None]
        new = alive & (L > cap)
        if not new.any():
            return rnd
        k_round += 1
        rnd[new] = k_round
        dead |= new


def hot_u(F, m, hot_idx=(0,)):
    u = loads(F, 10, m).copy()
    for i in hot_idx:
        u[:, i] = HOT
    return u


def summary(F, m, hot_idx=(0,)):
    f0 = first_mask(F); first = np.argmax(f0, 1)
    u = hot_u(F, m, hot_idx)
    dead = cascade_equal(u, f0)
    x = n_stopped(dead, f0)
    cas = x > 0
    from_hot = np.isin(first, hot_idx)
    r = {"m_other": m, "hot_machines": list(hot_idx),
         "cascade_pct": float(cas.mean() * 100),
         "from_hot_pct_of_cascades": float((cas & from_hot).sum() / max(cas.sum(), 1) * 100),
         "hot_first_pct_of_runs": float(from_hot.mean() * 100),
         "hot_start_cascade_pct": float(cas[from_hot].mean() * 100),
         "other_start_cascade_pct": float(cas[~from_hot].mean() * 100),
         "mean_stopped": float(x.mean()), "all_pct": float((x == 9).mean() * 100),
         "middle_pct": float(((x > 0) & (x < 9)).mean() * 100),
         "n_cascades": int(cas.sum()), "n_cascades_from_hot": int((cas & from_hot).sum())}
    x0 = n_stopped(cascade_equal(loads(F, 10, m), f0), f0)
    r["no_hot_cascade_pct"] = float((x0 > 0).mean() * 100)
    return r, u, f0, first, dead, x


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()

    # ---- 主な値：ほかの台85%、台0 が95% ----
    m, u, f0, first, dead, x = summary(F, 0.85)
    cas = x > 0
    rnd = equal_rounds(u, f0)
    assert np.array_equal(rnd >= 0, dead)
    # 最初に止まった台ごとの連鎖の割合
    m["by_first_machine"] = [{"machine": i, "runs": int((first == i).sum()), "cascade_pct": float(cas[first == i].mean() * 100),
                              "all_pct": float((x[first == i] == 9).mean() * 100)} for i in range(10)]
    # ほかの台が最初に止まった連鎖：1回り目に止まった台の中身
    oc = cas & (first != 0)
    r1 = rnd == 1
    hot_r1 = r1[:, 0]
    others_r1 = r1[:, 1:].sum(1) - 0  # 台0 以外で1回り目に止まった台の数（最初の台は0回り目なので入らない）
    m["other_start"] = {
        "n": int(oc.sum()),
        "hot_in_round1_pct": float(hot_r1[oc].mean() * 100),
        "hot_only_round1_pct": float((hot_r1 & (others_r1 == 0))[oc].mean() * 100),
        "hot_and_others_round1_pct": float((hot_r1 & (others_r1 > 0))[oc].mean() * 100),
        "others_only_round1_pct": float((~hot_r1 & (others_r1 > 0))[oc].mean() * 100),
        "rounds_mean": float(rnd.max(1)[oc].mean()),
    }
    hc = cas & (first == 0)
    m["hot_start"] = {"n": int(hc.sum()), "rounds_mean": float(rnd.max(1)[hc].mean()),
                      "all_pct_of_cascades": float((x[hc] == 9).mean() * 100),
                      "max_other_u_mean_when_cascade": float(u[hc, 1:].max(1).mean()),
                      "max_other_u_mean_when_no_cascade": float(u[(first == 0) & ~cas, 1:].max(1).mean())}
    # 95%の台が最初に止まったとき：受け持ち分＝95%÷9（作りどおり）。ほかの台のいちばん高い台が 100%−95%÷9 を超えれば連鎖
    m["hot_share_per_machine"] = HOT / 9
    m["hot_start_line"] = 1 - HOT / 9
    m["hot_start_formula_check_pct"] = float(((u[:, 1:].max(1) > 1 - HOT / 9)[first == 0]).mean() * 100)
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：ほかの台の平均80〜90% ----
    grid = []
    for mo in np.round(np.arange(0.80, 0.9001, 0.01), 2):
        g = summary(F, float(mo))[0]
        grid.append({k: g[k] for k in ("m_other", "cascade_pct", "from_hot_pct_of_cascades", "hot_start_cascade_pct",
                                        "other_start_cascade_pct", "mean_stopped", "all_pct", "no_hot_cascade_pct")})
    out["grid_other_m"] = grid
    # ---- 確かめ2：95%の台を2台 ----
    out["two_hot"] = summary(F, 0.85, hot_idx=(0, 1))[0]
    # ---- 確かめ3：場を作り直す ----
    ref = []
    for k in range(1, 6):
        s = NO * 100 + k
        g = summary(make_field(seed=s), 0.85)[0]
        ref.append({"seed": s, "cascade_pct": g["cascade_pct"], "from_hot_pct_of_cascades": g["from_hot_pct_of_cascades"],
                    "hot_first_pct_of_runs": g["hot_first_pct_of_runs"], "hot_start_cascade_pct": g["hot_start_cascade_pct"],
                    "other_start_cascade_pct": g["other_start_cascade_pct"], "no_hot_cascade_pct": g["no_hot_cascade_pct"]})
    out["refield"] = ref
    # 企画の詳しい決まり の見込み（4.096〜4.556%）は seed 2721×100＋k で作り直した値。照らすために同じ種でも数える
    out["refield_seed2721x100"] = [{"seed": 2721 * 100 + k, "from_hot_pct_of_cascades":
                                    summary(make_field(seed=2721 * 100 + k), 0.85)[0]["from_hot_pct_of_cascades"]} for k in range(1, 6)]
    print("checks", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows_):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows_[0].keys()); f.write(",".join(ks) + "\n")
            for r_ in rows_:
                f.write(",".join(f"{r_[k]:.6f}" if isinstance(r_[k], float) else str(r_[k]) for k in ks) + "\n")
    wcsv(RES / "grid_other_m.csv", grid)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "by_first_machine.csv", m["by_first_machine"])

    # ---- 図1：最初に止まった台ごとの、連鎖が起きた割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ys = [b["cascade_pct"] for b in m["by_first_machine"]]
    ax.bar(range(10), ys, color=[ORANGE] + [BLUE] * 9, width=0.65)
    for i, y in enumerate(ys):
        ax.text(i, y + 1.5, fmt(y, 1) + "%", ha="center", fontsize=8.5)
    ax.set_xticks(range(10)); ax.set_xticklabels(["台0\n（95%）"] + [f"台{i}" for i in range(1, 10)])
    ax.set_ylim(0, 112); ax.set_ylabel("連鎖が起きた回の割合（%）")
    ax.set_xlabel("最初に止まった台（どの台も約1割の回）")
    ax.set_title("最初に止まった台ごとの連鎖の割合（ほかの9台は平均85%・±5ポイント）")
    save(fig, f"a{NO}_by_first_machine.png", SRC + "。残り全部で均等に受け持つ。20,000回", y=-0.07)

    # ---- 図2：ほかの台の平均を変える ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    xs = [g["m_other"] * 100 for g in grid]
    ax.plot(xs, [g["cascade_pct"] for g in grid], "-o", color=BLUE, ms=4, label="連鎖が起きた回（95%の台あり）")
    ax.plot(xs, [g["no_hot_cascade_pct"] for g in grid], "--s", color=GRAY, ms=4, label="連鎖が起きた回（95%の台なし）")
    ax.plot(xs, [g["from_hot_pct_of_cascades"] for g in grid], "-^", color=ORANGE, ms=5, label="連鎖のうち95%の台から始まった割合")
    ax.axhline(10, color=GRAY, lw=0.8, ls=":")
    ax.text(80.1, 11.5, "どの台も同じなら1割", fontsize=8, color=GRAY)
    ax.set_xlabel("ほかの9台の使用の割合の平均（%）"); ax.set_ylabel("割合（%）")
    ax.set_ylim(-3, 105); ax.set_xticks(range(80, 91))
    ax.set_title("ほかの台の平均を80〜90%に変えると")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", bbox_to_anchor=(1.0, 0.14))
    save(fig, f"a{NO}_by_other_mean.png", SRC + "。台0 だけ95%、残り全部で均等に受け持つ")

    # ---- 図3：95%の台が最初に止まった回の、ほかの9台のいちばん高い使用の割合 ----
    hs = first == 0
    mx = u[hs, 1:].max(1) * 100
    bins = np.arange(85.0, 90.01, 0.25)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.hist(mx[~cas[hs]], bins=bins, color=GRAY, label=f"連鎖なし（{fmt(100 - m['hot_start_cascade_pct'], 2)}%）")
    ax.hist(mx[cas[hs]], bins=bins, color=ORANGE, label=f"連鎖あり（{fmt(m['hot_start_cascade_pct'], 2)}%）")
    line = m["hot_start_line"] * 100
    ax.axvline(line, color=INK, lw=1, ls="--")
    ax.text(line - 0.08, ax.get_ylim()[1] * 0.62, f"100%−95%÷9\n＝{fmt(line, 2)}%", fontsize=9, ha="right")
    ax.set_xlabel("ほかの9台のうち、いちばん高い台の使用の割合（%）"); ax.set_ylabel("回数")
    ax.set_title(f"95%の台が最初に止まった{int(hs.sum()):,}回で、連鎖が起きたかどうか")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_hot_start_max_other.png", SRC + "。ほかの9台は平均85%・±5ポイント、残り全部で均等に受け持つ")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
