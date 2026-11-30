"""1655 休んだ人に、あとで埋め合わせて入れる決まりにすると、回数の偏りはどれだけ消え、何日のずれが残るのか（当番の回り方）

企画72の共通の場：架空の職場の大人の集まりの当番（1営業日に1人、記号 A〜I の9人）。
暦は 52週×月〜金＝260日、休業日10日で営業日250日。休みは1人1営業日あたり4%で、人・日ごとに別々にでたらめ。
比べる決まり（埋め合わせの決まりはこの記事で置いたもの）：
  ① 飛ばすだけ（共通の場の既定）：札の人から順に見て最初に休んでいない人が当番、札はその人の次へ。飛ばされた人は番をなくす
  ② すぐ埋め合わせ：①で飛ばされた人は「借り」を1つ持つ。次の営業日から、借りのある人が休んでいなければ、
     札より先にその人が当番に入る（借りの古い人から。同じ日の借りは札の順で A に近い人から）。この日は札を動かさない
  ③ 一回りの終わりに埋め合わせ：借りのある人は、札が A に戻った日に、札より先に入る（休んでいれば次の回りへ）。
     この日は札を動かさない
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1655            # 場面の乱数（記事番号）
FIELD_SEED = 1653      # 共通の場の乱数（企画72の最初の記事番号）
N_DAYS = 260
P_ABS = 0.04
N_BASE = 9
YEARS = 10_000
K = 32                 # 1人が同時に持てる借りの数の上限（越えたら止める）
NAMES = list("ABCDEFGHIJ")
WD = ["月", "火", "水", "木", "金"]
RULES = {"skip": "①飛ばすだけ", "next": "②すぐ埋め合わせ", "round": "③一回りの終わりに埋め合わせ"}
SRC = "出典：架空の職場の当番（企画72の共通の場。作成者が置いた暦・休業日と、休みの乱数 seed 1653・1655）"


def holidays():
    mon = [5 * (w - 1) + 1 for w in (10, 20, 30, 40, 50)]
    w26 = [5 * 25 + 4, 5 * 25 + 5]
    w52 = [5 * 51 + 3, 5 * 51 + 4, 5 * 51 + 5]
    return sorted(mon + w26 + w52)


HOL = holidays()
OPEN = np.ones(N_DAYS, bool)
OPEN[np.array(HOL) - 1] = False
WEEKDAY = np.arange(N_DAYS) % 5
OPEN_IDX = np.nonzero(OPEN)[0]


def example_absent():
    rng = np.random.default_rng(FIELD_SEED)
    return rng.random((N_DAYS, 10)) < P_ABS


def quant(x, p):
    """小さい順に並べて累積の割合が初めて p 以上になる値（補間しない）"""
    s = np.sort(np.asarray(x).ravel())
    if len(s) == 0:
        return float("nan")
    k = int(np.ceil(p * len(s))) - 1
    return s[max(k, 0)]


def rotate(absent, rule):
    """absent: (Y, 260, n)。rule は skip / next / round。
    返す：回数 (Y, n)、埋め合わせまでの営業日の数（1次元）、年末に残った借り (Y, n)、埋め合わせの日数 (Y,)、
    当番 (Y, 260)（休業日・当番なしは −1）、埋め合わせの日の印 (Y, 260)、当番なしの日数"""
    Y, _, n = absent.shape
    ar = np.arange(Y)
    ptr = np.zeros(Y, int)
    cnt = np.zeros((Y, n), int)
    q = np.zeros((Y, n, K), int)        # 借りの日（営業日の番号）の待ち行列
    head = np.zeros((Y, n), int)
    size = np.zeros((Y, n), int)
    duty = np.full((Y, N_DAYS), -1, int)
    mk = np.zeros((Y, N_DAYS), bool)
    delays = []
    nmake = np.zeros(Y, int)
    nskip = np.zeros(Y, int)
    nobody = 0
    BIG = 10 ** 9
    for b, d in enumerate(OPEN_IDX):
        ab = absent[:, d, :]
        who = np.full(Y, -1, int)
        # 埋め合わせ
        if rule != "skip":
            hd = np.take_along_axis(q, (head % K)[:, :, None], axis=2)[:, :, 0]
            elig = (size > 0) & ~ab
            if rule == "round":
                elig &= (ptr == 0)[:, None]
            key = np.where(elig, hd * n + np.arange(n)[None, :], BIG)
            j = key.argmin(axis=1)
            use = key[ar, j] < BIG
            yy = ar[use]
            jj = j[use]
            delays.append(b - hd[yy, jj])
            head[yy, jj] += 1
            size[yy, jj] -= 1
            who[use] = jj
            mk[yy, d] = True
            nmake += use
        # ふつうの番（埋め合わせの日は札を動かさない）
        normal = who < 0
        for k in range(n):
            c = (ptr + k) % n
            free = normal & (who < 0)
            isab = ab[ar, c]
            sk = free & isab
            nskip += sk
            if rule != "skip" and sk.any():
                ys = ar[sk]
                cs = c[sk]
                pos = (head[ys, cs] + size[ys, cs]) % K
                if (size[ys, cs] >= K).any():
                    raise RuntimeError("借りの数が上限を越えた")
                q[ys, cs, pos] = b
                size[ys, cs] += 1
            ok = free & ~isab
            who[ok] = c[ok]
        has = who >= 0
        nobody += int((~has).sum())
        duty[ar[has], d] = who[has]
        cnt[ar[has], who[has]] += 1
        adv = normal & has
        ptr[adv] = (who[adv] + 1) % n
    dl = np.concatenate(delays) if delays else np.zeros(0, int)
    rotate.nskip = nskip
    return cnt, dl, size.copy(), nmake, duty, mk, nobody


def summarize(cnt, dl, left, nmake):
    n = cnt.shape[1]
    gap = cnt.max(axis=1) - cnt.min(axis=1)
    ratio = cnt.max(axis=1) / (cnt.sum(axis=1) / n)
    tot_left = left.sum(axis=1)
    out = {
        "people": n,
        "duty_days_mean": float(cnt.sum(axis=1).mean()),
        "gap_mean": float(gap.mean()),
        "gap_q10": int(quant(gap, 0.1)), "gap_q50": int(quant(gap, 0.5)), "gap_q90": int(quant(gap, 0.9)),
        "gap_max": int(gap.max()),
        "share_gap_le1": float((gap <= 1).mean()),
        "share_gap_ge3": float((gap >= 3).mean()),
        "max_over_mean_mean": float(ratio.mean()),
        "makeups_per_year_mean": float(nmake.mean()),
        "delay_n": int(len(dl)),
        "delay_mean": float(dl.mean()) if len(dl) else float("nan"),
        "delay_q50": float(quant(dl, 0.5)), "delay_q90": float(quant(dl, 0.9)),
        "delay_max": float(dl.max()) if len(dl) else float("nan"),
        "delay_share_1day": float((dl == 1).mean()) if len(dl) else float("nan"),
        "left_debts_per_year_mean": float(tot_left.mean()),
        "share_years_with_left_debt": float((tot_left > 0).mean()),
    }
    return out, gap, dl


def main():
    t0 = time.time()
    ex = example_absent()
    res = {"field_check": { "holidays_day_numbers": HOL,
                           "open_days": int(OPEN.sum()),
                           "example_absent_total_260x10": int(ex.sum()),
                           "example_absent_open_AtoI": int(ex[OPEN][:, :9].sum()),
                           "expected_total_260x10": 132, "expected_open_AtoI": 118},
           "rules": RULES}

    # 例の1年（共通の場の休み、A〜I の列）
    ex_rows = []
    days = pd.DataFrame({"day": np.arange(1, N_DAYS + 1), "weekday": [WD[k] for k in WEEKDAY],
                         "open": OPEN.astype(int)})
    for c, name in enumerate(NAMES[:N_BASE]):
        days[f"absent_{name}"] = ex[:, c].astype(int)
    res["example_year"] = {}
    for rk, rl in RULES.items():
        cnt, dl, left, nmake, duty, mk, nb = rotate(ex[None, :, :N_BASE], rk)
        for i in range(N_BASE):
            ex_rows.append({"rule": rl, "person": NAMES[i], "count": int(cnt[0, i]), "left_debt": int(left[0, i])})
        res["example_year"][rk] = {"counts": dict(zip(NAMES[:N_BASE], cnt[0].tolist())),
                                   "gap": int(cnt.max() - cnt.min()),
                                   "skipped": int(rotate.nskip[0]),
                                   "makeups": int(nmake[0]), "left_debts": int(left.sum()),
                                   "delay_mean": float(dl.mean()) if len(dl) else None,
                                   "delay_max": int(dl.max()) if len(dl) else None,
                                   "days_without_duty": nb}
        days[f"duty_{rk}"] = [NAMES[x] if x >= 0 else "" for x in duty[0]]
        days[f"makeup_{rk}"] = mk[0].astype(int)
    pd.DataFrame(ex_rows).to_csv(RES / "example_year_counts.csv", index=False)
    days.to_csv(DATA / "example_year_9people.csv", index=False)

    # 10,000年（人数ごとに種 1655 から引き直す。休みの割合は同じ乱数のしきい値だけ変える。3つの決まりは同じ休みで比べる）
    rows = []
    gap_dist = {}
    delay_dist = {}
    for n in [9, 7, 10]:
        U = np.random.default_rng(SEED).random((YEARS, N_DAYS, n))
        for p in [0.02, 0.04, 0.08]:
            A = U < p
            for rk, rl in RULES.items():
                cnt, dl, left, nmake, _, _, nobody = rotate(A, rk)
                s, gap, dl = summarize(cnt, dl, left, nmake)
                rows.append({"rule": rl, "p_absent": p, "years": YEARS, "days_without_duty": nobody, **s})
                if n == N_BASE and p == P_ABS:
                    gap_dist[rk] = gap
                    delay_dist[rk] = dl
    sim = pd.DataFrame(rows)
    sim.to_csv(RES / "sim_summary.csv", index=False)
    base = sim[(sim.people == N_BASE) & (sim.p_absent == P_ABS)].set_index("rule")
    res["sim_base"] = {rk: base.loc[rl].to_dict() for rk, rl in RULES.items()}
    res["years"] = YEARS

    # 分布の表
    g_rows = []
    for rk, rl in RULES.items():
        vc = pd.Series(gap_dist[rk]).value_counts()
        for g in range(0, 9):
            g_rows.append({"rule": rl, "gap": g, "years": int(vc.get(g, 0)), "share": vc.get(g, 0) / YEARS})
    pd.DataFrame(g_rows).to_csv(RES / "gap_distribution_base.csv", index=False)
    d_rows = []
    for rk in ["next", "round"]:
        dl = delay_dist[rk]
        for v in range(1, 31):
            d_rows.append({"rule": RULES[rk], "delay_days": v, "count": int((dl == v).sum()),
                           "share": float((dl == v).mean())})
        d_rows.append({"rule": RULES[rk], "delay_days": "31以上", "count": int((dl > 30).sum()),
                       "share": float((dl > 30).mean())})
    pd.DataFrame(d_rows).to_csv(RES / "delay_distribution_base.csv", index=False)

    # ---------- 図1：回数の差の分布（3つの決まり） ----------
    fig, ax = plt.subplots(figsize=(8, 4.3))
    w = 0.27
    cols = {"skip": GRAY, "next": BLUE, "round": ORANGE}
    gx = np.arange(0, 9)
    for k, (rk, rl) in enumerate(RULES.items()):
        vc = pd.Series(gap_dist[rk]).value_counts()
        v = np.array([vc.get(g, 0) for g in gx]) / YEARS * 100
        ax.bar(gx + (k - 1) * w, v, w, color=cols[rk], label=rl)
    ax.set_xticks(gx)
    ax.set_xlabel("いちばん多い人の回数 − いちばん少ない人の回数（回）")
    ax.set_ylabel("年の割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("9人・休み4%で10,000年回したときの回数の差")
    ax.legend(frameon=False)
    save(fig, "a1655_gap_by_rule.png", SRC)

    # ---------- 図2：埋め合わせまでの営業日の分布 ----------
    fig, ax = plt.subplots(figsize=(8, 4.3))
    vx = np.arange(1, 21)
    for k, rk in enumerate(["next", "round"]):
        dl = delay_dist[rk]
        v = np.array([(dl == x).mean() for x in vx]) * 100
        ax.bar(vx + (k - 0.5) * 0.4, v, 0.4, color=cols[rk], label=RULES[rk])
    ax.set_xticks(vx)
    ax.set_xlabel("休んで飛ばされた日から埋め合わせた日までの営業日の数（20日まで）")
    ax.set_ylabel("埋め合わせの割合（%）")
    ax.set_ylim(0, None)
    ax.set_title("埋め合わせまでの日数（9人・休み4%、10,000年）")
    ax.legend(frameon=False)
    save(fig, "a1655_delay.png", SRC)

    # ---------- 図3：人数・休みの割合での差の平均と、平均の日数 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    labels = []
    for n in [7, 9, 10]:
        for p in [0.02, 0.04, 0.08]:
            labels.append((n, p))
    xx = np.arange(len(labels))
    for k, (rk, rl) in enumerate(RULES.items()):
        v = [sim[(sim.rule == rl) & (sim.people == n) & (sim.p_absent == p)].gap_mean.iloc[0] for n, p in labels]
        axes[0].bar(xx + (k - 1) * w, v, w, color=cols[rk], label=rl)
    for k, rk in enumerate(["next", "round"]):
        v = [sim[(sim.rule == RULES[rk]) & (sim.people == n) & (sim.p_absent == p)].delay_mean.iloc[0]
             for n, p in labels]
        axes[1].bar(xx + (k - 0.5) * 0.4, v, 0.4, color=cols[rk], label=RULES[rk])
    for ax in axes:
        ax.set_xticks(xx)
        ax.set_xticklabels([f"{n}人\n{int(p * 100)}%" for n, p in labels], fontsize=9)
    axes[0].set_ylim(0, 6.5)
    axes[1].set_ylim(0, 9)
    axes[0].set_ylabel("回数の差の平均（回）")
    axes[0].set_title("いちばん多い人と少ない人の差", fontsize=12)
    axes[1].set_ylabel("埋め合わせまでの営業日の平均（日）")
    axes[1].set_title("埋め合わせまでの日数", fontsize=12)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[1].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("人数と休みの割合を変えた確かめ（10,000年の平均）", y=1.02)
    fig.tight_layout()
    save(fig, "a1655_robust.png", SRC)

    with open(RES / "a1655_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    print(f"{time.time() - t0:.1f} 秒")


if __name__ == "__main__":
    main()
