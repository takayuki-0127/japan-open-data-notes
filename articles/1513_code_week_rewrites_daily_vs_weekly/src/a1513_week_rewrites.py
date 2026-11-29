"""A1513 同じ行を1週間に何度も書き直したとき、毎日の変更を足した量と、週の初めと終わりを比べた量はどれだけ違うのか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SRC = "出典：架空のアプリの変更の記録（作成者が置いた部分ごとの手の入れ方からの乱数、seed 1513）"
SEED = 1513
PARTS = list("ABCDEFGH")
# 部分ごとの手の入れ方（作成者が置いた値）：1日の変更の数、1つの変更で手を入れる行の数、
# 手入れの種類（書きかえ・書き足し・消す）の割合、その週にすでに手を入れた行をまた選ぶ確率
PART_SET = {
    "A": (4, 6, (0.30, 0.60, 0.10), 0.10),
    "B": (3, 8, (0.50, 0.40, 0.10), 0.30),
    "C": (6, 5, (0.70, 0.20, 0.10), 0.80),
    "D": (2, 10, (0.30, 0.50, 0.20), 0.20),
    "E": (5, 4, (0.60, 0.25, 0.15), 0.60),
    "F": (3, 6, (0.40, 0.50, 0.10), 0.40),
    "G": (1, 12, (0.20, 0.70, 0.10), 0.05),
    "H": (6, 3, (0.50, 0.30, 0.20), 0.70),
}
START_LINES, WEEKS, DAYS = 3000, 8, 5


class Part:
    def __init__(self, rng, n0):
        self.rng = rng
        self.ver = {i: 0 for i in range(n0)}       # 行の番号 → 版（何回書きかえたか）
        self.alive = list(range(n0)); self.pos = {i: i for i in range(n0)}
        self.next_id = n0

    def _remove(self, i):
        k = self.pos.pop(i); last = self.alive.pop()
        if last != i:
            self.alive[k] = last; self.pos[last] = k
        del self.ver[i]

    def _add(self):
        i = self.next_id; self.next_id += 1
        self.ver[i] = 0; self.pos[i] = len(self.alive); self.alive.append(i)
        return i


def diff(start, part):
    """期間の初めの版（start: 行→版、なかった行は None）と今を比べ、足した行・消した行"""
    a = d = 0
    for i, v0 in start.items():
        v1 = part.ver.get(i)
        if v0 is None and v1 is not None:
            a += 1
        elif v0 is not None and v1 is None:
            d += 1
        elif v0 is not None and v0 != v1:
            a += 1; d += 1
    return a, d


def simulate(rng, c_scale=1.0, e_scale=1.0, q_scale=1.0, keep_log=False):
    rows, log, kinds_rows = [], [], []
    for p in PARTS:
        lam_c, lam_e, mix, q = PART_SET[p]
        q = min(0.95, q * q_scale)
        P = Part(rng, START_LINES)
        for w in range(WEEKS):
            wk_start, hot = {}, []          # 週の初めの版、その週に手を入れた行
            hot_set = set()
            touched_days = {}               # 行 → 手を入れた日の数
            sum_change = [0, 0]; sum_day = [0, 0]
            for dday in range(DAYS):
                day_start = {}
                for c in range(rng.poisson(lam_c * c_scale)):
                    ch_start = {}
                    ne = 1 + rng.poisson(max(lam_e * e_scale - 1, 0))
                    for _ in range(ne):
                        kind = rng.choice(3, p=mix)
                        if kind == 1:
                            i = P.next_id
                            for st in (ch_start, day_start, wk_start):
                                st.setdefault(i, None)
                            P._add()
                        else:
                            live_hot = [h for h in hot if h in P.ver] if hot else []
                            if live_hot and rng.random() < q:
                                i = live_hot[rng.integers(len(live_hot))]
                            else:
                                i = P.alive[rng.integers(len(P.alive))]
                            v = P.ver[i]
                            for st in (ch_start, day_start, wk_start):
                                st.setdefault(i, v)
                            if kind == 0:
                                P.ver[i] = v + 1
                            else:
                                P._remove(i)
                        if i not in hot_set:
                            hot_set.add(i); hot.append(i)
                        touched_days.setdefault(i, set()).add(dday)
                    a, d = diff(ch_start, P); sum_change[0] += a; sum_change[1] += d
                    if keep_log and len(log) < 5000:
                        log.append((w + 1, dday + 1, p, c + 1, ne, a, d))
                a, d = diff(day_start, P); sum_day[0] += a; sum_day[1] += d
            a, d = diff(wk_start, P)
            # 週の差に残らなかった分の内わけ：週の中で足して消した行、同じ行を2日以上書きかえた分
            temp = sum(1 for i, v0 in wk_start.items() if v0 is None and i not in P.ver)
            multi = sum(1 for i, s in touched_days.items() if len(s) >= 2)
            rows.append({"week": w + 1, "part": p, "per_change": sum_change[0] + sum_change[1], "per_day": sum_day[0] + sum_day[1],
                         "week_diff": a + d, "week_added": a, "week_deleted": d, "distinct_lines": len(hot_set),
                         "added_then_deleted_in_week": temp, "lines_touched_2plus_days": multi})
    return pd.DataFrame(rows), log


def rank_corr(x, y):
    return float(np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1])


def r3(x):
    return round(float(x), 3)


def summarize(df):
    t = df[["per_change", "per_day", "week_diff", "distinct_lines"]].sum()
    pp = df.groupby("part")[["per_change", "per_day", "week_diff", "distinct_lines"]].mean()
    return {"per_change_over_week": r3(t.per_change / t.week_diff), "per_day_over_week": r3(t.per_day / t.week_diff),
            "rho_day_vs_week": r3(rank_corr(pp.per_day, pp.week_diff)), "rho_change_vs_week": r3(rank_corr(pp.per_change, pp.week_diff)),
            "top_change": str(pp.per_change.idxmax()), "top_day": str(pp.per_day.idxmax()), "top_week": str(pp.week_diff.idxmax()),
            "part_ratio_change_over_week_min": r3((pp.per_change / pp.week_diff).min()), "part_ratio_change_over_week_max": r3((pp.per_change / pp.week_diff).max()),
            "part_ratio_day_over_week_min": r3((pp.per_day / pp.week_diff).min()), "part_ratio_day_over_week_max": r3((pp.per_day / pp.week_diff).max())}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, log = simulate(rng, keep_log=True)
    df.to_csv(DATA / "weekly_parts.csv", index=False)
    pd.DataFrame(log, columns=["week", "day", "part", "change_no", "lines_touched", "added", "deleted"]).to_csv(DATA / "changes_head.csv", index=False)
    pp = df.groupby("part")[["per_change", "per_day", "week_diff", "distinct_lines", "added_then_deleted_in_week", "lines_touched_2plus_days"]].mean()
    pp["day_over_week"] = pp.per_day / pp.week_diff; pp["change_over_week"] = pp.per_change / pp.week_diff
    for k in ["per_change", "per_day", "week_diff"]:
        pp[f"rank_{k}"] = pp[k].rank(ascending=False).astype(int)
    pp = pp.reset_index()
    pp.insert(1, "changes_per_day", [PART_SET[p][0] for p in pp.part]); pp.insert(2, "lines_per_change", [PART_SET[p][1] for p in pp.part])
    pp.insert(3, "repeat_prob", [PART_SET[p][3] for p in pp.part])
    pp.round(3).to_csv(RES / "by_part.csv", index=False)
    tot = df[["per_change", "per_day", "week_diff", "distinct_lines", "added_then_deleted_in_week"]].sum()
    res = {"setup": {"parts": {p: {"changes_per_day": v[0], "lines_per_change_mean": v[1], "mix_rewrite_add_delete": list(v[2]), "repeat_prob": v[3]}
                               for p, v in PART_SET.items()}, "start_lines_per_part": START_LINES, "weeks": WEEKS, "days_per_week": DAYS}}
    res["base"] = {**summarize(df),
                   "weekly_mean_all_parts": {k: round(float(tot[k] / WEEKS), 1) for k in ["per_change", "per_day", "week_diff", "distinct_lines"]},
                   "rank_moves_day_vs_week": int((pp.rank_per_day != pp.rank_week_diff).sum())}
    # 毎日の足し算が週の差より多かった分
    excess = float(tot.per_day - tot.week_diff)
    res["base"]["excess_day_minus_week_per_week"] = round(excess / WEEKS, 1)
    res["base"]["added_then_deleted_per_week"] = round(float(tot.added_then_deleted_in_week / WEEKS), 1)
    res["base"]["share_lines_touched_2plus_days_pct"] = r3(100 * df.lines_touched_2plus_days.sum() / df.distinct_lines.sum())
    # 式どおりの確かめ：前からある行を m 日書きかえると、毎日の足し算は 2m 行、週の差は 2 行（m 倍）
    res["formula"] = {"existing_line_rewritten_on_m_days": "per_day=2m, week_diff=2, ratio=m", "added_then_deleted_in_week": "per_day>=2, week_diff=0"}
    pc = {p: {k: r3(pp.set_index("part").loc[p, k]) for k in ["per_change", "per_day", "week_diff", "distinct_lines", "day_over_week"]} for p in PARTS}
    res["by_part"] = pc
    # くり返し（8週を作り直して40回）
    reps = [summarize(simulate(rng)[0]) for _ in range(40)]
    rp = pd.DataFrame(reps); rp.to_csv(RES / "replicates.csv", index=False)
    res["reps"] = {"n": 40, "per_day_over_week_min": r3(rp.per_day_over_week.min()), "per_day_over_week_max": r3(rp.per_day_over_week.max()),
                   "per_change_over_week_min": r3(rp.per_change_over_week.min()), "per_change_over_week_max": r3(rp.per_change_over_week.max()),
                   "rho_day_vs_week_min": r3(rp.rho_day_vs_week.min()), "rho_day_vs_week_max": r3(rp.rho_day_vs_week.max()),
                   "top_change_C_pct": r3(100 * (rp.top_change == "C").mean()), "top_day_C_pct": r3(100 * (rp.top_day == "C").mean()), "top_week_C_pct": r3(100 * (rp.top_week == "C").mean()),
                   "top_same_pct": r3(100 * (rp.top_day == rp.top_week).mean()),
                   "rho_change_vs_week_min": r3(rp.rho_change_vs_week.min()), "rho_change_vs_week_max": r3(rp.rho_change_vs_week.max())}
    # 確かめ：27通り
    grid = []
    for qs in (0.5, 1.0, 1.5):
        for cs in (0.5, 1.0, 2.0):
            for es in (0.5, 1.0, 2.0):
                s = summarize(simulate(rng, c_scale=cs, e_scale=es, q_scale=qs)[0])
                grid.append({"repeat_scale": qs, "changes_scale": cs, "lines_scale": es, **s})
    g = pd.DataFrame(grid); g.to_csv(RES / "grid.csv", index=False)
    res["grid_summary"] = {"n": len(g), "per_day_over_week_min": r3(g.per_day_over_week.min()), "per_day_over_week_max": r3(g.per_day_over_week.max()),
                           "per_change_over_week_min": r3(g.per_change_over_week.min()), "per_change_over_week_max": r3(g.per_change_over_week.max()),
                           "rho_day_vs_week_min": r3(g.rho_day_vs_week.min()), "rho_day_vs_week_max": r3(g.rho_day_vs_week.max()),
                           "n_top_differs": int((g.top_day != g.top_week).sum()),
                           "rho_change_vs_week_min": r3(g.rho_change_vs_week.min()), "rho_change_vs_week_max": r3(g.rho_change_vs_week.max()),
                           "n_top_change_differs": int((g.top_change != g.top_week).sum())}
    figs(pp, res, g)
    (RES / "a1513_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("done", round(time.time() - t0, 1), "sec")


def figs(pp, res, g):
    # 図1：部分ごとの3つの数え方
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(PARTS)); w = 0.26
    for j, (k, c, lab) in enumerate((("per_change", ORANGE, "変更ごとに足す"), ("per_day", GREEN, "日ごとに足す"), ("week_diff", BLUE, "週の初めと終わりを比べる"))):
        ax.bar(x + (j - 1) * w, pp[k], w, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"部分{p}" for p in pp.part]); ax.set_ylim(0, None)
    ax.set_ylabel("1週間の変更の量（足した行＋消した行）")
    ax.set_title("同じ行を何度も書きかえる部分（C・E・H）は、足すほど大きく見えた（8週の平均）", fontsize=11.5)
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a1513_by_part.png", SRC)
    # 図2：部分ごとの 日ごとに足す ÷ 週の差 と、また選ぶ確率
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(pp.repeat_prob, pp.change_over_week, color=ORANGE, s=45, zorder=3, label="変更ごとに足す÷週の差")
    ax.scatter(pp.repeat_prob, pp.day_over_week, color=GREEN, s=45, zorder=3, marker="s", label="日ごとに足す÷週の差")
    for r in pp.itertuples():
        ax.annotate(r.part, (r.repeat_prob, r.change_over_week), textcoords="offset points", xytext=(-4, 7), fontsize=9, color=ORANGE)
        ax.annotate(r.part, (r.repeat_prob, r.day_over_week), textcoords="offset points", xytext=(6, -10), fontsize=9, color=GREEN)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.set_xlim(0, 1); ax.set_ylim(0, pp.change_over_week.max() * 1.12)
    ax.set_xlabel("その週にすでに手を入れた行をまた選ぶ確率（作成者が置いた値）")
    ax.set_ylabel("週の初めと終わりの差の何倍か（倍）")
    ax.set_title("同じ行に戻る部分ほど、足した量は週の差より大きくなった（8週の平均）", fontsize=11.5)
    save(fig, "a1513_ratio_repeat.png", SRC)
    # 図3：27通り
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.2), sharey=True)
    for ax, qs in zip(axes, (0.5, 1.0, 1.5)):
        d = g[g.repeat_scale == qs].reset_index(drop=True); xx = np.arange(len(d))
        ax.bar(xx - 0.2, d.per_change_over_week, 0.4, color=ORANGE, label="変更ごとに足す÷週の差")
        ax.bar(xx + 0.2, d.per_day_over_week, 0.4, color=GREEN, label="日ごとに足す÷週の差")
        ax.axhline(1, color=GRAY, lw=0.8, ls="--")
        ax.set_xticks(xx); ax.set_xticklabels([f"{r.changes_scale:g}/{r.lines_scale:g}" for r in d.itertuples()], rotation=60, fontsize=8)
        ax.set_title(f"また選ぶ確率：基本の{qs:g}倍", fontsize=10)
    axes[0].set_ylabel("週の差の何倍か（倍）"); axes[0].set_ylim(0, None)
    axes[1].set_xlabel("1日の変更の数／1つの変更で手を入れる行の数（基本の何倍か）")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("27通り：どの通りでも足した量は週の差より大きく、また選ぶ確率が高いほど開いた（アプリ全体）", fontsize=11.5, y=1.03)
    save(fig, "a1513_grid.png", SRC, y=-0.13)


if __name__ == "__main__":
    main()
