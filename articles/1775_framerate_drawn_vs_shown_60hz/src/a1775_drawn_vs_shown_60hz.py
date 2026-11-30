"""1775 1秒に70〜100コマ描いても、60回しか書き換えない画面に出るのは何コマで、描いたコマの何%が一度も画面に出ないのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, frames_nowait, field_check,
                    FIELD_EXPECTED, MEDIANS, REFRESH_60, q_inv, round_half_up)

t0 = time.time()
SRC = "出典：作成者が置いた架空のゲームの場面と描く時間（企画82の共通の場、場の種1773）"
REFRESH_120 = np.floor(np.arange(1, 7201) * 1_000_000 / 120 + 0.5).astype(np.int64)
VARIANTS = [
    ("base", "共通の場（6区間 10〜18ms）", dict()),
    ("no_heavy", "重い処理なし", dict(heavy_p=0.0)),
    ("spread030", "ばらつき0.30", dict(log_sd=0.30)),
    ("flat10", "60秒とも10ms", dict(medians=(10.0,) * 6)),
]


def shown(en, refresh):
    """待たずに出す設定：書き換えの時刻までに描き終わった（以下）いちばん新しいコマを出す。
    返り値：書き換えごとに出たコマの番号（なければ −1）"""
    return np.searchsorted(en, refresh, side="right") - 1


fc = field_check()
fc_ok = fc == FIELD_EXPECTED

runs = []; sec_rows = []
var = {k: dict(unshown=[], shown_fps=[], drawn_fps=[]) for k, _, _ in VARIANTS}
for r, (z, u, s) in enumerate(iter_field()):
    for key, _, kw in VARIANTS:
        st, en, d, sec, idx = frames_nowait(z, u, s, **kw)
        n = len(d)
        sh = shown(en, REFRESH_60)
        uniq = np.unique(sh[sh >= 0])
        var[key]["unshown"].append((1 - len(uniq) / n) * 100)
        var[key]["shown_fps"].append(len(uniq) / 60); var[key]["drawn_fps"].append(n / 60)
        if key != "base":
            continue
        is_shown = np.zeros(n, dtype=bool); is_shown[uniq] = True
        repeat = np.r_[sh[0] < 0, sh[1:] == sh[:-1]]       # 前の書き換えと同じコマ（または何も出ない）
        sh120 = shown(en, REFRESH_120); uniq120 = np.unique(sh120[sh120 >= 0])
        times_shown = np.bincount(sh[sh >= 0], minlength=n)
        runs.append(dict(run=r + 1, n_drawn=n, n_shown_60=len(uniq), unshown_pct_60=(1 - len(uniq) / n) * 100,
                         shown_per_sec_60=len(uniq) / 60, drawn_per_sec=n / 60, repeat_refresh_pct_60=float(repeat.mean() * 100),
                         n_shown_120=len(uniq120), unshown_pct_120=(1 - len(uniq120) / n) * 100, shown_per_sec_120=len(uniq120) / 60,
                         shown_twice_or_more_60=int((times_shown >= 2).sum())))
        # 区間ごと：コマは描き始めた時刻の区間、書き換えはその時刻の区間（k×1,000,000÷60 の時刻）
        rsec = np.minimum((REFRESH_60 - 1) // 10_000_000, 5)
        for k in range(6):
            m = sec == k; mr = rsec == k
            sec_rows.append(dict(run=r + 1, section=k + 1, median_ms=MEDIANS[k], n_drawn=int(m.sum()), n_shown=int(is_shown[m].sum()),
                                 unshown_pct=float((1 - is_shown[m].mean()) * 100), drawn_per_sec=m.sum() / 10,
                                 shown_per_sec=is_shown[m].sum() / 10, repeat_refresh_pct=float(repeat[mr].mean() * 100)))


def summ(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q10=float(q_inv(x, 0.1)), q50=float(q_inv(x, 0.5)),
                q90=float(q_inv(x, 0.9)), min=float(x.min()), max=float(x.max()))


R = {k: np.array([x[k] for x in runs]) for k in runs[0]}
sec_sum = []
for k in range(6):
    rows = [x for x in sec_rows if x["section"] == k + 1]
    g = lambda c: float(np.mean([x[c] for x in rows]))
    dr = g("drawn_per_sec")
    sec_sum.append(dict(section=k + 1, median_ms=MEDIANS[k], drawn_per_sec_mean=dr, shown_per_sec_mean=g("shown_per_sec"),
                        unshown_pct_mean=g("unshown_pct"),
                        unshown_pct_of_sums=(1 - sum(x["n_shown"] for x in rows) / sum(x["n_drawn"] for x in rows)) * 100,
                        unshown_lower_bound_pct=max(0.0, (1 - 60 / dr) * 100), repeat_refresh_pct_mean=g("repeat_refresh_pct")))
var_rows = []
for key, label, _ in VARIANTS:
    var_rows.append(dict(variant=key, label=label, drawn_per_sec_mean=float(np.mean(var[key]["drawn_fps"])),
                         shown_per_sec_mean=float(np.mean(var[key]["shown_fps"])), unshown_pct_mean=float(np.mean(var[key]["unshown"])),
                         unshown_pct_q10=float(q_inv(var[key]["unshown"], 0.1)), unshown_pct_q90=float(q_inv(var[key]["unshown"], 0.9))))

check100 = dict(unshown_pct_60_first100=float(R["unshown_pct_60"][:100].mean()), unshown_pct_120_first100=float(R["unshown_pct_120"][:100].mean()),
                expected=dict(unshown_pct_60_first100=25.30, unshown_pct_120_first100=0.20))
main = dict(field_check=dict(expected=FIELD_EXPECTED, got=fc, match=fc_ok), runs=len(runs),
            drawn_per_sec=summ(R["drawn_per_sec"]), shown_per_sec_60=summ(R["shown_per_sec_60"]), unshown_pct_60=summ(R["unshown_pct_60"]),
            unshown_pct_of_sums_60=float((1 - R["n_shown_60"].sum() / R["n_drawn"].sum()) * 100),
            repeat_refresh_pct_60=summ(R["repeat_refresh_pct_60"]), shown_twice_or_more_60=summ(R["shown_twice_or_more_60"]),
            shown_per_sec_120=summ(R["shown_per_sec_120"]), unshown_pct_120=summ(R["unshown_pct_120"]),
            unshown_lower_bound_whole_pct=float((1 - 60 / R["drawn_per_sec"].mean()) * 100),
            unshown_minus_lower_bound_pt=float(R["unshown_pct_60"].mean() - (1 - 60 / R["drawn_per_sec"].mean()) * 100),
            all_sections_unshown_at_or_above_lower_bound=bool(all(r_["unshown_pct_mean"] >= r_["unshown_lower_bound_pct"] for r_ in sec_sum)),
            runs_sections_unshown_at_or_above_lower_bound=int(sum(x["unshown_pct"] >= max(0.0, (1 - 60 / x["drawn_per_sec"]) * 100) for x in sec_rows)),
            n_run_sections=len(sec_rows),
            runs_whole_unshown_at_or_above_lower_bound=int((R["n_shown_60"] <= 3600).sum()),
            by_section=sec_sum, variants=var_rows, scene_guide_check=check100,
            rounded=dict(unshown_pct_60=round_half_up(R["unshown_pct_60"].mean(), 2), shown_per_sec_60=round_half_up(R["shown_per_sec_60"].mean(), 3),
                         drawn_per_sec=round_half_up(R["drawn_per_sec"].mean(), 3), unshown_pct_120=round_half_up(R["unshown_pct_120"].mean(), 2)))


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for x in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


wcsv(DATA / "runs_1000.csv", runs)
wcsv(DATA / "runs_by_section.csv", sec_rows)
wcsv(RES / "by_section.csv", sec_sum)
wcsv(RES / "variants.csv", var_rows)

# ---- 図1：区間ごとの描いたコマと出たコマ ----
fig, ax = plt.subplots(figsize=(8, 4.4))
x = np.arange(6); w = 0.38
a = [r_["drawn_per_sec_mean"] for r_ in sec_sum]; b = [r_["shown_per_sec_mean"] for r_ in sec_sum]
ax.bar(x - w / 2, a, w, color=BLUE, label="描いたコマ（1秒あたり）")
ax.bar(x + w / 2, b, w, color=ORANGE, label="画面に出たコマ（1秒あたり）")
for i in range(6):
    ax.text(x[i] - w / 2, a[i] + 1, f"{a[i]:.3f}", ha="center", fontsize=8)
    ax.text(x[i] + w / 2, b[i] + 1, f"{b[i]:.3f}", ha="center", fontsize=8)
ax.axhline(60, color=GRAY, lw=1, ls="--"); ax.text(5.55, 61, "60回", color=GRAY, fontsize=8.5, ha="right")
ax.set_xticks(x, [f"区間{k + 1}\n（{MEDIANS[k]:.0f}ms）" for k in range(6)])
ax.set_ylim(0, 115); ax.set_ylabel("1秒あたりのコマ数（1,000回の平均）")
ax.set_title("描いたコマが多くても、画面に出たのは1秒60コマまで")
ax.legend(frameon=False, loc="upper right", fontsize=9)
save(fig, "a1775_drawn_vs_shown_by_section.png", SRC)

# ---- 図2：区間ごとの出なかった割合 ----
fig, ax = plt.subplots(figsize=(8, 4.2))
c = [r_["unshown_pct_mean"] for r_ in sec_sum]; lb = [r_["unshown_lower_bound_pct"] for r_ in sec_sum]
ax.bar(x, c, 0.55, color=BLUE, label="一度も画面に出なかったコマ")
ax.scatter(x, lb, color=ORANGE, zorder=3, marker="_", s=600, lw=2.2, label="1−60÷描いたコマ数（書き換えの回数で決まる下限）")
for i in range(6):
    ax.text(x[i], c[i] + 1.2, f"{c[i]:.2f}%", ha="center", fontsize=8.5)
ax.set_xticks(x, [f"区間{k + 1}\n（{MEDIANS[k]:.0f}ms）" for k in range(6)])
ax.set_ylim(0, 50); ax.set_ylabel("描いたコマのうちの割合（%、1,000回の平均）")
ax.set_title("区間ごとの、一度も画面に出なかったコマの割合（60Hz）")
ax.legend(frameon=False, loc="upper right", fontsize=8.5)
save(fig, "a1775_unshown_by_section.png", SRC)

# ---- 図3：60Hz と120Hz、置き方 ----
fig, ax = plt.subplots(figsize=(8.4, 4.4))
labs = [v["label"] + "・60Hz" for v in var_rows] + ["共通の場・120Hz"]
vals = [v["unshown_pct_mean"] for v in var_rows] + [float(R["unshown_pct_120"].mean())]
cols = [ORANGE] + [BLUE] * (len(var_rows) - 1) + [GREEN]
yy = np.arange(len(vals))[::-1]
ax.barh(yy, vals, color=cols)
for yv, v in zip(yy, vals):
    ax.text(v + 0.5, yv, f"{v:.2f}%", va="center", fontsize=8.5)
ax.set_yticks(yy, labs, fontsize=8.5); ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel("一度も画面に出なかったコマの割合（1,000回の平均、%）")
ax.set_title("置き方と書き換えの回数を変えた確かめ")
save(fig, "a1775_variants_120hz.png", SRC)

run_sec = round(time.time() - t0, 1)
with open(RES / "a1775_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ["field_check", "drawn_per_sec", "shown_per_sec_60", "unshown_pct_60", "unshown_pct_of_sums_60", "repeat_refresh_pct_60",
                                        "shown_twice_or_more_60", "shown_per_sec_120", "unshown_pct_120", "unshown_lower_bound_whole_pct", "scene_guide_check"]}, ensure_ascii=False, indent=1))
print(json.dumps(sec_sum, ensure_ascii=False, indent=1)); print(json.dumps(var_rows, ensure_ascii=False, indent=1)); print("sec", run_sec)
