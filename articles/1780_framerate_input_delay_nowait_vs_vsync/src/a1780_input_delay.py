"""1780 1秒に約95コマ描く設定は、書き換えに合わせて60コマにする設定より、入力から表示までの遅れがどれだけ短いのか"""
import json, time, csv
import numpy as np
from common import (plt, save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, iter_field, frames_nowait, field_check,
                    FIELD_EXPECTED, HEAVY_P, LOG_SD, T_US, REFRESH_60, dur_us, q_inv, round_half_up)

t0 = time.time()
SCENE_SEED = 1780
SRC = "出典：作成者が置いた架空のゲームの場面と描く時間（企画82の共通の場、場の種1773・場面の種1780。1,000回×入力1,000回）"
REFRESH_120 = np.floor(np.arange(1, 7201) * 1_000_000 / 120 + 0.5).astype(np.int64)

# 置き方（場の同じ乱数 z・u・s と、場面の同じ入力の時刻を使う）
VARIANTS = [
    ("m10", "中央値10ms（この場面）", dict(med=10.0), REFRESH_60),
    ("m8", "中央値8ms", dict(med=8.0), REFRESH_60),
    ("m12", "中央値12ms", dict(med=12.0), REFRESH_60),
    ("m14", "中央値14ms", dict(med=14.0), REFRESH_60),
    ("m16", "中央値16ms", dict(med=16.0), REFRESH_60),
    ("m10_no_heavy", "中央値10ms・重い処理なし", dict(med=10.0, heavy_p=0.0), REFRESH_60),
    ("m10_120hz", "中央値10ms・書き換え120Hz", dict(med=10.0), REFRESH_120),
]

fc = field_check()
if fc != FIELD_EXPECTED:
    raise SystemExit(f"共通の場の確かめの値と合わない: {fc}")


def vsync_frames(d, grid):
    """書き換えに合わせる：最初のコマは0µsに描き始め、描き終わり f 以後（以上）の最初の書き換えの時刻に出し、
    その時刻に次のコマを描き始める。出た時刻が T_US 以下のコマを返す（start, end, show）"""
    g = [0] + grid.tolist()
    st, en, sh = [], [], []
    j, t = 0, 0
    last = len(g) - 1
    for x in d.tolist():
        f = t + x
        while j <= last and g[j] < f:
            j += 1
        if j > last:
            break
        st.append(t); en.append(f); sh.append(g[j])
        t = g[j]
    if len(st) == len(d):
        raise RuntimeError("乱数が足りない")
    return np.array(st, dtype=np.int64), np.array(en, dtype=np.int64), np.array(sh, dtype=np.int64)


def nowait_shown(en, grid):
    """待たずに出す：書き換えの時刻までに描き終わった（以下）いちばん新しいコマを出す。画面に出たコマの数"""
    j = np.searchsorted(en, grid, side="right") - 1
    j = j[j >= 0]
    return int(len(np.unique(j)))


def delays(st, en, show_of_frame, x):
    """入力は、その時刻以後（以上）に描き始める最初のコマで読む。遅れ＝そのコマの中身が初めて画面に出た時刻−入力の時刻"""
    j = np.searchsorted(st, x, side="left")
    if (j >= len(st)).any():
        raise RuntimeError("入力を読むコマがない")
    return show_of_frame[j] - x, st[j] - x, en[j] - st[j], show_of_frame[j] - en[j]


rng = np.random.default_rng(SCENE_SEED)
res = {k: dict(nw=[], vs=[], nw_parts=[], vs_parts=[], nw_drawn=[], nw_shown=[], vs_shown=[]) for k, *_ in VARIANTS}
run_rows = []
for r, (z, u, s) in enumerate(iter_field()):
    x = rng.integers(0, 59_000_000, 1000)           # 1回ごとに入力1,000回（場面の乱数）
    for key, label, kw, grid in VARIANTS:
        med = kw["med"]; hp = kw.get("heavy_p", HEAVY_P)
        # 待たずに出す
        st, en, d, sec, idx = frames_nowait(z, u, s, medians=(med,) * 6, heavy_p=hp)
        gi = np.searchsorted(grid, en, side="left")     # 描き終わり以後の最初の書き換え
        show_nw = grid[gi]
        dl_nw, a1, b1, c1 = delays(st, en, show_nw, x)
        # 書き換えに合わせる
        dd = dur_us(med, z, u, s, LOG_SD, hp)
        st2, en2, sh2 = vsync_frames(dd, grid)
        dl_vs, a2, b2, c2 = delays(st2, en2, sh2, x)
        R = res[key]
        R["nw"].append(dl_nw); R["vs"].append(dl_vs)
        R["nw_parts"].append([a1.mean(), b1.mean(), c1.mean()]); R["vs_parts"].append([a2.mean(), b2.mean(), c2.mean()])
        R["nw_drawn"].append(len(d)); R["nw_shown"].append(nowait_shown(en, grid)); R["vs_shown"].append(len(sh2))
        if key == "m10":
            run_rows.append(dict(run=r + 1, delay_nowait_ms=dl_nw.mean() / 1000, delay_vsync_ms=dl_vs.mean() / 1000,
                                 diff_ms=(dl_vs.mean() - dl_nw.mean()) / 1000, nowait_drawn=len(d), nowait_shown=R["nw_shown"][-1],
                                 vsync_shown=len(sh2)))


def summ(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), q10=float(q_inv(x, 0.1)), q50=float(q_inv(x, 0.5)),
                q90=float(q_inv(x, 0.9)), min=float(x.min()), max=float(x.max()))


var_rows = []
detail = {}
for key, label, kw, grid in VARIANTS:
    R = res[key]
    nw = np.concatenate(R["nw"]) / 1000; vs = np.concatenate(R["vs"]) / 1000      # ms
    nw_run = np.array([a.mean() for a in R["nw"]]) / 1000; vs_run = np.array([a.mean() for a in R["vs"]]) / 1000
    diff_run = vs_run - nw_run
    pn = np.array(R["nw_parts"]).mean(axis=0) / 1000; pv = np.array(R["vs_parts"]).mean(axis=0) / 1000
    row = dict(variant=key, label=label,
               nowait_drawn_fps=float(np.mean(R["nw_drawn"]) / 60), nowait_shown_fps=float(np.mean(R["nw_shown"]) / 60),
               vsync_shown_fps=float(np.mean(R["vs_shown"]) / 60),
               delay_nowait_mean=float(nw.mean()), delay_vsync_mean=float(vs.mean()),
               diff_mean=float(vs.mean() - nw.mean()), diff_pct_of_vsync=float((vs.mean() - nw.mean()) / vs.mean() * 100),
               delay_nowait_q50=float(q_inv(nw, 0.5)), delay_nowait_q90=float(q_inv(nw, 0.9)), delay_nowait_q99=float(q_inv(nw, 0.99)),
               delay_vsync_q50=float(q_inv(vs, 0.5)), delay_vsync_q90=float(q_inv(vs, 0.9)), delay_vsync_q99=float(q_inv(vs, 0.99)),
               runs_nowait_shorter=int((diff_run > 0).sum()), runs_nowait_not_shorter=int((diff_run <= 0).sum()),
               runs_vsync_shorter=int((diff_run < 0).sum()),
               diff_run_q10=float(q_inv(diff_run, 0.1)), diff_run_q50=float(q_inv(diff_run, 0.5)), diff_run_q90=float(q_inv(diff_run, 0.9)),
               nowait_wait_start=float(pn[0]), nowait_draw=float(pn[1]), nowait_wait_refresh=float(pn[2]),
               vsync_wait_start=float(pv[0]), vsync_draw=float(pv[1]), vsync_wait_refresh=float(pv[2]))
    var_rows.append(row)
    if key == "m10":
        detail = dict(nw=nw, vs=vs, nw_run=nw_run, vs_run=vs_run,
                      first100=dict(nowait=float(nw_run[:100].mean()), vsync=float(vs_run[:100].mean())))

V = {x["variant"]: x for x in var_rows}
m = V["m10"]
main = dict(
    field_check=dict(expected=FIELD_EXPECTED, got=fc, match=True),
    runs=1000, inputs_per_run=1000, scene_seed=SCENE_SEED,
    main=m,
    per_run=dict(delay_nowait=summ(detail["nw_run"]), delay_vsync=summ(detail["vs_run"]),
                 diff=summ(detail["vs_run"] - detail["nw_run"])),
    pooled=dict(nowait=summ(detail["nw"]), vsync=summ(detail["vs"])),
    first100_runs=detail["first100"],
    variants=var_rows,
    rounded=dict(delay_nowait=round_half_up(m["delay_nowait_mean"], 3), delay_vsync=round_half_up(m["delay_vsync_mean"], 3),
                 diff=round_half_up(m["diff_mean"], 3), diff_pct=round_half_up(m["diff_pct_of_vsync"], 2),
                 drawn=round_half_up(m["nowait_drawn_fps"], 3), shown_nw=round_half_up(m["nowait_shown_fps"], 3),
                 shown_vs=round_half_up(m["vsync_shown_fps"], 3)),
)


def wcsv(path, rr):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
        w.writeheader()
        for x in rr:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in x.items()})


wcsv(DATA / "runs_1000_m10.csv", run_rows)
wcsv(RES / "variants.csv", var_rows)

# ---- 図1：遅れの中身 ----
fig, ax = plt.subplots(figsize=(8, 4.4))
labs = ["待たずに出す", "書き換えに合わせる"]
parts = [[m["nowait_wait_start"], m["nowait_draw"], m["nowait_wait_refresh"]], [m["vsync_wait_start"], m["vsync_draw"], m["vsync_wait_refresh"]]]
names = ["描き始めるまで", "描く時間", "書き換えまで"]
cols = [LIGHT, BLUE, ORANGE]
for i, p in enumerate(parts):
    left = 0
    for k in range(3):
        ax.barh(i, p[k], left=left, color=cols[k], label=names[k] if i == 0 else None)
        ax.text(left + p[k] / 2, i, f"{p[k]:.3f}", ha="center", va="center", fontsize=8.5, color=INK)
        left += p[k]
    ax.text(left + 0.3, i, f"計 {left:.3f}ms", va="center", fontsize=9)
ax.set_yticks([0, 1], [f"{labs[0]}\n（描く{m['nowait_drawn_fps']:.3f}・出る{m['nowait_shown_fps']:.3f}コマ/秒）",
                       f"{labs[1]}\n（出る{m['vsync_shown_fps']:.3f}コマ/秒）"], fontsize=9)
ax.set_xlim(0, max(sum(p) for p in parts) * 1.25)
ax.set_xlabel("入力から画面に出るまでの遅れ（ms、1,000回×1,000入力の平均）")
ax.set_title(f"中央値10ms：待たずに出しても、遅れは{m['diff_mean']:.3f}msしか短くならない")
ax.set_ylim(-0.6, 1.9)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=3)
save(fig, "a1780_delay_parts.png", SRC)

# ---- 図2：遅れの分布 ----
fig, ax = plt.subplots(figsize=(8, 4.4))
bins = np.arange(0, 80.5, 1)
ax.hist(np.clip(detail["nw"], 0, 80), bins=bins, density=True, histtype="step", lw=1.6, color=BLUE, label="待たずに出す")
ax.hist(np.clip(detail["vs"], 0, 80), bins=bins, density=True, histtype="step", lw=1.6, color=ORANGE, label="書き換えに合わせる")
ax.set_xlabel("入力から画面に出るまでの遅れ（ms、1ms刻み、80ms以上は80に寄せた）")
ax.set_ylabel("割合（1msあたり）")
ax.set_title(f"遅れの50%点は{m['delay_nowait_q50']:.3f}ms と{m['delay_vsync_q50']:.3f}ms、90%点は{m['delay_nowait_q90']:.3f}ms と{m['delay_vsync_q90']:.3f}ms", fontsize=11)
ax.set_ylim(0, None)
ax.legend(frameon=False, fontsize=9)
save(fig, "a1780_delay_hist.png", SRC)

# ---- 図3：置き方を変えた確かめ ----
fig, ax = plt.subplots(figsize=(9, 4.8))
order = ["m8", "m10", "m12", "m14", "m16", "m10_no_heavy", "m10_120hz"]
y = np.arange(len(order))[::-1]; h = 0.38
a = [V[k]["delay_nowait_mean"] for k in order]; b = [V[k]["delay_vsync_mean"] for k in order]
ax.barh(y + h / 2, a, h, color=BLUE, label="待たずに出す")
ax.barh(y - h / 2, b, h, color=ORANGE, label="書き換えに合わせる")
for i in range(len(order)):
    ax.text(a[i] + 0.4, y[i] + h / 2, f"{a[i]:.3f}", va="center", fontsize=8)
    ax.text(b[i] + 0.4, y[i] - h / 2, f"{b[i]:.3f}（差{V[order[i]]['diff_mean']:+.3f}）", va="center", fontsize=8)
ax.set_yticks(y, [V[k]["label"] for k in order], fontsize=8.5)
ax.set_xlim(0, max(a + b) * 1.35)
ax.set_xlabel("入力から画面に出るまでの遅れの平均（ms。差＝合わせる−待たずに出す）")
dmin = min(V[k]["diff_mean"] for k in order); dmax = max(V[k]["diff_mean"] for k in order)
ax.set_title(f"置き方を変えた確かめ：差は{dmin:+.3f}〜{dmax:+.3f}ms（12・14msは合わせるほうが短い）", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "a1780_variants.png", SRC)

run_sec = round(time.time() - t0, 1)
with open(RES / "a1780_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
print(json.dumps({k: main[k] for k in ["per_run", "pooled", "first100_runs", "rounded"]}, ensure_ascii=False, indent=1))
for x in var_rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print("sec", run_sec)
