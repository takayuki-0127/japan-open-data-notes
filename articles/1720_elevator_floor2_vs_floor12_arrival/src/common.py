"""共通：フォント・保存先・企画77の共通の場（架空の事務所の建物・エレベーター4台）・朝と昼の回り方"""
from pathlib import Path
from collections import deque
import logging, warnings
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---- 企画77の共通の場 ----
FIELD_SEED = 1713          # 共通の場を作る乱数（企画の最初の記事番号）
TOP = 12                   # 地上12階（1階は玄関、2〜12階が事務所で各階80人）
N_CARS, CAP = 4, 16        # かご4台（A〜D）、定員16人
FLOOR, DOOR, PERSON = 20, 60, 10   # 刻み0.1秒：1階分2.0秒・扉の開け閉め6.0秒・1人1.0秒
HOLD = 80                  # 朝の1階：最初の人が乗ってから8.0秒で出発
HOUR = 36000               # 1時間＝36,000刻み
DAYS = 30
N_MORNING = 880
N_UP, N_DOWN, N_INTER = 300, 330, 110
FIELD_EXPECTED = {"morning_day1_first3_time_s": [6.2, 12.7, 18.2], "morning_day1_first3_dest": [11, 12, 9],
                  "morning_day1_dest_sum": 6114, "lunch_day1_first3": [[2.2, 1, 4], [2.4, 10, 7], [6.2, 1, 7]],
                  "peak_day1_in_peak": 330,
                  "morning_wait_mean_s": 5.483, "morning_wait_pos_pct": 47.39, "morning_wait_30_pct": 2.57,
                  "morning_wait_max_s": 54.5, "morning_depart_mean_s": 11.78, "morning_arrive_mean_s": 37.19,
                  "morning_trips": 5988, "morning_load_mean": 4.409, "morning_stops_mean": 3.521,
                  "morning_top_mean": 9.865, "morning_cycle_mean_s": 60.99,
                  "lunch_wait_mean_s": 12.638, "lunch_wait_30_pct": 10.36, "lunch_arrive_mean_s": 35.94,
                  "lunch_stops_per_day": 919.5}


def gen_morning(rng, days=DAYS, n=N_MORNING):
    out = []
    for _ in range(days):
        t = np.floor(rng.random(n) * HOUR).astype(np.int64)
        d = rng.integers(2, TOP + 1, n)
        o = np.argsort(t, kind="stable")
        out.append((t[o], d[o]))
    return out


def gen_lunch(rng, days=DAYS):
    """返り値：日ごとに (時刻, 出る階, 行き先, 種類 0上る・1下る・2階どうし)"""
    out = []
    for _ in range(days):
        tu = np.floor(rng.random(N_UP) * HOUR).astype(np.int64)
        du = rng.integers(2, TOP + 1, N_UP)
        td = np.floor(rng.random(N_DOWN) * HOUR).astype(np.int64)
        od = np.repeat(np.arange(2, TOP + 1), N_DOWN // (TOP - 1))
        ti = np.floor(rng.random(N_INTER) * HOUR).astype(np.int64)
        oi = np.empty(N_INTER, dtype=np.int64); di = np.empty(N_INTER, dtype=np.int64)
        for k in range(N_INTER):
            o = int(rng.integers(2, TOP + 1))
            d = int(rng.integers(2, TOP + 1))
            while d == o:
                d = int(rng.integers(2, TOP + 1))
            oi[k], di[k] = o, d
        t = np.concatenate([tu, td, ti])
        org = np.concatenate([np.ones(N_UP, dtype=np.int64), od, oi])
        dst = np.concatenate([du, np.ones(N_DOWN, dtype=np.int64), di])
        kind = np.concatenate([np.zeros(N_UP, dtype=np.int64), np.ones(N_DOWN, dtype=np.int64),
                               np.full(N_INTER, 2, dtype=np.int64)])
        o = np.argsort(t, kind="stable")
        out.append((t[o], org[o], dst[o], kind[o]))
    return out


def gen_peak(rng, days=DAYS):
    out = []
    for _ in range(days):
        a = np.floor(rng.random(550) * 30000).astype(np.int64)
        a = np.where(a >= 24000, a + 6000, a)
        b = 24000 + np.floor(rng.random(330) * 6000).astype(np.int64)
        d = rng.integers(2, TOP + 1, 880)
        t = np.concatenate([a, b])
        o = np.argsort(t, kind="stable")
        out.append((t[o], d[o]))
    return out


def make_field():
    """場（種1713）：朝30日 → 昼30日 → 朝の山30日 の順に引く"""
    rng = np.random.default_rng(FIELD_SEED)
    morning = gen_morning(rng)
    lunch = gen_lunch(rng)
    peak = gen_peak(rng)
    return {"morning": morning, "lunch": lunch, "peak": peak}


# ---- 朝の回り方 ----
def sim_morning(t_arr, dest, hold=HOLD, ncars=N_CARS, cap=CAP):
    """朝（1階から上る人だけ）。刻みは整数。返り値：人ごとの 乗れた・出発・着いた時刻と、
    かごの回の記録（かご, 出発, 1階に戻った時刻, 人数, 止まる階の数, いちばん上の階）"""
    t_l = [int(x) for x in t_arr]; d_l = [int(x) for x in dest]
    n = len(t_l)
    board = [-1] * n; dep = [-1] * n; arr = [-1] * n
    trips = []
    at_lobby = [True] * ncars
    load = [[] for _ in range(ncars)]
    depart_at = [None] * ncars
    ret_at = [None] * ncars
    queue = deque()
    i = 0
    while True:
        cand = [t_l[i]] if i < n else []
        for c in range(ncars):
            if not at_lobby[c]:
                cand.append(ret_at[c])
            elif depart_at[c] is not None:
                cand.append(depart_at[c])
        if not cand:
            break
        t = min(cand)
        # ① 1階に戻ったかごが扉を開ける（A→D の順に、列の人を乗せる）
        for c in range(ncars):
            if not at_lobby[c] and ret_at[c] == t:
                at_lobby[c] = True; ret_at[c] = None; load[c] = []; depart_at[c] = None
                while queue and len(load[c]) < cap:
                    p = queue.popleft(); load[c].append(p); board[p] = t
                if load[c]:
                    depart_at[c] = t if len(load[c]) >= cap else t + hold
        # ② その刻みに来た人（引いた順）
        while i < n and t_l[i] == t:
            p = i; i += 1
            if queue:
                queue.append(p); continue
            for c in range(ncars):
                if at_lobby[c] and len(load[c]) < cap:
                    load[c].append(p); board[p] = t
                    if len(load[c]) == 1:
                        depart_at[c] = t + hold
                    if len(load[c]) >= cap:
                        depart_at[c] = t
                    break
            else:
                queue.append(p)
        # ③ 出発するかご
        for c in range(ncars):
            if at_lobby[c] and depart_at[c] == t and load[c]:
                ps = load[c]
                cnt = {}
                for p in ps:
                    cnt[d_l[p]] = cnt.get(d_l[p], 0) + 1
                fl = sorted(cnt)
                at = {}
                cur, prev = t, 1
                for f in fl:
                    cur += (f - prev) * FLOOR
                    at[f] = cur
                    cur += DOOR + PERSON * cnt[f]
                    prev = f
                cur += (prev - 1) * FLOOR
                for p in ps:
                    dep[p] = t; arr[p] = at[d_l[p]]
                trips.append((c, t, cur, len(ps), len(fl), fl[-1]))
                at_lobby[c] = False; ret_at[c] = cur; load[c] = []; depart_at[c] = None
    return (np.array(board, dtype=np.int64), np.array(dep, dtype=np.int64), np.array(arr, dtype=np.int64), trips)


def run_morning(days, hold=HOLD, ncars=N_CARS):
    """日ごとに回して人の記録をつなぐ"""
    rec = {"t": [], "dest": [], "wait": [], "to_dep": [], "to_arr": [], "in_car": []}
    trips = []
    for t_arr, dest in days:
        b, dp, ar, tr = sim_morning(t_arr, dest, hold=hold, ncars=ncars)
        rec["t"].append(t_arr); rec["dest"].append(dest)
        rec["wait"].append(b - t_arr); rec["to_dep"].append(dp - t_arr); rec["to_arr"].append(ar - t_arr)
        rec["in_car"].append(ar - dp)
        trips.extend(tr)
    rec = {k: np.concatenate(v) for k, v in rec.items()}
    return rec, np.array(trips, dtype=np.int64)


# ---- 昼の回り方（企画77の12本で同じもの。レビューで1つの読み方にそろえた） ----
# 読み方：1719 の作りを元に、扉の開いているかごがいま止まっている階も、道がその階へ戻ってきて止まる予定なら
# 止まる予定の階に数える（1716 の作りと30日すべてで同じ結果になる）。動いているかごは、次の階に着くまでの
# 残りの刻み＋次の階からの道で見積もる。止まる予定の階は、道が通る行き先・当てられた呼びの階を1回ずつ数える。
# 扉を閉めて止まっているかごに呼びが2つ以上当てられたら、その階の呼びを先に、なければ先に当たった呼びの階へ。
# both（場面11）は両方のボタンを押す人の印。押した向きの違う呼びもふつうの呼びと同じに当てる。
from collections import deque as _deque
_NF, _ND, _NP, _NCAP, _NTOP, _NHOUR = 20, 60, 10, 16, 12, 36000


class _NoonCar:
    __slots__ = ("floor", "dir", "state", "t_ev", "pas", "assigned", "returning", "idle_since", "tot")

    def __init__(self):
        self.floor, self.dir, self.state, self.t_ev = 1, 0, "idle", None
        self.pas = []            # 乗っている人の番号
        self.assigned = []       # 当てられた呼び (階, 向き)
        self.returning = False   # 1階へ戻る途中（park_lobby のときだけ）
        self.idle_since = 0
        self.tot = 0             # いまの止まる1回で乗り降りした人数


def sim_noon_core(t_arr, org, dst, ncars=4, park_lobby=False, both=None, cap=_NCAP, eta_lag=0):
    """昼（上下がまざる時間）。返り値：人ごとの 乗れた刻み・着いた刻み、止まる回数（扉を開けた回数。止まる時間が
    終わってから向きを変えて乗せるのは同じ回）、扉を閉めて止まっていた時間（階ごと、12:00〜13:00 の中だけ、刻み）、
    stats（empty_stops：だれも乗り降りしなかった止まる回、empty_at_open：扉を開けた時にだれも乗り降りしなかった回、
    both_press：両方のボタンを押した人、both_new_call：それで新しくできた呼び）。
    park_lobby=True で、用のないかごを1階へ戻す（戻る途中も呼びを当てられる。1階では扉を開けずに止まる）。
    eta_lag は確かめ用：動いているかごの見積もりに足す刻み（既定0）"""
    t_l = [int(x) for x in t_arr]; o_l = [int(x) for x in org]; d_l = [int(x) for x in dst]
    n = len(t_l)
    bl = [bool(x) for x in both] if both is not None else [False] * n
    board = [-1] * n; arrive = [-1] * n
    pdir = [1 if d_l[p] > o_l[p] else -1 for p in range(n)]
    queues = {(f, d): _deque() for f in range(1, _NTOP + 1) for d in (1, -1)}
    call = {(f, d): -1 for f in range(1, _NTOP + 1) for d in (1, -1)}
    cars = [_NoonCar() for _ in range(ncars)]
    idle_time = [0] * (_NTOP + 1)
    stats = {"stops": 0, "empty_stops": 0, "empty_at_open": 0, "both_press": 0, "both_new_call": 0}
    left = n

    def useful(car):
        s = {d_l[p] for p in car.pas}
        for f, _ in car.assigned:
            s.add(f)
        return s

    def ahead_behind(car, f, d):
        s = useful(car)
        return any((x - f) * d > 0 for x in s), any((x - f) * d < 0 for x in s)

    def eta(car, c, cd, t):
        """いちばん早く着ける時刻の見積もり（刻み）"""
        if car.state == "idle":
            return abs(car.floor - c) * _NF
        d, p, extra = car.dir, car.floor, car.t_ev - t
        if car.state == "move":
            extra += eta_lag
        incl = car.state == "move"      # 動いているかごは次の階（car.floor）に着く前なので、その階も道に入る
        S = useful(car)
        S2 = S | {c}
        visited = set()

        def walk(a, b, inc_a):
            if a == b:
                if inc_a:
                    visited.add(a)
                return
            step = 1 if b > a else -1
            visited.update(range(a if inc_a else a + step, b + step, step))

        if cd == d and ((c - p) * d > 0 or (incl and c == p)):
            dist = abs(c - p)
            walk(p, c, incl)
        else:
            c1 = [x for x in S2 if (x - p) * d > 0 or (incl and x == p)]
            t1 = (max(c1) if d > 0 else min(c1)) if c1 else p
            walk(p, t1, incl)
            if cd == -d:
                dist = abs(t1 - p) + abs(t1 - c)
                walk(t1, c, False)
            else:
                c2 = [x for x in S2 if (x - t1) * (-d) > 0]
                t2 = (min(c2) if d > 0 else max(c2)) if c2 else t1
                walk(t1, t2, False)
                walk(t2, c, False)
                dist = abs(t1 - p) + abs(t1 - t2) + abs(c - t2)
        visited.discard(c)
        # 扉の開いているかごのいまの階は、道がその階へ戻ってくるときだけ visited に入る（そのときは止まる予定に数える）
        return extra + dist * _NF + len(S & visited) * _ND

    def wake(car, t):
        if car.state == "idle":
            lo, hi = max(car.idle_since, 0), min(t, _NHOUR)
            if hi > lo:
                idle_time[car.floor] += hi - lo

    def assign(key, t, cur_idx):
        best, bt = -1, None
        for k, car in enumerate(cars):
            e = eta(car, key[0], key[1], t)
            if bt is None or e < bt:
                best, bt = k, e
        call[key] = best
        car = cars[best]
        car.assigned.append(key)
        car.returning = False
        if car.state == "idle" and car.t_ev is None:
            car.t_ev = t if best > cur_idx else t + 1   # ②でまだ順の来ていないかごはこの刻み、済んだかごは次の刻み

    def clear_or_reassign(key, t, cur_idx):
        owner = call[key]
        if owner >= 0 and key in cars[owner].assigned:
            cars[owner].assigned.remove(key)
        call[key] = -1
        if queues[key]:              # 乗り残しが出たら当て直す
            assign(key, t, cur_idx)

    def leave(car):
        if car.tot == 0:
            stats["empty_stops"] += 1

    def do_stop(k, car, f, d, t):
        nonlocal left
        stats["stops"] += 1
        wake(car, t)
        car.state, car.floor, car.dir = "open", f, d
        out = [p for p in car.pas if d_l[p] == f]
        if out:
            car.pas = [p for p in car.pas if d_l[p] != f]
            for p in out:
                arrive[p] = t
            left -= len(out)
        q = queues[(f, d)]
        b = 0
        while q and len(car.pas) < cap:
            p = q.popleft(); car.pas.append(p); board[p] = t; b += 1
        car.t_ev = t + _ND + _NP * (len(out) + b)
        car.tot = len(out) + b
        if car.tot == 0:
            stats["empty_at_open"] += 1
        if call[(f, d)] >= 0:
            clear_or_reassign((f, d), t, k)

    def go_idle(car, f, t):
        if park_lobby and f > 1:
            car.state, car.floor, car.dir, car.t_ev, car.returning = "move", f - 1, -1, t + _NF, True
        else:
            car.state, car.floor, car.dir, car.t_ev, car.returning = "idle", f, 0, None, False
            car.idle_since = t

    i = 0
    while left > 0:
        t = min([car.t_ev for car in cars if car.t_ev is not None] + ([t_l[i]] if i < n else []))
        # ① その刻みに来た人（引いた順）
        while i < n and t_l[i] == t:
            p = i; i += 1
            f, d = o_l[p], pdir[p]
            done = False
            if not queues[(f, d)]:
                for car in cars:
                    if car.state == "open" and car.floor == f and car.dir == d and len(car.pas) < cap:
                        car.pas.append(p); board[p] = t; car.t_ev += _NP; car.tot += 1; done = True
                        break
            if not done:
                queues[(f, d)].append(p)
                if call[(f, d)] < 0:
                    assign((f, d), t, -1)
            if bl[p] and 1 < f < _NTOP:     # 両方のボタン：向きの違う呼びも作る（その向きの扉が開いていれば作らない）
                stats["both_press"] += 1
                k2 = (f, -d)
                if call[k2] < 0 and not any(c.state == "open" and c.floor == f and c.dir == -d for c in cars):
                    stats["both_new_call"] += 1
                    assign(k2, t, -1)
        # ② かご A→D
        for k, car in enumerate(cars):
            if car.t_ev != t:
                continue
            if car.state == "move":            # 階に着いた
                f, d = car.floor, car.dir
                here = any(d_l[p] == f for p in car.pas)
                ah, bh = ahead_behind(car, f, d)
                if here or (f, d) in car.assigned:
                    do_stop(k, car, f, d, t)
                elif (f, -d) in car.assigned and not ah:
                    do_stop(k, car, f, -d, t)
                elif not ah and not bh:
                    if car.returning and f > 1:
                        car.floor, car.t_ev = f - 1, t + _NF
                    else:
                        go_idle(car, f, t)
                elif not ah:
                    car.dir = -d; car.floor, car.t_ev = f - d, t + _NF
                else:
                    car.floor, car.t_ev = f + d, t + _NF
            elif car.state == "open":          # 止まる時間が終わった
                f, d = car.floor, car.dir
                ah, bh = ahead_behind(car, f, d)
                q2 = queues[(f, -d)]
                if ah:
                    leave(car)
                    car.state, car.floor, car.t_ev = "move", f + d, t + _NF
                elif call[(f, -d)] == k:       # 反対の向きの呼びが自分に当てられている：向きを変えて乗せる（扉の6.0秒は足さない）
                    car.dir = -d
                    b = 0
                    while q2 and len(car.pas) < cap:
                        p = q2.popleft(); car.pas.append(p); board[p] = t; b += 1
                    car.tot += b
                    car.t_ev = t + _NP * b
                    clear_or_reassign((f, -d), t, k)
                elif bh:
                    leave(car)
                    car.dir = -d
                    car.state, car.floor, car.t_ev = "move", f - d, t + _NF
                else:
                    leave(car)
                    go_idle(car, f, t)
            else:                              # 扉を閉めて止まっているかごに呼びが当てられた
                if not car.assigned:
                    car.t_ev = None
                    continue
                f = car.floor
                here = [a for a in car.assigned if a[0] == f]
                if here:
                    do_stop(k, car, f, here[0][1], t)
                else:
                    wake(car, t)
                    c = car.assigned[0][0]
                    d = 1 if c > f else -1
                    car.state, car.dir, car.floor, car.t_ev = "move", d, f + d, t + _NF
    for car in cars:
        wake(car, _NHOUR)
    return (np.array(board, dtype=np.int64), np.array(arrive, dtype=np.int64), stats["stops"],
            np.array(idle_time), stats)


def sim_lunch(t_arr, org, dst, park_lobby=False, ncars=N_CARS, cap=CAP, eta_lag=0):
    """昼の1日。返り値：人ごとの 乗れた・着いた時刻、止まる回数、扉を閉めて止まっていたかごの時間（階ごと、刻み）"""
    b, a, s, it, _ = sim_noon_core(t_arr, org, dst, ncars=ncars, park_lobby=park_lobby, cap=cap, eta_lag=eta_lag)
    return b, a, s, it


def run_lunch(days, park_lobby=False, eta_lag=0):
    rec = {"t": [], "org": [], "dst": [], "kind": [], "wait": [], "to_arr": []}
    stops, idle = [], []
    for t_arr, org, dst, kind in days:
        b, a, s, it = sim_lunch(t_arr, org, dst, park_lobby=park_lobby, eta_lag=eta_lag)
        rec["t"].append(t_arr); rec["org"].append(org); rec["dst"].append(dst); rec["kind"].append(kind)
        rec["wait"].append(b - t_arr); rec["to_arr"].append(a - t_arr)
        stops.append(s); idle.append(it)
    rec = {k: np.concatenate(v) for k, v in rec.items()}
    return rec, np.array(stops), np.array(idle)


def r3(x):
    return float(round(float(x), 3))


def pct(x):
    return float(round(float(x) * 100, 2))


def check_field(F):
    """共通の場の確かめの値を自分の作りで出して、企画の節の値とくらべる（丸めは企画の節の書き方に合わせる）"""
    m_t, m_d = F["morning"][0]
    l = F["lunch"][0]
    p = F["peak"][0][0]
    r, tr = run_morning(F["morning"])
    w = r["wait"]
    L, st, _ = run_lunch(F["lunch"])
    lw = L["wait"]
    got = {"morning_day1_first3_time_s": [round(float(x) / 10, 1) for x in m_t[:3]],
           "morning_day1_first3_dest": [int(x) for x in m_d[:3]],
           "morning_day1_dest_sum": int(m_d.sum()),
           "lunch_day1_first3": [[round(float(l[0][k]) / 10, 1), int(l[1][k]), int(l[2][k])] for k in range(3)],
           "peak_day1_in_peak": int(((p >= 24000) & (p < 30000)).sum()),
           "morning_wait_mean_s": r3(w.mean() / 10), "morning_wait_pos_pct": pct((w > 0).mean()),
           "morning_wait_30_pct": pct((w >= 300).mean()), "morning_wait_max_s": round(float(w.max()) / 10, 1),
           "morning_depart_mean_s": round(float(r["to_dep"].mean()) / 10, 2),
           "morning_arrive_mean_s": round(float(r["to_arr"].mean()) / 10, 2),
           "morning_trips": int(len(tr)), "morning_load_mean": r3(tr[:, 3].mean()),
           "morning_stops_mean": r3(tr[:, 4].mean()), "morning_top_mean": r3(tr[:, 5].mean()),
           "morning_cycle_mean_s": round(float((tr[:, 2] - tr[:, 1]).mean()) / 10, 2),
           "lunch_wait_mean_s": r3(lw.mean() / 10), "lunch_wait_30_pct": pct((lw >= 300).mean()),
           "lunch_arrive_mean_s": round(float(L["to_arr"].mean()) / 10, 2),
           "lunch_stops_per_day": round(float(st.mean()), 1)}
    out = {}
    for k, v in FIELD_EXPECTED.items():
        out[k] = {"got": got[k], "expected": v, "same": got[k] == v}
    return out, (r, tr), (L, st)
