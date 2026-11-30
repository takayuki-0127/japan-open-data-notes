"""共通：フォント・保存先・企画77の共通の場（架空の事務所の建物・エレベーター4台）と、朝・昼の回り方"""
from pathlib import Path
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
FIELD_SEED = 1713            # 共通の場を作る乱数（企画の最初の記事番号）
TOP = 12                     # 地上12階。1階は玄関、2〜12階が事務所（各階80人）
PER_FLOOR = 80
N_MORNING = 880
N_UP, N_DOWN, N_INTER = 300, 330, 110
DAYS = 30
CAP = 16                     # 定員16人
T_FLOOR, T_DOOR, T_PERSON = 20, 60, 10   # 刻み（0.1秒）：1階分2.0秒、扉6.0秒、1人1.0秒
DEPART = 80                  # 最初の人が乗ってから8.0秒で出発
HOUR = 36000                 # 1時間＝36,000刻み
CARS = "ABCDEF"


def make_field():
    """種1713で、朝30日 → 昼30日 → 朝の山30日 の順に引く。時刻は 8:00（昼は 12:00）からの刻み（0.1秒）"""
    rng = np.random.default_rng(FIELD_SEED)
    morning, noon, peak = [], [], []
    for _ in range(DAYS):
        t = np.floor(rng.random(N_MORNING) * HOUR).astype(np.int64)
        d = rng.integers(2, TOP + 1, N_MORNING)
        o = np.argsort(t, kind="stable")
        morning.append((t[o], d[o]))
    for _ in range(DAYS):
        tu = np.floor(rng.random(N_UP) * HOUR).astype(np.int64)
        du = rng.integers(2, TOP + 1, N_UP)
        td = np.floor(rng.random(N_DOWN) * HOUR).astype(np.int64)
        od = np.repeat(np.arange(2, TOP + 1), N_DOWN // (TOP - 1))
        ti = np.floor(rng.random(N_INTER) * HOUR).astype(np.int64)
        oi = np.empty(N_INTER, dtype=np.int64); di = np.empty(N_INTER, dtype=np.int64)
        for k in range(N_INTER):
            oi[k] = rng.integers(2, TOP + 1)
            x = rng.integers(2, TOP + 1)
            while x == oi[k]:
                x = rng.integers(2, TOP + 1)
            di[k] = x
        t = np.concatenate([tu, td, ti])
        org = np.concatenate([np.ones(N_UP, dtype=np.int64), od, oi])
        dst = np.concatenate([du, np.ones(N_DOWN, dtype=np.int64), di])
        o = np.argsort(t, kind="stable")
        noon.append((t[o], org[o], dst[o]))
    for _ in range(DAYS):
        a = np.floor(rng.random(550) * 30000).astype(np.int64)
        a = np.where(a >= 24000, a + 6000, a)
        b = 24000 + np.floor(rng.random(330) * 6000).astype(np.int64)
        d = rng.integers(2, TOP + 1, 880)
        t = np.concatenate([a, b])
        o = np.argsort(t, kind="stable")
        peak.append((t[o], d[o]))
    return {"morning": morning, "noon": noon, "peak": peak}


def make_mornings(rng, n_days=DAYS):
    """場面の乱数で、場の朝と同じ作り方の朝を n_days 日分作り直す（来る時刻 → 行き先 → 時刻の順に並べる）"""
    out = []
    for _ in range(n_days):
        t = np.floor(rng.random(N_MORNING) * HOUR).astype(np.int64)
        d = rng.integers(2, TOP + 1, N_MORNING)
        o = np.argsort(t, kind="stable")
        out.append((t[o], d[o]))
    return out


def trip_plan(dests):
    """上りの1回：乗った人の行き先から、止まる階（下から順）、各階で降りる人数、出発から各階に着くまでの刻み、1周の刻み"""
    cnt = {}
    for f in dests:
        cnt[f] = cnt.get(f, 0) + 1
    floors = sorted(cnt)
    counts = [cnt[f] for f in floors]
    reach = {}
    t = 0
    prev = 1
    for f, c in zip(floors, counts):
        t += (f - prev) * T_FLOOR
        reach[f] = t
        t += T_DOOR + T_PERSON * c
        prev = f
    t += (prev - 1) * T_FLOOR
    return floors, counts, reach, t


def sim_morning_day(times, dests, n_cars=4, depart=DEPART, groups=None):
    """朝の1日。groups は [(かごの番号の列, 受け持つ階の集合), ...]（既定は全部のかごで2〜12階）。
    受け持ちごとに1階の列を分ける。返り値：人ごとの記録と、かごの回ごとの記録。
    同じ刻みの中の順：①1階に戻ったかご（A→順）②来た人（引いた順）③出発するかご"""
    if groups is None:
        groups = [(list(range(n_cars)), set(range(2, TOP + 1)))]
    floor_group = {}
    for g, (cs, fl) in enumerate(groups):
        for f in fl:
            floor_group[f] = g
    car_group = {}
    for g, (cs, fl) in enumerate(groups):
        for c in cs:
            car_group[c] = g
    ncar = sum(len(cs) for cs, _ in groups)
    is_open = [True] * ncar          # 1階で扉が開いているか
    riders = [[] for _ in range(ncar)]
    dep_at = [None] * ncar           # 出発の刻み（乗っている人がいるとき）
    ret_at = [None] * ncar           # 1階に戻る刻み（動いているとき）
    queues = [[] for _ in groups]    # 1階の列（人の添字）
    n = len(times)
    dl = [int(x) for x in dests]
    tl = [int(x) for x in times]
    board = np.full(n, -1, dtype=np.int64)
    dep = np.full(n, -1, dtype=np.int64)
    arr = np.full(n, -1, dtype=np.int64)
    carof = np.full(n, -1, dtype=np.int64)
    trips = []                       # (かご, 出発, 乗る人数, 止まる階の数, いちばん上, 1周)

    def get_on(c, i, t):
        board[i] = t; carof[i] = c
        if not riders[c]:
            dep_at[c] = t + depart
        riders[c].append(i)
        if len(riders[c]) == CAP:
            dep_at[c] = t

    def go(c, t):
        floors, counts, reach, cyc = trip_plan([dl[i] for i in riders[c]])
        for i in riders[c]:
            dep[i] = t; arr[i] = t + reach[dl[i]]
        trips.append((c, t, len(riders[c]), len(floors), int(floors[-1]), cyc))
        riders[c] = []; is_open[c] = False; dep_at[c] = None; ret_at[c] = t + cyc

    def come_back(c, t):
        is_open[c] = True; ret_at[c] = None
        q = queues[car_group[c]]
        while q and len(riders[c]) < CAP:
            get_on(c, q.pop(0), t)

    i = 0
    while True:
        # 次の出来事の刻みと段（0：戻る、1：来る、2：出発）
        cand = []
        for c in range(ncar):
            if ret_at[c] is not None:
                cand.append((ret_at[c], 0, c))
            if dep_at[c] is not None:
                cand.append((dep_at[c], 2, c))
        if i < n:
            cand.append((tl[i], 1, -1))
        if not cand:
            break
        t, ph, c = min(cand)
        if ph == 0:
            come_back(c, t)
        elif ph == 2:
            go(c, t)
        else:
            g = floor_group[dl[i]]
            if queues[g]:
                queues[g].append(i)
            else:
                cs = [c2 for c2 in groups[g][0] if is_open[c2] and len(riders[c2]) < CAP]
                if cs:
                    get_on(min(cs), i, t)
                else:
                    queues[g].append(i)
            i += 1
    return {"t": np.asarray(times), "dest": np.asarray(dests), "board": board, "dep": dep, "arr": arr, "car": carof,
            "trips": np.array(trips, dtype=np.int64).reshape(-1, 6)}


def sim_mornings(days, **kw):
    """30日分をつないだ人の記録とかごの回の記録（day の列を足す）"""
    P, T = {k: [] for k in ("day", "t", "dest", "board", "dep", "arr", "car")}, []
    for k, (t, d) in enumerate(days):
        r = sim_morning_day(t, d, **kw)
        P["day"].append(np.full(len(t), k))
        for key in ("t", "dest", "board", "dep", "arr", "car"):
            P[key].append(r[key])
        tr = r["trips"]
        T.append(np.column_stack([np.full(len(tr), k), tr]))
    P = {k: np.concatenate(v) for k, v in P.items()}
    P["wait"] = P["board"] - P["t"]
    P["to_dep"] = P["dep"] - P["t"]
    P["in_car"] = P["arr"] - P["dep"]
    P["to_arr"] = P["arr"] - P["t"]
    T = np.concatenate(T)   # 列：日, かご, 出発, 乗る人数, 止まる階の数, いちばん上, 1周（刻み）
    return P, T


def morning_summary(P, T):
    w = P["wait"]
    return {"wait_mean_s": float(w.mean() / 10), "wait_pos_pct": float((w > 0).mean() * 100),
            "wait_ge30_pct": float((w >= 300).mean() * 100), "wait_max_s": float(w.max() / 10),
            "to_dep_mean_s": float(P["to_dep"].mean() / 10), "in_car_mean_s": float(P["in_car"].mean() / 10),
            "to_arr_mean_s": float(P["to_arr"].mean() / 10),
            "trips": int(len(T)), "riders_mean": float(T[:, 3].mean()), "stops_mean": float(T[:, 4].mean()),
            "top_mean": float(T[:, 5].mean()), "cycle_mean_s": float(T[:, 6].mean() / 10)}


FIELD_EXPECTED = {"morning_day1_first3_t": [62, 127, 182], "morning_day1_first3_dest": [11, 12, 9],
                  "morning_day1_dest_sum": 6114,
                  "noon_day1_first3": [[22, 1, 4], [24, 10, 7], [62, 1, 7]], "peak_day1_in_peak": 330,
                  "wait_mean_s": 5.483, "wait_pos_pct": 47.39, "wait_ge30_pct": 2.57, "wait_max_s": 54.5,
                  "to_dep_mean_s": 11.78, "to_arr_mean_s": 37.19, "trips": 5988, "riders_mean": 4.409,
                  "stops_mean": 3.521, "top_mean": 9.865, "cycle_mean_s": 60.99}
FIELD_DIGITS = {"wait_mean_s": 3, "wait_pos_pct": 2, "wait_ge30_pct": 2, "wait_max_s": 1, "to_dep_mean_s": 2,
                "to_arr_mean_s": 2, "riders_mean": 3, "stops_mean": 3, "top_mean": 3, "cycle_mean_s": 2}


def check_field(F, P, T):
    """場の確かめの値（共通の場に書かれた値）と照らす。P・T は場の朝（既定）の記録"""
    t0, d0 = F["morning"][0]
    tn, on, dn = F["noon"][0]
    pt, _ = F["peak"][0]
    got = {"morning_day1_first3_t": [int(x) for x in t0[:3]], "morning_day1_first3_dest": [int(x) for x in d0[:3]],
           "morning_day1_dest_sum": int(d0.sum()),
           "noon_day1_first3": [[int(tn[k]), int(on[k]), int(dn[k])] for k in range(3)],
           "peak_day1_in_peak": int(((pt >= 24000) & (pt < 30000)).sum())}
    got.update(morning_summary(P, T))
    out = {}
    for k, v in FIELD_EXPECTED.items():
        g = got[k]
        ok = (round(g, FIELD_DIGITS[k]) == v) if k in FIELD_DIGITS else (g == v)
        out[k] = {"expected": v, "got": g, "match": bool(ok)}
    return out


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


def sim_noon_day(times, orgs, dests, n_cars=4):
    """昼の1日（場の確かめにだけ使う）。返り値：人ごとの待ち（刻み）・着くまで（刻み）、扉を開けた回数"""
    b, a, s, _, _ = sim_noon_core(times, orgs, dests, ncars=n_cars)
    return b - np.asarray(times), a - np.asarray(times), s


def noon_summary(days):
    W, A, S = [], [], []
    for (t, o, d) in days:
        w, a, s = sim_noon_day(t, o, d)
        W.append(w); A.append(a); S.append(s)
    W = np.concatenate(W); A = np.concatenate(A)
    return {"noon_wait_mean_s": float(W.mean() / 10), "noon_wait_ge30_pct": float((W >= 300).mean() * 100),
            "noon_to_arr_mean_s": float(A.mean() / 10), "noon_stops_per_day": float(np.mean(S))}
