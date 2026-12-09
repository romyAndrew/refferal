"""Static charts for ANALYSIS.md (light theme, same palette as the dashboard)."""
import json
import os
import sys
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle

from extract import load

# usage: python charts.py DASHBOARD.html OUT_DIR   (run facts.py first)
SRC = sys.argv[1] if len(sys.argv) > 1 else "dashboard.html"
OUT = sys.argv[2] if len(sys.argv) > 2 else "charts"
os.makedirs(OUT, exist_ok=True)
for f in font_manager.findSystemFonts():
    if "/inter/" in f.lower():
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "Inter", "font.size": 10.5, "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
})
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
DPI = 200

d = load(SRC)
F = json.load(open("facts.json"))
chat_tot = pd.DataFrame(d["chats"]).groupby("chat").messages.sum().sort_values(ascending=False)
LABEL = {t: f"Чат {i}" for i, t in enumerate(chat_tot.index, 1)}


def num(x, digits=0):
    s = f"{x:,.{digits}f}".replace(",", " ").replace(".", ",")
    return s


def rounded_bars(ax, xs, heights, width, color, horizontal=False, radius_px=4, gap_px=0):
    """Bars with 4px rounded data ends, square at the baseline."""
    ax.figure.canvas.draw()
    to_px = ax.transData.transform
    (x0, y0), (x1, y1) = to_px((0, 0)), to_px((1, 1))
    px_per_x, px_per_y = abs(x1 - x0), abs(y1 - y0)
    # FancyBboxPatch rounds in a space where y is divided by mutation_aspect;
    # aspect = px_per_x / px_per_y makes that space isotropic in pixels.
    aspect = px_per_x / px_per_y
    rx, ry = radius_px / px_per_x, radius_px / px_per_y
    for x, h in zip(xs, heights):
        if h <= 0:
            continue
        if horizontal:
            r = min(rx, h / 2, width / 2 * px_per_y / px_per_x)
            ax.add_patch(FancyBboxPatch((0, x - width / 2), h, width, boxstyle=f"round,pad=0,rounding_size={r}",
                                        mutation_aspect=aspect, linewidth=0, facecolor=color))
            ax.add_patch(Rectangle((0, x - width / 2), min(h, rx * 1.2), width, linewidth=0, facecolor=color))
        else:
            r = min(rx, width / 2, h / 2 * px_per_y / px_per_x)
            ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                        mutation_aspect=aspect, linewidth=0, facecolor=color))
            ax.add_patch(Rectangle((x - width / 2, 0), width, min(h, ry * 1.2), linewidth=0, facecolor=color))


def title(fig, text, sub):
    fig.text(0.012, 0.975, text, ha="left", va="top", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.012, 0.915, sub, ha="left", va="top", fontsize=10.5, color=INK2)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=DPI)
    plt.close(fig)


# 1. Leads per day, before/after the rule change -------------------------------
daily = pd.DataFrame(d["daily"])
daily = daily[(daily.day >= "2026-10-30") & (daily.day <= "2026-12-08")].reset_index(drop=True)
x = np.arange(len(daily))
fig = plt.figure(figsize=(10, 4.6))
ax = fig.add_axes([0.06, 0.13, 0.80, 0.66])
ax.set_xlim(-0.8, len(daily) - 0.2)
ax.set_ylim(0, 46)
ax.yaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=0)
rounded_bars(ax, x, daily.leads.values, 0.62, ORANGE)
digest = daily.digest_items.where(daily.day >= "2026-11-10")
ax.plot(x, digest, color=BLUE, linewidth=2, solid_capstyle="round")
change = int(daily.index[daily.day == "2026-11-10"][0])
ax.axvline(change - 0.5, color="#999999", linewidth=1, linestyle=(0, (3, 3)))
ax.text(change - 0.3, 44.5, "10.11 заказчик уточнил правила:\nвопросы о выплатах и неясные\nупоминания больше не срочные",
        fontsize=9.5, color=INK2, va="top")
p1 = daily.index[daily.day <= "2026-11-09"]
p2 = daily.index[daily.day >= "2026-11-11"]
ax.hlines(F["p1_leads_per_day"], p1[0] - 0.4, p1[-1] + 0.4, color=INK, linewidth=1)
ax.text(p1[0] - 0.4, 19.3, f"в среднем {num(F['p1_leads_per_day'], 1)} в день", fontsize=9.5, color=INK)
ax.hlines(F["p2_leads_per_day"], p2[0] - 0.4, p2[-1] + 0.4, color=INK, linewidth=1)
ax.text(p2[-1] + 0.6, F["p2_leads_per_day"], f"в среднем\n{num(F['p2_leads_per_day'], 1)} в день", fontsize=9.5,
        color=INK, va="center")
peak_i = int(daily.index[daily.day == "2026-11-09"][0])
ax.text(peak_i - 0.5, 42.5, f"9.11: {F['nov9_leads']} лида,\n{F['nov9_chat3_leads']} из них в Чате 3", fontsize=9.5,
        color=INK, ha="right", va="top")
d18 = int(daily.index[daily.day == "2026-11-18"][0])
ax.text(d18 + 0.6, daily.digest_items[d18] + 0.3, "неясные — в дайджест", fontsize=9.5, color=INK, va="bottom")
ticks = [i for i, dd in enumerate(daily.day) if dd[8:] in ("01", "08", "15", "22")]
ax.set_xticks(ticks, [f"{daily.day[i][8:]}.{daily.day[i][5:7]}" for i in ticks])
handles = [Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([0], [0], color=BLUE, linewidth=2)]
fig.legend(handles, ["Срочные лиды (алерт)", "Неясные упоминания (дайджест)"], loc="upper left",
           bbox_to_anchor=(0.06, 0.86), ncol=2, frameon=False, fontsize=9.5, handlelength=1.2)
title(fig, "Срочных лидов стало втрое меньше после уточнения правил",
      "Лидов в день по дате сообщения, МСК, 30 октября — 8 декабря 2026")
save(fig, "leads_daily")

# 2. Leads by chat (current rules) ----------------------------------------------
rows = pd.DataFrame([r for r in F["chat_rows"] if r["period"] == "p2"])
rows = rows.sort_values(["leads", "messages"], ascending=[True, True]).reset_index(drop=True)
fig = plt.figure(figsize=(10, 5.4))
ax = fig.add_axes([0.25, 0.06, 0.55, 0.76])
y = np.arange(len(rows))
ax.set_ylim(-0.7, len(rows) - 0.3); ax.set_xlim(0, 75)
ax.xaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
ax.tick_params(length=0)
rounded_bars(ax, y, rows.leads.values, 0.62, ORANGE, horizontal=True)
ax.set_yticks(y, [f"{r.label}  ·  {num(r.messages)} сообщ." for r in rows.itertuples()], fontsize=10)
for r, yy in zip(rows.itertuples(), y):
    txt = f"{r.leads}" + (f"  ({num(r.per_1000, 2)} на 1000 сообщ.)" if r.leads else "  лидов нет")
    ax.text(r.leads + 0.8, yy, txt, va="center", fontsize=9.5, color=INK)
ax.spines["bottom"].set_visible(False); ax.set_xticks([])
title(fig, "Половину срочных лидов даёт один чат, четыре чата не дали ни одного",
      "Срочные лиды по чатам за 11 ноября — 8 декабря 2026 (28 дней, текущие правила)")
save(fig, "leads_by_chat")

# 3. Alert delay by week ----------------------------------------------------------
a = pd.DataFrame(d["alerts"])
s = a[(a.status == "sent") & (a.day >= "2026-10-29")].copy()
s["week"] = pd.to_datetime(s.day).dt.to_period("W-SUN")
bins = [-1, 60, 300, 3600, 10**9]
names = ["до 1 минуты", "1–5 минут", "5–60 минут", "больше часа"]
s["bucket"] = pd.cut(s.reaction_s, bins, labels=names)
tab = pd.crosstab(s.week, s.bucket, normalize="index").reindex(columns=names, fill_value=0) * 100
counts = s.groupby("week").size()
tab = tab.iloc[::-1]
fig = plt.figure(figsize=(10, 4.8))
ax = fig.add_axes([0.17, 0.07, 0.70, 0.70])
ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(tab) - 0.4)
ax.tick_params(length=0); ax.spines["bottom"].set_visible(False); ax.set_xticks([])
gap = 0.35  # percentage points ≈ 2px at this width
for i, (week, row) in enumerate(tab.iterrows()):
    left = 0.0
    for name, color in zip(names, RAMP):
        w = row[name]
        if w > 0:
            ax.add_patch(Rectangle((left, i - 0.31), max(w - gap, 0.01), 0.62, facecolor=color, linewidth=0))
            if w >= 7:
                ax.text(left + (w - gap) / 2, i, f"{w:.0f}%", ha="center", va="center", fontsize=9.5,
                        color=INK if color == RAMP[0] else "#ffffff")
        left += w
    ax.text(101, i, f"{counts[week]} алертов", va="center", fontsize=9.5, color=INK2)


def wlabel(p):
    lo, hi = p.start_time.date(), p.end_time.date()
    lo = max(lo, date(2026, 10, 29)); hi = min(hi, date(2026, 12, 9))
    return f"{lo:%d.%m} — {hi:%d.%m}"


ax.set_yticks(range(len(tab)), [wlabel(p) for p in tab.index])
handles = [Rectangle((0, 0), 1, 1, color=c) for c in RAMP]
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.17, 0.86), ncol=4, frameon=False,
           fontsize=9.5, handlelength=1.2)
title(fig, f"С 23 ноября половина алертов приходила позже чем через час",
      f"Время от сообщения до алерта, доля алертов по неделям. {F['gt1h_late_collect']} из {F['gt1h_alerts']} "
      "опозданий больше часа — сообщения, забранные после простоя")
save(fig, "alert_delay_weekly")

# 4. Leads vs messages by hour ------------------------------------------------------
hh = pd.DataFrame(F["p2_hourly"]).T
hh.index = hh.index.astype(int)
hh = hh.sort_index()
lead_share = hh.leads / hh.leads.sum() * 100
msg_share = hh.messages / hh.messages.sum() * 100
fig = plt.figure(figsize=(10, 4.4))
ax = fig.add_axes([0.06, 0.12, 0.86, 0.66])
ax.set_xlim(-0.7, 23.7); ax.set_ylim(0, 11.5)
ax.yaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
ax.tick_params(length=0)
rounded_bars(ax, hh.index.values, lead_share.values, 0.62, ORANGE)
ax.plot(hh.index, msg_share, color=BLUE, linewidth=2, solid_capstyle="round", marker="o", markersize=0)
ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.text(23.9, msg_share.iloc[-1] + 0.3, "сообщения", fontsize=9.5, color=INK, ha="right", va="bottom")
ax.text(8, lead_share.loc[8] + 0.3, "лиды", fontsize=9.5, color=INK, ha="center", va="bottom")
ax.annotate("", xy=(23.4, 10.6), xytext=(7.6, 10.6), arrowprops=dict(arrowstyle="<->", color="#999999", linewidth=0.8))
ax.text(15.5, 10.8, f"с 8 до 24 часов — {num(F['p2_leads_08_24_pct'], 0)}% лидов", ha="center", fontsize=9.5, color=INK)
handles = [Rectangle((0, 0), 1, 1, color=ORANGE), plt.Line2D([0], [0], color=BLUE, linewidth=2)]
fig.legend(handles, ["Доля срочных лидов", "Доля всех сообщений"], loc="upper left",
           bbox_to_anchor=(0.06, 0.86), ncol=2, frameon=False, fontsize=9.5, handlelength=1.2)
title(fig, "Лиды идут весь день, ночью их меньше, чем сообщений",
      "Доля за час суток, МСК, 11 ноября — 8 декабря 2026 (138 лидов, 143 тыс. сообщений)")
save(fig, "leads_by_hour")
print("ok")
