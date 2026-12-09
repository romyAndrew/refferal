"""Every number used in the write-up, computed from the dashboard JSON.

Periods (dates are message dates, Moscow time):
  P1  2026-10-30 .. 2026-11-09  old rules (11 full days)
  P2  2026-11-11 .. 2026-12-08  rules after the customer's change of
                                2026-11-10 15:45 (28 full days)
2026-10-29 (pipeline started mid-day), 2026-11-10 (change day) and
2026-12-09 (partial) are left out of per-day averages.
"""
import json
import sys

import numpy as np
import pandas as pd

from extract import load

P1 = ("2026-10-30", "2026-11-09")
P2 = ("2026-11-11", "2026-12-08")
LIVE_FROM = "2026-10-29"

# usage: python facts.py DASHBOARD.html [OLD_DASHBOARD_WITH_TEST_CHATS.html]
d = load(sys.argv[1] if len(sys.argv) > 1 else "dashboard.html")
old = load(sys.argv[2]) if len(sys.argv) > 2 else None

# anonymous labels as in the default dashboard (by all-time volume)
chat_tot = pd.DataFrame(d["chats"]).groupby("chat").messages.sum().sort_values(ascending=False)
LABEL = {title: f"Чат {i}" for i, title in enumerate(chat_tot.index, 1)}


def between(df, period, col="day"):
    return df[(df[col] >= period[0]) & (df[col] <= period[1])]


F = {}
daily = pd.DataFrame(d["daily"])
live = daily[daily.day >= LIVE_FROM]
F["live_days"] = int(len(live))
F["live_messages"] = int(live.messages.sum())
F["live_leads"] = int(live.leads.sum())
F["live_digest"] = int(live.digest_items.sum())
F["chats"] = int(d["overview"]["chats_total"])
F["excluded_test_chats"] = int(d["overview"]["excluded_test_chats"])

for name, period in (("p1", P1), ("p2", P2)):
    x = between(daily, period)
    n = len(x)
    s = x.sum(numeric_only=True)
    F[f"{name}_days"] = n
    F[f"{name}_messages"] = int(s.messages)
    F[f"{name}_messages_per_day"] = round(s.messages / n)
    F[f"{name}_passed_pct"] = round(s.prefilter_passed / s.prefilter_checked * 100, 1)
    F[f"{name}_to_ai_per_day"] = round(s.sent_to_ai / n)
    F[f"{name}_ai_failed_pct"] = round(s.ai_failed / s.sent_to_ai * 100, 1)
    F[f"{name}_leads"] = int(s.leads)
    F[f"{name}_leads_per_day"] = round(s.leads / n, 1)
    F[f"{name}_leads_per_1000"] = round(s.leads / s.messages * 1000, 2)
    F[f"{name}_digest"] = int(s.digest_items)
    F[f"{name}_digest_per_day"] = round(s.digest_items / n, 1)
    F[f"{name}_relevant_pct_of_ai"] = round(s.relevant / s.ai_ok * 100, 1)
    F[f"{name}_alerts_sent"] = int(s.alerts_sent)
    F[f"{name}_alerts_failed"] = int(s.alerts_failed)
F["live_alert_delivery_pct"] = round(live.alerts_sent.sum() / live.leads.sum() * 100, 1)
F["live_alerts_failed"] = int(live.alerts_failed.sum())

# categories
cat = pd.DataFrame(d["categories"])
for name, period in (("p1", P1), ("p2", P2)):
    c = between(cat, period).groupby("category").n.sum()
    n = F[f"{name}_days"]
    for k in ("referral_request", "referral_inquiry", "payout_status_inquiry", "recruitment_offer",
              "referral_offer", "job_interest", "company_contact_search", "uncertain", "irrelevant"):
        F[f"{name}_cat_{k}_per_day"] = round(float(c.get(k, 0)) / n, 1)
F["change_day_first_inquiry"] = cat[(cat.category == "referral_inquiry") & (cat.n > 0)].day.min()
F["change_day_first_payout"] = cat[(cat.category == "payout_status_inquiry") & (cat.n > 0)].day.min()

# chats
ch = pd.DataFrame(d["chats"])
ch["label"] = ch.chat.map(LABEL)
rows = []
for name, period in (("p1", P1), ("p2", P2)):
    g = between(ch, period).groupby("label")[["messages", "prefilter_passed", "leads"]].sum()
    for label, r in g.iterrows():
        rows.append({"period": name, "label": label, "messages": int(r.messages),
                     "to_ai": int(r.prefilter_passed), "leads": int(r.leads),
                     "per_1000": round(r.leads / r.messages * 1000, 2) if r.messages else 0.0})
F["chat_rows"] = rows
p2c = between(ch, P2).groupby("label")[["messages", "prefilter_passed", "leads"]].sum().sort_values("leads", ascending=False)
F["p2_top2_lead_share_pct"] = round(p2c.leads.iloc[:2].sum() / p2c.leads.sum() * 100, 1)
F["p2_top3_lead_share_pct"] = round(p2c.leads.iloc[:3].sum() / p2c.leads.sum() * 100, 1)
F["p2_chat1_msg_share_pct"] = round(p2c.loc["Чат 1"].messages / p2c.messages.sum() * 100, 1)
F["p2_chat1_lead_share_pct"] = round(p2c.loc["Чат 1"].leads / p2c.leads.sum() * 100, 1)
F["p2_zero_lead_chats"] = sorted(p2c[p2c.leads == 0].index.tolist(), key=lambda s: int(s.split()[1]))
F["p2_chat5_to_ai_share_pct"] = round(p2c.loc["Чат 5"].prefilter_passed / p2c.prefilter_passed.sum() * 100, 1)
last30 = ch[(ch.day >= "2026-11-09") & (ch.day <= "2026-12-08")].groupby("label")[["messages", "leads"]].sum()
F["last30_zero_lead_big_chats"] = sorted(last30[(last30.leads == 0) & (last30.messages >= 1000)].index.tolist())
mg = ch[ch.label == "Чат 3"]
F["chat3_p1_leads_per_day"] = round(between(mg, P1).leads.sum() / F["p1_days"], 1)
F["chat3_p2_leads_per_day"] = round(between(mg, P2).leads.sum() / F["p2_days"], 1)
F["nov9_leads"] = int(daily[daily.day == "2026-11-09"].leads.iloc[0])
F["nov9_chat3_leads"] = int(mg[mg.day == "2026-11-09"].leads.iloc[0])

# hours
h = pd.DataFrame(d["hourly"])
p2h = between(h, P2).groupby("hour")[["messages", "leads"]].sum()
F["p2_leads_08_24_pct"] = round(p2h.leads.loc[8:23].sum() / p2h.leads.sum() * 100, 1)
F["p2_msgs_00_08_pct"] = round(p2h.messages.loc[0:7].sum() / p2h.messages.sum() * 100, 1)
F["p2_leads_00_08_pct"] = round(p2h.leads.loc[0:7].sum() / p2h.leads.sum() * 100, 1)
best = max(((s, sum(p2h.leads.loc[(s + k) % 24] for k in range(3))) for s in range(24)), key=lambda t: t[1])
F["p2_best3h_start"] = int(best[0])
F["p2_best3h_share_pct"] = round(best[1] / p2h.leads.sum() * 100, 1)
F["p2_hourly"] = {int(k): {"messages": int(v.messages), "leads": int(v.leads)} for k, v in p2h.iterrows()}

# weekly trend inside P2 (full Mon-Sun weeks)
dd = between(daily, P2).copy()
dd["week"] = pd.to_datetime(dd.day).dt.to_period("W-SUN").astype(str)
wk = dd.groupby("week").agg(days=("day", "size"), messages=("messages", "sum"), leads=("leads", "sum"),
                           digest=("digest_items", "sum"))
wk = wk[wk.days == 7]
F["p2_full_weeks"] = {w: {"messages_per_day": round(r.messages / 7), "leads": int(r.leads), "digest": int(r.digest)}
                      for w, r in wk.iterrows()}

# alerts and delays
a = pd.DataFrame(d["alerts"])
s = a[(a.status == "sent") & (a.is_bootstrap == 0)].copy()
s["collect"] = s.reaction_s - s.processing_s
F["alerts_sent_total"] = int(len(s))
for name, period in (("all", (LIVE_FROM, "2026-12-31")), ("p1", P1), ("p2", P2)):
    x = between(s, period)
    lv = x[x.collect <= 300]
    F[f"{name}_alert_n"] = int(len(x))
    F[f"{name}_reaction_median_s"] = round(float(x.reaction_s.median()))
    F[f"{name}_reaction_le_60_pct"] = round((x.reaction_s <= 60).mean() * 100, 1)
    F[f"{name}_reaction_le_300_pct"] = round((x.reaction_s <= 300).mean() * 100, 1)
    F[f"{name}_reaction_gt_3600_pct"] = round((x.reaction_s > 3600).mean() * 100, 1)
    F[f"{name}_late_collect_pct"] = round((x.collect > 300).mean() * 100, 1)
    F[f"{name}_live_n"] = int(len(lv))
    F[f"{name}_live_reaction_median_s"] = round(float(lv.reaction_s.median()))
    F[f"{name}_live_reaction_p90_s"] = round(float(np.percentile(lv.reaction_s, 90)))
    F[f"{name}_live_processing_median_s"] = round(float(lv.processing_s.median()))
    F[f"{name}_live_processing_p90_s"] = round(float(np.percentile(lv.processing_s, 90)))
late = s[(s.collect > 300) & (s.day >= LIVE_FROM)]
F["late_collect_hours_buckets"] = {
    k: int(v) for k, v in pd.cut(late.collect / 3600, [5 / 60, 1, 6, 12, 24, 1000],
                                 labels=["5мин-1ч", "1-6ч", "6-12ч", "12-24ч", ">24ч"]).value_counts().sort_index().items()}
F["late_collect_max_h"] = round(float(late.collect.max() / 3600), 1)
F["nov8_ai_delay_median_h"] = round(float(s[(s.day == "2026-11-08") & (s.processing_s > 3600)].processing_s.median() / 3600), 1)
F["nov8_ai_delayed_alerts"] = int(((s.day == "2026-11-08") & (s.processing_s > 3600)).sum())
s["week"] = pd.to_datetime(s.day).dt.to_period("W-SUN").astype(str)
F["weekly_late_alert_pct"] = {w: {"n": int(len(g)), "gt_1h_pct": round((g.reaction_s > 3600).mean() * 100),
                                  "le_5m_pct": round((g.reaction_s <= 300).mean() * 100)}
                              for w, g in s[s.day >= LIVE_FROM].groupby("week")}

# API
api = pd.DataFrame(d["api"])
api_live = api[api.day >= LIVE_FROM]
F["api_days_missing"] = sorted(set(pd.date_range("2026-10-29", "2026-12-09").strftime("%Y-%m-%d")) - set(api_live.day))
x = between(api, P2)
F["p2_api_per_day"] = round(x.used.sum() / F["p2_days"])
F["p2_api_per_lead"] = round(x.used.sum() / F["p2_leads"])
F["p2_api_per_lead_or_digest"] = round(x.used.sum() / (F["p2_leads"] + F["p2_digest"]), 1)
F["p2_api_per_ai_message"] = round(x.used.sum() / between(daily, P2).sent_to_ai.sum(), 2)
F["api_max_day"] = api_live.loc[api_live.used_total.idxmax()].day
F["api_max"] = int(api_live.used_total.max())
F["api_limit"] = int(d["meta"]["api_daily_limit"])
F["p2_limit_use_pct"] = round(F["p2_api_per_day"] / F["api_limit"] * 100, 1)

# prefilter rules (one message can match several rules)
r = between(pd.DataFrame(d["rules"]), P2).groupby("rule_id")[["passed", "relevant", "leads"]].sum()
F["p2_rules"] = {k: {"passed": int(v.passed), "relevant_pct": round(v.relevant / v.passed * 100, 1), "leads": int(v.leads)}
                 for k, v in r.iterrows()}
ref = r.loc["prefilter.referral"].leads
code = r.loc["prefilter.referral_code_request"].leads
F["p2_leads_only_broad_rules_min"] = int(max(F["p2_leads"] - ref - code, 0))
F["p2_leads_only_broad_rules_max"] = int(F["p2_leads"] - ref)
F["p2_referral_rules_passed_max_pct"] = round((r.loc["prefilter.referral"].passed + r.loc["prefilter.referral_code_request"].passed)
                                              / between(daily, P2).prefilter_passed.sum() * 100, 1)

# authors
la = pd.DataFrame(d["lead_authors"])
x = between(la[la.author.notna()], P2)
vc = x.author.value_counts()
F["p2_unique_authors"] = int(x.author.nunique())
F["p2_repeat_authors"] = int((vc >= 2).sum())
F["p2_leads_from_repeat_authors_pct"] = round(vc[vc >= 2].sum() / len(x) * 100, 1)
F["p2_top5_authors_leads"] = int(vc.head(5).sum())
F["p2_same_day_repeats"] = int((x.groupby(["author", "day"]).size() - 1).sum())

# test chats in the earlier dashboard (built before they were excluded;
# they were the two smallest chats, "Чат 13" and "Чат 14")
if old is not None:
    oc = pd.DataFrame(old["chats"]).groupby("chat")[["messages", "leads"]].sum()
    F["old_dashboard_leads"] = int(pd.DataFrame(old["daily"]).leads.sum())
    F["old_dashboard_test_leads"] = int(oc.loc[["Чат 13", "Чат 14"]].leads.sum())

json.dump(F, open("facts.json", "w"), ensure_ascii=False, indent=1, default=str)
for k, v in F.items():
    if k not in ("chat_rows", "p2_hourly"):
        print(k, "=", v)

# H7: requests per lead by full week (API days are UTC; close enough over a week)
api["week"] = pd.to_datetime(api.day).dt.to_period("W-SUN").astype(str)
aw = api.groupby("week").used.sum()
F["p2_weekly_api_per_lead"] = {w: {"api": int(aw.get(w, 0)), "leads": v["leads"],
                                   "per_lead": round(aw.get(w, 0) / v["leads"]),
                                   "per_lead_or_digest": round(aw.get(w, 0) / (v["leads"] + v["digest"]), 1)}
                               for w, v in F["p2_full_weeks"].items()}

# Cost estimate, current DeepSeek price list for model deepseek-flash
# (V4.1 Flash, per 1M tokens, off-peak / peak): cache hit 0.003 / 0.006,
# cache miss 0.15 / 0.30, output 0.60 / 1.20. Token counts are assumptions:
# the system prompt is 4,471 characters (~1,100 tokens); the message and the
# JSON answer are not logged, so a wide range is used.
req_month = F["p2_api_per_day"] * 30.4
low = (1100 * 0.003 + 100 * 0.15 + 60 * 0.60) / 1e6       # cached prompt, off-peak
high = (1600 * 0.30 + 150 * 1.20) / 1e6                    # no cache, all at peak
F["cost_requests_per_month"] = round(req_month, -2)
F["cost_month_low_usd"] = round(req_month * low, 2)
F["cost_month_high_usd"] = round(req_month * high, 2)
leads_month = F["p2_leads_per_day"] * 30.4
F["cost_per_lead_high_usd"] = round(req_month * high / leads_month, 3)
h2 = between(h, P2).copy()
h2["dow"] = pd.to_datetime(h2.day).dt.dayofweek
peak = h2[(h2.dow < 5) & h2.hour.isin([4, 5, 6, 9, 10, 11, 12])].messages.sum()
F["p2_msgs_in_peak_price_hours_pct"] = round(peak / h2.messages.sum() * 100, 1)
json.dump(F, open("facts.json", "w"), ensure_ascii=False, indent=1, default=str)
print("weekly", F["p2_weekly_api_per_lead"])
print("cost", F["cost_requests_per_month"], F["cost_month_low_usd"], F["cost_month_high_usd"], F["cost_per_lead_high_usd"], F["p2_msgs_in_peak_price_hours_pct"])

# late alerts: is it collection (downtime) or the AI queue?
gt = s[(s.day >= LIVE_FROM) & (s.reaction_s > 3600)]
F["gt1h_alerts"] = int(len(gt))
F["gt1h_late_collect"] = int((gt.collect > 300).sum())
x = s[s.day >= "2026-11-23"]
F["since_nov23_alerts"] = int(len(x))
F["since_nov23_gt1h"] = int((x.reaction_s > 3600).sum())
F["since_nov23_gt1h_pct"] = round((x.reaction_s > 3600).mean() * 100, 1)
json.dump(F, open("facts.json", "w"), ensure_ascii=False, indent=1, default=str)

# whole UTC days without a single AI request: how late were those leads?
dz = s[s.day.isin(["2026-11-29", "2026-12-02"])]
F["down_days_alerts"] = int(len(dz))
F["down_days_reaction_min_h"] = round(float(dz.reaction_s.min() / 3600), 1)
F["down_days_reaction_max_h"] = round(float(dz.reaction_s.max() / 3600), 1)
F["p2_live_collect_median_s"] = round(float((between(s, P2).query("collect <= 300").collect).median()))
F["live_collect_median_s"] = round(float(s[(s.day >= LIVE_FROM) & (s.collect <= 300)].collect.median()))
json.dump(F, open("facts.json", "w"), ensure_ascii=False, indent=1, default=str)
late_dz = dz[dz.reaction_s > 3600]
F["down_days_late_alerts"] = int(len(late_dz))
F["down_days_late_min_h"] = round(float(late_dz.reaction_s.min() / 3600), 1)
F["p1_chat3_leads"] = int(between(mg, P1).leads.sum())
json.dump(F, open("facts.json", "w"), ensure_ascii=False, indent=1, default=str)
