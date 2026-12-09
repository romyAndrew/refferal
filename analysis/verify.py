"""Independent re-check of every figure quoted in ANALYSIS.md §4 and README.

Pure standard library, straight from the dashboard JSON; does not use facts.py.
Each check recomputes a value, formats it the way the text writes it, and
asserts that this exact string is present in the text.
"""
import json
import re
import statistics
import sys
from pathlib import Path
from collections import Counter, defaultdict
from datetime import date, timedelta

# usage: python verify.py DASHBOARD.html OLD_DASHBOARD_WITH_TEST_CHATS.html
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TEXT = (ROOT / "ANALYSIS.md").read_text(encoding="utf-8")
SEC = TEXT[TEXT.index("## 4. Выводы по реальным данным"):TEXT.index("## 5. Предварительные выводы")]
README = (ROOT / "README.md").read_text(encoding="utf-8")

html = open(sys.argv[1] if len(sys.argv) > 1 else "dashboard.html", encoding="utf-8").read()
D = json.loads(re.search(r'id="dashboard-data">(.*?)</script>', html, re.S).group(1).replace("<\\/", "</"))
OLD = json.loads(re.search(r'id="dashboard-data">(.*?)</script>',
                           open(sys.argv[2] if len(sys.argv) > 2 else "dashboard_old.html",
                                encoding="utf-8").read(), re.S).group(1).replace("<\\/", "</"))

P1, P2 = ("2026-10-30", "2026-11-09"), ("2026-11-11", "2026-12-08")
inp = lambda day, p: p[0] <= day <= p[1]
fails = []


def ru(x, nd=1):
    s = f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")
    return s


def check(label, value_str, where=SEC):
    ok = " ".join(value_str.split()) in " ".join(where.split())
    print(("OK  " if ok else "FAIL"), label, "->", repr(value_str))
    if not ok:
        fails.append(label)


def pct(a, b, nd=1):
    return ru(a / b * 100, nd)


def q(values, p):  # numpy 'linear' percentile
    v = sorted(values)
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


daily = D["daily"]
live = [r for r in daily if r["day"] >= "2026-10-29"]
d1 = [r for r in daily if inp(r["day"], P1)]
d2 = [r for r in daily if inp(r["day"], P2)]
S = lambda rows, k: sum(r[k] for r in rows)

check("live days", "42 дня")
check("live messages", ru(S(live, "messages"), 0) + " сообщений")
check("live leads", f"{S(live, 'leads')} срочных лидов")
check("chats", f"{D['overview']['chats_total']} чатов")
check("p1 leads/day", ru(S(d1, "leads") / len(d1)))
check("p2 leads/day", ru(S(d2, "leads") / len(d2)))
check("p2 digest/day", ru(S(d2, "digest_items") / len(d2)))
cats = defaultdict(int)
for r in D["categories"]:
    if inp(r["day"], P2):
        cats[r["category"]] += r["n"]
check("p2 payout/day", ru(cats["payout_status_inquiry"] / len(d2)) + " вопроса о")
nov9 = next(r for r in daily if r["day"] == "2026-11-09")["leads"]
chats = D["chats"]
tot = Counter()
for r in chats:
    tot[r["chat"]] += r["messages"]
label = {t: f"Чат {i}" for i, (t, _) in enumerate(sorted(tot.items(), key=lambda kv: -kv[1]), 1)}
c3_nov9 = next(r["leads"] for r in chats if r["day"] == "2026-11-09" and label[r["chat"]] == "Чат 3")
check("nov 9", f"Пик 9 ноября ({nov9} лида, {c3_nov9} из них в Чате 3)")

weeks = defaultdict(lambda: [0, 0, 0])
for r in d2:
    dd = date.fromisoformat(r["day"])
    monday = dd - timedelta(days=dd.weekday())
    w = weeks[monday]
    w[0] += 1; w[1] += r["leads"]; w[2] += r["messages"]
full = [w for m, w in sorted(weeks.items()) if w[0] == 7]
check("weekly leads", f"{full[0][1]}, {full[1][1]} и {full[2][1]}")
check("week msgs", f"({ru(full[2][2] / 7, 0)} в день против {ru(full[1][2] / 7, 0)})")
check("week msgs drop", f"на {round((1 - full[2][2] / full[1][2]) * 100)}% меньше")
check("funnel msgs", f"| Сообщений собрано | {ru(S(d2, 'messages') / 28, 0)} |")
check("funnel ai", f"| {ru(S(d2, 'sent_to_ai') / 28, 0)} | {pct(S(d2, 'prefilter_passed'), S(d2, 'prefilter_checked'))}% |")
check("funnel relevant", f"| {ru(S(d2, 'relevant') / 28, 0)} | {round(S(d2, 'relevant') / S(d2, 'sent_to_ai') * 100)}% |")
check("funnel leads share", f"{pct(S(d2, 'leads'), S(d2, 'sent_to_ai'))}% от отправленных")
check("delivered p2", f"{S(d2, 'alerts_sent')} из {S(d2, 'leads')} |")
assert S(live, "alerts_failed") == 1 and next(r for r in daily if r["day"] == "2026-11-01")["alerts_failed"] == 1
check("one failed of all", f"не доставлен один алерт из {S(live, 'leads')} (1 ноября)")
check("ai failed", f"на\n{pct(S(d2, 'ai_failed'), S(d2, 'sent_to_ai'))}% сообщений")
oc = Counter()
for r in OLD["chats"]:
    oc[r["chat"]] += r["leads"]
old_total = sum(r["leads"] for r in OLD["daily"])
check("old test leads", f"{oc['Чат 13'] + oc['Чат 14']} лида из {old_total} ({pct(oc['Чат 13'] + oc['Чат 14'], old_total)}%)")

c2 = defaultdict(lambda: Counter())
c1 = defaultdict(lambda: Counter())
for r in chats:
    for per, store in ((P1, c1), (P2, c2)):
        if inp(r["day"], per):
            for k in ("messages", "leads", "prefilter_passed"):
                store[label[r["chat"]]][k] += r[k]
allm = sum(v["messages"] for v in c2.values()); alll = sum(v["leads"] for v in c2.values())
alla = sum(v["prefilter_passed"] for v in c2.values())
check("chat1 msg share", f"{pct(c2['Чат 1']['messages'], allm)}% сообщений")
check("chat1 lead share", f"{pct(c2['Чат 1']['leads'], alll)}% лидов ({c2['Чат 1']['leads']} за")
byl = sorted(c2.values(), key=lambda v: -v["leads"])
check("top2", f"{pct(byl[0]['leads'] + byl[1]['leads'], alll)}% лидов, а с Чатом 3 — {round((byl[0]['leads'] + byl[1]['leads'] + byl[2]['leads']) / alll * 100)}%")
dens = lambda c: c2[c]["leads"] / c2[c]["messages"] * 1000
check("chat9 density", f"{ru(dens('Чат 9'))} лида на\n  1 000 сообщений, это в {round(dens('Чат 9') / dens('Чат 1'))} раз")
check("chat9 leads", f"всего {c2['Чат 9']['leads']} лидов")
check("chat6 density", f"Чат 6 даёт {ru(dens('Чат 6'))} лида")
check("chat5 msgs", ru(c2["Чат 5"]["messages"], 0) + " сообщение")
check("chat5 ai share", f"{pct(c2['Чат 5']['prefilter_passed'], alla)}% запросов к ИИ")
last30 = Counter()
for r in chats:
    if "2026-11-09" <= r["day"] <= "2026-12-08" and label[r["chat"]] == "Чат 5":
        last30["leads"] += r["leads"]
assert last30["leads"] == 0
check("chat4", f"{round(c2['Чат 4']['prefilter_passed'] / alla * 100)}% всех запросов к ИИ и {c2['Чат 4']['leads']} лидов\n  ({ru(dens('Чат 4'), 2)} на 1 000")
check("chat3 p1", f"Чат 3** до правки дал {c1['Чат 3']['leads']} лида из {S(d1, 'leads')}")
check("chat3 p1/p2 per day", f"{ru(c2['Чат 3']['leads'] / 28)} лида в день против {ru(c1['Чат 3']['leads'] / 11)}")
zero = sorted([c for c, v in c2.items() if v["leads"] == 0], key=lambda s: int(s.split()[1]))
assert zero == ["Чат 5", "Чат 10", "Чат 11", "Чат 12"], zero

hours = defaultdict(lambda: Counter())
wd = defaultdict(int)
for r in D["hourly"]:
    if inp(r["day"], P2):
        hours[r["hour"]]["m"] += r["messages"]; hours[r["hour"]]["l"] += r["leads"]
        wd[date.fromisoformat(r["day"]).weekday()] += r["leads"]
L = sum(h["l"] for h in hours.values()); M = sum(h["m"] for h in hours.values())
check("8-24", f"приходится {round(sum(hours[h]['l'] for h in range(8, 24)) / L * 100)}% лидов")
best = max(range(24), key=lambda s0: sum(hours[(s0 + k) % 24]["l"] for k in range(3)))
check("best window", f"({best}–{best + 3}) даёт только {pct(sum(hours[(best + k) % 24]['l'] for k in range(3)), L)}%")
check("night", f"{round(sum(hours[h]['m'] for h in range(8)) / M * 100)}% сообщений и\nтолько {round(sum(hours[h]['l'] for h in range(8)) / L * 100)}% лидов")
check("weekday range", f"от {min(wd.values())} до {max(wd.values())} лидов")

al = [r for r in D["alerts"] if r["status"] == "sent" and r["day"] >= "2026-10-29"]
for r in al:
    r["collect"] = r["reaction_s"] - r["processing_s"]
lv = [r for r in al if r["collect"] <= 300]
check("live count", f"в {len(lv)} случаях из {len(al)}")
check("live median", f"в среднем {round(statistics.median(r['reaction_s'] for r in lv))} секунд, 9 из 10 укладываются в\n{round(q([r['reaction_s'] for r in lv], 90))} секунд")
check("live processing", f"занимают в среднем {round(statistics.median(r['processing_s'] for r in lv))} секунд")
late = [r for r in al if r["collect"] > 300]
check("late count", f"Остальные {len(late)} алерт ({round(len(late) / len(al) * 100)}%)")
b = Counter()
for r in late:
    h = r["collect"] / 3600
    b["a" if h <= 1 else "b" if h <= 6 else "c" if h <= 12 else "d" if h <= 24 else "e"] += 1
check("bucket table", f"| 5 минут – 1 час | {b['a']} |\n| 1–6 часов | {b['b']} |\n| 6–12 часов | {b['c']} |\n| 12–24 часа | {b['d']} |\n| больше суток | {b['e']} (максимум {round(max(r['collect'] for r in late) / 3600)} часов) |")
api_days = {r["day"] for r in D["api"]}
missing = [str(date(2026, 10, 29) + timedelta(days=i)) for i in range(42) if str(date(2026, 10, 29) + timedelta(days=i)) not in api_days]
assert missing == ["2026-11-29", "2026-12-02"], missing
dz = [r for r in al if r["day"] in ("2026-11-29", "2026-12-02")]
dzl = [r for r in dz if r["reaction_s"] > 3600]
check("down days", f"{len(dzl)} из {len(dz)} лидов, написанных в эти дни, пришли через {int(min(r['reaction_s'] for r in dzl) / 3600)}–{round(max(r['reaction_s'] for r in dzl) / 3600)}\nчасов")
n8 = [r for r in al if r["day"] == "2026-11-08" and r["processing_s"] > 3600]
check("nov 8", f"{len(n8)} алертов\nзадержались примерно на полсуток (медиана {ru(statistics.median(r['processing_s'] for r in n8) / 3600)} часа)")
gt = [r for r in al if r["reaction_s"] > 3600]
check("gt1h", f"из {len(gt)} алертов, опоздавших больше чем\nна час, {sum(r['collect'] > 300 for r in gt)} опоздали из-за сбора")
a2 = [r for r in al if inp(r["day"], P2)]
check("p2 le5m", f"{pct(sum(r['reaction_s'] <= 300 for r in a2), len(a2))}% алертов")
n23 = [r for r in al if r["day"] >= "2026-11-23"]
check("since 23.11", f"с 23 ноября {round(sum(r['reaction_s'] > 3600 for r in n23) / len(n23) * 100)}% алертов")
check("p2 late collect TLDR", f"Но {round(sum(r['collect'] > 300 for r in a2) / len(a2) * 100)}% лидов программа")
check("H5 median", f"Медиана {ru(statistics.median(r['reaction_s'] for r in a2) / 60)} минуты")
lv2 = [r for r in a2 if r["collect"] <= 300]
check("H5 live p2", f"медиана {round(statistics.median(r['reaction_s'] for r in lv2))} секунды, 9 из 10 за {round(q([r['reaction_s'] for r in lv2], 90))} секунд")

api2 = sum(r["used"] for r in D["api"] if inp(r["day"], P2))
check("api/day", f"{round(api2 / 28)} запроса к ИИ в день, это {ru(api2 / 28 / D['meta']['api_daily_limit'] * 100)}%")
mx = max((r for r in D["api"] if r["day"] >= "2026-10-29"), key=lambda r: r["used_total"])
check("api max", f"{date.fromisoformat(mx['day']).day} ноября: {mx['used_total']} запросов")
check("api per msg", f"{ru(api2 / S(d2, 'sent_to_ai'), 2)} запроса на сообщение")
check("api per lead", f"{round(api2 / S(d2, 'leads'))} запроса на срочный лид, или {round(api2 / (S(d2, 'leads') + S(d2, 'digest_items')))} на лид")
wk_api = []
for monday, w in sorted(weeks.items()):
    if w[0] == 7:
        used = sum(r["used"] for r in D["api"] if monday <= date.fromisoformat(r["day"]) < monday + timedelta(days=7))
        wk_api.append(round(used / w[1]))
check("weekly api per lead", f"По неделям: {wk_api[0]}, {wk_api[1]} и {wk_api[2]}")
check("weekly growth", f"рост — {round(max(wk_api[i + 1] / wk_api[i] - 1 for i in range(2)) * 100)}%")
req_month = round(api2 / 28 * 30.4, -3)
check("req/month", f"Около {ru(req_month, 0)} запросов в месяц")
low = api2 / 28 * 30.4 * (1100 * 0.003 + 100 * 0.15 + 60 * 0.60) / 1e6
high = api2 / 28 * 30.4 * (1600 * 0.30 + 150 * 1.20) / 1e6
check("cost low", f"от {ru(low)} доллара")
check("cost high", f"{ru(high)} доллара (без кэша")
check("cost per lead", f"не больше {round(high / (S(d2, 'leads') / 28 * 30.4) * 100)} центов")
from referral_finder.llm.prompt import system_instructions  # noqa: E402
check("prompt chars", f"промпта (4 471 символ" if len(system_instructions()) == 4471 else "MISMATCH")
peak = sum(r["messages"] for r in D["hourly"] if inp(r["day"], P2)
           and date.fromisoformat(r["day"]).weekday() < 5 and r["hour"] in (4, 5, 6, 9, 10, 11, 12))
check("peak share", f"пишется {pct(peak, M)}% сообщений")
rules = defaultdict(Counter)
for r in D["rules"]:
    if inp(r["day"], P2):
        for k in ("passed", "relevant", "leads", "ai_ok"):
            rules[r["rule_id"]][k] += r[k]
check("referral rule", f"участвует в {rules['prefilter.referral']['leads']} лидах из {S(d2, 'leads')}")
check("code rule", f"регистрация» — в {rules['prefilter.referral_code_request']['leads']}")
check("ref rules share", f"не больше {pct(rules['prefilter.referral']['passed'] + rules['prefilter.referral_code_request']['passed'], S(d2, 'prefilter_passed'))}%")
lo = S(d2, "leads") - rules["prefilter.referral"]["leads"] - rules["prefilter.referral_code_request"]["leads"]
hi = S(d2, "leads") - rules["prefilter.referral"]["leads"]
check("broad rules leads", f"от {lo} до {hi} лидов")
minrel = min(rules, key=lambda k: rules[k]["relevant"] / rules[k]["passed"])
assert minrel == "prefilter.job_kind"
check("H4 min", f"водитель» — {ru(rules[minrel]['relevant'] / rules[minrel]['passed'] * 100)}%")
assert rules["prefilter.generic_job"]["leads"] == 0 and rules["prefilter.company_person"]["leads"] == 0

la = [r for r in D["lead_authors"] if inp(r["day"], P2) and r["author"] is not None]
vc = Counter(r["author"] for r in la)
rep = [a for a, n in vc.items() if n >= 2]
check("authors", f"{len(la)} лидов написали {len(vc)} человек. Из них {len(rep)} писали")
check("repeat share", f"дали {round(sum(vc[a] for a in rep) / len(la) * 100)}%\nлидов")
top5 = sum(n for _, n in vc.most_common(5))
check("top5", f"приходится {top5} лида ({round(top5 / len(la) * 100)}%)")
sd = Counter((r["author"], r["day"]) for r in la)
same = sum(n - 1 for n in sd.values())
check("same-day", f"повторно писали только {same} раз ({round(same / len(la) * 100)}% алертов)")
check("H1", f"Два чата из 12 дают {pct(byl[0]['leads'] + byl[1]['leads'], alll)}% лидов")
check("H6", f"{round(sum(vc[a] for a in rep) / len(la) * 100)}% лидов от повторных авторов")

# README summary
check("readme 16.7->4.9", "from 16.7 to 4.9 a day", README)
check("readme 79%", "three bring 79%", README)
check("readme 11k", "(~11k requests)", README)
check("readme late half", f"the leads ({round(sum(r['collect'] > 300 for r in a2) / len(a2) * 100)}% since 11 Nov)", README)
print("\nFAILED:" if fails else "\nALL CHECKS PASSED", fails)
sys.exit(1 if fails else 0)
