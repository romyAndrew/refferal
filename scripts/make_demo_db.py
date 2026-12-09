#!/usr/bin/env python3
"""Build a synthetic demo database for the analytics dashboard.

Nothing here comes from Telegram: chats, authors and messages are generated
from templates, so the demo can be shown and committed safely. The *pipeline*
is real where it can be: every message goes through the production prefilter
and the rule-based classifier, and the schema is created by ``MessageStore``.
Only the LLM verdict is simulated (the true template category with a
configurable error rate), because the demo must not call DeepSeek.

The file is marked with a ``demo_dataset`` table, and the dashboard shows a
"demo data" banner for it, so it can never be mistaken for real results.

    python scripts/make_demo_db.py --out demo.db --days 45
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from referral_finder.classifier import CLASSIFIER_VERSION, classify  # noqa: E402
from referral_finder.companies import load_default_catalog  # noqa: E402
from referral_finder.llm.prompt import PROMPT_HASH, PROMPT_VERSION  # noqa: E402
from referral_finder.llm.schema import expected_relevant  # noqa: E402
from referral_finder.llm.versioning import effective_analysis_version  # noqa: E402
from referral_finder.models import IncomingMessage  # noqa: E402
from referral_finder.prefilter import effective_prefilter_version, prefilter  # noqa: E402
from referral_finder.storage import MessageStore  # noqa: E402

MSK = timezone(timedelta(hours=3))
PROVIDER, MODEL = "deepseek", "deepseek-flash"

# Share of each true category in the stream and example phrasings.
TEMPLATES = {
    "referral_request": (0.012, [
        "Скиньте реферальную ссылку в Лавку, пожалуйста",
        "Есть у кого код для подключения в Самокат?",
        "Кто может пригласить в Яндекс Еду? Нужна рефка",
        "Нужна реферальная ссылка, кто даст?",
        "Подкиньте рефку на пешего курьера",
        "Дайте реф-код для регистрации",
        "Ищу пригласительную ссылку в Купер, поделитесь",
    ]),
    "referral_inquiry": (0.008, [
        "А по рефералке сейчас как, ещё работает программа?",
        "Кто-нибудь регистрировался по реферальной ссылке? Как это вообще",
        "Реферальная программа в Лавке ещё действует?",
    ]),
    "job_interest": (0.03, [
        "Хочу подрабатывать велокурьером по вечерам, куда обратиться?",
        "Ищу работу курьером, какие условия в Самокате?",
        "Как устроиться в Яндекс Еду пешим курьером?",
        "Вот бы поработать курьером в Магните, кто там работает?",
        "Сколько платят пешим курьерам в центре?",
    ]),
    "recruitment_offer": (0.04, [
        "Набираю курьеров в парк, выплаты ежедневно, пишите в лс",
        "Требуются пешие курьеры, оформление за 10 минут",
        "Подключу к сервису доставки, бонус 5000 за первые заказы",
        "Вакансия: водитель-курьер на своём авто, график 2/2",
    ]),
    "referral_offer": (0.02, [
        "Вот моя реферальная ссылка, регистрируйтесь",
        "Держите рефку, бонус после 30 заказов",
        "Делюсь реф-кодом, кому нужно — пишите",
    ]),
    "payout_status_inquiry": (0.015, [
        "Пришла кому рефка за 25?",
        "Когда придёт рефералка за прошлую неделю?",
        "Кому-нибудь начислили реферальные?",
    ]),
    "company_contact_search": (0.007, [
        "Кто работает в Лавке на Таганке? Есть вопрос",
        "Есть знакомые в Самокате? Нужно уточнить про смены",
    ]),
    "uncertain": (0.01, [
        "курьер?",
        "а можно подработать?",
        "реферальная ссылка",
    ]),
    "irrelevant": (None, [
        "Опять приложение висит, заказы не грузятся",
        "Кто на Курской сейчас? Очередь на сборке огромная",
        "Сегодня дождь, заказов много, коэффициент хороший",
        "Подскажите, как поменять слот на завтра",
        "Выплата за неделю пришла, всем спасибо",
        "Где ближайшая зарядка для самоката?",
        "Клиент не открывает дверь, что делать?",
        "Доставка задерживается, склад закрыт на инвентаризацию",
        "Кто знает, termobox где купить недорого?",
        "Спасибо, разобрался",
        "Всем доброе утро",
        "Сколько сегодня заказов у вас было?",
        "Поддержка не отвечает уже час",
        "Велосипед сломался, кто чинит на районе?",
        "Опять штраф за опоздание, хотя пробки",
    ]),
}

# How the simulated LLM errs: true category -> plausible wrong answers.
CONFUSIONS = {
    "referral_request": ["referral_inquiry", "uncertain", "referral_offer"],
    "referral_inquiry": ["referral_request", "uncertain", "irrelevant"],
    "job_interest": ["uncertain", "recruitment_offer", "irrelevant"],
    "recruitment_offer": ["referral_offer", "job_interest"],
    "referral_offer": ["recruitment_offer", "referral_request"],
    "payout_status_inquiry": ["referral_inquiry", "irrelevant"],
    "company_contact_search": ["uncertain", "job_interest"],
    "uncertain": ["irrelevant"],
    "irrelevant": ["uncertain"],
}

# Messages per hour of day (Moscow time), relative.
HOUR_PROFILE = [1, 1, 1, 1, 1, 2, 4, 7, 9, 9, 8, 8, 8, 8, 7, 7, 8, 9, 10, 11, 11, 9, 6, 3]
# Referral requests lean to the evening, when people plan to start working.
LEAD_HOUR_BOOST = [0.5] * 7 + [0.8] * 11 + [1.6, 1.8, 2.0, 1.8, 1.2, 0.8]


def _pick_category(rng, hour):
    roll = rng.random()
    acc = 0.0
    for category, (share, _) in TEMPLATES.items():
        if share is None:
            continue
        if category in ("referral_request", "referral_inquiry"):
            share *= LEAD_HOUR_BOOST[hour]
        acc += share
        if roll < acc:
            return category
    return "irrelevant"


def _fake_llm(rng, true_category, error_rate):
    if rng.random() < error_rate:
        return rng.choice(CONFUSIONS[true_category])
    return true_category


def build(out: Path, *, days: int, chats: int, per_day: int, seed: int,
          error_rate: float, end: datetime) -> dict:
    rng = random.Random(seed)
    if out.exists():
        out.unlink()
    store = MessageStore(out)
    catalog = load_default_catalog()
    analysis_version = effective_analysis_version(PROMPT_VERSION, "")
    prefilter_version = effective_prefilter_version(catalog)

    chat_ids = [-1001900000000 - index for index in range(chats)]
    weights = [1.0 / (index + 1) ** 0.8 for index in range(chats)]
    lead_bias = [rng.uniform(0.3, 2.2) for _ in range(chats)]
    authors = {chat_id: [rng.randrange(10**8, 10**9) for _ in range(400)] for chat_id in chat_ids}
    next_id = {chat_id: 1 for chat_id in chat_ids}
    start_day = (end - timedelta(days=days - 1)).date()
    history_days = 3  # stored by history sync before the AI worker started

    stats = {"messages": 0, "ai": 0, "leads": 0}
    api_by_day: dict = {}
    bootstrap_done = False
    true_category = {}

    for day_index in range(days):
        day = start_day + timedelta(days=day_index)
        weekend = 1.15 if day.weekday() >= 5 else 1.0
        trend = 1.0 + 0.25 * day_index / max(days - 1, 1)
        total = int(per_day * weekend * trend * rng.uniform(0.9, 1.1))
        if day_index == days // 2:
            total = int(total * 0.35)  # a collector outage day, visible in health
        batch = []
        for _ in range(total):
            hour = rng.choices(range(24), weights=HOUR_PROFILE)[0]
            chat_index = rng.choices(range(chats), weights=weights)[0]
            chat_id = chat_ids[chat_index]
            category = _pick_category(rng, hour)
            if category in ("referral_request", "referral_inquiry"):
                if rng.random() > min(1.0, lead_bias[chat_index] / 2.2):
                    category = "irrelevant"
            text = rng.choice(TEMPLATES[category][1])
            moment = datetime(day.year, day.month, day.day, hour, rng.randrange(60),
                              rng.randrange(60), tzinfo=MSK)
            date_utc = int(moment.timestamp())
            message_id = next_id[chat_id]
            next_id[chat_id] += 1
            pool = authors[chat_id]
            sender = pool[min(int(rng.expovariate(1 / 60)), len(pool) - 1)]
            true_category[(chat_id, message_id)] = category
            batch.append(IncomingMessage(
                chat_id=chat_id, message_id=message_id, date_utc=date_utc,
                received_at_utc=date_utc + rng.randint(1, 20), text=text,
                sender_id=sender, sender_kind="user",
                chat_title=f"Демо-чат курьеров {chat_index + 1}",
            ))
        batch.sort(key=lambda message: message.date_utc)
        store.save_many(batch)
        stats["messages"] += len(batch)

        # Rule-based baseline for every message (as with CLASSIFY_ON_INGEST).
        store.save_classifications(
            (m.chat_id, m.message_id, CLASSIFIER_VERSION, c.category, c.score,
             json.dumps(list(c.matched_rules)), m.received_at_utc)
            for m in batch for c in [classify(m.text)]
        )

        if day_index < history_days - 1:
            continue

        to_analyse = []
        if not bootstrap_done:
            store.snapshot_bootstrap(chat_ids, limit=60, clock=lambda: batch[-1].received_at_utc)
            bootstrap_done = True
            rows = store._conn.execute(
                "SELECT b.chat_id, b.message_id, m.received_at_utc FROM ai_bootstrap_item b "
                "JOIN messages m USING (chat_id, message_id)"
            ).fetchall()
            to_analyse.extend((chat_id, message_id, received + 3600)
                              for chat_id, message_id, received in rows)
        else:
            decisions = []
            for message in batch:
                result = prefilter(message.text, catalog)
                decisions.append((message.chat_id, message.message_id, prefilter_version,
                                  int(result.matched), json.dumps(list(result.rule_ids)),
                                  message.received_at_utc))
                if result.matched:
                    to_analyse.append((message.chat_id, message.message_id,
                                       message.received_at_utc + rng.randint(2, 40)))
            store.save_prefilter_results(decisions)

        ai_rows = []
        for chat_id, message_id, analysed_at in to_analyse:
            truth = true_category[(chat_id, message_id)]
            utc_day = datetime.fromtimestamp(analysed_at, timezone.utc).strftime("%Y-%m-%d")
            attempts = 2 if rng.random() < 0.015 else 1
            api_by_day[utc_day] = api_by_day.get(utc_day, 0) + attempts
            if rng.random() < 0.003:
                ai_rows.append((chat_id, message_id, PROVIDER, MODEL, analysis_version,
                                PROMPT_HASH, "invalid", None, None, None, None,
                                "ValidationError", analysed_at))
                continue
            predicted = _fake_llm(rng, truth, error_rate)
            relevant = expected_relevant(predicted)
            ai_rows.append((chat_id, message_id, PROVIDER, MODEL, analysis_version,
                            PROMPT_HASH, "ok", None if relevant is None else int(relevant),
                            predicted, round(rng.uniform(0.55, 0.98), 2), "demo", None,
                            analysed_at))
            if predicted == "referral_request" and relevant:
                stats["leads"] += 1
                roll = rng.random()
                if roll < 0.03:
                    store.mark_notification_failed(chat_id, message_id, predicted,
                                                   "NotificationError: HTTP 429",
                                                   failed_at_utc=analysed_at + 2)
                elif roll < 0.035:
                    store.mark_notification_pending(chat_id, message_id, predicted,
                                                    created_at_utc=analysed_at)
                else:
                    store.mark_notification_sent(chat_id, message_id, predicted,
                                                 sent_at_utc=analysed_at + rng.randint(1, 8))
        store.upsert_ai_analysis(ai_rows)
        stats["ai"] += len(ai_rows)

    for utc_day, used in api_by_day.items():
        store._conn.execute(
            "INSERT INTO api_request_budget (day_utc, used, updated_at_utc) VALUES (?, ?, ?)",
            (utc_day, used, int(time.time())),
        )
    store._conn.execute(
        "CREATE TABLE demo_dataset (note TEXT NOT NULL, created_at_utc INTEGER NOT NULL)"
    )
    store._conn.execute(
        "INSERT INTO demo_dataset VALUES (?, ?)",
        ("Synthetic data from scripts/make_demo_db.py; not real Telegram messages.",
         int(time.time())),
    )
    store._conn.commit()
    store.close()
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="path of the demo SQLite file (overwritten)")
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--chats", type=int, default=12)
    parser.add_argument("--per-day", type=int, default=1200, help="approximate messages per day")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--llm-error-rate", type=float, default=0.08,
                        help="share of simulated LLM answers that are wrong")
    parser.add_argument("--end-date", help="last day, YYYY-MM-DD (default: today, Moscow)")
    args = parser.parse_args(argv)
    end = (datetime.strptime(args.end_date, "%Y-%m-%d").replace(tzinfo=MSK)
           if args.end_date else datetime.now(MSK))
    stats = build(Path(args.out), days=args.days, chats=args.chats, per_day=args.per_day,
                  seed=args.seed, error_rate=args.llm_error_rate, end=end)
    print(f"demo database: {args.out} messages={stats['messages']} "
          f"ai={stats['ai']} leads={stats['leads']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
