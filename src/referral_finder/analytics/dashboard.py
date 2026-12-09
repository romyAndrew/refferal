"""Render the analytics dashboard as one self-contained HTML file.

The page embeds its CSS, JavaScript and data (aggregates from
:mod:`referral_finder.analytics.metrics`), needs no server and no internet
connection, and can be opened from disk, e-mailed or published as is. Charts
are drawn in the browser, so the period switch (7/30/90 days, all time),
tooltips and table views work without regenerating the file.
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path
from typing import Dict

_PACKAGE = "referral_finder.analytics"


def _asset(name: str) -> str:
    return resources.files(_PACKAGE).joinpath("assets").joinpath(name).read_text(encoding="utf-8")


def _json_for_script(data: Dict) -> str:
    # ``</`` must not appear inside a <script> element.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def render_html(data: Dict, *, title: str = "Реферальные лиды в Telegram") -> str:
    meta = data["meta"]
    tz = timezone(timedelta(hours=float(meta["utc_offset_hours"])))
    generated = datetime.fromtimestamp(meta["generated_at_utc"], tz).strftime("%d.%m.%Y %H:%M")
    offset = float(meta["utc_offset_hours"])
    tz_label = "МСК" if offset == 3 else f"UTC{offset:+g}"
    demo = (
        '<div class="banner" role="note"><b>Демо-данные.</b> Это синтетическая база из '
        "scripts/make_demo_db.py: чаты, авторы и сообщения сгенерированы, ответы ИИ смоделированы. "
        "Цифры показывают, как работает дашборд, и не являются результатами.</div>"
        if meta.get("demo")
        else ""
    )
    replacements = {
        "TITLE": html.escape(title),
        "GENERATED": html.escape(f"{generated} {tz_label}"),
        "DEMO_BANNER": demo,
        "CSS": _asset("dashboard.css"),
        "DATA": _json_for_script(data),
        "JS": _asset("dashboard.js"),
    }
    # One pass, so a placeholder-like string inside the data is never expanded.
    return re.sub(r"\{\{([A-Z_]+)\}\}", lambda m: replacements[m.group(1)], _TEMPLATE)


def write_html(path: Path, content: str) -> None:
    """Write atomically so a browser never sees half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(temp_name, str(path))
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{{TITLE}}</title>
<style>{{CSS}}</style>
</head>
<body class="viz-root">
<div class="page">
  <header class="top">
    <div>
      <h1>{{TITLE}}</h1>
      <div class="subtle">Обновлено {{GENERATED}} · <span id="period-caption"></span></div>
    </div>
    <button class="linkbtn" id="theme-toggle" type="button">Светлая / тёмная тема</button>
  </header>
  {{DEMO_BANNER}}
  <div class="filters" role="group" aria-label="Период">
    <div class="seg">
      <button type="button" data-days="7" aria-pressed="false">7 дней</button>
      <button type="button" data-days="30" aria-pressed="true">30 дней</button>
      <button type="button" data-days="90" aria-pressed="false">90 дней</button>
      <button type="button" data-days="0" aria-pressed="false">Всё время</button>
    </div>
    <span class="subtle small">Все блоки ниже считаются за выбранный период; сравнение — с таким же периодом до него.</span>
  </div>

  <section aria-labelledby="h-kpi">
    <h2 id="h-kpi" class="subtle small" style="font-weight:600;margin-bottom:8px">Главное</h2>
    <div class="kpis" id="kpis"></div>
  </section>

  <div class="grid" style="margin-top:16px">
    <section class="card span-7" aria-labelledby="h-insights">
      <div class="card-head"><div><h2 id="h-insights">Наблюдения</h2>
        <p class="subtle small">Считаются автоматически за выбранный период.</p></div></div>
      <div id="insights"></div>
    </section>
    <section class="card span-5" aria-labelledby="h-health">
      <div class="card-head"><div><h2 id="h-health">Состояние сбора</h2>
        <p class="subtle small">На момент обновления дашборда.</p></div></div>
      <div class="health" id="health"></div>
    </section>

    <section class="card span-12" id="card-trend" aria-labelledby="h-trend">
      <div class="card-head"><div><h2 id="h-trend">Динамика по дням</h2>
        <p class="subtle small">По дате сообщения. Слева — весь поток, справа — лиды (столбцы) и их среднее за 7 дней.</p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="grid">
        <div class="span-6"><div class="legend"><span><i style="background:var(--series-1)"></i>Сообщений в день</span></div>
          <div class="chart" id="chart-messages"></div></div>
        <div class="span-6"><div class="legend"><span><i style="background:var(--series-2)"></i>Лидов в день</span>
          <span><i class="line" style="background:var(--text-primary)"></i>Среднее за 7 дней</span></div>
          <div class="chart" id="chart-leads"></div></div>
      </div>
      <div class="table-host" hidden></div>
    </section>

    <section class="card span-6" id="card-funnel" aria-labelledby="h-funnel">
      <div class="card-head"><div><h2 id="h-funnel">Воронка: от сообщения до алерта</h2>
        <p class="subtle small">Каждый шаг — часть предыдущего; процент — конверсия из предыдущего шага.</p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="chart" id="chart-funnel"></div>
      <div class="table-host" hidden></div>
    </section>

    <section class="card span-6" id="card-categories" aria-labelledby="h-cat">
      <div class="card-head"><div><h2 id="h-cat">О чём пишут: категории ИИ</h2>
        <p class="subtle small">Только сообщения, которые ИИ успешно разобрал. Оранжевым — целевые лиды.</p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="chart" id="chart-categories"></div>
      <div class="table-host" hidden></div>
    </section>

    <section class="card span-12" id="card-when" aria-labelledby="h-when">
      <div class="card-head"><div><h2 id="h-when">Когда пишут и когда просят ссылку</h2>
        <p class="subtle small">Время московское. Слева — средняя активность чатов, справа — сколько лидов приходится на каждый час.</p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="grid">
        <div class="span-7"><div class="chart" id="chart-heatmap"></div></div>
        <div class="span-5"><div class="legend"><span><i style="background:var(--series-2)"></i>Лидов за час суток</span></div>
          <div class="chart" id="chart-hours"></div></div>
      </div>
      <div class="table-host" hidden></div>
    </section>

    <section class="card span-6" aria-labelledby="h-chats">
      <div class="card-head"><div><h2 id="h-chats">Какие чаты приносят лиды</h2>
        <p class="subtle small">Отсортировано по числу лидов. Полоса — лидов на 1000 сообщений: чем длиннее, тем выгоднее чат.</p></div></div>
      <div id="chats-table"></div>
    </section>

    <section class="card span-6" id="card-rules" aria-labelledby="h-rules">
      <div class="card-head"><div><h2 id="h-rules">Префильтр: что пропускает каждое правило</h2>
        <p class="subtle small" id="rules-caption"></p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="chart" id="chart-rules"></div>
      <div class="table-host" hidden></div>
    </section>

    <section class="card span-6" aria-labelledby="h-agree">
      <div class="card-head"><div><h2 id="h-agree">Правила против ИИ</h2>
        <p class="subtle small" id="agreement-caption"></p></div></div>
      <div class="chart" id="chart-agreement"></div>
    </section>

    <section class="card span-6" aria-labelledby="h-quality">
      <div class="card-head"><div><h2 id="h-quality">Качество ИИ на ручной разметке</h2>
        <p class="subtle small" id="quality-caption"></p></div></div>
      <div class="chart" id="chart-quality"></div>
    </section>

    <section class="card span-12" id="card-api" aria-labelledby="h-api">
      <div class="card-head"><div><h2 id="h-api">Расход запросов к ИИ</h2>
        <p class="subtle small">HTTP-попытки по дням UTC, включая повторы. <span id="api-caption"></span></p></div>
        <button class="linkbtn" data-table type="button" aria-expanded="false">Таблица</button></div>
      <div class="chart" id="chart-api"></div>
      <div class="table-host" hidden></div>
    </section>
  </div>

  <footer class="card" style="margin-top:16px">
    <h2>Как считаются цифры</h2>
    <div class="notes">
      <p><b>Лид</b> — сообщение, которое ИИ отнёс к категории «просят реферальную ссылку» и пометил как релевантное. Если сообщение анализировалось несколько раз (сменились промпт или модель), учитывается последний успешный ответ.</p>
      <p><b>День</b> — дата самого сообщения по московскому времени. Сообщения из стартового снимка истории (bootstrap) попадают в свои исторические дни и не учитываются в задержке алертов.</p>
      <p><b>Префильтр</b> — бесплатные правила на ключевых словах, которые решают, отправлять ли сообщение в ИИ. Стартовый снимок истории отправляется в ИИ без префильтра.</p>
      <p><b>Задержка алерта</b> — время от получения сообщения сборщиком до доставки уведомления. «От сообщения» дополнительно включает задержку Telegram.</p>
      <p><b>Правила против ИИ</b> — сравнение дешёвого классификатора на правилах с ответом ИИ. Ответ ИИ здесь служит ориентиром, а не истиной; истину даёт только ручная разметка.</p>
      <p><b>Приватность.</b> В файле только агрегаты: нет текстов сообщений, имён, юзернеймов и идентификаторов Telegram. Чаты обозначены как «Чат 1», «Чат 2»… по убыванию объёма.</p>
      <p><b>Тестовые чаты</b> владельца (настройка TEST_CHATS, по умолчанию «referral test» и «referral test super group») в отчёт не попадают. <b>Хранение:</b> через 50 дней (RETENTION_DAYS) у сообщений удаляются текст и данные автора; счётчики остаются, поэтому история на дашборде не пропадает, но повторных авторов можно отличить только за последние 50 дней.</p>
    </div>
  </footer>
</div>
<script type="application/json" id="dashboard-data">{{DATA}}</script>
<script>{{JS}}</script>
</body>
</html>
"""
