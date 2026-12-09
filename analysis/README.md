# Анализ реальных данных: как воспроизвести

Скрипты для раздела 4 в [ANALYSIS.md](../ANALYSIS.md). Источник данных — файл
дашборда: в нём есть только агрегаты по дням, но при `--show-chat-titles` там
стоят названия чатов. Поэтому сам файл в репозиторий не кладётся.

```bash
pip install pandas matplotlib            # только для этих скриптов
python -m referral_finder.analytics --out dashboard.html --show-chat-titles
cd analysis
python facts.py ../dashboard.html [старый_дашборд.html]   # все цифры → facts.json
python charts.py ../dashboard.html ../docs/analysis        # графики для ANALYSIS.md
python verify.py ../dashboard.html старый_дашборд.html     # сверка каждой цифры в тексте
```

- `facts.py` считает все показатели по двум периодам: до правки правил
  10 ноября и после неё.
- `charts.py` рисует графики в палитре дашборда, чаты подписаны как «Чат N».
- `verify.py` пересчитывает каждую цифру из раздела 4 и README заново: на чистом
  Python, без pandas и без `facts.json`. Затем проверяет, что в тексте стоит
  именно это значение. Старый дашборд, собранный до исключения тестовых чатов,
  нужен только для одной цифры: сколько лидов было тестовыми.
