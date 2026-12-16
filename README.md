# Решение

Я обучил CatBoostRanker на `train.csv.gz` и сформировал прогноз для `test.csv.gz`. На отложенном дне 4 получил NDCG@10 = 0.297359;

## Как запустить

Закиньте  `train.csv.gz` и `test.csv.gz`  рядом со скриптами.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python avito_listwise.py --full --model-output avito_catboost_v2.cbm --prediction-output avito_submission_v2.csv
.venv/bin/python pack_submission.py avito_submission_v2.csv --candidates test.csv.gz --output submission_rebuilt-top10.txt
```

## Что не сработало

Я проверил CatBoostClassifier на выдачах с действиями: он получил 0.292741 на дне 4 и уступил выбранной модели. CatBoost с LambdaMart/NDCG@10 дал 0.288673. Дополнительные ручные признаки текста в классификаторе снизили результат до 0.290714. Zero-shot Qwen3 не дал устойчивого прироста в смеси с CatBoost, а короткое LoRA-дообучение сгладило оценки, поэтому нейросетевую модель я в ответ не включал.

