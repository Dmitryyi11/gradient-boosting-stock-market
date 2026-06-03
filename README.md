# Применение градиентного бустинга для анализа данных на фондовых рынках

Курсовая работа, МГУ им. М.В. Ломоносова — Механико-математический факультет  
Кафедра математической теории интеллектуальных систем, 2024

## О проекте

Исследование возможности применения модели **XGBoost** для прогнозирования цен акций на примере компании Adaniports (индекс NIFTY 50, фондовый рынок Индии).  
Данные охватывают период с 2000 по 2021 год.

## Результаты

| Модель | MSE | RMSE |
|---|---|---|
| XGBoost (базовая) | 25.39 | 5.04 |
| XGBoost (оптимизированная) | 23.86 | 4.88 |
| LSTM (для сравнения) | 154.87 | 12.44 |

Оптимизация гиперпараметров через GridSearchCV снизила RMSE с **5.04 → 4.88**.  
XGBoost показал значительно лучший результат по сравнению с LSTM на данной задаче.

Лучшие гиперпараметры: `learning_rate=0.1`, `max_depth=5`, `n_estimators=400`, `subsample=0.9`, `colsample_bytree=0.9`

## Структура репозитория

```
.
├── gradient_boosting_stock_market.ipynb  # основной ноутбук
├── requirements.txt                      # зависимости
└── README.md
```

> Файл с данными (`ADANIPORTS.csv`) не включён в репозиторий.  
> Датасет доступен на [Kaggle — NIFTY 50 Stock Market Data](https://www.kaggle.com/datasets/rohanrao/nifty50-stock-market-data).

## Методология

- Предобработка данных: заполнение пропусков, масштабирование признаков (StandardScaler)
- Разбиение: 80% train / 20% test
- Оптимизация: GridSearchCV с RepeatedKFold (5 splits, 5 repeats)
- Валидация: кросс-валидация на обучающей выборке
- Метрики: MSE, RMSE
- Сравнение с LSTM (3 слоя, оптимизатор Adam)

## Стек

`Python` `XGBoost` `scikit-learn` `pandas` `numpy` `matplotlib` `scipy`

## Запуск

```bash
pip install -r requirements.txt
jupyter notebook gradient_boosting_stock_market.ipynb
```

Перед запуском укажи путь к датасету в первой ячейке:
```python
DATA_PATH = "ADANIPORTS.csv"
```
