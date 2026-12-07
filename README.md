# Yelp Popularity Prediction — REST API и десктопное приложение

Система превращает результаты анализа набора **Yelp Open Dataset** в готовый сервис для пользователя без блокнотов: бэкенд на FastAPI загружает витрину признаков и обученную модель при старте, отдаёт состояние сервиса, статистику по штатам, топ важных признаков и прогноз числа отзывов заведения (`review_count`), а десктопное окно на Tkinter отправляет запросы в фоновом потоке и отображает ответы и ошибки.

![Окно десктопного приложения](docs/desktop_app.png)

## Выбор модели из ЛР № 3

В сервис вынесена регрессионная модель **HistGradientBoostingRegressor** (прогноз `review_count`), так как она показала наибольший выигрыш над baseline:
* **Baseline (`DummyRegressor`, медиана):** MAE = `313.78`
* **Полная модель ЛР № 3 (32 признака):** MAE = `110.03` (выигрыш 64,9%, $R^2 = 0.9381$)
* **Облегчённая модель для API (7 полей ввода из окна):** MAE = `276.15`, RMSE = `479.50`, $R^2 = 0.3822$

Признаки для обучения и для `POST /predict` строятся одной функцией `build_api_features` из `src/features.py`, а групповой агрегат `state_records_count` берётся из загруженной витрины `features.parquet`.

## Требования

* **Python 3.12.14**
* **Poetry** (`pip install poetry`)
* **На Linux:** системный пакет для Tkinter (`sudo apt-get install python3-tk`)

## Установка

```powershell
git clone [https://github.com/shichebuka1/python-yelp-lab1.git](https://github.com/shichebuka1/python-yelp-lab1.git)
cd python-yelp-lab1
poetry install