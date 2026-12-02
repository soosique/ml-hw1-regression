from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

from features import brand_features, parse_cars, rich_features

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (ROOT / "model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda():
    return pd.read_csv(ROOT / "eda.csv")


def show_plot(fig):
    st.pyplot(fig)
    plt.close(fig)


st.set_page_config(page_title="Оценка стоимости автомобиля")
st.title("Оценка стоимости автомобиля")
bundle = load_model()
model = bundle["model"]

predict_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with predict_tab:
    st.caption("CSV с заголовками и запятыми. Используйте исходные единицы датасета.")
    columns = bundle["raw_columns"]
    st.download_button("Скачать шаблон CSV", ",".join(columns) + "\n",
                       file_name="cars_template.csv", mime="text/csv")
    upload = st.file_uploader("Загрузите CSV с автомобилями", type="csv")
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            frame.columns = frame.columns.str.strip()
            missing = sorted(set(columns) - set(frame.columns))
            if missing:
                raise ValueError(f"Отсутствуют колонки {', '.join(missing)}")
            if frame.empty:
                raise ValueError("Добавьте хотя бы одну строку с автомобилем.")
            parsed = parse_cars(frame[columns])
            if parsed[["year", "km_driven"]].isna().any().any():
                raise ValueError("Проверьте, что год и пробег заполнены числами.")
            build_features = rich_features if bundle["level"] == "rich" else brand_features
            features = build_features(parsed)
            result = frame.assign(predicted_selling_price=model.predict(features).round(2))
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            st.dataframe(result.head(100))
            st.download_button("Скачать все прогнозы", result.to_csv(index=False),
                               file_name="predictions.csv", mime="text/csv")

with eda_tab:
    eda = load_eda()
    fig, ax = plt.subplots()
    ax.hist(eda["selling_price"], bins=35)
    ax.set(xlabel="Цена", ylabel="Количество авто", title="Распределение цен в train")
    show_plot(fig)

    by_year = eda.groupby("year")["selling_price"].agg(["median", "size"])
    st.subheader("Медианная цена по году выпуска")
    st.caption("Показаны годы с 10 и более объявлениями в train.")
    st.line_chart(by_year.loc[by_year["size"] >= 10, "median"])

with weights_tab:
    uses_log = isinstance(model, TransformedTargetRegressor)
    pipeline = model.regressor_ if uses_log else model
    coef = pd.Series(
        pipeline["model"].coef_,
        index=pipeline["prep"].get_feature_names_out(),
    )
    top = coef.loc[coef.abs().nlargest(15).index].sort_values()
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    top.plot.barh(ax=ax)
    ax.axvline(0, color="grey", linewidth=1)
    ax.set_xlabel("Коэффициент для log(1 + цена)" if uses_log else "Коэффициент для цены")
    show_plot(fig)
    st.caption("Числовые признаки стандартизованы. Веса категорий считаются относительно базовой категории.")