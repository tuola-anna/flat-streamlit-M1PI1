"""
Streamlit-дашборд для прогноза цены квартиры с помощью CatBoost.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from catboost import Pool
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Константы
# =============================================================================

NUMERIC_FEATURES = [
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
    "is_first_floor",
    "is_last_floor",
    "is_middle_floor",
    "floor_ratio",
    "living_to_area_ratio",
    "log_area",
    "log_living_area",
    "log_kitchen_area",
    "price_per_sqm",
]

CATEGORICAL_FEATURES = ["Apartment type", "Metro station", "Region", "Renovation"]

RENOVATION_MAP = {
    "Without renovation": 0,
    "Cosmetic": 1,
    "European-style renovation": 2,
    "Designer": 3,
}

RENOVATION_LABELS = [
    "Without renovation",
    "Cosmetic",
    "European-style renovation",
    "Designer",
]


# =============================================================================
# Классы-трансформеры
# =============================================================================


class NumericScaler(BaseEstimator, TransformerMixin):
    """Масштабирует только числовые признаки, категориальные пропускает."""

    def __init__(self, numeric_features=None):
        self.numeric_features = numeric_features
        self.scaler = StandardScaler()

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.scaler.fit(X[self.numeric_features])
        else:
            self.scaler.fit(X[:, : len(self.numeric_features)])
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            X_scaled = X.copy()
            X_scaled[self.numeric_features] = self.scaler.transform(
                X[self.numeric_features]
            )
            return X_scaled
        else:
            X_new = X.copy()
            X_new[:, : len(self.numeric_features)] = self.scaler.transform(
                X[:, : len(self.numeric_features)]
            )
            return X_new


# =============================================================================
# Кешированная загрузка модели и данных
# =============================================================================


@st.cache_data
def load_model():
    """Загружает обученный пайплайн и smearing factor."""
    try:
        pipeline = joblib.load("models/saved/best_pipeline.pkl")
        smearing = np.load("models/saved/smearing_factor.npy")
        return pipeline, smearing
    except OSError:
        st.error(
            title="Модель не найдена",
            body="Не удалось загрузить модель: файлы не найдены в `models/saved/`",
        )
        return None, None


@st.cache_data
def load_reference_data():
    """Загружает справочные списки из JSON."""
    try:
        with open("data/unique_values.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except OSError:
        st.error(
            title="Справочные данные не найдены",
            body="Файл `data/unique_values.json` не найден",
        )
        return {"metro_stations": [], "apartment_types": [], "regions": []}


# =============================================================================
# Feature engineering
# =============================================================================


def build_features(params):
    """
    Создаёт DataFrame с 16 числовыми и 4 категориальными признаками
    из 11 пользовательских параметров.
    """
    floor = params["Floor"]
    num_floors = params["Number of floors"]
    area = params["Area"]
    living_area = params["Living area"]
    kitchen_area = params["Kitchen area"]

    features = {
        "Minutes to metro": [params["Minutes to metro"]],
        "Number of rooms": [params["Number of rooms"]],
        "Area": [area],
        "Living area": [living_area],
        "Kitchen area": [kitchen_area],
        "Floor": [floor],
        "Number of floors": [num_floors],
    }

    # Производные признаки
    features["is_first_floor"] = [int(floor == 1)]
    features["is_last_floor"] = [int(floor == num_floors)]
    features["is_middle_floor"] = [int((floor != 1) and (floor != num_floors))]
    features["floor_ratio"] = [floor / num_floors if num_floors > 0 else 0]
    features["living_to_area_ratio"] = [living_area / area if area > 0 else 0]
    features["log_area"] = [np.log1p(area)]
    features["log_living_area"] = [np.log1p(living_area)]
    features["log_kitchen_area"] = [np.log1p(kitchen_area)]
    features["price_per_sqm"] = [0.0]
    features["Renovation_encoded"] = [RENOVATION_MAP[params["Renovation"]]]

    df = pd.DataFrame(features)

    # Категориальные признаки
    df["Apartment type"] = [params["Apartment type"]]
    df["Metro station"] = [params["Metro station"]]
    df["Region"] = [params["Region"]]
    df["Renovation"] = [params["Renovation"]]

    return df


# =============================================================================
# Прогноз
# =============================================================================


def predict_price(pipeline, smearing, params):
    """Возвращает прогноз цены в рублях."""
    features_df = build_features(params)

    scaler = pipeline.named_steps["scaler"]
    cat_model = pipeline.named_steps["classifier"]

    numeric_scaled = scaler.transform(features_df[NUMERIC_FEATURES])

    renovation_encoded = features_df[["Renovation_encoded"]].values

    combined = pd.DataFrame(numeric_scaled, columns=NUMERIC_FEATURES).reset_index(
        drop=True
    )
    combined["Renovation_encoded"] = renovation_encoded.ravel()
    for col in CATEGORICAL_FEATURES:
        combined[col] = features_df[col].values.astype(str)

    test_pool = Pool(combined, cat_features=CATEGORICAL_FEATURES)

    y_pred_log = cat_model.predict(test_pool)
    price = np.expm1(y_pred_log[0]) * smearing
    return price


# =============================================================================
# Валидация
# =============================================================================


def validate_params(params):
    """Валидирует параметры, возвращает список ошибок."""
    errors = []
    if params["Floor"] > params["Number of floors"]:
        errors.append("Этаж не может быть больше этажности дома")
    if params["Living area"] > params["Area"]:
        errors.append("Жилая площадь не может быть больше общей")
    if params["Kitchen area"] > params["Living area"]:
        errors.append("Площадь кухни не может быть больше жилой")
    return errors


# =============================================================================
# Streamlit UI
# =============================================================================


def main():
    st.set_page_config(
        page_title="Прогноз стоимости жилья",
        page_icon=":material/home:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Заголовок
    st.title(":material/home: Прогноз цены квартиры")
    st.caption(":material/info: CatBoost-модель \u2022 RMSE = 8,71 млн руб.")

    # --- Загрузка модели ---
    with st.spinner(":material/hourglass_top: Загрузка модели..."):
        pipeline, smearing = load_model()
    if pipeline is None:
        st.stop()

    ref_data = load_reference_data()

    # --- Сайдбар с параметрами ---
    with st.sidebar:
        st.header(":material/settings: Параметры квартиры")

        # Группировка параметров
        with st.container(border=True):
            st.subheader(":material/square_foot: Площадь и этаж")

            col1, col2 = st.columns(2)
            with col1:
                floor = st.number_input(
                    "Этаж",
                    min_value=1,
                    max_value=50,
                    value=5,
                    step=1,
                    help="Номер этажа квартиры",
                    key="floor",
                )
                living_area = st.number_input(
                    "Жилая площадь (м\u00b2)",
                    min_value=10,
                    max_value=200,
                    value=25,
                    step=1,
                    help="Общая жилая площадь квартиры",
                    key="living_area",
                )
            with col2:
                num_floors = st.number_input(
                    "Этажей в доме",
                    min_value=1,
                    max_value=50,
                    value=17,
                    step=1,
                    help="Общая этажность дома",
                    key="num_floors",
                )
                kitchen_area = st.number_input(
                    "Площадь кухни (м\u00b2)",
                    min_value=5,
                    max_value=50,
                    value=12,
                    step=1,
                    help="Площадь кухни",
                    key="kitchen_area",
                )

        with st.container(border=True):
            st.subheader(":material/directions_run: Расположение")

            minutes_metro = st.number_input(
                "Минут до метро пешком",
                min_value=0,
                max_value=60,
                value=10,
                step=1,
                help="Время пешком до ближайшей станции метро",
                key="minutes_metro",
            )
            area = st.number_input(
                "Общая площадь (м\u00b2)",
                min_value=20,
                max_value=300,
                value=45,
                step=1,
                help="Общая площадь квартиры",
                key="area",
            )

        with st.container(border=True):
            st.subheader(":material/location_on: Локация и тип")

            region = st.selectbox(
                "Регион",
                options=ref_data["regions"],
                index=0,
                help="Москва или Московская область",
                key="region",
            )
            metro = st.selectbox(
                "Станция метро",
                options=sorted(ref_data["metro_stations"]),
                index=0,
                help="Ближайшая станция метро",
                key="metro",
            )
            apt_type = st.selectbox(
                "Тип жилья",
                options=ref_data["apartment_types"],
                index=0,
                help="Новостройка или вторичное жилье",
                key="apt_type",
            )

        with st.container(border=True):
            st.subheader(":material/paint: Ремонт и комнаты")

            num_rooms = st.number_input(
                "Количество комнат",
                min_value=0,
                max_value=6,
                value=2,
                step=1,
                help="Число комнат в квартире",
                key="num_rooms",
            )
            renovation = st.selectbox(
                "Ремонт",
                options=RENOVATION_LABELS,
                index=1,
                help="Тип отделки и ремонта",
                key="renovation",
            )

    # --- Параметры и валидация ---
    params = {
        "Minutes to metro": minutes_metro,
        "Area": area,
        "Living area": living_area,
        "Kitchen area": kitchen_area,
        "Floor": floor,
        "Number of floors": num_floors,
        "Number of rooms": num_rooms,
        "Renovation": renovation,
        "Apartment type": apt_type,
        "Metro station": metro,
        "Region": region,
    }

    errors = validate_params(params)

    if errors:
        for err in errors:
            st.sidebar.error(err)

    # --- Прогноз ---
    main_col, detail_col = st.columns([2, 1])

    if not errors:
        price = predict_price(pipeline, smearing, params)
        price_mln = price / 1_000_000
        price_formatted = f"{price:,.0f}".replace(",", "\u00a0")

        with main_col:
            with st.container(border=True):
                st.subheader(":material/assessment: Результат")

                col_a, col_b = st.columns([1, 2], vertical_alignment="bottom")
                with col_a:
                    st.metric(
                        label="Прогноз цены",
                        value=f"{price_mln:.1f} млн \u20bd",
                        width="stretch",
                    )
                with col_b:
                    st.markdown(f"**{price_formatted} \u20bd**")

                # Предупреждение о крайних значениях
                if price > 500_000_000:
                    st.warning(
                        title="Прогноз выше 500 млн руб.",
                        body="Значение может быть неточным за пределами обучающей выборки",
                    )
                elif price < 1_000_000:
                    st.warning(
                        title="Прогноз ниже 1 млн руб.",
                        body="Значение может быть неточным за пределами обучающей выборки",
                    )

        with detail_col:
            with st.container(border=True):
                st.subheader(":material/info: Параметры")

                st.markdown(f":material/transfer_within_a_station: До метро — {minutes_metro} мин")
                st.markdown(f":material/square_foot: Общая площадь — **{area} м\u00b2**")
                st.markdown(f":material/kitchen: Жилая площадь — **{living_area} м\u00b2**")
                st.markdown(f":material/table_restaurant: Кухня — **{kitchen_area} м\u00b2**")
                st.markdown(f":material/apartment: Этаж — **{floor} / {num_floors}**")
                st.markdown(f":material/view_agenda: Комнат — **{num_rooms}**")
                st.markdown(f":material/paint: Ремонт — **{renovation}**")
                st.markdown(f":material/location_on: Тип жилья — **{apt_type}**")
                st.markdown(f":material/train: Метро — **{metro}**")
                st.markdown(f":material/public: Регион — **{region}**")

    else:
        st.error(
            title="Ошибка в параметрах",
            body="Исправьте выделенные ошибки в панели слева",
        )


if __name__ == "__main__":
    main()
