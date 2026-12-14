import os
import certifi

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/"
    "MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
)

@st.cache_resource
def load_artifact():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv(TRAIN_URL)


artifact = load_artifact()
df = load_train()

st.title("Предсказание стоимости автомобиля")
st.success("Модель загружена")
st.write("Признаков в модели:", len(artifact["columns"]))

st.header("EDA")

# Распределение цен
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(df["selling_price"], bins=50, color="steelblue")
ax.set_title("Распределение цены")
ax.set_xlabel("Цена")
ax.set_ylabel("Количество")
st.pyplot(fig)

# Цена от максимальной мощности
max_power = (
    df["max_power"]
    .str.extract(r"(\d+\.?\d*)", expand=False)
    .astype(float)
)
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(max_power, df["selling_price"], alpha=0.3)
ax.set_title("Цена от максимальной мощности")
ax.set_xlabel("Макс. мощность")
ax.set_ylabel("Цена")
st.pyplot(fig)

# Цена от года выпуска
fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(df["year"], df["selling_price"], alpha=0.3)
ax.set_title("Цена от года выпуска")
ax.set_xlabel("Год")
ax.set_ylabel("Цена")
st.pyplot(fig)

# Boxplot пробега
fig, ax = plt.subplots(figsize=(8, 4))
ax.boxplot(df["km_driven"].dropna(), vert=False)
ax.set_title("Распределение пробега")
ax.set_xlabel("Пробег")
st.pyplot(fig)

CATEGORIES = {
    "fuel": ["CNG", "Diesel", "LPG", "Petrol"],
    "seller_type": ["Dealer", "Individual", "Trustmark Dealer"],
    "transmission": ["Automatic", "Manual"],
    "owner": [
        "First Owner",
        "Fourth & Above Owner",
        "Second Owner",
        "Test Drive Car",
        "Third Owner",
    ],
    "seats": [2, 4, 5, 6, 7, 8, 9, 10, 14],
}

st.header("Предсказание стоимости")

with st.form("car_form"):
    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input(
            "Год выпуска",
            min_value=1980,
            max_value=2026,
            value=2015,
            step=1,
        )

        mileage = st.number_input(
            "Mileage",
            min_value=0.0,
            max_value=50.0,
            value=20.0,
            step=0.1,
        )

        engine = st.number_input(
            "Объём двигателя",
            min_value=500,
            max_value=6000,
            value=1200,
            step=100,
        )

        fuel = st.selectbox("Тип топлива", CATEGORIES["fuel"])

        transmission = st.selectbox(
            "Коробка передач",
            CATEGORIES["transmission"],
        )

    with col2:
        km_driven = st.number_input(
            "Пробег",
            min_value=0,
            max_value=3_000_000,
            value=60_000,
            step=1000,
        )

        max_power = st.number_input(
            "Максимальная мощность",
            min_value=20.0,
            max_value=500.0,
            value=80.0,
            step=1.0,
        )

        seller_type = st.selectbox(
            "Тип продавца",
            CATEGORIES["seller_type"],
        )

        owner = st.selectbox(
            "Владелец",
            CATEGORIES["owner"],
        )

        seats = st.selectbox(
            "Количество мест",
            CATEGORIES["seats"],
        )

    submitted = st.form_submit_button("Предсказать цену")

if submitted:
    raw = pd.DataFrame([{
        "year": year,
        "km_driven": km_driven,
        "mileage": mileage,
        "engine": engine,
        "max_power": max_power,
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "seats": seats,
    }])

    for col, values in CATEGORIES.items():
        raw[col] = pd.Categorical(raw[col], categories=values)

    X = pd.get_dummies(
        raw,
        columns=list(CATEGORIES.keys()),
        drop_first=True,
    )

    X = X.reindex(
        columns=artifact["columns"],
        fill_value=0,
    )

    prediction = artifact["model"].predict(X)[0]

    st.metric(
        "Предсказанная цена",
        f"{prediction:,.0f}",
    )

st.header("Коэффициенты модели")

coefs = pd.Series(
    artifact["model"].coef_,
    index=artifact["columns"],
).sort_values()

top = coefs.reindex(
    coefs.abs().sort_values(ascending=False).index
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top.values, color="steelblue")
ax.invert_yaxis()
ax.set_title("Коэффициенты модели по убыванию")
ax.set_xlabel("Коэффициент")
st.pyplot(fig)