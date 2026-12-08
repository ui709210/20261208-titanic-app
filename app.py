from pathlib import Path

import altair as alt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "fare", "family_size"]
CATEGORICAL = ["pclass", "sex", "embarked"]
RAW = ["age", "fare", "sibsp", "parch", *CATEGORICAL]
CLASSES = {1: "一等艙", 2: "二等艙", 3: "三等艙"}
SEXES = {"female": "女性", "male": "男性"}
PORTS = {"C": "瑟堡", "Q": "皇后鎮", "S": "南安普敦"}


def prepare_features(rows):
    features = rows.copy()
    features["family_size"] = features["sibsp"] + features["parch"] + 1
    return features[NUMERIC + CATEGORICAL]


@st.cache_data
def load_data():
    # The bundled seaborn CSV is also the cache used by load_dataset.
    raw = sns.load_dataset("titanic", data_home=Path(__file__).resolve().parent)
    rows = raw[["survived", *RAW]].dropna(subset=["survived"]).copy()
    rows["survived"] = rows["survived"].astype(int)
    return rows


@st.cache_resource
def train_model(rows):
    features = prepare_features(rows)
    x_train, x_test, y_train, y_test = train_test_split(
        features, rows["survived"], test_size=0.2, random_state=42,
        stratify=rows["survived"],
    )
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    return model, accuracy, auc


def survival_chart(rows, groups, label, color, order):
    summary = (
        rows.assign(group=groups)
        .groupby("group", observed=True)["survived"]
        .agg(rate="mean", total="size").reset_index()
    )
    return alt.Chart(summary).mark_bar(color=color, cornerRadiusEnd=5).encode(
        x=alt.X("group:N", title=label, sort=order, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="生存率", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".0%")),
        tooltip=[
            alt.Tooltip("group:N", title=label),
            alt.Tooltip("rate:Q", format=".1%", title="生存率"),
            alt.Tooltip("total:Q", title="乘客數"),
        ],
    ).properties(height=215)


def main():
    st.set_page_config(page_title="鐵達尼號生存預測", page_icon="🚢", layout="wide")
    st.title("鐵達尼號生存預測")
    st.write("從歷史乘客資料探索生存率，再輸入條件試算模型預測。")
    rows = load_data()
    model, accuracy, auc = train_model(rows)

    st.header("乘客資料與生存率")
    passengers, overall, test_score = st.columns(3)
    passengers.metric("資料集乘客數", f"{len(rows):,}")
    overall.metric("資料集生存率", f"{rows['survived'].mean():.1%}")
    test_score.metric("測試集準確率", f"{accuracy:.1%}")
    left, right = st.columns(2)
    left.altair_chart(survival_chart(
        rows, rows["sex"].map(SEXES), "性別", "#087b80", list(SEXES.values())
    ), width="stretch")
    right.altair_chart(survival_chart(
        rows, rows["pclass"].map(CLASSES), "艙等", "#3659a2", list(CLASSES.values())
    ), width="stretch")
    age_labels = ["未滿 13 歲", "13–17 歲", "18–34 歲", "35–54 歲", "55 歲以上", "未記錄"]
    age_groups = pd.cut(
        rows["age"], [0, 13, 18, 35, 55, float("inf")],
        labels=age_labels[:-1], right=False,
    ).cat.add_categories(["未記錄"]).fillna("未記錄")
    st.altair_chart(survival_chart(
        rows, age_groups, "年齡", "#087b80", age_labels
    ), width="stretch")
    st.caption(f"模型以 80% 資料訓練、20% 資料測試。測試集 ROC AUC 為 {auc:.3f}。")

    st.divider()
    st.header("預測乘客生存機率")
    with st.form("passenger"):
        left, middle, right = st.columns(3)
        sex = left.selectbox("性別", list(SEXES), format_func=SEXES.get)
        age = left.number_input("年齡（歲）", min_value=0.0, max_value=120.0, value=30.0, step=0.5)
        pclass = middle.selectbox("艙等", list(CLASSES), index=2, format_func=CLASSES.get)
        fare = middle.number_input("票價（英鎊）", min_value=0.0, value=15.0, step=0.5)
        embarked = right.selectbox("登船港口", list(PORTS), index=2, format_func=PORTS.get)
        sibsp = right.number_input("同行兄弟姊妹與配偶人數", min_value=0, value=0)
        parch = right.number_input("同行父母與子女人數", min_value=0, value=0)
        submitted = st.form_submit_button("預測生存", type="primary")
    if submitted:
        passenger = pd.DataFrame([{
            "sex": sex, "age": age, "pclass": pclass, "fare": fare,
            "embarked": embarked, "sibsp": sibsp, "parch": parch,
        }])
        probability = model.predict_proba(prepare_features(passenger))[0, 1]
        st.metric("預測生存機率", f"{probability:.1%}")
        st.write("模型分類為「生存」。" if probability >= 0.5 else "模型分類為「未生存」。")
    st.caption("分類門檻為 50%。模型機率是根據歷史資料估算的練習結果。")


if __name__ == "__main__":
    main()
