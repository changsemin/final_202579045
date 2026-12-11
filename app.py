
import streamlit as st
import pandas as pd
import joblib

# 모델 불러오기
model = joblib.load("results/model.joblib")

# 제목
st.title("따릉이 대여수준 예측")
st.write("요일과 날씨, 대여소 정보를 입력하면 대여수준을 예측합니다.")

# 입력
요일 = st.selectbox(
    "요일",
    ["월", "화", "수", "목", "금", "토", "일"]
)

대여소유형 = st.selectbox(
    "대여소유형",
    ["공원", "주거지", "역세권", "대학가"]
)

거치대수 = st.number_input(
    "거치대수",
    min_value=1,
    max_value=100,
    value=20
)

기온 = st.number_input(
    "기온(℃)",
    min_value=-20.0,
    max_value=40.0,
    value=20.0
)

강수량 = st.number_input(
    "강수량(mm)",
    min_value=0.0,
    max_value=200.0,
    value=0.0
)

풍속 = st.number_input(
    "풍속(m/s)",
    min_value=0.0,
    max_value=30.0,
    value=2.0
)

# 예측
if st.button("예측하기"):

    data = pd.DataFrame([{
        "요일": 요일,
        "대여소유형": 대여소유형,
        "거치대수": 거치대수,
        "기온": 기온,
        "강수량": 강수량,
        "풍속": 풍속
    }])

    pred = model.predict(data)[0]

    st.success(f"예측 결과: {pred}")

    if pred == "많음":
        st.info("따릉이 대여가 많은 수준으로 예측됩니다.")
    else:
        st.info("따릉이 대여가 적은 수준으로 예측됩니다.")


# 한계 안내
st.divider()
st.subheader("예측 결과 이용 시 주의사항")
st.caption(
    "1. 학습 데이터가 600행으로 제한되어 있어 다양한 상황을 충분히 반영하지 못할 수 있습니다.\n\n"
    "2. 행사, 주변 교통 상황, 대여소 위치 등 학습 데이터에 포함되지 않은 상황에서는 "
    "예측 정확도가 낮아질 수 있습니다.\n\n"
    "따라서 이 앱의 예측 결과는 참고 정보로 활용해야 하며 실제 대여량과 다를 수 있습니다."
)