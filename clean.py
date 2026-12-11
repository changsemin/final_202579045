
import pandas as pd
import numpy as np
from pathlib import Path

# 프로젝트 폴더 기준 경로
BASE_DIR = Path(__file__).resolve().parent

# 원본 데이터 읽기
df = pd.read_csv(BASE_DIR / "data" / "따릉이_A.csv")

print("원본 데이터 행 수:", len(df))

# 1. 중복 데이터 제거
before = len(df)
df = df.drop_duplicates()
print("중복 제거:", before - len(df), "행")

# 2. 개인정보 삭제
if "담당자연락처" in df.columns:
    df = df.drop(columns=["담당자연락처"])

# 3. 요일 표기 통일
day_map = {
    "월요일": "월", "화요일": "화", "수요일": "수",
    "목요일": "목", "금요일": "금", "토요일": "토",
    "일요일": "일",
    "Mon": "월", "Tue": "화", "Wed": "수",
    "Thu": "목", "Fri": "금", "Sat": "토",
    "Sun": "일"
}

df["요일"] = df["요일"].replace(day_map)

# 4. 기온의 '도' 문자 제거 및 숫자 변환
df["기온"] = (
    df["기온"].astype(str)
    .str.replace("도", "", regex=False)
    .str.strip()
)

df["기온"] = pd.to_numeric(df["기온"], errors="coerce")

# 5. 기온의 비정상적인 -99 값 결측 처리
df.loc[df["기온"] == -99, "기온"] = np.nan

# 6. 강수량 숫자 변환
df["강수량"] = pd.to_numeric(
    df["강수량"], errors="coerce"
)

# 7. 음수 거치대 수 결측 처리
df["거치대수"] = pd.to_numeric(
    df["거치대수"], errors="coerce"
)

df.loc[df["거치대수"] < 0, "거치대수"] = np.nan

# 정제 데이터 저장
output_path = BASE_DIR / "data" / "clean.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("정제 완료!")
print("최종 데이터 행 수:", len(df))
print("결측값 현황:")
print(df.isnull().sum())
print("저장 위치:", output_path)
