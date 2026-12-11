
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# 데이터 읽기
df = pd.read_csv("data/clean.csv")

X = df[["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속"]]
y = df["대여수준"]

# 훈련 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 전처리 설정
num_features = ["거치대수", "기온", "강수량", "풍속"]
cat_features = ["요일", "대여소유형"]

preprocessor = ColumnTransformer([
    (
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        num_features
    ),
    (
        "cat",
        OneHotEncoder(handle_unknown="ignore"),
        cat_features
    )
])

# 비교할 모델 설정
models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(20,),
        max_iter=1000,
        random_state=42
    )
}

results = []
best_model = None
best_score = 0

# 모델 학습 및 평가
for name, model in models.items():

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])

    # 훈련 데이터로만 전처리 및 모델 학습
    pipe.fit(X_train, y_train)

    # 훈련 정확도
    train_acc = accuracy_score(
        y_train,
        pipe.predict(X_train)
    )

    # 테스트 정확도
    test_acc = accuracy_score(
        y_test,
        pipe.predict(X_test)
    )

    results.append({
        "name": name,
        "train_acc": train_acc,
        "test_acc": test_acc
    })

    # 테스트 정확도가 가장 높은 모델 선택
    if test_acc > best_score:
        best_score = test_acc
        best_model = pipe

# 모델별 정확도 표 출력
print("\n모델별 정확도 비교")
print("=" * 55)
print(f"{'모델':<20}{'훈련 정확도':>15}{'테스트 정확도':>15}")
print("-" * 55)

for r in results:
    print(
        f"{r['name']:<20}"
        f"{r['train_acc']:>15.3f}"
        f"{r['test_acc']:>15.3f}"
    )

print("=" * 55)

# 최고 성능 모델로 테스트 데이터 예측
pred = best_model.predict(X_test)

# 혼동행렬 출력
cm = confusion_matrix(y_test, pred)

print("\n혼동행렬")
print(cm)

# 틀린 사례 저장
wrong_examples = X_test.copy()
wrong_examples["실제값"] = y_test.values
wrong_examples["예측값"] = pred

wrong_examples = wrong_examples[
    wrong_examples["실제값"] != wrong_examples["예측값"]
]

wrong_examples.to_csv(
    "results/wrong_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

# 학습 결과 로그 저장
with open("results/train_log.txt", "w", encoding="utf-8") as f:

    f.write("모델별 정확도 비교\n")
    f.write("=" * 55 + "\n")
    f.write(f"{'모델':<20}{'훈련 정확도':>15}{'테스트 정확도':>15}\n")
    f.write("-" * 55 + "\n")

    for r in results:
        f.write(
            f"{r['name']:<20}"
            f"{r['train_acc']:>15.3f}"
            f"{r['test_acc']:>15.3f}\n"
        )

    f.write("=" * 55 + "\n\n")

    f.write(
        f"최고 성능 모델: "
        f"{best_model.named_steps['model'].__class__.__name__}\n\n"
    )

    f.write("혼동행렬\n")
    f.write(str(cm))

# 최종 모델 저장
joblib.dump(
    best_model,
    "results/model.joblib"
)

print("\n결과 저장 완료")
