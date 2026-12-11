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

# 훈련/테스트 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 전처리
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

models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Tree": DecisionTreeClassifier(random_state=42),
    "MLP": MLPClassifier(
        hidden_layer_sizes=(20,),
        max_iter=1000,
        random_state=42
    )
}

results = []
best_model = None
best_score = 0

for name, model in models.items():

    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)

    train_acc = accuracy_score(
        y_train,
        pipe.predict(X_train)
    )

    test_acc = accuracy_score(
        y_test,
        pipe.predict(X_test)
    )

    results.append({
        "name": name,
        "train_acc": train_acc,
        "test_acc": test_acc
    })

    print(name, train_acc, test_acc)

    if test_acc > best_score:
        best_score = test_acc
        best_model = pipe

pred = best_model.predict(X_test)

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

# 로그 저장
with open("results/train_log.txt", "w", encoding="utf-8") as f:

    f.write("모델 비교 결과\n")
    f.write("========================\n\n")

    for r in results:
        f.write(f"{r['name']}\n")
        f.write(f"훈련 정확도: {r['train_acc']:.3f}\n")
        f.write(f"테스트 정확도: {r['test_acc']:.3f}\n\n")

    f.write(
        f"최고 성능 모델: "
        f"{best_model.named_steps['model'].__class__.__name__}\n\n"
    )

    f.write("혼동행렬\n")
    f.write(str(cm))

# 모델 저장
joblib.dump(
    best_model,
    "results/model.joblib"
)

print("\n결과 저장 완료")
