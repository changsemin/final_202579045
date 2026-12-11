
from pathlib import Path
import ast
import re
import sys

# 프로젝트 최상위 폴더
BASE_DIR = Path(__file__).resolve().parent

checks = []


def add_check(name, condition):
    status = "PASS" if condition else "FAIL"
    checks.append((name, status))
    print(f"{status} | {name}")


def read_text(path):
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


# 1. README 검사
readme_path = BASE_DIR / "README.md"
readme = read_text(readme_path)

blank_patterns = [
    r"TODO",
    r"TBD",
    r"작성\s*필요",
    r"여기에\s*작성",
    r"\[입력\]",
    r"\[출력\]",
    r"_{3,}",
]

has_blank = any(
    re.search(pattern, readme, re.IGNORECASE)
    for pattern in blank_patterns
)

add_check(
    "README",
    readme_path.exists()
    and "넣으면" in readme
    and not has_blank
)


# 2. 정제 데이터 검사
clean_path = BASE_DIR / "data" / "clean.csv"

try:
    import pandas as pd
    df = pd.read_csv(clean_path)
    data_ok = len(df) >= 100
except Exception:
    df = None
    data_ok = False

add_check("데이터", data_ok)


# 3. 모든 Python 파일 문법 검사
python_files = [
    p for p in BASE_DIR.rglob("*.py")
    if ".venv" not in p.parts
    and "venv" not in p.parts
    and "__pycache__" not in p.parts
]

syntax_ok = len(python_files) > 0

for path in python_files:
    try:
        ast.parse(
            path.read_text(encoding="utf-8"),
            filename=str(path)
        )
    except Exception:
        syntax_ok = False
        print(f"  문법 오류: {path.relative_to(BASE_DIR)}")

add_check("코드 문법", syntax_ok)


# 4. 실행 증거 검사
log_path = BASE_DIR / "results" / "train_log.txt"

required_files = [
    BASE_DIR / "clean.py",
    BASE_DIR / "train.py",
    clean_path,
]

evidence_ok = (
    log_path.exists()
    and all(p.exists() for p in required_files)
)

if evidence_ok:
    log_time = log_path.stat().st_mtime
    evidence_ok = all(
        log_time > p.stat().st_mtime
        for p in required_files
    )

add_check("실행 증거", evidence_ok)


# 5. 틀린 사례 파일 검사
wrong_path = BASE_DIR / "results" / "wrong_examples.csv"
add_check("틀린 사례", wrong_path.exists())


# 6. API 키 노출 검사
secret_pattern = re.compile(
    r"""api_key\s*=\s*["'][^"']+["']""",
    re.IGNORECASE
)

secret_ok = True

for path in BASE_DIR.rglob("*"):
    if not path.is_file():
        continue
    if any(x in path.parts for x in
           [".venv", "venv", "__pycache__", ".git"]):
        continue
    if path.suffix not in [".py", ".md", ".txt"]:
        continue

    try:
        content = path.read_text(
            encoding="utf-8", errors="ignore"
        )
        if secret_pattern.search(content):
            secret_ok = False
            print(f"  API 키 형태 발견: {path.name}")
    except OSError:
        pass

add_check("비밀키", secret_ok)


# 7. 개인정보 검사
privacy_ok = df is not None

if privacy_ok:
    sensitive_names = re.compile(
        r"이름|학번|연락처|주소|전화번호|휴대폰|이메일",
        re.IGNORECASE
    )

    for column in df.columns:
        if sensitive_names.search(str(column)):
            privacy_ok = False
            print(f"  개인정보 열 발견: {column}")

    phone_pattern = re.compile(
        r"01[016789][-\s]?\d{3,4}[-\s]?\d{4}"
    )
    email_pattern = re.compile(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    )

    for value in df.values.flatten():
        value = str(value)
        if phone_pattern.search(value) or email_pattern.search(value):
            privacy_ok = False
            print(f"  개인정보 형태 발견: {value}")

add_check("개인정보", privacy_ok)


# 8. AI_LOG 검사
ai_path = BASE_DIR / "AI_LOG.md"
ai_log = read_text(ai_path)

ai_blank = any(
    re.search(pattern, ai_log, re.IGNORECASE)
    for pattern in blank_patterns
)

add_check(
    "AI 기록",
    ai_path.exists() and bool(ai_log.strip()) and not ai_blank
)


# 최종 결과
fail_count = sum(
    status == "FAIL" for _, status in checks
)

print("-" * 35)
print(f"FAIL {fail_count}개")

# 결과 파일 저장
if len(sys.argv) > 1:
    output_path = Path(sys.argv[1])
    if not output_path.is_absolute():
        output_path = BASE_DIR / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(
            [f"{status} | {name}" for name, status in checks]
            + ["-" * 35, f"FAIL {fail_count}개"]
        ) + "\n",
        encoding="utf-8"
    )
