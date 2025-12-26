import os
import json
import re
import time
from google import genai  # 최신 SDK 임포트 방식

# 1. Gemini 3.0 클라이언트 설정
# 여기에 사용자님의 API 키를 넣으세요
client = genai.Client(api_key="-")
MODEL_ID = "gemini-3-pro-preview"

# 2. 경로 및 설정
SOURCE_DIR = "F:/AI/open_source_repos"
OUTPUT_FILE = "F:/AI/fine_tuning_data_v5.jsonl"
TARGET_COUNT = 150


# 3. 중국어 및 노이즈 필터링 (순도 99% 한국어 데이터 보장)
def is_clean_code(text):
    if not text:
        return False
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    chinese_ratio = len(chinese_chars) / len(text)

    # 한자가 2% 이상이면 가차없이 탈락
    if chinese_ratio > 0.02:
        return False
    if len(text) < 500 or len(text) > 6000:
        return False
    return True


# 4. Gemini 3.0 전용 마스터 프롬프트
SYSTEM_PROMPT = """
당신은 대한민국 최고의 시니어 백엔드 아키텍트입니다. 
다음 Java 코드를 분석하여 실무용 '한국어 API 명세서'를 Markdown으로 작성하세요.
인사말은 절대 하지 말고, 맞춤법을 완벽히 지켜서 본문만 출력하세요.
중국어 주석이 있다면 무시하고 한국어로 의역하세요.
"""


def run_generator():
    print(f"🚀 Gemini 3.0 이어서 생성 모드를 시작합니다.")

    # 1. 이미 완료된 데이터 불러오기 (중복 제거용)
    processed_codes = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # input(소스코드)을 기준으로 중복 여부 판단
                    processed_codes.add(data["input"].strip())
                except:
                    continue

    initial_count = len(processed_codes)
    print(f"✅ 기존에 완료된 데이터: {initial_count}개 발견. 이 파일들은 건너뜁니다.")

    # 2. 모든 컨트롤러 파일 검색
    controller_files = []
    print("🔍 새 컨트롤러 파일을 검색 중입니다...")
    for root, _, files in os.walk(SOURCE_DIR):
        for file in files:
            if file.endswith(".java"):
                full_path = os.path.join(root, file)
                try:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as jf:
                        content = jf.read()
                        if "@Controller" in content or "@RestController" in content:
                            controller_files.append(full_path)
                except:
                    continue

    print(f"📂 분석 가능한 총 컨트롤러: {len(controller_files)}개")

    # 3. 데이터 생성 (이어서 하기)
    current_total = initial_count

    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for path in controller_files:
            if current_total >= TARGET_COUNT:
                print("🎯 목표 수량(150개)을 달성했습니다!")
                break

            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as jf:
                    code = jf.read().strip()

                # 이미 처리된 코드인지 확인
                if code in processed_codes:
                    continue

                # 중국어 필터링 등 클린 코드 검사
                if not is_clean_code(code):
                    continue

                # Gemini 3.0 호출 (지능형 재시도 포함)
                try:
                    response = client.models.generate_content(
                        model=MODEL_ID, contents=f"{SYSTEM_PROMPT}\n\n[코드]:\n{code}"
                    )
                except Exception as e:
                    if "429" in str(e):
                        print(
                            "⏳ 할당량 초과! 20초간 휴식 후 다음 파일로 넘어갑니다..."
                        )
                        time.sleep(20)
                        continue
                    else:
                        raise e

                if response.text:
                    record = {
                        "instruction": "Java 코드를 분석하여 한국어 API 명세서를 작성하세요.",
                        "input": code,
                        "output": response.text.strip(),
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    processed_codes.add(code)  # 메모리에도 추가
                    current_total += 1
                    print(
                        f"✨ [{current_total}/{TARGET_COUNT}] 새 데이터 생성 성공: {os.path.basename(path)}"
                    )

                    # 안정적인 생성을 위해 대기 시간 조절 (RPM 제한 방지)
                    time.sleep(5)

            except Exception as e:
                print(f"⚠️ 오류 발생 ({os.path.basename(path)}): {e}")
                time.sleep(5)
                continue

    print(f"🏁 작업 완료! 최종 데이터 수: {current_total}개")


if __name__ == "__main__":
    run_generator()
