import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

# 1. 설정

DATASET_PATH = "F:/AI/fine_tuning_data_v5.jsonl"  # 방금 만든 데이터셋 경로
OUTPUT_DIR = "F:/AI/llama3_api_expert_model"

# F:/AI/train_expert.py

# F:/AI/train_expert.py 수정본

# 1. 2025년 최신 안정화 모델 ID로 교체
MODEL_ID = "sh2orc/Llama-3.1-Korean-8B-Instruct"
HF_TOKEN = "-"  # 사용자님의 토큰을 여기에 넣으세요

print(f"📦 모델 로딩 시작: {MODEL_ID}")

# 2. bnb_config 정의
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# 3. 모델 로드 (token 인자 확인)
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        token=HF_TOKEN,  # 인증 토큰
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token
    print("✅ 모델과 토크나이저 로드 성공!")

except Exception as e:
    print(f"❌ 로드 실패: {e}")
    print(
        "💡 팁: Meta 공식 페이지(https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)에서 승인을 받았는지 다시 확인해주세요."
    )

# 4. 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
tokenizer.pad_token = tokenizer.eos_token


# 3. Llama 3 전용 프롬프트 포맷팅
# 5. 프롬프트 포맷팅 함수 (에러 수정 버전)
# 5. 프롬프트 포맷팅 함수 (최종 수정)
def formatting_prompts_func(example):
    # 리스트로 감싸지 말고, 순수 문자열(String)만 반환합니다.
    text = (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        f"너는 Java 코드를 분석하여 전문적인 한국어 API 명세서를 작성하는 백엔드 아키텍트야.<|eot_id|>\n"
        f"<|start_header_id|>user<|end_header_id|>\n\n"
        f"다음 코드를 분석해줘:\n{example['input']}<|eot_id|>\n"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{example['output']}<|eot_id|>"
    )
    return text  # [text] 에서 text로 수정


# 4. LoRA 설정 (효율적인 학습)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "v_proj",
        "k_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)

# 5. SFT 세부 설정
sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    max_length=1024,  # 2048 -> 1024로 절반 축소 (연산 속도 대폭 상승)
    per_device_train_batch_size=4,  # 2 -> 4로 증가 (RTX 5070은 이 정도 버팁니다)
    gradient_accumulation_steps=1,  # 4 -> 1로 변경 (매 연산마다 게이지가 올라감)
    learning_rate=1e-4,
    num_train_epochs=3,  # 5 -> 3으로 단축 (77개면 3번만 돌려도 충분)
    bf16=True,  # RTX 5070 가속 활성화 확인
    optim="paged_adamw_8bit",
    logging_steps=1,
    save_strategy="no",
)

# 6. 학습 시작
trainer = SFTTrainer(
    model=model,
    train_dataset=load_dataset("json", data_files=DATASET_PATH, split="train"),
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    args=sft_config,
)

print("🚀 RTX 5070이 학습을 시작합니다. 잠시만 기다려주세요...")
trainer.train()
trainer.model.save_pretrained(OUTPUT_DIR)
print(f"✅ 학습 완료! 모델이 {OUTPUT_DIR}에 저장되었습니다.")
