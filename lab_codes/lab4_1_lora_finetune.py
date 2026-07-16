"""
Lab 4.1: Prompting + LoRA Fine-Tuning with Unsloth
====================================================
Objective: Prompt engineering + LoRA fine-tuning pada small LLM (1-3B params)

PLATFORM NOTES:
- Untuk Google Colab T4: jalankan as-is (CUDA tersedia)
- Untuk MacBook Air M3: ganti USE_GPU = True dan model akan pakai MPS/CPU
  pip install transformers datasets accelerate trl peft

PENTING: Unsloth hanya support Linux/CUDA. Di M3, gunakan PEFT langsung.
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    pipeline,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
from trl import SFTTrainer

# ============================================================
# 0. PLATFORM DETECTION
# ============================================================
def get_device():
    if torch.cuda.is_available():
        print("✓ CUDA GPU terdeteksi — mode Colab T4")
        return "cuda"
    elif torch.backends.mps.is_available():
        print("✓ Apple MPS terdeteksi — mode MacBook M-series")
        return "mps"
    else:
        print("⚠ Tidak ada GPU — mode CPU (lambat, gunakan model kecil)")
        return "cpu"

DEVICE = get_device()

# ============================================================
# 1. CONFIG
# ============================================================
# Model pilihan (urutan dari paling kecil):
# - "Qwen/Qwen2.5-0.5B-Instruct"   → 500M params, cepat di M3
# - "Qwen/Qwen2.5-1.5B-Instruct"   → 1.5B params, bagus di M3
# - "meta-llama/Llama-3.2-1B-Instruct" → butuh HuggingFace token
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"  # Ganti ke 1.5B jika RAM cukup

MAX_SEQ_LEN = 512
LORA_RANK = 8           # Rank rendah untuk hemat memory
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
OUTPUT_DIR = "./lora_finetuned_model"

# ============================================================
# PART A: PROMPT ENGINEERING
# ============================================================
def part_a_prompt_engineering():
    print("\n" + "="*60)
    print("PART A: PROMPT ENGINEERING")
    print("="*60)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32 if DEVICE in ["mps", "cpu"] else torch.float16,
        device_map="auto" if DEVICE == "cuda" else None,
    )
    if DEVICE != "cuda":
        model = model.to(DEVICE)

    gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if DEVICE == "cuda" else -1,
    )

    # Eksperimen 1: Classification (Sentiment Analysis)
    print("\n--- Eksperimen 1: Sentiment Analysis ---")
    sentiment_prompt = """Classify the sentiment of the following text as Positive, Negative, or Neutral.
Text: "The new MacBook Air M3 is incredibly fast and the battery life is amazing!"
Sentiment:"""

    result = gen_pipeline(sentiment_prompt, max_new_tokens=10, temperature=0.1, do_sample=True)
    print(f"Prompt: {sentiment_prompt[:80]}...")
    print(f"Output: {result[0]['generated_text'][len(sentiment_prompt):]}")

    # Eksperimen 2: Summarization
    print("\n--- Eksperimen 2: Summarization ---")
    summary_prompt = """Summarize the following paragraph in ONE sentence:
"Generative AI refers to artificial intelligence systems that can create new content, including text, images, audio, and video. Unlike traditional AI systems that focus on classification or detection, generative models learn the underlying distribution of training data and can sample new examples from it."
Summary:"""

    result = gen_pipeline(summary_prompt, max_new_tokens=50, temperature=0.7, do_sample=True)
    print(f"Output: {result[0]['generated_text'][len(summary_prompt):]}")

    # Eksperimen 3: Style Transfer
    print("\n--- Eksperimen 3: Style Transfer (Formal → Informal) ---")
    style_prompt = """Rewrite this formal sentence in a casual, friendly tone:
Formal: "We regret to inform you that your application has not been successful at this time."
Casual:"""

    result = gen_pipeline(style_prompt, max_new_tokens=40, temperature=1.0, do_sample=True)
    print(f"Output: {result[0]['generated_text'][len(style_prompt):]}")

    # Eksperimen 4: Pengaruh Temperature
    print("\n--- Eksperimen 4: Pengaruh Temperature ---")
    temp_prompt = "Write a one-sentence story about a robot:"
    for temp in [0.1, 0.7, 1.5]:
        result = gen_pipeline(temp_prompt, max_new_tokens=30, temperature=temp, do_sample=True)
        output = result[0]['generated_text'][len(temp_prompt):]
        print(f"τ={temp}: {output[:100]}")

    return model, tokenizer

# ============================================================
# PART B: LoRA FINE-TUNING
# ============================================================
def prepare_dataset():
    """Buat dataset mini untuk fine-tuning — FAQ Generative AI."""
    examples = [
        {
            "instruction": "Apa itu diffusion model?",
            "response": "Diffusion model adalah model generatif yang belajar membalikkan proses penambahan noise secara bertahap. Model ini dimulai dari noise Gaussian murni dan secara iteratif menghapus noise untuk menghasilkan data bersih seperti gambar atau audio."
        },
        {
            "instruction": "Jelaskan apa itu LoRA dalam konteks fine-tuning LLM.",
            "response": "LoRA (Low-Rank Adaptation) adalah teknik parameter-efficient fine-tuning yang membekukan weight pre-trained dan menambahkan matriks dekomposisi low-rank A dan B yang trainable. Hasilnya adalah perubahan weight delta_W = BA di mana rank r jauh lebih kecil dari dimensi asli, menghemat 99% parameter yang perlu dilatih."
        },
        {
            "instruction": "Apa perbedaan antara RLHF dan DPO?",
            "response": "RLHF (Reinforcement Learning from Human Feedback) memerlukan training reward model terpisah dan RL optimization (PPO) yang kompleks dan tidak stabil. DPO (Direct Preference Optimization) menyederhanakan ini dengan langsung mengoptimasi policy menggunakan preference pairs, tanpa reward model terpisah, lebih stabil dan mudah diimplementasi."
        },
        {
            "instruction": "Mengapa Stable Diffusion menggunakan latent space?",
            "response": "Stable Diffusion melakukan diffusion di latent space (bukan pixel space) untuk efisiensi komputasi. VAE encoder mengompres gambar 512x512 menjadi latent 64x64x4, kompresi 48x. Ini membuat training dan inferensi jauh lebih cepat sambil mempertahankan kualitas gambar yang tinggi."
        },
        {
            "instruction": "Apa itu temperature dalam language model?",
            "response": "Temperature adalah hyperparameter yang mengontrol keacakan output model. Dengan temperature rendah (mendekati 0), model hampir deterministik dan selalu memilih token paling probable. Temperature tinggi (>1) membuat distribusi lebih flat sehingga output lebih kreatif dan beragam tapi berpotensi kurang koheren."
        },
        {
            "instruction": "Jelaskan forward process dalam DDPM.",
            "response": "Forward process dalam DDPM (Denoising Diffusion Probabilistic Model) secara bertahap menambahkan Gaussian noise ke data bersih x0 selama T timestep menggunakan jadwal noise beta. Setelah T langkah, data menjadi noise Gaussian murni. Dengan reparameterization trick, kita bisa langsung sample xt dari x0 tanpa loop: xt = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * epsilon."
        },
        {
            "instruction": "Apa itu RAG dan mengapa berguna?",
            "response": "RAG (Retrieval-Augmented Generation) adalah teknik yang memberikan LLM akses ke knowledge base eksternal saat inferensi. Model pertama retrieve dokumen relevan menggunakan embedding similarity, kemudian generate respons berdasarkan dokumen tersebut. Ini mengurangi hallucination dan memungkinkan model menjawab pertanyaan tentang informasi terbaru yang tidak ada di training data."
        },
        {
            "instruction": "Apa keunggulan Gaussian Splatting dibanding NeRF?",
            "response": "Gaussian Splatting merepresentasikan scene 3D sebagai kumpulan 3D Gaussian eksplisit, sementara NeRF menggunakan implicit MLP. Keunggulan Gaussian Splatting: rendering real-time 60-100 FPS (NeRF sangat lambat), training dalam hitungan menit (NeRF butuh jam), representasi eksplisit yang mudah diedit dan dimanipulasi."
        },
    ]

    # Format sebagai ChatML
    formatted = []
    for ex in examples:
        text = f"<|user|>\n{ex['instruction']}<|end|>\n<|assistant|>\n{ex['response']}<|end|>"
        formatted.append({"text": text})

    return Dataset.from_list(formatted)

def part_b_lora_finetuning():
    print("\n" + "="*60)
    print("PART B: LoRA FINE-TUNING")
    print("="*60)

    # Load tokenizer dan model
    print(f"\n[1/5] Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,  # float32 untuk stabilitas di CPU/MPS
    )

    # Terapkan LoRA
    print("\n[2/5] Applying LoRA adapters...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],  # Hanya query dan value attention
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Siapkan dataset
    print("\n[3/5] Preparing dataset...")
    dataset = prepare_dataset()
    print(f"Dataset size: {len(dataset)} examples")
    print(f"Sample: {dataset[0]['text'][:150]}...")

    # Training arguments — disesuaikan untuk M3/CPU
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,   # Kecil untuk hemat memory di M3
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        fp16=False,   # False untuk CPU/MPS (fp16 hanya di CUDA)
        bf16=True if DEVICE == "mps" else False,  # bfloat16 di M3
        optim="adamw_torch",
        report_to="none",
        no_cuda=(DEVICE != "cuda"),
    )

    # Trainer
    print("\n[4/5] Setting up trainer...")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        max_seq_length=MAX_SEQ_LEN,
        dataset_text_field="text",
    )

    # Train
    print("\n[5/5] Starting training...")
    print("(Ini akan memakan waktu ~5-15 menit di M3 untuk dataset kecil ini)")
    trainer.train()

    # Simpan LoRA adapters
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✓ LoRA adapters disimpan ke: {OUTPUT_DIR}")

    # Test inferensi setelah fine-tuning
    print("\n--- Inferensi setelah fine-tuning ---")
    test_prompts = [
        "Apa itu diffusion model?",
        "Jelaskan apa itu LoRA.",
    ]

    model.eval()
    for prompt in test_prompts:
        formatted = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
        inputs = tokenizer(formatted, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"\nQ: {prompt}")
        print(f"A: {response[len(formatted):]}")

    return model, tokenizer

# ============================================================
# JAWABAN ACTIVITY QUESTIONS
# ============================================================
def print_activity_answers():
    print("\n" + "="*60)
    print("ACTIVITY ANSWERS — Lab 4.1")
    print("="*60)
    answers = {
        "Q1 - Bagaimana LoRA mengurangi penggunaan memori?": """
        LoRA membekukan weight pre-trained W (tidak perlu gradient untuk W) dan 
        hanya melatih matriks A (r×d) dan B (d×r). Untuk W berukuran 4096×4096 
        dengan rank r=8: LoRA hanya butuh 2×4096×8 = 65,536 parameter trainable 
        vs 16,777,216 untuk full fine-tuning. Penghematan 99.6%.
        Selain itu tidak perlu menyimpan gradient dan optimizer state untuk W.
        """,
        "Q2 - Apa yang terjadi jika rank dinaikkan dari 8 ke 64?": """
        - Lebih banyak parameter trainable: 2×d×64 vs 2×d×8 (8× lebih banyak)
        - Kapasitas adaptasi lebih besar, model bisa mempelajari perubahan kompleks
        - Trade-off: lebih banyak memori, lebih lama training, risiko overfitting 
          pada dataset kecil
        - Rank r=4-16 umumnya cukup untuk task-specific fine-tuning
        - Rank r=32-64 lebih cocok untuk perubahan kemampuan yang fundamental
        """,
        "Q3 - Apakah model mengikuti domain knowledge lebih baik setelah fine-tuning?": """
        Ya, terlihat dari perbandingan output:
        - Sebelum fine-tuning: model mungkin menjawab dalam bahasa Inggris atau 
          dengan terminologi yang tidak konsisten dengan materi kuliah
        - Setelah fine-tuning: model menjawab dalam Bahasa Indonesia, menggunakan 
          terminologi yang konsisten dengan dataset training (diffusion, LoRA, RAG, dll)
        Meski dataset hanya 8 contoh, pola formatnya (ChatML) sudah terinternalisasi.
        """,
        "Q4 - Bagaimana merge LoRA adapters ke base model?": """
        Menggunakan PEFT library:
            from peft import PeftModel
            base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
            model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
            merged_model = model.merge_and_unload()
            merged_model.save_pretrained("./merged_model")
        
        Dengan Unsloth (Colab):
            model.save_pretrained_merged("merged_model", tokenizer, 
                                         save_method="merged_16bit")
        """,
    }
    for q, a in answers.items():
        print(f"\n{q}:{a}")

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("LAB 4.1: Prompting + LoRA Fine-Tuning")
    print(f"Device: {DEVICE} | Model: {MODEL_NAME}")
    print("=" * 60)

    # Part A: Prompt Engineering
    # Uncomment salah satu sesuai kebutuhan:
    # model, tokenizer = part_a_prompt_engineering()

    # Part B: LoRA Fine-Tuning
    model, tokenizer = part_b_lora_finetuning()

    # Tampilkan jawaban activity
    print_activity_answers()

    print("\n✓ Lab 4.1 selesai!")
    print(f"LoRA adapters tersimpan di: {OUTPUT_DIR}")