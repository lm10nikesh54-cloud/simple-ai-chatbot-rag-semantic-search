import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

AVAILABLE_MODELS = {
    "SmolLM2-135M (Fastest, ~270MB)": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen2.5-0.5B (Smarter, ~1GB)": "Qwen/Qwen2.5-0.5B-Instruct",
    "TinyLlama-1.1B (Classic, ~2.2GB)": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def get_device():
    """Use a compatible NVIDIA GPU when available; otherwise use the CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_chatbot(model_id: str):
    """Download (first time) and load the tokenizer and language model."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, device


def get_reply(
    user_text,
    messages,
    tokenizer,
    model,
    max_new_tokens=128,
    temperature=0.7,
    context=None,
):
    """Generate an answer, optionally grounding it in retrieved document text."""
    recent_messages = messages[-8:]


    if context:
        system_message = {
            "role": "system",
            "content": (
                "You are a helpful assistant. Answer the user's question using "
                "the reference information below when it is relevant. If the "
                "answer is not in the reference information, clearly say that "
                "you could not find it in the uploaded documents. Do not invent "
                "facts. Mention the source filename when useful.\n\n"
                f"REFERENCE INFORMATION:\n{context}"
            ),
        }

        conversation = [system_message] + recent_messages + [
            {"role": "user", "content": user_text}
        ]
    else:
        conversation = recent_messages + [{"role": "user", "content": user_text}]

    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )

    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    generation_options = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        generation_options["do_sample"] = True
        generation_options["temperature"] = temperature
    else:
        generation_options["do_sample"] = False

    with torch.no_grad():
        output = model.generate(**inputs, **generation_options)

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    if not answer:
        answer = "I couldn't generate an answer. Please try asking in a different way."

    return answer
