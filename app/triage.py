import json
import re
from typing import Optional

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
LABEL_SET = set(LABELS)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

_MODEL = None
_TOKENIZER = None
_MODEL_TRIED = False


def load_local_model():
    global _MODEL, _TOKENIZER, _MODEL_TRIED
    if _MODEL_TRIED:
        return _MODEL, _TOKENIZER
    _MODEL_TRIED = True
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        # No device_map -> avoids needing `accelerate`; dtype replaces deprecated torch_dtype
        mdl = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        mdl = mdl.to("cpu")
        mdl.eval()
        _TOKENIZER, _MODEL = tok, mdl
        print(f"[triage] Loaded local model: {MODEL_NAME}")
    except Exception as e:
        print(f"[triage] Local model unavailable ({type(e).__name__}: {e}); using deterministic stub.")
        _TOKENIZER, _MODEL = None, None
    return _MODEL, _TOKENIZER


def _stub_classify(text: str) -> str:
    t = text.lower()
    rules = {
        "delivery_delay": ["late", "rider", "hour", "increasing", "waiting", "not reached"],
        "refund": ["refund", "money back", "reimburse", "cancelled order"],
        "wrong_item": ["different dish", "missing", "wrong order", "someone else", "items are missing"],
        "payment_failure": ["deducted", "payment failed", "charged two", "declined", "debited", "wallet balance"],
        "food_quality": ["cold", "stale", "tasted bad", "smelled off", "hair", "soggy", "undercooked", "oily", "poor quality"],
        "account": ["log in", "delete my account", "phone number", "otp", "saved address", "account"],
    }
    best_label, best_hits = "account", 0
    for label, kws in rules.items():
        hits = sum(1 for kw in kws if kw in t)
        if hits > best_hits:
            best_hits, best_label = hits, label
    return best_label


def classify_ticket(text: str, prompt: str, max_new_tokens: int = 48):
    model, tokenizer = load_local_model()
    if model is None or tokenizer is None:
        label = _stub_classify(text)
        return label, label in LABEL_SET

    filled = prompt.format(ticket_text=text)
    messages = [{"role": "user", "content": filled}]
    inputs = tokenizer.apply_chat_template(
        messages, return_dict=True, add_generation_prompt=True, return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    outputs = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    generated = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    try:
        m = re.search(r"\{.*\}", generated, flags=re.S)
        candidate = m.group(0) if m else generated
        parsed = json.loads(candidate)
        label = parsed.get("category")
        if isinstance(label, str) and label in LABEL_SET:
            return label, True
    except Exception:
        pass
    return None, False