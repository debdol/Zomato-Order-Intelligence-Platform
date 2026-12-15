REFUSAL_TEXT = "I don't have information about that. Please contact support."

def top_dense_similarity(question: str, collection, embed_model) -> float:
    q_emb = embed_model.encode([question], normalize_embeddings=True)[0]
    res = collection.query(query_embeddings=[q_emb.tolist()], n_results=1)
    return float(1.0 - res["distances"][0][0])

def answer(question: str, retriever, collection, embed_model, model, tokenizer,
           prompt_template: str, threshold: float = 0.35, top_k: int = 3):
    sim = top_dense_similarity(question, collection, embed_model)
    if sim < threshold:
        return REFUSAL_TEXT, sim, False
    doc_ids = retriever.retrieve(question, k=top_k)
    fetched = collection.get(ids=doc_ids)
    context = "\n\n".join(fetched["documents"]) if fetched["documents"] else ""
    if model is None or tokenizer is None:
        return context if context else REFUSAL_TEXT, sim, bool(context)
    prompt = prompt_template.format(context=context, question=question)
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, return_dict=True, add_generation_prompt=True, return_tensors="pt"
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=128,
                             pad_token_id=tokenizer.eos_token_id)
    gen = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True).strip()
    return gen, sim, True