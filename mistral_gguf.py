from llama_cpp import Llama

print("Loading Mistral...")

llm = Llama(
    model_path="mistral-7b-instruct-v0.1.Q5_K_S.gguf",
    n_ctx=512,
    n_threads=8,
    n_gpu_layers=20
)

print("Mistral Loaded ✅")

last_text = ""


def correct_text(text):
    global last_text

    if text == last_text or len(text) < 5:
        return text

    last_text = text

    prompt = f"""
[INST]
Fix grammar and spelling only.
Do not change meaning.
Keep sentence close to original.

{text}
[/INST]
"""

    output = llm(
        prompt,
        max_tokens=40,
        temperature=0.2
    )

    return output["choices"][0]["text"].strip()