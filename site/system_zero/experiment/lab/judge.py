"""Exercise a one-token decision over System Zero evidence. No chat generation."""

import time

import torch
from common import THREADS, clock, read, save, summary
from models import QWEN, local
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(THREADS)
stats = {}

model_name = local(QWEN)
with clock(stats, "load"):
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32, local_files_only=True).eval()


@torch.inference_mode()
def judge(utterance, meaning):
    phrase = (meaning + " " if meaning else "") + "Student: " + utterance
    msg = (
        "Classify the student's intent as Help or Wait. Help = the student needs a hint. Wait = the student wants to think.\n"
        + phrase
        + "\nAnswer with one word."
    )
    x = tok.apply_chat_template(
        [{"role": "user", "content": msg}], add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    options = ["Wait", "Help"]
    y = model(**x, logits_to_keep=1).logits[0, -1]
    choices = [tok.encode(s, add_special_tokens=False)[0] for s in options]
    return float(y[choices].softmax(-1)[1]), int(x.input_ids.shape[-1])


if __name__ == "__main__":
    handoff = read("handoff.json")
    cases = [(x[k]["text"], x[k]["note"]) for x in handoff["rows"] for k in ("base", "memory")]
    cases += [
        ("I need help with this problem.", ""),
        ("Give me a minute. I want to solve this myself.", ""),
        ("I got it now.", ""),
        ("Could you give me a hint?", ""),
    ]
    judge(*cases[0])
    lat = []
    with clock(stats, "decisions"):
        for i in range(3):
            results = []
            for phrase, note in cases:
                t = time.perf_counter()
                score, n = judge(phrase, note)
                lat.append(time.perf_counter() - t)
                results.append(dict(text=phrase, note=note, score=score, tokens=n))
                if i == 0:
                    print(phrase[:26], round(score, 3), n, flush=True)
    stats["latency"] = summary(lat)
    print(stats["latency"])
    save("judge.json", dict(stats=stats, results=results))
