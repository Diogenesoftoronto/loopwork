"""CPU-only local next-token choices for the installed Inkling Q4_K_XL GGUF.

from local_inkling import Inkling
with Inkling() as model:
    answer = model.choose("A. Red\nB. Blue\nC. Green\nWhich is the sky? Answer:")

Provide the whole prompt ending at the colon. Outputs are the raw logits and
softmax restricted to the space-prefixed answer tokens. Each query starts fresh.
"""

from __future__ import annotations

import ctypes as c
import hashlib
import json
import math
import os
import time
from functools import cache
from pathlib import Path

MODEL = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
SNAPSHOT = "8078d149286eec7193795413b9e0643da6d11fa1"
LIB_SHA = "f45cd69df7b318594fdb2bb6f41d6bd663d4039de0abe0c6021b7a7cc8f1054e"
P, I32, F32, U32, B = c.c_void_p, c.c_int32, c.c_float, c.c_uint32, c.c_bool


def fields(kind, names):
    return [(name, kind) for name in names.split()]


# Layout of the installed 64-bit Unsloth llama.cpp build 13146, commit 963971fd8.
# Check the library digest before using structs passed by value.
class ModelParams(c.Structure):
    _fields_ = [
        *fields(P, "devices tensor_buft_overrides"),
        *fields(I32, "n_gpu_layers split_mode load_mode lazy_mode main_gpu"),
        *fields(P, "tensor_split progress_callback user_data kv_overrides"),
        *fields(B, "vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp"),
    ]


class ContextParams(c.Structure):
    _fields_ = [
        *fields(U32, "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq"),
        *fields(
            I32, "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type"
        ),
        *fields(F32, "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow"),
        ("yarn_orig_ctx", U32),
        *fields(P, "cb_eval cb_eval_user_data"),
        *fields(I32, "type_k type_v"),
        ("moe_cache_size", c.c_size_t),
        ("moe_cache_cpu_share", F32),
        *fields(P, "abort_callback abort_callback_data"),
        *fields(B, "embeddings offload_kqv no_perf op_offload swa_full kv_unified"),
        ("samplers", P),
        ("n_samplers", c.c_size_t),
        ("ctx_other", P),
    ]


class Batch(c.Structure):
    _fields_ = [("n_tokens", I32), *fields(P, "token embd pos n_seq_id seq_id logits")]


@cache
def backend():
    if directory := os.getenv("LOOPWORK_LLAMA_BIN"):
        root = Path(directory)
    else:
        root = Path((Path.home() / ".unsloth/desktop_studio_home").read_text().strip()) / "llama.cpp/build/bin"
    library = root / "libllama.so"
    if hashlib.sha256(library.read_bytes()).hexdigest() != LIB_SHA or c.sizeof(P) != 8:
        raise RuntimeError("Unrecognized local llama.cpp ABI. Recheck the installed header.")
    lib = c.CDLL(str(library))

    def define(name, result, *args):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result

    define("ggml_backend_load", P, c.c_char_p)
    define("llama_backend_init", None)
    define("llama_model_default_params", ModelParams)
    define("llama_model_load_from_file", P, c.c_char_p, ModelParams)
    define("llama_model_get_vocab", P, P)
    define("llama_vocab_bos", I32, P)
    define("llama_vocab_eos", I32, P)
    define("llama_tokenize", I32, P, c.c_char_p, I32, c.POINTER(I32), I32, B, B)
    define("llama_context_default_params", ContextParams)
    define("llama_init_from_model", P, P, ContextParams)
    define("llama_get_memory", P, P)
    define("llama_memory_clear", None, P, B)
    define("llama_batch_get_one", Batch, c.POINTER(I32), I32)
    define("llama_decode", I32, P, Batch)
    define("llama_get_logits_ith", c.POINTER(F32), P, I32)
    define("llama_free", None, P)
    define("llama_model_free", None, P)
    if not lib.ggml_backend_load(bytes(root / "libggml-cpu-haswell.so")):
        raise RuntimeError("Could not initialize the AVX2 CPU backend")
    lib.llama_backend_init()
    return lib


class Inkling:
    def __init__(self, *, threads=6, context=1024):
        self.lib = lib = backend()
        self.context = context
        self.ctx = None
        cache = Path(os.getenv("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
        path = cache / "models--unsloth--Inkling-2-Mini-GGUF/snapshots" / SNAPSHOT / MODEL
        params = lib.llama_model_default_params()
        params.n_gpu_layers, params.load_mode = 0, 1
        self.model = lib.llama_model_load_from_file(bytes(path), params)
        if not self.model:
            raise RuntimeError("GGUF load failed")
        try:
            self.vocab = lib.llama_model_get_vocab(self.model)
            self.bos = lib.llama_vocab_bos(self.vocab)
            if self.bos < 0:
                self.bos = lib.llama_vocab_eos(self.vocab)
            self.letter_ids = []
            for letter in "ABC":
                (index,) = self.tokenize(" " + letter)
                self.letter_ids.append(index)
            if len(set(self.letter_ids)) != 3 or min(self.bos, *self.letter_ids) < 0:
                raise ValueError("Missing BOS or distinct answer tokens")
            cfg = lib.llama_context_default_params()
            cfg.n_ctx = cfg.n_batch = context
            cfg.n_ubatch = min(256, context)
            cfg.n_threads = cfg.n_threads_batch = threads
            cfg.n_outputs_max = 1
            cfg.offload_kqv = cfg.op_offload = False
            self.ctx = lib.llama_init_from_model(self.model, cfg)
            if not self.ctx:
                raise RuntimeError("Context creation failed")
        except BaseException:
            self.close()
            raise

    def tokenize(self, text):
        raw = text.encode("utf8")
        tokens = (I32 * self.context)()
        n = self.lib.llama_tokenize(self.vocab, raw, len(raw), tokens, self.context, False, False)
        if n < 0:
            raise ValueError(f"Input needs {-n + 1} tokens including BOS (capacity {self.context})")
        return tokens[:n]

    def choose(self, prompt):
        if not self.ctx:
            raise RuntimeError("Model is closed")
        start = time.perf_counter_ns()
        ids = [self.bos, *self.tokenize(prompt)]
        if not 1 < len(ids) <= self.context:
            raise ValueError("Empty or oversized prompt")
        lib = self.lib
        lib.llama_memory_clear(lib.llama_get_memory(self.ctx), True)
        tokens = (I32 * len(ids))(*ids)
        batch = lib.llama_batch_get_one(tokens, len(ids))
        status = lib.llama_decode(self.ctx, batch)
        if status != 0:
            raise RuntimeError(f"llama_decode failed with status {status}")
        out = lib.llama_get_logits_ith(self.ctx, -1)
        if not out:
            raise RuntimeError("No logits available")
        logits = [out[t] for t in self.letter_ids]
        if not all(map(math.isfinite, logits)):
            raise ValueError("Nonfinite logits")
        best = max(range(3), key=logits.__getitem__)
        exps = [math.exp(z - logits[best]) for z in logits]
        return dict(
            choice=best,
            letter="ABC"[best],
            logits=logits,
            probabilities=[e / sum(exps) for e in exps],
            tokens=len(ids),
            ms=(time.perf_counter_ns() - start) / 1e6,
        )

    def close(self):
        if self.ctx:
            self.lib.llama_free(self.ctx)
            self.ctx = None
        if self.model:
            self.lib.llama_model_free(self.model)
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


if __name__ == "__main__":
    import sys

    with Inkling() as model:
        prompt = sys.stdin.read().strip() if not sys.stdin.isatty() else ""
        print(
            json.dumps(
                model.choose(
                    prompt
                    or "Which direction is opposite to east?\nA. North\nB. West\nC. South\nAnswer with one letter.\nAnswer:"
                )
            )
        )
