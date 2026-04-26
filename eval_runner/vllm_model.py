import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_THIS_DIR)
for _p in (_ROOT_DIR, _THIS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve.client import score as _score, generate as _generate, VLLM_MODEL, VLLM_URL
from cache import Cache

from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

_cache = Cache()


@register_model("vllm-remote")
class VLLMRemote(LM):
    def __init__(self, **kwargs):
        super().__init__()

    @classmethod
    def create_from_arg_string(cls, arg_string, additional_config=None):
        return cls()

    @property
    def max_length(self):
        return 2048

    # lm-eval may call tok_encode to check context length; byte-level fallback.
    def tok_encode(self, string, left_truncate_len=None, add_special_tokens=None):
        tokens = list(string.encode("utf-8"))
        if left_truncate_len is not None:
            tokens = tokens[-left_truncate_len:]
        return tokens

    def tok_decode(self, tokens, skip_special_tokens=True):
        return bytes(tokens).decode("utf-8", errors="replace")

    def loglikelihood(self, requests):
        results = []
        for req in requests:
            ctx, cont = req.args
            cached = _cache.get(
                model=VLLM_MODEL, url=VLLM_URL,
                task="loglikelihood", ctx=ctx, cont=cont,
            )
            if cached is not None:
                results.append(tuple(cached))
                continue
            logprob, greedy = _score(ctx, cont)
            _cache.put([logprob, greedy],
                       model=VLLM_MODEL, url=VLLM_URL,
                       task="loglikelihood", ctx=ctx, cont=cont)
            results.append((logprob, greedy))
        return results

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("loglikelihood_rolling is not supported by vllm-remote")

    def generate_until(self, requests):
        results = []
        for req in requests:
            ctx, gen_kwargs = req.args
            until = gen_kwargs.get("until", [])
            max_tokens = gen_kwargs.get("max_gen_toks", 256)
            stop = until if until else None
            cached = _cache.get(
                model=VLLM_MODEL, url=VLLM_URL,
                task="generate", ctx=ctx,
                until=sorted(until), max_tokens=max_tokens,
            )
            if cached is not None:
                results.append(cached)
                continue
            text = _generate(ctx, max_tokens=max_tokens, temperature=0, stop=stop, stream=False)
            _cache.put(text,
                       model=VLLM_MODEL, url=VLLM_URL,
                       task="generate", ctx=ctx,
                       until=sorted(until), max_tokens=max_tokens)
            results.append(text)
        return results
