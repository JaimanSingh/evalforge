import os
from dotenv import load_dotenv
import openai

load_dotenv()

VLLM_URL = os.getenv("VLLM_URL")
VLLM_MODEL = os.getenv("VLLM_MODEL")

if not VLLM_URL:
    raise RuntimeError("VLLM_URL is not set in environment / .env")
if not VLLM_MODEL:
    raise RuntimeError("VLLM_MODEL is not set in environment / .env")

_client = openai.OpenAI(
    base_url=f"{VLLM_URL}/v1",
    api_key="EMPTY",
)


def _build_kwargs(prompt, max_tokens, temperature, top_p, stop):
    kwargs = dict(
        model=VLLM_MODEL,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    if stop is not None:
        kwargs["stop"] = stop
    return kwargs


def _generate_stream(prompt, max_tokens, temperature, top_p, stop):
    kwargs = _build_kwargs(prompt, max_tokens, temperature, top_p, stop)
    response = _client.completions.create(**kwargs, stream=True)
    for chunk in response:
        token = chunk.choices[0].text
        if token:
            yield token


def _generate_complete(prompt, max_tokens, temperature, top_p, stop):
    kwargs = _build_kwargs(prompt, max_tokens, temperature, top_p, stop)
    response = _client.completions.create(**kwargs, stream=False)
    return response.choices[0].text


def generate(prompt, max_tokens=128, temperature=0.7, top_p=0.95, stop=None, stream=False):
    if stream:
        return _generate_stream(prompt, max_tokens, temperature, top_p, stop)
    return _generate_complete(prompt, max_tokens, temperature, top_p, stop)


def generate_deterministic(prompt, max_tokens=128, stop=None, seed=42):
    """Return completion string using fully deterministic decoding params.

    Uses temperature=0, top_p=1, top_k=-1, seed=seed.
    Does NOT go through any cache — each call hits the server fresh so
    that callers can validate server-side determinism directly.
    """
    kwargs = dict(
        model=VLLM_MODEL,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=0,
        top_p=1,
        seed=seed,
        stream=False,
        extra_body={"top_k": -1},
    )
    if stop is not None:
        kwargs["stop"] = stop
    response = _client.completions.create(**kwargs)
    return response.choices[0].text


def score(prompt, continuation):
    """Return (sum_logprob, is_greedy) for continuation tokens given prompt.

    Sends prompt+continuation as a single completions request with echo=True
    and max_tokens=0 so the server returns logprobs for every input token.
    Only the tokens whose text_offset falls within the continuation portion
    are summed. is_greedy is True iff every continuation token was the
    argmax at its position (checked against top_logprobs).
    """
    full = prompt + continuation
    response = _client.completions.create(
        model=VLLM_MODEL,
        prompt=full,
        max_tokens=0,
        logprobs=1,
        echo=True,
        extra_body={"prompt_logprobs": 1},
    )

    choice = response.choices[0]
    lp = choice.logprobs
    if lp is None:
        raise RuntimeError(f"vLLM returned no logprobs from {VLLM_URL}")

    prompt_len = len(prompt)
    sum_logprob = 0.0
    is_greedy = True

    for i, offset in enumerate(lp.text_offset):
        if offset < prompt_len:
            continue
        val = lp.token_logprobs[i]
        if val is None:
            continue
        sum_logprob += val
        tops = lp.top_logprobs[i] if lp.top_logprobs else None
        if tops:
            max_lp = max(tops.values())
            if val < max_lp - 1e-6:
                is_greedy = False

    return sum_logprob, is_greedy
