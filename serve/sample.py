import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from serve.client import generate

print("=" * 60)
print("A) GREEDY DECODING (temp=0)")
print("=" * 60)
result = generate(
    prompt="The three laws of robotics are:",
    temperature=0,
    max_tokens=100,
)
print(result)

print()
print("=" * 60)
print("B) SAMPLED DECODING (temp=0.8)")
print("=" * 60)
result = generate(
    prompt="Write a haiku about debugging:",
    temperature=0.8,
    max_tokens=50,
)
print(result)

print()
print("=" * 60)
print("C) STREAMED OUTPUT")
print("=" * 60)
for token in generate(prompt="Count from 1 to 10:", stream=True):
    print(token, end="", flush=True)
print()
