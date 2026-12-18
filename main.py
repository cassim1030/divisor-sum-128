"""Sigma(X): sum of all positive divisors, for up to 128 X < 2**62.

Trial division by the primes below 1000; exact isqrt split for
squares; deterministic Miller-Rabin (seven bases, exact below 2**64,
so strong pseudoprimes and Carmichael numbers are composite);
Pollard-Brent rho, gcd batched every 64 steps, a fresh constant
whenever a run ends without a factor.  Sigma is the product of
(p**(e+1) - 1) // (p - 1) over X's prime powers, exact integers.
Fixed parameters, so every run writes identical bytes.  Reads
$MAKEFUN_INPUT_DIR/<id>.in (fallback /input), writes
$MAKEFUN_OUTPUT_DIR/<id>.out (fallback /output).
"""

import os
from math import gcd, isqrt


def _primes(limit=1000):
    sieve = bytearray(b"\x01") * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i :: i] = b"\x00" * len(sieve[i * i :: i])
    return [i for i, v in enumerate(sieve) if v]


_SMALL = _primes()
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n):
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        if a >= n:
            a %= n
            if a == 0:
                continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def rho(n):
    """One nontrivial factor of composite n, Pollard-Brent."""
    if n % 2 == 0:
        return 2
    c = 1
    while True:
        y, r, q, g = 2, 1, 1, 1
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(64, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 64
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def sigma(n):
    counts = {}
    get = counts.get
    for p in _SMALL:
        if p * p > n:
            break
        while n % p == 0:
            counts[p] = get(p, 0) + 1
            n //= p
        if n == 1:
            break
    stack = [n] if n > 1 else []
    while stack:
        x = stack.pop()
        if x == 1:
            continue
        root = isqrt(x)
        if root * root == x:
            stack += [root, root]
        elif is_prime(x):
            counts[x] = get(x, 0) + 1
        else:
            d = rho(x)
            stack += [d, x // d]
    total = 1
    for p, e in counts.items():
        total *= p + 1 if e == 1 else (p ** (e + 1) - 1) // (p - 1)
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = next(f for f in os.listdir(in_dir) if f.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    cache = {}
    lines = []
    for x in nums[1 : 1 + nums[0]]:
        v = cache.get(x)
        if v is None:
            v = cache[x] = str(sigma(x))
        lines.append(v)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
