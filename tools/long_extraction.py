"""Check article and amount extraction in English and Brazilian Portuguese on a running Basalt server.

    python3 tools/long_extraction.py --base http://127.0.0.1:PORT --tokens 4096 32768 --seed 3

One JSON line per prompt. Compare the same seeds and prompt hashes across runs.
Allow room for chat markup and the answer above each target. Exit 1 on any mismatch.
"""
import argparse
import hashlib
import json
import random
import urllib.request

TEXT = {
    "pt-BR": (
        "Boletim de apoio a projetos culturais. Os valores estão em centavos.\n",
        "Projeto {}. Exercício de {}. Artigo {}. Pedido de {} centavos. Aprovados {} centavos.\n",
        "\nPara o exercício de 2025, informe o artigo e o valor aprovado em centavos para cada projeto "
        "a seguir. {}. Ignore outros anos e os valores pedidos. Responda apenas com um objeto JSON, "
        "sem Markdown. Use o código de cada projeto como chave e uma lista de dois elementos como valor "
        "(o artigo como string com o ponto, o valor aprovado como número inteiro). "
        "Use null se o projeto não constar em 2025.",
    ),
    "en": (
        "Cultural project funding bulletin. All amounts are in cents.\n",
        "Project {}. Fiscal year {}. Article {}. Requested {} cents. Approved {} cents.\n",
        "\nFor fiscal year 2025, report the article and the amount approved in cents for each of these "
        "projects. {}. Ignore other years and requested amounts. Reply only with a JSON object, without "
        "Markdown. Use each project code as a key and a two-element list as its value (article as a "
        "string with the period, approved amount as an integer). Use null if the project is absent in 2025.",
    ),
}
DEPTHS = (.10, .35, .65, .90)


def rows(seed):
    """Reuse each queried project in the neighboring years. The fifth has no 2025 grant."""
    rng = random.Random(seed)
    projects = rng.sample(range(26 * 26 * 1000), 2000)
    names = [f"{chr(65 + n//26000)}{chr(65 + n//1000%26)}-{n%1000:03d}" for n in projects]
    numbers = rng.sample(range(100000, 1000000), 6000)

    def record(name, year, i):
        code, amount, extra = numbers[3*i:3*i+3]
        return name, year, f"{code//1000}.{code%1000:03d}", amount + extra, amount

    targets = [record(names[i], 2025, i) for i in range(4)]
    expected = {r[0]: [r[2], r[4]] for r in targets}
    expected[names[4]] = None
    keys = list(expected)
    rng.shuffle(keys)
    special = dict(zip(DEPTHS, targets))
    for i, at in enumerate((.04, .20, .52, .77, .58)):
        special[at] = record(names[i], 2024, i+4)
    for i, at in enumerate((.24, .45, .71, .96, .30)):
        special[at] = record(names[i], 2026, i+9)
    background = [record(names[i], rng.randint(2024, 2026), i) for i in range(14, len(names))]
    return {k: expected[k] for k in keys}, special, background


def bulletin(count_tokens, target, lang, seed):
    """Fit whole records to the target, keeping the four answers at separated depths."""
    intro, line, question = TEXT[lang]
    expected, special, background = rows(seed)
    suffix = question.format(", ".join(expected))
    costs = count_tokens(intro), count_tokens(suffix)
    budget = target - sum(costs)
    sample = "".join(line.format(*r) for r in background[:30])
    count = round(budget * 30 / count_tokens(sample))
    for _ in range(5):
        if not 40 <= count <= len(background):
            raise ValueError("target does not fit the bulletin, try 4096 to 65536 tokens")
        selected = background[:count]
        indexes = {p: round((target*p - costs[0]) * count / budget) for p in special}
        if len(set(indexes.values())) != len(special) or not all(0 <= j < count for j in indexes.values()):
            raise ValueError("target too small for separate project records")
        for p, rec in special.items():
            selected[indexes[p]] = rec
        prompt = intro + "".join(line.format(*r) for r in selected) + suffix
        size = count_tokens(prompt)
        updated = round(count * budget / (size - sum(costs)))
        if count == updated or abs(size - target) < 24:
            break
        count = updated
    if abs(size - target) > 100:
        raise ValueError("could not fit the token target within 100 tokens")
    return prompt, size, expected


def mistakes(reply, expected):
    """Score the whole object. Keep key, shape and missing-record errors distinct from field errors."""
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate key")
        return obj

    def invalid(value):
        raise ValueError(value)

    try:
        obj = json.loads(reply, object_pairs_hook=unique, parse_constant=invalid)
    except (ValueError, RecursionError):
        return {"response": "invalid JSON or duplicate key"}
    if not isinstance(obj, dict):
        return {"response": "expected a JSON object"}
    errors = {k: "unexpected key" for k in obj if k not in expected}
    for k, wanted in expected.items():
        if k not in obj:
            errors[k] = "missing key"
        elif obj[k] is None:
            if wanted is not None:
                errors[k] = "null for present grant"
        elif not (isinstance(obj[k], list) and len(obj[k]) == 2 and
                  isinstance(obj[k][0], str) and type(obj[k][1]) is int):
            errors[k] = "expected [article string, integer cents]"
        elif wanted is None:
            errors[k] = "invented grant"
        elif obj[k] != wanted:
            errors[k] = [name for name, value, ref in zip(("article", "approved"), obj[k], wanted) if value != ref]
    return errors


def probe(post, target, lang, seed):
    def count(text):
        return len(post("/tokenize", content=text, parse_special=False)["tokens"])

    prompt, size, expected = bulletin(count, target, lang, seed)
    out = post("/v1/chat/completions", temperature=0, max_tokens=240, reasoning_effort="none",
               messages=[{"role": "user", "content": prompt}])
    choice = out["choices"][0]
    reply = choice["message"]["content"] or ""
    finish = choice["finish_reason"]
    errors = mistakes(reply, expected) if finish == "stop" else {"finish": finish}
    usage = out["usage"]
    row = dict(seed=seed, lang=lang, target=target, tokens=size, prompt_tokens=usage["prompt_tokens"],
               cached_tokens=usage["prompt_tokens_details"]["cached_tokens"], model=out["model"],
               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
               finish=finish, errors=errors)
    if errors:
        row.update(expected=expected, reply=reply)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="m", help="model name for a multi-model server")
    ap.add_argument("--tokens", type=int, nargs="+", required=True, help="target lengths before chat formatting")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def post(path, **fields):
        data = json.dumps(dict(model=args.model, **fields)).encode()
        req = urllib.request.Request(args.base.rstrip("/") + path, data, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as response:
            return json.load(response)

    failed = False
    for target in args.tokens:
        for lang in TEXT:
            row = probe(post, target, lang, args.seed)
            print(json.dumps(row), flush=True)
            failed |= bool(row["errors"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
