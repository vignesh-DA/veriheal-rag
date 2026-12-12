"""Phase 2 claim schema and independent evidence checks."""

import ast
import asyncio
import operator
import re
import unicodedata
from decimal import Decimal, DecimalException, localcontext

from pydantic import BaseModel


class Calculation(BaseModel):
    expression: str
    result: str


class AtomicClaim(BaseModel):
    text: str
    source_id: str
    verbatim_quote: str
    calculation: Calculation | None


class AtomicClaimsResponse(BaseModel):
    claims: list[AtomicClaim]


def normalized(text):
    # Preserve word boundaries, signs, decimal points and other semantic punctuation.
    return " ".join(
        unicodedata.normalize("NFC", text)
        .translate(str.maketrans({"“": '"', "”": '"', "’": "'", "‘": "'", "–": "-", "−": "-"}))
        .split()
    )


def quote_matches(quote, raw):
    needle = normalized(quote)
    return bool(needle and (quote in raw or needle in normalized(raw)))


NUMBER = re.compile(r"(?<![\w.,])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|[.,]\d)")
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def math_matches(calc, quote, claim):
    expression = calc.expression.strip()
    if len(expression) > 240 or not re.fullmatch(r"[\d.()+*/\s-]+", expression):
        return False
    try:
        tree = ast.parse(expression, mode="eval")
        if len(list(ast.walk(tree))) > 60:
            return False
        evidence = {x.replace(",", "") for x in NUMBER.findall(normalized(quote))}

        def compute(node):
            if isinstance(node, ast.BinOp) and type(node.op) in OPS:
                return OPS[type(node.op)](compute(node.left), compute(node.right))
            literal = ast.get_source_segment(expression, node)
            if not literal or not re.fullmatch(r"-?\d+(?:\.\d+)?", literal):
                raise ValueError("invalid operand")
            value = Decimal(literal)
            if literal not in evidence:
                raise ValueError("operand absent from quote")
            return value

        with localcontext() as ctx:
            ctx.prec = 50
            value = compute(tree.body)
            stated = Decimal(calc.result)
            return (
                stated.is_finite()
                and stated in {Decimal(x.replace(",", "")) for x in NUMBER.findall(claim)}
                and abs(value - stated) <= abs(value) * Decimal("0.005")
            )
    except (ValueError, SyntaxError, DecimalException, RecursionError):
        return False


async def verify(claims, sources, model, threshold):
    if not claims:
        return []

    async def deterministic(c):
        return quote_matches(c.verbatim_quote, sources.get(c.source_id, "")) and (
            c.calculation is None or math_matches(c.calculation, c.verbatim_quote, c.text)
        )

    async def nli():
        scores = await asyncio.to_thread(
            model.predict, [(c.verbatim_quote, c.text) for c in claims]
        )
        return scores.reshape(-1).tolist()

    scores, checks = await asyncio.gather(
        nli(), asyncio.gather(*(deterministic(c) for c in claims))
    )
    return [ok and score >= threshold for ok, score in zip(checks, scores, strict=True)]
