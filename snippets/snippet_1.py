"""
tokens_101.py
-------------
Glosario vivo: cómo un LLM "ve" el texto.
Demuestra:
  1) Tokenización sub-palabra con tiktoken (estilo GPT-4).
  2) Mapeo token <-> id y decodificación.
  3) Conteo de tokens (importante para context window y coste).
  4) Cómo la misma frase se tokeniza distinto según el modelo (tiktoken vs
     tokenizer de HuggingFace), prueba de que no existe "una sola" tokenización.

Requisitos:
  pip install tiktoken transformers
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import tiktoken
from transformers import AutoTokenizer  # type: ignore


@dataclass(frozen=True)
class TokenSlice:
    """Representa un fragmento tokenizado: los strings y sus ids."""
    text: str
    token_ids: List[int]


def encode_with_tiktoken(text: str, model: str = "gpt-4o") -> TokenSlice:
    """Tokeniza con el encoder de OpenAI (BPE sub-palabra)."""
    enc = tiktoken.encoding_for_model(model)
    ids: List[int] = enc.encode(text)
    # decodificamos cada id por separado para mostrar los trozos crudos
    pieces = [enc.decode([i]) for i in ids]
    # Reconstruimos el texto a partir de las piezas para mostrar fidelidad
    reconstructed = "".join(pieces)
    return TokenSlice(text=reconstructed, token_ids=ids)


def decode_ids(ids: Sequence[int], model: str = "gpt-4o") -> str:
    """Decodifica una lista de ids a texto."""
    return tiktoken.encoding_for_model(model).decode(list(ids))


def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Cuenta tokens de un string (útil para预算 de context window)."""
    return len(encode_with_tiktoken(text, model).token_ids)


def compare_tokenizers(text: str) -> None:
    """Muestra cómo cambia la tokenización entre modelos."""
    gpt_ids = encode_with_tiktoken(text, "gpt-4o").token_ids
    # Mini modelo HF solo para la demo de vocabulario distinto
    hf_tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    hf_ids = hf_tok.encode(text)
    print(f"  tiktoken(gpt-4o): {len(gpt_ids):>3} tokens -> {gpt_ids}")
    print(f"  HF (bert-base-uncased): {len(hf_ids):>3} tokens -> {hf_ids}")


def show_token_pieces(text: str, model: str = "gpt-4o") -> None:
    """Impieza cada token en su propia línea — la "moneda" del LLM."""
    slice_ = encode_with_tiktoken(text, model)
    print(f"\nFrase: {text!r}")
    print(f"Modelo: {model}  |  Total tokens: {len(slice_.token_ids)}\n")
    for idx, (tok_id, piece) in enumerate(zip(slice_.token_ids,
                                              [decode_ids([i], model)
                                               for i in slice_.token_ids])):
        print(f"  #{idx:02d}  id={tok_id:<6}  pieza={piece!r}")


def estimate_cost(text: str,
                  price_per_1k_usd: float = 0.005) -> float:
    """
    Estimación burda de coste: $price_per_1k_usd por cada 1k tokens de input.
    Útil para que el lector 'sienta' por qué importa el conteo.
    """
    n = count_tokens(text)
    return (n / 1000.0) * price_per_1k_usd


def main() -> None:
    examples: List[str] = [
        "Los LLM no leen palabras, leen tokens.",
        "Agentic workflows orchestrate LLM tool calls.",
        "LangGraph enables stateful, multi-agent graphs.",
        "subpalabra vs sub-palabra vs sub palabra",  # espacios y guiones
    ]

    for phrase in examples:
        show_token_pieces(phrase)

    print("\nComparativa entre tokenizadores (misma frase):")
    compare_tokenizers("LangGraph agents coordinate tools and memory.")

    print("\nEstimación rápida de coste (input, gpt-4o-mini ~$0.005/1k):")
    big = ("Retrieval-Augmented Generation combines a vector database "
           "with a generative LLM to ground answers in external documents. ")
    big *= 50  # ~2.5k chars
    print(f"  texto={len(big)} chars, "
          f"tokens={count_tokens(big)}, "
          f"coste≈${estimate_cost(big):.5f} USD")


if __name__ == "__main__":
    main()