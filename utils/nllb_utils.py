"""
utils/nllb_utils.py
Helpers for NLLB-200 translation that are compatible with both
old and new versions of the transformers library.

The `tokenizer.lang_code_to_id` attribute was deprecated in transformers v4.38
and will be removed. The correct approach is:

    tokenizer.convert_tokens_to_ids(lang_code)

This module provides a single `get_forced_bos_id()` function that tries
the new API first and falls back to the old one, so the pipeline works
on both transformers >= 4.38 and older versions.
"""

from loguru import logger


def get_forced_bos_id(tokenizer, lang_code: str) -> int:
    """
    Return the forced BOS token ID for a given NLLB language code.

    Works with transformers >= 4.38 (uses convert_tokens_to_ids)
    and falls back to the deprecated lang_code_to_id for older versions.

    Args:
        tokenizer : NllbTokenizer or NllbTokenizerFast instance
        lang_code : NLLB language code, e.g. 'hau_Latn', 'swh_Latn'

    Returns:
        int : token ID to use as forced_bos_token_id in model.generate()

    Raises:
        ValueError : if the lang_code is not found in the tokenizer vocabulary
    """
    # Primary: new API (transformers >= 4.38)
    token_id = tokenizer.convert_tokens_to_ids(lang_code)

    # convert_tokens_to_ids returns the unk_token_id when the token is not found
    unk_id = tokenizer.unk_token_id
    if token_id != unk_id:
        return token_id

    # Fallback: deprecated attribute (transformers < 4.38)
    if hasattr(tokenizer, "lang_code_to_id"):
        if lang_code in tokenizer.lang_code_to_id:
            return tokenizer.lang_code_to_id[lang_code]

    # Last resort: search added_tokens_decoder
    if hasattr(tokenizer, "added_tokens_decoder"):
        for tid, tok in tokenizer.added_tokens_decoder.items():
            tok_str = tok.content if hasattr(tok, "content") else str(tok)
            if tok_str == lang_code:
                return tid

    raise ValueError(
        f"Language code '{lang_code}' not found in tokenizer vocabulary.\n"
        f"Check that you are using the correct NLLB language code.\n"
        f"Available codes can be listed with: list(tokenizer.additional_special_tokens)"
    )


def set_src_lang(tokenizer, lang_code: str) -> None:
    """
    Set the source language for the NLLB tokenizer.
    Handles both NllbTokenizer (uses src_lang attribute) and
    M2M100Tokenizer (uses set_src_lang_special_tokens).
    """
    tokenizer.src_lang = lang_code
