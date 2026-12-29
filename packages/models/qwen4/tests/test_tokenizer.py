"""Exercise the real fast-tokenizer and streaming paths with a tiny offline vocabulary."""

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from deploy.pkg.recipes import load_recipe
from frontend.detok.unit import Stream
from frontend.interfaces import Message
from frontend.tokenizer.unit import HFTokenizer


def write_tokenizer(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(WordLevel({"?": 0, "A": 1, "B": 2}, unk_token="?"))
    special = ["<think>", "</think>", "<|im_end|>", "<|endoftext|>"]
    tokenizer.add_special_tokens(special)
    tokenizer.save(str(path / "tokenizer.json"))
    tokens = json.loads((path / "tokenizer.json").read_text())["added_tokens"]
    config = dict(tokenizer_class="TokenizersBackend", eos_token="<|im_end|>",
                  additional_special_tokens=special,
                  added_tokens_decoder={str(t["id"]): t for t in tokens})
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    (path / "chat_template.jinja").write_text(
        "{{ messages[0].content }}{% if reasoning_effort != 'off' %}<think>{% endif %}")


@pytest.mark.parametrize("nested", [True, False])
def test_reasoning_boundaries_survive_fast_and_streaming_decode(tmp_path: Path, nested: bool) -> None:
    recipe = load_recipe("qwen4", tmp_path, extra_registries=[Path(__file__).resolve().parents[1]])
    model, run = tmp_path / "model", tmp_path / "run"
    source = model / "tokenizer-compat" if nested else model
    write_tokenizer(source)
    (model / "generation_config.json").write_text('{"eos_token_id": [5, 6]}')
    before = {p: p.read_bytes() for p in source.iterdir()}
    path = recipe.frontend_tokenizer(model, run, None)
    assert path.is_relative_to(run)
    assert recipe.tokenizer_source(model, model) == source
    assert recipe.frontend_tokenizer(model, run, model) == path
    assert recipe.frontend_tokenizer(model, run, source) == path
    assert {p: p.read_bytes() for p in source.iterdir()} == before
    for effort in ("off", "high", "xhigh"):
        kwargs = {"reasoning_effort": effort}
        original = HFTokenizer(str(source), str(model), template_kwargs=kwargs)
        tokenizer = HFTokenizer(str(path), str(model), template_kwargs=kwargs)
        prompt = [Message("user", "A")]
        assert tokenizer.chat(prompt) == original.chat(prompt) == ([1] if effort == "off" else [1, 3])
        assert tokenizer.stop_token_ids == original.stop_token_ids == [5, 6]
        assert tokenizer.tokenizer.get_vocab() == original.tokenizer.get_vocab()
    assert original.decode([3, 4]) == ""
    assert tokenizer.decode([3, 4, 5, 6]) == "<think> </think>"
    # The opening token already belongs to the prompt. Only the closing token is emitted.
    for eos in (5, 6):
        stream = Stream(tokenizer, [])
        pieces = [stream.push([1]), stream.push([4]), stream.push([2]), stream.push([eos], final=True)]
        assert "".join(piece.text for piece in pieces) == "A </think> B"


def test_explicit_custom_tokenizer_is_untouched(tmp_path: Path) -> None:
    recipe = load_recipe("qwen4", tmp_path, extra_registries=[Path(__file__).resolve().parents[1]])
    custom = tmp_path / "custom"
    write_tokenizer(custom)
    run = tmp_path / "run"
    assert recipe.frontend_tokenizer(tmp_path / "model", run, custom) == custom
    missing = custom / "tokenizer-compat"
    assert recipe.frontend_tokenizer(custom, run, missing) == missing
    assert not run.exists()
