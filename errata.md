# Errata

Page numbers refer to the print edition of [*Build a Reasoning Model (From Scratch)*](https://mng.bz/lZ5B).

&nbsp;
## Appendix C

### Page 354, Listing C.9 (Tokenizer)

If you're using `tokenizers` 0.22.2 (the version listed on page 21), you can skip this one.

With `tokenizers` 1.0, we get an [`AttributeError`](https://github.com/rasbt/reasoning-from-scratch/issues/289) on page 355 when we instantiate `Qwen3Tokenizer`. In this version, we have to compile the tokenizer before we can call `token_to_id()`.

In `Qwen3Tokenizer.__init__` on page 354, add the two lines marked with `+`.

```diff
 self._tok = Tokenizer.from_file(str(tok_path))
+if hasattr(self._tok, "compile"):
+    self._tok = self._tok.compile()
 self._special_to_id = {t: self._tok.token_to_id(t)
                        for t in self._SPECIALS}
```

I used `hasattr` here since earlier versions of `tokenizers` don't have a `compile()` method.

I've included these two lines in the [Appendix C notebook](./chC/01_main-chapter-code/chC_main.ipynb) and [qwen3.py](./reasoning_from_scratch/qwen3.py).
