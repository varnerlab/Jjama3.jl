# Combine 40 inputs with 25 contexts to exercise boundaries without random sampling.
const fragments = [
    "", " ", " \t  ", "\n\n", "\r\n", "one  two", " leading", "trailing ", "e\u0301", "café",
    "ΔG = −RT ln K", "你好，世界", "こんにちは", "हिन्दी", "العربية", "안녕하세요", "עברית", "naïve", "🐈‍⬛", "🇬🇧",
    "🏃🏽‍♀️", "we're", "I'll", "DON'T", "1234567890", "-1.25e-07", "1_000", "2026-12-23", "a/b?x=1&y=2", "x^2+y^2",
    "A[1:end-1,:]", "println(\"hi\")", "a\u00a0b", "zero\u200bwidth", "<|im_start|>", "<|im_end|>",
    "<|begin_of_text|>", "<|eot_id|>", "<|endoftext|>", "<|start_header_id|>assistant<|end_header_id|>"
]

# Vary the text on both sides of each fragment to test token boundaries.
const contexts = [
    ("",""), ("Hello, ","!"), ("A","Z"), ("(",")"), ("<",">"), (" ","\n"), ("\t","  "), ("*","*"),
    ("foo/","/bar"), ("[","]"), ("123","789"), ("α","β"), ("🐈","🙂"), ("中文","测试"), ("ا","ب"),
    ("function f(x)\n    ","\nend"), ("# ","\r\n"), ("{\"value\":\"","\"}"), ("https://example.org/","?n=3"),
    ("I can't "," today."), ("<|im_start|>user\n","<|im_end|>\n"), ("user\n\n","<|eot_id|>"),
    ("cost = "," USD"), ("long " ^ 80,"..."), ("π ≈ "," → ∞")
]

# Use a fixed order so the saved reference and Julia IDs line up by index.
const samples = [left * s * right for (left,right) in contexts for s in fragments]
@assert length(samples) == length(unique(samples)) == 1000
const token_models = ("Qwen2.5-0.5B-Instruct", "Llama-3.2-1B-Instruct")
