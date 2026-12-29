from recommender.data import normalize_title

def test_moves_article_to_the_front():
    assert normalize_title("Purple Llama, The") == "the purple llama"

def test_removes_accents():
    assert normalize_title("áéíóú") == "aeiou"

def test_removes_end_brackets():
    assert normalize_title("Purple Llama (Lama Morado)") == "purple llama"

def test_removes_symbols():
    assert normalize_title("Purple Llama: the best ice-cream") == "purple llama the best ice cream"

def test_all_together():
    assert normalize_title("Púrplé LLáma: the best ice-cream, The (of all time)") == "the purple llama the best ice cream"