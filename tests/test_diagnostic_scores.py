import pytest
from caca.nlp import selective_label

@pytest.mark.parametrize("scores",[[float("nan"),.2],[float("inf"),.3],[-.1,.4],[1.1,0]])
def test_invalid_scores_rejected(scores):
    with pytest.raises(ValueError):
        selective_label(["yes","no"],scores)

def test_duplicate_labels_rejected():
    with pytest.raises(ValueError):
        selective_label(["same","same"],[.6,.4])
