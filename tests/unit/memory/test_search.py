import itertools
import unicodedata
from datetime import UTC, datetime, timedelta

from proyecto_y.memory.search import (
    _WORD,
    BONUS_FTS,
    MAX_TERMS,
    RECENCY_WEIGHT,
    fts_query,
    merge,
    normalize,
    recency,
)

NOW = datetime(2026, 9, 4, tzinfo=UTC)


def test_normalize_folds_uppercase_accents_and_spaces() -> None:
    assert normalize("  Soy ALÉRGICO  a las Nueces ") == "soy alergico a las nueces"


def test_fts_consultation_constructs_or_with_quotes_and_preserves_accents() -> None:
    assert fts_query("¿qué te conté de Málaga?") == '"qué" OR "conté" OR "málaga"'


def test_fts_consultation_of_only_short_words_is_empty() -> None:
    assert fts_query("¿y?") == ""


def test_fts_includes_digits_of_three_or_more_but_does_not_mix_letter_and_digit() -> None:
    assert fts_query("SP3d 2026") == '"2026"'


def test_fts_two_digits_are_few_three_digits_already_enough() -> None:
    assert fts_query("12 345") == '"345"'


def test_fts_consultation_deduplicates_while_preserving_order_of_appearance() -> None:
    assert fts_query("hola hola mundo") == '"hola" OR "mundo"'


def test_fts_trims_to_max_terms() -> None:
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = ["".join(t) for t in itertools.islice(itertools.product(letters, repeat=3), 100)]
    result = fts_query(" ".join(words))
    assert len(result.split(" OR ")) == MAX_TERMS


def test_fts_normalizes_nfd_to_nfc_before_searching_words() -> None:
    nfd_input = unicodedata.normalize("NFD", "Málaga")
    assert fts_query(nfd_input) == '"málaga"'


def test_word_never_captures_a_quote() -> None:
    assert _WORD.findall('hola"mundo') == ["hola", "mundo"]


def test_today_recency_is_one() -> None:
    assert recency(NOW, NOW) == 1.0


def test_thirty_day_recency_is_half_life() -> None:
    ago_30 = NOW - timedelta(days=30)
    assert abs(recency(ago_30, NOW) - 0.5) < 1e-9


def test_sixty_day_recency_is_quarter() -> None:
    ago_60 = NOW - timedelta(days=60)
    assert abs(recency(ago_60, NOW) - 0.25) < 1e-9


def test_future_recency_does_not_exceed_one() -> None:
    future = NOW + timedelta(days=10)
    assert recency(future, NOW) == 1.0


def test_merge_favors_most_similar_even_if_much_older() -> None:
    by_vector = [(1, 0.30), (2, 0.40)]
    moments = {1: NOW - timedelta(days=300), 2: NOW}
    assert merge(by_vector, [], {}, moments, NOW, k=2) == [1, 2]


def test_merging_only_fts_id_with_good_vector_comes_first() -> None:
    assert merge([(1, 0.50)], [7], {7: 0.10}, {1: NOW, 7: NOW}, NOW, k=2) == [7, 1]


def test_merge_fts_id_without_vector_yet_does_not_score_by_similarity() -> None:
    assert merge([(1, 0.50)], [9], {}, {1: NOW, 9: NOW}, NOW, k=2) == [1, 9]


def test_distance_greater_than_one_does_not_yield_negative_similarity() -> None:
    moments = {1: NOW, 2: NOW}
    assert merge([(1, 1.80), (2, 1.20)], [], {}, moments, NOW, k=2) == [1, 2]


def test_merge_knn_distance_of_consulted_vec_0_takes_precedence() -> None:
    moments = {1: NOW, 2: NOW}
    assert merge([(1, 0.10), (2, 0.50)], [], {1: 0.90}, moments, NOW, k=2) == [1, 2]


def test_merge_fts_presence_breaks_tie_between_two_similar_equal() -> None:
    moments = {10: NOW, 20: NOW}
    assert merge([(10, 0.50), (20, 0.50)], [20], {}, moments, NOW, k=2) == [20, 10]


def test_merge_recency_breaks_tie_when_similarity_and_fts_tie() -> None:
    moments = {20: NOW - timedelta(days=60), 30: NOW}
    assert merge([(20, 0.50), (30, 0.50)], [20, 30], {}, moments, NOW, k=2) == [30, 20]


def test_merge_fts_bonus_weights_more_than_all_recency() -> None:
    assert BONUS_FTS > RECENCY_WEIGHT
    moments = {10: NOW, 20: NOW - timedelta(days=300)}
    assert merge([(10, 0.50), (20, 0.50)], [20], {}, moments, NOW, k=2) == [20, 10]


def test_merge_total_tie_wins_by_lowest_id() -> None:
    moments = {8: NOW, 50: NOW}
    assert merge([(50, 0.50), (8, 0.50)], [8, 50], {}, moments, NOW, k=2) == [8, 50]


def test_merge_absent_moment_counts_as_zero_recency() -> None:
    assert merge([(1, 0.50), (2, 0.50)], [], {}, {2: NOW}, NOW, k=2) == [2, 1]


def test_merge_a_distant_candidate_via_vector_enters_equally() -> None:
    moments = {1: NOW, 2: NOW}
    assert merge([(1, 0.90), (2, 0.30)], [], {}, moments, NOW, k=10) == [2, 1]
    assert merge([(1, 0.90), (2, 0.30)], [], {}, moments, NOW, k=1) == [2]


def test_merge_without_any_distance_orders_by_fts() -> None:
    by_fts = [5, 3, 9]
    moments = {5: NOW - timedelta(days=300), 3: NOW - timedelta(days=30), 9: NOW}
    assert merge([], by_fts, {}, moments, NOW, k=3) == [5, 3, 9]


def test_merge_without_any_distance_trims_to_k() -> None:
    assert merge([], [5, 3, 9], {}, {}, NOW, k=2) == [5, 3]


def test_merge_returns_as_many_k_ids_as_possible_first() -> None:
    moments = {1: NOW, 2: NOW, 3: NOW}
    assert merge([(1, 0.10), (2, 0.20), (3, 0.30)], [], {}, moments, NOW, k=2) == [1, 2]


def test_merge_with_k_zero_is_empty() -> None:
    assert merge([(1, 0.10)], [1], {}, {1: NOW}, NOW, k=0) == []


def test_merge_without_vector_or_fts_is_empty() -> None:
    assert merge([], [], {}, {}, NOW, k=5) == []


def test_merging_duplicate_fts_id_returns_once_and_at_best_position() -> None:
    moments = {2: NOW, 4: NOW}
    assert merge([(2, 0.50), (4, 0.40)], [4, 4, 2], {}, moments, NOW, k=5) == [4, 2]
    moments_2 = {4: NOW, 2: NOW, 7: NOW}
    assert merge([], [4, 2, 7, 4], {}, moments_2, NOW, k=5) == [4, 2, 7]
