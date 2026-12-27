"""Tests for choosing the context size from RAM and model size."""

import pytest

from localchat.context import (
    GB,
    MIN_CTX,
    choose_num_ctx,
    get_total_ram,
    kv_bytes_per_token,
)


def test_override_is_used_as_is():
    assert choose_num_ctx(8 * GB, 2 * GB, override=1000) == 1000


def test_zero_override_is_ignored():
    # 0 is falsy, so the computed value is used instead
    assert choose_num_ctx(8 * GB, 2 * GB, override=0) == 4096


def test_8gb_laptop_with_3b_model_gets_4096():
    assert choose_num_ctx(8 * GB, 2 * GB) == 4096


def test_16gb_machine_gets_8192_ceiling():
    assert choose_num_ctx(16 * GB, 2 * GB) == 8192


def test_ceiling_switches_at_12gb():
    assert choose_num_ctx(int(11.9 * GB), 2 * GB) == 4096
    assert choose_num_ctx(12 * GB, 2 * GB) == 8192


def test_model_bigger_than_ram_falls_back_to_minimum():
    assert choose_num_ctx(8 * GB, 5 * GB) == MIN_CTX


def test_model_exactly_half_of_ram_falls_back_to_minimum():
    assert choose_num_ctx(8 * GB, 4 * GB) == MIN_CTX


def test_tight_fit_never_goes_below_minimum():
    assert choose_num_ctx(4 * GB, int(1.9 * GB)) == MIN_CTX


def test_small_model_on_small_ram_is_capped_at_4096():
    assert choose_num_ctx(8 * GB, int(0.5 * GB)) == 4096


@pytest.mark.parametrize(
    "ram_gb, model_gb",
    [(4, 1.9), (8, 2), (8, 0.5), (16, 2), (16, 4), (32, 6)],
)
def test_result_is_always_a_multiple_of_512(ram_gb, model_gb):
    result = choose_num_ctx(int(ram_gb * GB), int(model_gb * GB))
    assert result % 512 == 0


def test_kv_bytes_per_token_has_a_floor_for_small_models():
    assert kv_bytes_per_token(1_000_000) == 16_384


def test_kv_bytes_per_token_scales_with_big_models():
    assert kv_bytes_per_token(18_000 * 100_000) == pytest.approx(100_000)


def test_get_total_ram_returns_positive_int():
    ram = get_total_ram()
    assert isinstance(ram, int)
    assert ram > 0