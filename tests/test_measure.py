import math

import pytest

torch = pytest.importorskip("torch")

from helpers import sample, step_metrics  # noqa: E402

from experiments.measure import foreign_chars, wilson  # noqa: E402


@pytest.mark.parametrize("seed", range(5))
def test_kl_equals_identity(seed):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(5000, generator=g) * 4
    blocked = torch.rand(5000, generator=g) < 0.3
    m = step_metrics(logits, blocked)
    assert 0 < m["mass"] < 1
    assert m["kl"] == pytest.approx(m["kl_identity"], abs=1e-10)


def test_known_values():
    logits = torch.tensor([0.5, 0.3, 0.2]).log()
    m = step_metrics(logits, torch.tensor([True, False, False]), top=2)
    assert m["mass"] == pytest.approx(0.5)
    assert m["kl"] == pytest.approx(math.log(2))
    assert m["top1_blocked"]
    assert [r[0] for r in m["before"]] == [0, 1] and [r[0] for r in m["after"]] == [1, 2]
    assert m["after"][0][2] == pytest.approx(0.6)


def test_nothing_blocked_is_no_change():
    m = step_metrics(torch.randn(50), torch.zeros(50, dtype=torch.bool))
    assert m["mass"] == 0 and m["kl"] == pytest.approx(0, abs=1e-12)


def test_sample_blocks_and_shares_noise():
    logits = torch.tensor([[5.0, 4.0, 0.0]])
    zero = torch.zeros(1, 3)
    blocked = torch.tensor([[True, False, False]])
    assert sample(logits, zero, zero).item() == 0
    assert sample(logits, zero, zero, blocked).item() == 1
    assert sample(logits, torch.tensor([[1.0, 0, 0]]), zero, presence_penalty=2.0).item() == 1
    noise = torch.tensor([[0.0, 0.0, 99.0]])
    assert sample(logits, zero, noise, top_k=2).item() == 0
    assert sample(logits, zero, noise, top_k=0, top_p=0.9).item() == 0


def test_sampling_follows_distribution():
    p = torch.tensor([0.6, 0.3, 0.1])
    u = torch.rand(20000, 3, generator=torch.Generator().manual_seed(0))
    picks = sample(p.log().repeat(20000, 1), torch.zeros(20000, 3), -(-u.log()).log(), top_k=0)
    assert torch.allclose(picks.bincount(minlength=3) / 20000, p, atol=0.015)


def test_foreign_chars():
    assert foreign_chars("혈당 血糖, ひカｶ Привет ABC 😀 ㎏ ㅋ。") == list("血糖ひカｶПривет")


def test_wilson():
    lo, hi = wilson(3, 12)
    assert (round(lo, 3), round(hi, 3)) == (0.089, 0.532)
    assert wilson(0, 0) == (0.0, 1.0)
