import pytest

from test_native_continuous_fast import execute, make_sampler, row
from test_native_simple_single_tap import sample_pixels


def _tap(stream, sampler, token, at, *, context=('run', 0), intentional=False):
    execute(stream, [row(token, 100 + token, at, single=True, intentional=intentional)], at, context=context)
    sampler.capture_due(at + .001)
    sample_pixels(sampler, at + .03, at + .04, fast=2200)


def _between(sampler, start, end):
    while start + .35 < end:
        start += .35
        sample_pixels(sampler, start - .01, start)


def _scenario(*, enabled=True, cycles=3, slow=False, reused=False, second=11.5, changed=False,
              random=True, intentional=False, third=19.6, flat=False, additional=True):
    stream, sampler, requests = make_sampler(random=random)
    sampler._feedback_priority = True
    sampler._early_feedback = enabled
    _tap(stream, sampler, 1, 1.)
    last = 1.04
    for at in [3., 6., 9.][-cycles:] if cycles else []:
        _between(sampler, last, at)
        sample_pixels(sampler, at - .01, at, fast=2200, reused=reused)
        last = at
    _between(sampler, last, second - .15)
    if slow:
        sample_pixels(sampler, second - .15, second - .14, slow=2200)
    sample_pixels(sampler, second - .06, second - .05)
    context = ('run', int(changed))
    _tap(stream, sampler, 2, second, context=context, intentional=intentional)
    last = second + .04
    for at in ([second + 3., second + 4.2] if additional else []):
        _between(sampler, last, at)
        sample_pixels(sampler, at - .01, at, fast=2200)
        last = at
    _between(sampler, last, third - .1)
    sample_pixels(sampler, third - .1, third - .09)
    if flat:
        sample_pixels(sampler, third - .06, third - .05, fast=2200)
    for token in range(3, 6):
        _tap(stream, sampler, token, third + (token - 3) * .10, context=context)
    return sampler, requests


@pytest.mark.parametrize('random', [True, False])
def test_reappearing_fast_can_preserve_only_two_votes_and_complete_once(random):
    sampler, requests = _scenario(random=random)
    assert len(requests) == 1
    assert sampler.summary['direction_votes'] == 3
    assert sampler.summary['ordinary_initial_grace_requests'] == 1
    assert [r['action_token'] for r in sampler._counted_vote_records] == [1, 2, 3]
    assert sampler.summary['sustained_fast_grace_windows'] == 1
    assert not sampler.votes
    for at in (19.9, 20., 20.1):
        sample_pixels(sampler, at, at + .01, fast=2200)
    assert len(requests) == 1


@pytest.mark.parametrize('options', [
    dict(enabled=False), dict(cycles=2), dict(cycles=0), dict(slow=True), dict(reused=True),
    dict(second=13.1), dict(changed=True), dict(intentional=True), dict(third=20.6),
    dict(second=12.7, third=21.1), dict(flat=True), dict(additional=False),
])
def test_only_fresh_independent_votes_can_complete_the_request(options):
    sampler, requests = _scenario(**options)
    assert not requests
    if options.get('flat'):
        assert sampler.summary['direction_votes'] == 2


def test_first_interval_alone_only_allows_short_wait():
    sampler, requests = _scenario(additional=False, third=15.6)
    assert len(requests) == 1
    assert sampler.summary['direction_votes'] == 3
    assert not sampler.summary['sustained_fast_grace_windows']
