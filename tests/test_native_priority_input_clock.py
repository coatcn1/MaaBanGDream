import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.realtime import native_engine, native_play, runtime_flags
from agent.realtime.native_observation_clock import (
    ClockIdentity, JLOG_DEVICE_UNCERTAINTY_S, ObservationClockMapper, ObservationProbe,
)


pytestmark = pytest.mark.skipif(not native_engine.available(), reason='Native 未构建')


def backend_fixture(tmp_path, monkeypatch, *, enabled=True, continuous=True,
                    calibration=False, observer=True):
    monkeypatch.setattr(runtime_flags, '_early_feedback', enabled)
    monkeypatch.setattr(runtime_flags, '_continuous_fast', continuous)
    chart = tmp_path / 'priority-clock.json'
    chart.write_text(json.dumps([
        dict(type='BPM', beat=0, bpm=60),
        *(dict(type='Single', beat=beat, lane=3) for beat in (1, 1.3, 1.6)),
    ]), encoding='utf-8')
    identity = ClockIdentity('priority-clock', 23, 42, 100)
    mapper = ObservationClockMapper(identity)
    for sequence in range(1, 6):
        host = 200 + sequence * .05
        mapper.observe(ObservationProbe(identity, sequence, host, host + .0008,
            host + .0004 - 100, host + .0004 - 100,
            host + .0004 - 101, host + .0004 - 101))
    source = [mapper.snapshot()]
    now, logs, payloads, accepted = [200.2508], [], [], []
    device = SimpleNamespace(request_reset=lambda: True, publish=payloads.append,
        log_records_since=lambda cursor: (len(logs), logs[cursor:]))
    session = SimpleNamespace(apply_future_phase=lambda *_: False,
        observe_minitouch_log=lambda _: None,
        observe_execution=lambda *args: accepted.append(args) or True,
        report=lambda: dict(state='running'))
    backend = native_play.NativeMinitouchBackend(chart, adb_path='unused', serial='unused',
        device=device, run_id=identity.run_id, clock=lambda: now[0], life_feedback_enabled=True,
        start_gate_mode='calibration-rehearsal' if calibration else 'realtime',
        observation_clock=SimpleNamespace(snapshot=lambda: source[0]) if observer else None,
        observation_clock_trial_enabled=False, session_factory=lambda **_: session)
    backend._device_clock_offset_s = 100.
    backend._clock_basis, backend._clock_uncertainty_ms = 'probe-midpoint', .5
    backend._first_action_anchor_s = 200.
    backend._state = backend._session_state = 'running'
    backend._playback_observation_started = True

    def publish(sequence=1, index=0, at=200.3):
        assert backend._publish_chunk(dict(sequence=sequence, window_start_s=at - .05,
            window_end_s=at + .05, actions=[dict(action=backend._actions[index], engine_due_s=at)],
            final_chunk=False)), backend._publish_error

    def feed(*, before_command=None, delay=.001):
        device_s = max(now[0] - 100, 100.2508)
        for index, expected in enumerate(tuple(backend._expected_commands)):
            if before_command is not None:
                before_command(index, expected)
            command = expected.command
            start = device_s
            device_s += float(command.split()[1]) / 1000 if command.startswith('w ') else .00001
            received = device_s + 100 + delay
            logs.append(('jlog ' + json.dumps(dict(st=start * 1000, et=device_s * 1000,
                c=(device_s - start) * 1000, cmd=command)), received))
            now[0] = received
            backend._observe_new_logs()
        return backend.feedback_observation_snapshot()

    return backend, publish, feed, source, now, accepted


@pytest.mark.parametrize('mode', ['cooperative', 'versus'])
def test_random_plan_preserves_original_clock_without_observer(tmp_path, monkeypatch, mode):
    from test_native_random_great import ENABLED, write_chart

    for flag in ('_adaptive_random_great', '_feedback_priority', '_continuous_fast', '_early_feedback'):
        monkeypatch.setattr(runtime_flags, flag, True)
    session = SimpleNamespace(apply_future_phase=lambda *_: None, restore_future_random_taps=lambda *_: [])
    backend = native_play.NativeMinitouchBackend(write_chart(tmp_path), adb_path='unused', serial='unused',
        device=SimpleNamespace(request_reset=lambda: True), life_feedback_enabled=True,
        random_great_options=ENABLED, start_gate_mode=mode, chart_level=26, expected_notes=100,
        run_id='priority', session_factory=lambda **kwargs: session, observation_clock_trial_enabled=False)
    assert backend._random_great_identity_enabled and backend._feedback_priority
    assert backend._random_great_feedback_identity_chain is not None
    assert not backend._early_feedback_input_clock


def test_ordinary_publication_and_continuous_jlog_produce_trusted_input_start(tmp_path, monkeypatch):
    backend, publish, feed, _, _, accepted = backend_fixture(tmp_path, monkeypatch)
    assert backend._early_feedback_input_clock
    assert not backend._random_great_identity_enabled
    assert not backend._random_great_feedback_enabled
    publish()
    receipts = [row for command in backend._expected_commands for row in command.receipts]
    assert receipts and all(row['feedback_identity_trusted'] for row in receipts)
    assert all(not row['intentional_random_great'] for row in receipts)
    assert all(command.publication_clock_key is not None for command in backend._expected_commands)
    snapshot = feed(delay=.020)
    commit, = backend.execution_commit_snapshot()
    assert accepted and backend._feedback_ticket_disabled_reason is None
    assert commit.input_clock_key is not None and commit.input_provenance is not None
    assert commit.device_input_start_s < commit.device_commit_start_s <= commit.device_actual_s
    lower = commit.input_start_execution_s - .0005 - JLOG_DEVICE_UNCERTAINTY_S
    assert snapshot.input_start_history[0][2] == pytest.approx(lower)
    assert snapshot.input_start_history[0][2] < commit.received_host_s - .019
    assert snapshot.ticket.input_clock_context == (backend._run_id, 100., 'probe-midpoint', 1)
    json.dumps(backend._feedback_tickets.report())


@pytest.mark.parametrize('problem', ['no-source', 'foreign-run', 'generation', 'epoch',
    'warming', 'stale', 'probe-identity', 'offset', 'basis', 'uncertainty', 'transaction-clock'])
def test_untrusted_or_changed_clock_cannot_supply_a_lower_bound(tmp_path, monkeypatch, problem):
    backend, publish, feed, source, now, accepted = backend_fixture(
        tmp_path, monkeypatch)
    if problem == 'no-source':
        backend._observation_clock = None
    publish()
    original = source[0]

    def change(index, expected):
        if not expected.receipts:
            return
        if problem in {'foreign-run', 'generation'}:
            identity = replace(original.identity, **(
                dict(run_id='other') if problem == 'foreign-run' else dict(generation=24)))
            source[0] = replace(original, identity=identity,
                probes=tuple(replace(row, identity=identity) for row in original.probes))
        elif problem == 'epoch':
            source[0] = replace(original, epoch=original.epoch + 1)
        elif problem == 'warming':
            source[0] = replace(original, reason='warming')
        elif problem == 'stale':
            source[0] = replace(original, maximum_age_s=.001)
        elif problem == 'probe-identity':
            source[0] = replace(original, probes=(replace(original.probes[-1],
                identity=replace(original.identity, generation=24)),))
        elif problem == 'offset':
            backend._device_clock_offset_s += .0001
        elif problem == 'basis':
            backend._clock_basis = 'first-action-relative'
        elif problem == 'uncertainty':
            backend._clock_uncertainty_ms = 2.
        elif problem == 'transaction-clock':
            expected.publication_clock_key = None

    snapshot = feed(before_command=change)
    assert accepted
    assert snapshot.input_clock_context is None
    assert snapshot.input_start_history[0][2] is None
    assert all(row.input_start_execution_s is None for row in backend.execution_commit_snapshot())


@pytest.mark.parametrize('enabled,continuous,calibration', [(False, True, False),
    (True, False, False), (True, True, True), (True, True, False)])
def test_disabled_or_calibration_path_preserves_original_ticket_compatibility(
        tmp_path, monkeypatch, enabled, continuous, calibration):
    backend, publish, feed, _, _, accepted = backend_fixture(tmp_path, monkeypatch,
        enabled=enabled, continuous=continuous, calibration=calibration, observer=False)
    assert not backend._early_feedback_input_clock
    assert backend._random_great_feedback_identity_chain is None
    publish()
    snapshot = feed()
    assert accepted and backend._feedback_ticket_disabled_reason is None
    assert snapshot.ticket is not None
    assert snapshot.input_clock_context == (backend._run_id, 100., 'probe-midpoint')


@pytest.mark.parametrize('error', [OSError, ValueError])
def test_identity_setup_failure_degrades_only_if_source_is_not_ambiguous(tmp_path, monkeypatch, error):
    from agent.realtime import native_random_great

    def fail(*args, **kwargs):
        raise error('identity setup')

    monkeypatch.setattr(native_random_great, 'build_random_great_feedback_plan', fail)
    backend, publish, feed, _, _, _ = backend_fixture(tmp_path, monkeypatch)
    if error is ValueError:
        assert backend._feedback_ticket_disabled_reason.startswith('init:ValueError:')
        assert backend.feedback_observation_snapshot() is None
    else:
        assert not backend._early_feedback_input_clock
        assert backend._early_feedback_input_clock_disabled_reason == 'plan-identity:OSError'
        publish()
        assert feed().ticket is not None


def test_new_epoch_uses_new_publication_and_a_distinct_serializable_context(tmp_path, monkeypatch):
    backend, publish, feed, source, _, _ = backend_fixture(tmp_path, monkeypatch)
    publish()
    first = feed()
    source[0] = replace(source[0], epoch=source[0].epoch + 1)
    publish(sequence=2, index=1, at=200.4)
    second = feed()
    assert first.input_clock_context[-1] == 1
    assert second.input_clock_context[-1] == 2
    assert first.ticket.input_clock_context != second.ticket.input_clock_context
    assert all(row.input_start_execution_s is not None for row in backend.execution_commit_snapshot())
    assert backend.execution_commit_snapshot()[0].input_clock_key[1] + 1 == (
        backend.execution_commit_snapshot()[1].input_clock_key[1])
    json.dumps(backend._feedback_tickets.report())


@pytest.mark.parametrize('problem', ['source-note', 'source-time', 'executed-identity', 'wait-in-transaction'])
def test_identity_or_transaction_failure_keeps_execution_and_withholds_enhanced_evidence(
        tmp_path, monkeypatch, problem):
    backend, publish, feed, _, _, accepted = backend_fixture(tmp_path, monkeypatch)
    if problem in {'source-note', 'source-time'}:
        original_reader = backend._receipt_reader

        def receipts():
            rows = [dict(row) for row in original_reader()]
            rows[0]['source_note_index' if problem == 'source-note' else 'source_due_s'] = 999
            return rows

        backend._receipt_reader = receipts
    publish()
    if problem == 'executed-identity':
        for expected in backend._expected_commands:
            for receipt in expected.receipts:
                receipt['feedback_identity_trusted'] = False
    if problem == 'wait-in-transaction':
        index = next(index for index, expected in enumerate(backend._expected_commands) if expected.receipts)
        commit = backend._expected_commands[index]
        backend._expected_commands.insert(index, native_play._ExpectedCommand('w 1', commit.chunk_sequence,
            publication_clock_key=commit.publication_clock_key,
            publication_provenance=commit.publication_provenance, publish_start_s=commit.publish_start_s))
    snapshot = feed()
    assert accepted and backend._observation_error is None
    if problem == 'wait-in-transaction':
        assert backend._geometry_input_proof_disabled_reason == 'touch-transaction-without-commit'
        assert snapshot.input_clock_context is None
        assert snapshot.input_start_history[0][2] is None
    else:
        assert backend._feedback_ticket_disabled_reason
        assert snapshot is None
