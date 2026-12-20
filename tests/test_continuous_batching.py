from embodiinfer.engine.continuous_batching import ContinuousBatcher


class Countdown:
    batch_size = 2

    def prefill_slot(self, slot, length):
        if length < 1:
            raise ValueError("bad length")
        return [length]

    def decode_step(self, active):
        done = {}
        for slot, state in active.items():
            state[0] -= 1
            if not state[0]:
                done[slot] = slot
        return done


def test_reuse_slot_before_other_request_finishes():
    batcher = ContinuousBatcher(Countdown())
    for tag, length in [("A", 3), ("bad", 0), ("B", 1), ("C", 1)]:
        batcher.submit(tag, length)
    assert batcher.pending == 4
    (tag, error), completion = batcher.step()
    assert tag == "bad" and isinstance(error, ValueError)
    assert completion == ("B", 1)
    assert batcher.pending == 2
    assert batcher.step() == [("C", 1)]
    assert batcher.step() == [("A", 0)]
    assert batcher.pending == 0
    assert batcher.step() == []


def test_grouped_admission_reuses_only_free_slots_and_reports_bad_requests():
    class Grouped(Countdown):
        batch_size = 3

        def prefill_slots(self, requests):
            groups.append(dict(requests))
            return {
                slot: [length] if length > 0 else ValueError("bad length")
                for slot, length in requests.items()
            }

    groups = []
    batcher = ContinuousBatcher(Grouped())
    for key, length in [("a", 1), ("b", 3), ("bad", 0), ("c", 1), ("d", 1), ("e", 1)]:
        batcher.submit(key, length)
    error, *results = batcher.step()
    assert error[0] == "bad" and isinstance(error[1], ValueError)
    assert results == [("a", 0), ("c", 2)]
    assert batcher.step() == [("d", 0), ("e", 2)]
    assert groups == [{0: 1, 1: 3, 2: 0}, {0: 1, 2: 1}]
    assert batcher.step() == [("b", 1)]
    assert not batcher.pending
