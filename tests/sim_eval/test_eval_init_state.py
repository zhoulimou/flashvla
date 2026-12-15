"""The initial state of each episode in a subset run must be selected or fail loudly."""

from __future__ import annotations

import pytest

from sim_eval.libero.eval import pin_init_states


class _Open:
    def __init__(self) -> None:
        self.init_state_id = 0


class _Closed:
    __slots__ = ()


def test_pins_each_episode_to_its_init_state():
    envs = [_Open(), _Open()]
    pin_init_states(envs, [0, 5])
    assert [1, 11] == [env.init_state_id for env in envs]


def test_fails_when_an_environment_cannot_be_pinned():
    with pytest.raises(RuntimeError, match="initial state of episode 3"):
        pin_init_states([_Closed()], [3])


def test_fails_when_there_are_fewer_environments_than_episodes():
    with pytest.raises(RuntimeError, match="only 1 environments"):
        pin_init_states([_Open()], [0, 1])
