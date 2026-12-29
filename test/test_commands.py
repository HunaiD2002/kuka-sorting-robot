"""Checks that instructions become the right steps, or are refused."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kuka_pick_place.commands import NotUnderstood, check, parse  # noqa: E402


def moves(text):
    return [(s['color'], s['bin']) for s in parse(text)]


@pytest.mark.parametrize('text, expected', [
    ('Put the red block in the far bin', [('red', 'far')]),
    ('put red and blue in the near bin', [('red', 'near'), ('blue', 'near')]),
    ('put green in the near bin and the others in the middle bin',
     [('green', 'near'), ('red', 'middle'), ('blue', 'middle')]),
    ('move the blue block to the red bin', [('blue', 'near')]),
    ('red to the green bin, then green to the far bin',
     [('red', 'middle'), ('green', 'far')]),
    ('put everything in the middle bin',
     [('red', 'middle'), ('green', 'middle'), ('blue', 'middle')]),
    ('sort the blocks', [('red', 'near'), ('green', 'middle'), ('blue', 'far')]),
    ('sort the blue block', [('blue', 'far')]),
])
def test_moves(text, expected):
    assert moves(text) == expected


def test_other_actions():
    assert parse('go home') == [{'action': 'home'}]
    assert parse('reset the blocks') == [{'action': 'reset'}]


@pytest.mark.parametrize('text', [
    '', 'hello', 'pick up the red block', "don't put red in the far bin",
    'put everything except red in the far bin', 'put it in the near bin',
    'put the yellow block in the far bin',
    'put red in the near bin and red in the far bin'])
def test_refuses_to_guess(text):
    with pytest.raises(NotUnderstood):
        parse(text)


@pytest.mark.parametrize('steps', [
    [], None, 'place', [{'action': 'throw'}], ['home'],
    [{'action': 'place', 'color': 'pink', 'bin': 'near'}],
    [{'action': 'place', 'color': 'red', 'bin': 'left'}]])
def test_check_rejects_bad_model_output(steps):
    with pytest.raises(NotUnderstood):
        check(steps)
