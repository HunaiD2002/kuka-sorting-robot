"""Turn a plain-language instruction into robot steps.

A small rule-based parser handles everyday phrasing. Anything it cannot read
with certainty can go to a local AI model through Ollama. Both return the same
list of steps, and check() rejects anything the robot cannot do, so a model can
never make the robot run something outside this list.
"""
import json
import re
import urllib.request

from kuka_pick_place.layout import BIN_COLOR, BINS, COLORS, SORT

BIN_WORDS = {'near': 'near', 'nearest': 'near', 'closest': 'near', 'first': 'near',
             'middle': 'middle', 'center': 'middle', 'centre': 'middle',
             'second': 'middle',
             'far': 'far', 'farthest': 'far', 'furthest': 'far', 'last': 'far',
             'third': 'far'}
COLOR_BIN = {color: name for name, color in BIN_COLOR.items()}
CONTAINERS = {'bin', 'tray', 'container'}
ALL = {'all', 'every', 'everything', 'each'}
REST = {'rest', 'other', 'others', 'remaining'}
# Words that change the meaning in ways the rules do not model.
UNSURE = {'not', 'dont', 'never', 'except', 'without', 'unless', 'if', 'but',
          'instead', 'swap', 'before', 'after', 'until', 'only'}


class NotUnderstood(ValueError):
    pass


def parse(text):
    """Rule-based parser. Raises NotUnderstood rather than guessing."""
    words = re.findall(r'[a-z]+', text.lower().replace("'", '').replace('’', ''))
    if not words:
        raise NotUnderstood('empty command')
    if UNSURE & set(words):
        raise NotUnderstood('that phrasing is too subtle for the simple parser')
    if set(words) <= {'go', 'home', 'return', 'the', 'robot', 'please', 'to', 'move'} \
            and 'home' in words:
        return [{'action': 'home'}]
    if 'reset' in words or 'shuffle' in words:
        return [{'action': 'reset'}]

    steps, waiting, named = [], [], []
    sorting = 'sort' in words
    for i, word in enumerate(words):
        following = words[i + 1] if i + 1 < len(words) else ''
        bin_name = None
        if word in COLORS and following in CONTAINERS:
            bin_name = COLOR_BIN[word]
        elif word in BIN_WORDS:
            bin_name = BIN_WORDS[word]
        elif word in COLORS:
            waiting.append(word)
            named.append(word)
        elif word in ALL:
            waiting += [c for c in COLORS if c not in waiting]
            named += waiting
        elif word in REST:
            waiting += [c for c in COLORS if c not in named]
            named += waiting
        if bin_name:
            if not waiting:
                raise NotUnderstood('which block should go in that bin?')
            steps += [{'action': 'place', 'color': c, 'bin': bin_name}
                      for c in waiting]
            waiting = []
    if sorting and not steps:
        return [{'action': 'place', 'color': c, 'bin': SORT[c]}
                for c in (waiting or COLORS)]
    if waiting:
        raise NotUnderstood(f'which bin should the {waiting[0]} block go in?')
    if not steps:
        raise NotUnderstood('no block or bin was named')
    return check(steps)


def check(steps):
    """Accept only steps the robot really supports."""
    if not isinstance(steps, list) or not 0 < len(steps) <= 10:
        raise NotUnderstood('no usable steps')
    clean = []
    for step in steps:
        action = step.get('action') if isinstance(step, dict) else None
        if action in ('home', 'reset'):
            clean.append({'action': action})
        elif (action == 'place' and step.get('color') in COLORS
              and step.get('bin') in BINS):
            clean.append({'action': 'place', 'color': step['color'],
                          'bin': step['bin']})
        else:
            raise NotUnderstood(f'unsupported step: {step}')
    colors = [s['color'] for s in clean if s['action'] == 'place']
    if len(colors) != len(set(colors)):
        raise NotUnderstood('a block can only be moved once per command')
    return clean


PROMPT = """You control a robot arm that moves coloured blocks into bins.
Blocks: red, green, blue (one of each). Bins: near, middle, far.
The near bin is red, the middle bin is green, the far bin is blue.
"Sort" means each block goes in the bin of its own colour.
Reply with JSON: {"steps": [...]}. Each step is one of
{"action": "place", "color": "<block>", "bin": "<bin>"}
{"action": "home"}   (move the arm to its rest position)
{"action": "reset"}  (put all blocks back)
Include only the blocks the user wants moved. If the request is impossible or
unclear, reply {"steps": []}."""

SCHEMA = {
    'type': 'object', 'required': ['steps'],
    'properties': {'steps': {'type': 'array', 'items': {
        'type': 'object', 'required': ['action'],
        'properties': {'action': {'enum': ['place', 'home', 'reset']},
                       'color': {'enum': list(COLORS)},
                       'bin': {'enum': list(BINS)}}}}}}


def ask_model(text, model, url='http://localhost:11434'):
    """Ask a local Ollama model. Its answer goes through check() like any other."""
    body = json.dumps({
        'model': model, 'stream': False, 'format': SCHEMA,
        'options': {'temperature': 0},
        'messages': [{'role': 'system', 'content': PROMPT},
                     {'role': 'user', 'content': text}]}).encode()
    request = urllib.request.Request(url + '/api/chat', data=body,
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=120) as reply:
            content = json.load(reply)['message']['content']
        steps = json.loads(content)['steps']
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise NotUnderstood(f'the AI model gave no usable answer ({error})') from error
    return check(steps)


def understand(text, model=''):
    """Return (steps, 'rules' or the model name)."""
    try:
        return parse(text), 'rules'
    except NotUnderstood:
        if not model:
            raise
    return ask_model(text, model), model


def describe(step):
    if step['action'] == 'place':
        return f"{step['color']} block -> {step['bin']} bin"
    return {'home': 'move the arm home', 'reset': 'put the blocks back'}[step['action']]
