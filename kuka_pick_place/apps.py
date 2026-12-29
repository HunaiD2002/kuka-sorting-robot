"""The three programs: sort, chat and benchmark."""
import csv
import os
import random
import statistics
import sys

import rclpy

from kuka_pick_place import layout
from kuka_pick_place.commands import NotUnderstood, describe, understand
from kuka_pick_place.robot import Robot

ERRORS = (RuntimeError, ValueError)


def run(task, name):
    rclpy.init()
    robot, code = Robot(name), 0
    try:
        robot.connect()
        task(robot)
    except ERRORS as error:
        robot.get_logger().error(f'Stopped: {error}')
        code = 1
    except (KeyboardInterrupt, EOFError):
        print()
    robot.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    sys.exit(code)


# ---- sort ---------------------------------------------------------------
def sort_task(robot):
    """Put every block the camera sees into the bin of its own colour."""
    seen = [d.color for d in robot.look()]
    if not seen:
        raise RuntimeError('the camera sees no blocks on the table')
    for color in seen:
        robot.move_block(color, layout.SORT[color])
    robot.home()
    robot.get_logger().info(f'Sorted {len(seen)} blocks')


def sort():
    run(sort_task, 'sorter')


# ---- chat ---------------------------------------------------------------
def chat_task(robot):
    model = robot.declare_parameter('model', '').value
    print('\nTell the robot what to do. Examples:\n'
          '  sort the blocks\n'
          '  put the red block in the far bin\n'
          '  put green in the near bin and the others in the middle bin\n'
          '  reset          (put the blocks back)\n'
          '  quit')
    print(f'AI model: {model or "off, using the built-in parser only"}\n')
    while rclpy.ok():
        text = input('> ').strip()
        if text.lower() in ('quit', 'exit', 'q'):
            return
        if not text:
            continue
        try:
            steps, source = understand(text, model)
        except NotUnderstood as error:
            print(f'I did not understand that: {error}')
            continue
        print(f'Plan ({source}): ' + ', then '.join(describe(s) for s in steps))
        try:
            robot.catch_up()
            for step in steps:
                if step['action'] == 'place':
                    robot.move_block(step['color'], step['bin'])
                elif step['action'] == 'reset':
                    robot.home()
                    robot.reset_blocks()
            robot.home()
            print('Done')
        except ERRORS as error:
            print(f'That did not work: {error}')
            robot.recover()


def chat():
    run(chat_task, 'chat')


# ---- benchmark ----------------------------------------------------------
FIELDS = ['trial', 'color', 'success', 'vision_mm', 'slip_mm', 'place_mm', 'cycle_s',
          'planning_s', 'reason']


def summarise(rows, planner, seed):
    """Markdown table of the results, using only measured values."""
    good = [r for r in rows if r['success']]
    lines = [f'# Benchmark: {len(rows)} picks at random positions', '',
             f'Planner: {planner}. Random seed: {seed}. '
             'Times are simulated seconds, except planning.', '',
             '| Measure | Result |', '|---|---|',
             f'| Success rate | {len(good)}/{len(rows)} '
             f'({100 * len(good) / len(rows):.0f}%) |']
    for key, label, unit in (('vision_mm', 'Camera position error', 'mm'),
                             ('slip_mm', 'Slip in the gripper', 'mm'),
                             ('place_mm', 'Placement error', 'mm'),
                             ('cycle_s', 'Time per block', 's'),
                             ('planning_s', 'Planning time per block', 's')):
        values = [r[key] for r in good if key in r]
        if values and (key != 'planning_s' or any(values)):
            lines.append(f'| {label} | mean {statistics.mean(values):.2f} {unit}, '
                         f'worst {max(values):.2f} {unit} |')
    failures = [r for r in rows if not r['success']]
    if failures:
        lines += ['', '## Failures', '']
        lines += [f"- Trial {r['trial']} ({r['color']}): {r['reason']}"
                  for r in failures]
    return '\n'.join(lines) + '\n'


def benchmark_task(robot):
    trials = robot.declare_parameter('trials', 50).value
    seed = robot.declare_parameter('seed', 1).value
    folder = os.path.expanduser(
        robot.declare_parameter('output', '~/kuka_results').value)
    if trials < 1:
        raise ValueError('trials must be at least 1')
    os.makedirs(folder, exist_ok=True)
    planner = 'MoveIt 2 (RRTConnect), upright carry, with wall' if robot.wall else (
        'MoveIt 2 (RRTConnect), upright carry' if robot.planner else 'built-in joint-space moves')
    rng, rows, waiting = random.Random(seed), [], []
    path = os.path.join(folder, 'results.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for trial in range(1, trials + 1):
            if not waiting:                    # new random scene
                robot.home()
                robot.set_blocks(layout.random_layout(rng))
                waiting = list(layout.COLORS)
            color = waiting.pop(0)
            row = {'trial': trial, 'color': color, 'success': 1}
            try:
                row.update(robot.move_block(color, layout.SORT[color]))
            except ERRORS as error:
                row.update(success=0, reason=str(error))
                robot.recover()
                waiting = []                   # start again from a clean scene
            rows.append(row)
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v
                             for k, v in row.items()})
            f.flush()
            done = sum(r['success'] for r in rows)
            robot.get_logger().info(f'Trial {trial}/{trials}: {done} succeeded so far')
    robot.home()
    report = summarise(rows, planner, seed)
    with open(os.path.join(folder, 'results.md'), 'w', encoding='utf-8') as f:
        f.write(report)
    print('\n' + report + f'\nSaved in {folder}')


def benchmark():
    run(benchmark_task, 'benchmark')
