import random


def static_actions(state):
    return {}


def random_actions(state, seed=None, rng=None):
    generator = rng or random.Random(seed)
    return {sign_id: generator.choice(state["exit_ids"]) for sign_id in state["sign_ids"]}


def least_queue_actions(state):
    exit_ids = state["exit_ids"]
    target = min(exit_ids, key=lambda exit_id: (state["exits"][exit_id]["queue"], exit_id))
    return {sign_id: target for sign_id in state["sign_ids"]}


class RandomPolicy:
    def __init__(self, seed=0):
        self._rng = random.Random(seed)

    def __call__(self, state):
        return random_actions(state, rng=self._rng)


def make_policy(name, seed=0):
    if name == "static":
        return static_actions
    if name == "random":
        return RandomPolicy(seed)
    if name == "least_queue":
        return least_queue_actions
    raise ValueError(f"unknown policy: {name}")
