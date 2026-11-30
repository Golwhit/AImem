"""Wider hidden layer for the character-only chat model.

neural_experiment.py fixes HIDDEN = 16. WideNeuralModel is the same network
(embedding -> tanh hidden -> softmax with output prior) with the hidden width as a
per-model setting; its forward pass and gradients follow NeuralModel with HIDDEN
replaced by self.hidden. Checkpoints record "architecture" and "hidden", so the
16-unit loaders refuse them instead of misreading them.

grow() widens a checkpoint while preserving its function: existing hidden units keep
their weights, new units get small random input weights and zero output weights, so
the grown model's probabilities are unchanged until training moves the new units.
"""

import copy
import json
import math
import random

from neural_experiment import EMBEDDING, HIDDEN, NeuralModel
from neural_plasticity import PlasticityContext

ARCHITECTURE = "wide-hidden-v1"


class WideNeuralModel(NeuralModel):
    def __init__(self, characters, seed=17, *, context, hidden):
        if type(hidden) is not int or not 1 <= hidden <= 4096:
            raise ValueError("Hidden width must be an integer from 1 to 4096")
        super().__init__(characters, seed, context=context)
        self.hidden = hidden
        self.weights = {
            "embedding": self.weights["embedding"],
            "hidden": [0.0] * (self.context * EMBEDDING * hidden),
            "hidden_bias": [0.0] * hidden,
            "output": [0.0] * (hidden * self.size),
            "output_bias": [0.0] * self.size,
        }

    def set_reference_condition(self, features):
        if features is not None and (len(features) != self.hidden or
                                     any(not math.isfinite(value) for value in features)):
            raise ValueError(f"Reference condition requires {self.hidden} finite features")
        self.reference_condition = features

    def _preactivations(self, x):
        w, n = self.weights, self.hidden
        return [
            w["hidden_bias"][j] + sum(value * w["hidden"][i * n + j] for i, value in enumerate(x))
            + (self.reference_condition[j] if self.reference_condition is not None else 0.0)
            for j in range(n)
        ]

    def forward(self, context, *, output_prior=None):
        w, n = self.weights, self.hidden
        x = [w["embedding"][token * EMBEDDING + d] for token in context for d in range(EMBEDDING)]
        hidden = self._hidden_activation(x)
        logits = [
            w["output_bias"][k] + sum(hidden[j] * w["output"][j * self.size + k] for j in range(n))
            for k in range(self.size)
        ]
        if output_prior is not None:
            if len(output_prior) != self.size or any(
                not math.isfinite(value) or value < 0 for value in output_prior
            ) or not any(output_prior):
                raise ValueError("Output prior must have one finite nonnegative weight per token and positive mass")
            logits = [value + math.log(prior) if prior else -math.inf
                      for value, prior in zip(logits, output_prior)]
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        return x, hidden, [value / total for value in exponentials]

    def loss_and_gradients(self, context, target, *, output_prior=None):
        if output_prior is not None and 0 <= target < len(output_prior) and output_prior[target] == 0:
            raise ValueError("Cannot train a target excluded by the output prior")
        x, hidden, probabilities = self.forward(context, output_prior=output_prior)
        loss = -math.log(max(probabilities[target], 1e-300))
        delta = probabilities[:]
        delta[target] -= 1
        w, n = self.weights, self.hidden
        gradients = {name: [0.0] * len(values) for name, values in w.items()}
        gradients["output_bias"] = delta
        hidden_delta = self._hidden_gradient(x, hidden, [
            sum(w["output"][j * self.size + k] * delta[k] for k in range(self.size)) for j in range(n)
        ])
        gradients["hidden_bias"] = hidden_delta
        for j in range(n):
            for k in range(self.size):
                gradients["output"][j * self.size + k] = hidden[j] * delta[k]
        for i, value in enumerate(x):
            for j in range(n):
                gradients["hidden"][i * n + j] = value * hidden_delta[j]
            token = context[i // EMBEDDING]
            gradients["embedding"][token * EMBEDDING + i % EMBEDDING] += sum(
                w["hidden"][i * n + j] * hidden_delta[j] for j in range(n))
        return loss, gradients


class WideContext(PlasticityContext):
    def snapshot(self):
        state = super().snapshot()
        if isinstance(self.model, WideNeuralModel):
            state.update(architecture=ARCHITECTURE, hidden=self.model.hidden)
        return state

    @classmethod
    def restore(cls, state):
        if state.get("architecture") != ARCHITECTURE or state.get("plasticity_arm") != "plain":
            raise ValueError("Not a plain wide-hidden checkpoint")
        hidden = state["hidden"]
        # Validate everything except hidden width through the 16-unit restore,
        # using a correctly shaped placeholder, then attach the wide network.
        placeholder = NeuralModel(state["symbols"], context=state["context"]).weights
        narrow = {key: value for key, value in state.items() if key not in ("architecture", "hidden")}
        narrow["weights"] = {name: [0.0] * len(values) for name, values in placeholder.items()}
        base = PlasticityContext.restore(narrow)
        result = cls("", 17, lexicon=state["lexicon"], symbols=state["symbols"])
        result.gap_encoding = base.gap_encoding
        wide = WideNeuralModel(state["symbols"], context=state["context"], hidden=hidden)
        weights = state["weights"]
        if set(weights) != set(wide.weights) or any(
                not isinstance(weights[name], list) or len(weights[name]) != len(values)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in weights[name])
                for name, values in wide.weights.items()):
            raise ValueError("Wide checkpoint weights do not match their declared shape")
        wide.weights = weights
        result.model = wide
        result.set_output_mode(base.output_mode)
        return result


def hidden_width(net):
    return getattr(net, "hidden", HIDDEN)


def restore_any(state):
    """Restore a 16-unit or wide checkpoint state."""
    if "architecture" in state:
        return WideContext.restore(state)
    return PlasticityContext.restore(state)


def grow(model, hidden, seed):
    """Return a function-preserving wider copy of a plain (unnormalized) model."""
    old = model.model
    old_hidden = hidden_width(old)
    if type(old) not in (NeuralModel, WideNeuralModel) or old.reference_condition is not None:
        raise ValueError("Only plain models without reference conditions can be grown")
    if hidden <= old_hidden:
        raise ValueError(f"New width {hidden} must exceed the current {old_hidden}")
    state = copy.deepcopy(model.snapshot())
    w = state["weights"]
    inputs = old.context * EMBEDDING
    size = old.size
    rng = random.Random(seed)
    bound = math.sqrt(6 / (inputs + hidden))
    new_hidden = []
    for i in range(inputs):
        row = w["hidden"][i * old_hidden:(i + 1) * old_hidden]
        new_hidden.extend(row + [rng.uniform(-bound, bound) for _ in range(hidden - old_hidden)])
    new_output = w["output"][:old_hidden * size] + [0.0] * ((hidden - old_hidden) * size)
    state["weights"] = {
        "embedding": w["embedding"],
        "hidden": new_hidden,
        "hidden_bias": w["hidden_bias"] + [0.0] * (hidden - old_hidden),
        "output": new_output,
        "output_bias": w["output_bias"],
    }
    state.update(architecture=ARCHITECTURE, hidden=hidden)
    return WideContext.restore(json.loads(json.dumps(state, allow_nan=False)))
