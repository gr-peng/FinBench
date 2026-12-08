"""A durable receipt gate that can be loaded without the diagnostic session."""

from dataclasses import asdict, dataclass

from scope_gate import ScopeGate


@dataclass(frozen=True)
class ReceiptDeployment:
    visible: tuple[str, ...]
    required: tuple[str, ...] | None
    constant_fields: tuple[str, ...] = ()
    implied_equal: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        fields = (*self.visible, *self.constant_fields)
        if not self.visible or not all(isinstance(name, str) for name in fields):
            raise ValueError("The deployment needs named visible fields")
        if len(self.visible) != len(set(self.visible)):
            raise ValueError("The deployment lists duplicate visible fields")
        for pair in self.implied_equal:
            if len(pair) != 2 or not all(isinstance(name, str) for name in pair):
                raise ValueError("An implication needs an antecedent and a consequent")
        if self.required is not None and not all(
            isinstance(name, str) for name in self.required
        ):
            raise ValueError("Required fields must be named")

    def document(self):
        return {"version": 1, **asdict(self)}

    @classmethod
    def from_document(cls, document):
        expected = {
            "version",
            "visible",
            "required",
            "constant_fields",
            "implied_equal",
        }
        if (
            not isinstance(document, dict)
            or set(document) != expected
            or type(document["version"]) is not int
            or document["version"] != 1
        ):
            raise ValueError("Unknown receipt deployment format")
        required = document["required"]
        if required is not None and not isinstance(required, (list, tuple)):
            raise ValueError("Required fields need a list")
        if any(
            not isinstance(document[key], (list, tuple))
            for key in ("visible", "constant_fields", "implied_equal")
        ) or any(
            not isinstance(pair, (list, tuple)) for pair in document["implied_equal"]
        ):
            raise ValueError("Invalid field list or implication")
        return cls(
            visible=tuple(document["visible"]),
            required=None if required is None else tuple(required),
            constant_fields=tuple(document["constant_fields"]),
            implied_equal=tuple(tuple(pair) for pair in document["implied_equal"]),
        )

    def equal_fields(self, origin, target):
        equal = set(self.constant_fields) - set(self.visible)
        equal.update(
            field
            for field in self.visible
            if origin.get(field) is not None and origin.get(field) == target.get(field)
        )
        for premise, consequence in self.implied_equal:
            if premise in equal and consequence not in self.visible:
                equal.add(consequence)
        return equal

    def allows(self, origin, target):
        return self.required is not None and set(self.required) <= self.equal_fields(
            origin, target
        )


def deployment_from_feedback(
    gate: ScopeGate, visible, observations, *, constants=(), implications=()
):
    required = gate.compile_bounds(observations)
    return ReceiptDeployment(
        visible=tuple(visible),
        required=None if required is None else gate.names(required),
        constant_fields=tuple(constants),
        implied_equal=tuple(implications),
    )
