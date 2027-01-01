from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class _ParamKey:
    exps: Optional[frozenset]
    epochs: Optional[frozenset]
    opts: Optional[frozenset]
    is_default: bool = False

    def matches(self, exp: int, epochs: int, opt: int) -> bool:
        if self.is_default:
            return True
        if self.exps is not None and exp not in self.exps:
            return False
        if self.epochs is not None and epochs not in self.epochs:
            return False
        if self.opts is not None and opt not in self.opts:
            return False
        return True

    @property
    def specificity(self) -> int:
        """Higher score means more specific rule (overrides broader rules)."""
        if self.is_default:
            return -1
        return sum(x is not None for x in (self.exps, self.epochs, self.opts))


class _ParamValues:
    def __init__(self, **kwargs: Any):
        # Preserves insertion order for tuple unpacking
        self._data = OrderedDict(kwargs)

    def __iter__(self):
        return iter(self._data.values())

    def __getitem__(self, item: str) -> Any:
        return self._data[item]

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self._data.items())
        return f"ParamValues({args})"


class ParamSet:
    default_key = _ParamKey(exps=None, epochs=None, opts=None, is_default=True)

    def __init__(self):
        self._rules: list[tuple[_ParamKey, OrderedDict[str, Any]]] = []
        self._default: OrderedDict[str, Any] = OrderedDict()

    @staticmethod
    def key(
        exps: Optional[Iterable[int]] = None,
        epochs: Optional[Iterable[int]] = None,
        opts: Optional[Iterable[int]] = None,
    ) -> _ParamKey:
        return _ParamKey(
            exps=frozenset(exps) if exps is not None else None,
            epochs=frozenset(epochs) if epochs is not None else None,
            opts=frozenset(opts) if opts is not None else None,
        )

    @staticmethod
    def params(**kwargs: Any) -> OrderedDict[str, Any]:
        return OrderedDict(kwargs)

    def add_set(self, key: _ParamKey, params: OrderedDict[str, Any]) -> None:
        if key.is_default:
            self._default = params
        else:
            self._rules.append((key, params))

    def get_set(
        self,
        exp: int,
        epochs: int,
        opt: int,
        include_defaults: bool = False,
    ) -> _ParamValues:
        # Sort matching rules from least specific to most specific;
        # ties preserve registration order (later add_set overrides earlier).
        matching = [
            (k, p) for k, p in self._rules if k.matches(exp=exp, epochs=epochs, opt=opt)
        ]
        matching.sort(key=lambda item: item[0].specificity)

        if not matching:
            if not self._default:
                raise KeyError(
                    f"No matching parameter set for exp={exp}, epochs={epochs}, opt={opt}"
                )
            return _ParamValues(**self._default)

        if include_defaults:
            merged = OrderedDict(self._default)
            for _, p in matching:
                merged.update(p)
            return _ParamValues(**merged)

        # Merge matched rules while preserving the key order of the best match
        merged = OrderedDict()
        for _, p in matching:
            merged.update(p)
        return _ParamValues(**merged)
