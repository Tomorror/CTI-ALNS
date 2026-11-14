"""Explicit, optional transport assumptions; parcel physics are never switches."""
from dataclasses import asdict,dataclass


@dataclass(frozen=True)
class ModelOptions:
    own_delivery_before_cp: bool=True
    max_vehicles_per_cp: int|None=2
    enforce_satellite_vehicle_limit: bool=True
    second_vehicles_per_lsp: int|None=None

    @classmethod
    def parse(cls,value=None):
        if isinstance(value,cls):return value
        value={} if value is None else dict(value)
        unknown=set(value)-set(cls.__dataclass_fields__)
        if unknown:raise ValueError('Unknown model assumptions: '+str(sorted(unknown)))
        result=cls(**value)
        if type(result.own_delivery_before_cp) is not bool or type(result.enforce_satellite_vehicle_limit) is not bool:
            raise ValueError('Model switches must be bool')
        if result.max_vehicles_per_cp is not None and (type(result.max_vehicles_per_cp) is not int or result.max_vehicles_per_cp<2):
            raise ValueError('CP vehicle bound must be at least two or None')
        if result.second_vehicles_per_lsp is not None and (type(result.second_vehicles_per_lsp) is not int or result.second_vehicles_per_lsp<1):
            raise ValueError('Invalid physical fleet size')
        return result

    def to_dict(self):return asdict(self)


def rules(instance):return ModelOptions.parse(instance.metadata.get('model_options'))

