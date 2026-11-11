import dataclasses


# --8<-- [start:params]
@dataclasses.dataclass
class SamplingParams:
    temperature: float = 1.0


# --8<-- [end:params]

SECRET_NOT_INCLUDED = 1
