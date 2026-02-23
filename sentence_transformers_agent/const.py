from enum import Enum


class Model(str, Enum):
    ENGLISH = "intfloat/e5-small-v2"
    MULTILINGUAL = "intfloat/multilingual-e5-small"
