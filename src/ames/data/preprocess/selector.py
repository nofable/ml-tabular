from ames.data.preprocess.baseline import (
    gen_pipe as gen_baseline_pipe,
    preprocess as baseline_preprocess,
)
from ames.data.preprocess.fe_01_pipe import (
    gen_pipe as gen_fe_01_pipe,
    preprocess as fe_01_preprocess,
)


def select_pipe(pipe_key):
    if pipe_key == "baseline":
        return gen_baseline_pipe
    # fe_01 is ablation
    elif pipe_key == "fe_01":
        return gen_fe_01_pipe
    else:
        return ValueError(f"Invalid pipe_key: {pipe_key}")


def select_preprocessor(pipe_key):
    if pipe_key == "baseline":
        return baseline_preprocess
    # fe_01 is ablation
    elif pipe_key == "fe_01":
        return fe_01_preprocess
    else:
        return ValueError(f"Invalid pipe_key: {pipe_key}")
