from ames.data.preprocess.baseline import gen_pipe as gen_baseline_pipe
from ames.data.preprocess.fe_01_pipe import gen_pipe as gen_fe_01_pipe


def select_pipe(pipe_key):
    if pipe_key == "baseline":
        return gen_baseline_pipe
    elif pipe_key == "fe_01":
        return gen_fe_01_pipe
    else:
        return ValueError(f"Invalid pipe_key: {pipe_key}")
