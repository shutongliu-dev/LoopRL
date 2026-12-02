"""Verifiable reward for the seeded tiny integration fixture."""


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    if data_source != "looprl_fixture":
        raise ValueError(f"Unexpected reward source: {data_source}")
    for token in solution_str.split():
        if token.startswith("w") and token[1:].isdigit():
            return float(int(token[1:]) % 2 == int(ground_truth))
    return 0.0
