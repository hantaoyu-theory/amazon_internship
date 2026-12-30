"""Estimated model FLOPs, adapting Shen et al. (2607.16097, Appendix D) to LoRA.

One multiply-add counts as two operations. We price the seven linear projections
in each transformer block, their rank-16 adapters, and the output projection.
Use unpadded model tokens throughout. No estimates from elapsed time.
"""

from dataclasses import dataclass

TARGET_PER_PROBLEM = 25 * 10**12
VERSION = "qwen3-linear-lora16-v1"
RANK = 16


@dataclass(frozen=True)
class Linear:
    block: int
    head: int
    adapter: int = 0

    def forward(self, positions, responses):
        return 2 * ((self.block + self.adapter) * positions + self.head * responses)

    def train(self, positions, responses):
        # A frozen dense weight needs forward and input gradient matmuls.
        # The trainable low-rank factors also need weight gradients.
        return (
            4 * self.block + 6 * self.adapter
        ) * positions + 4 * self.head * responses


# Verify these counts against the actual loaded tensors before optimization.
STUDENT = Linear(1_409_286_144, 151_936 * 2_048, 17_432_576)
TEACHER = Linear(3_633_315_840, 151_936 * 2_560)


def validate_model(model, expected):
    block = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "_proj." in name and name.endswith(".weight") and "lora_" not in name
    )
    actual = Linear(
        block,
        model.get_output_embeddings().weight.numel(),
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    if actual != expected:
        raise ValueError(f"Incompatible model for {VERSION}: {actual} vs {expected}")


def estimate(mode, row):
    """Cost of a complete minibatch. Also works for historical SFT and OPD logs."""
    samples = row["prompts"]
    responses = row["tokens"]
    positions = row["input_tokens"] + responses - samples
    updates = row["updates"]
    assert positions >= responses >= samples > 0
    assert mode in ("warm", "sft", "grpo", "opd_verdict")
    generated = mode in ("grpo", "opd_verdict")
    assert row["rollout_tokens"] == (responses if generated else 0)
    assert (row["teacher_tokens"] > 0) == (mode == "opd_verdict")
    rollout = STUDENT.forward(positions, responses) if generated else 0
    old = teacher = 0
    if mode == "grpo":
        # These lengths are logged before taking the zero-advantage shortcut.
        # Never substitute a fraction of total tokens for actual mixed groups.
        assert 0 <= row["mixed_positions"] <= positions
        assert 0 <= row["mixed_responses"] <= responses
        positions = row["mixed_positions"]
        responses = row["mixed_responses"]
        assert positions >= responses >= 0
        assert bool(row["variable_groups"]) == bool(responses) == bool(updates)
        assert updates == (2 if responses else 0)
        old = STUDENT.forward(positions, responses)
    else:
        assert updates == 1
        if mode == "opd_verdict":
            teacher = TEACHER.forward(row["teacher_tokens"], responses)
    return {
        "rollout": rollout,
        "old_policy": old,
        "student_update": updates * STUDENT.train(positions, responses),
        "teacher": teacher,
    }


def batch_count(remaining, spent, visits, size, available, batch_size):
    """Require full coverage, then narrow the last batches using cost per visit.

    Return zero at the nearest estimated triple of questions (one per dataset).
    The final batch is always charged in full, including any overshoot.
    """
    limit = min(batch_size, available)
    if visits < size:
        return limit
    if remaining <= 0:
        return 0
    triples = (remaining * visits + (3 * spent) // 2) // (3 * spent)
    return min(limit, triples * 3)
