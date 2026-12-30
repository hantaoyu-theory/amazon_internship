"""Check five training recipes, paired examples, label access and SFT reuse."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import benchmark, regimes
from .coverage import prompts
from .train import tokens


class Plain:
    def apply_chat_template(self, messages, **kw):
        return [m["content"] for m in messages]


class Study(unittest.TestCase):
    def test_schema(self):
        for ds in benchmark.SETS:
            self.assertEqual(benchmark.outcome(ds, benchmark.SCHEMA), "Invalid")

    def test_access(self):
        selected = prompts(2, 73, "prompt")
        expected = [r["id"] for r in selected]
        self.assertEqual(expected, [r["id"] for r in prompts(4, 73, "prompt")][:6])
        self.assertCountEqual(
            regimes.ORDER, ["sft", "sft_grpo", "sft_opd", "grpo", "opd_verdict"]
        )
        self.assertCountEqual(
            regimes.METHODS.values(), ["SFT", "SFT + RL", "SFT + OPD", "RL", "OPD"]
        )
        for arm in regimes.ORDER:
            with patch.object(benchmark, "rows", wraps=benchmark.rows) as spy:
                mode, parent, items, meta = regimes.prepare(arm, 2, 73)
            opened = {call.args[-1] for call in spy.call_args_list}
            self.assertEqual(meta["ids"], expected)
            self.assertEqual(
                parent,
                str(regimes.path(73, 2, "sft"))
                if arm in {"sft_grpo", "sft_opd"}
                else "",
            )
            self.assertEqual(
                opened, {"prompts", "fol"} if arm == "sft" else {"prompts", "verdicts"}
            )
            self.assertEqual(
                meta["fol_used"], 0 if arm in ("grpo", "opd_verdict") else 6
            )
            self.assertEqual(meta["verdicts_used"], 0 if arm == "sft" else 6)
            for clean, item in zip(selected, items, strict=True):
                self.assertEqual(
                    tokens(Plain(), item),
                    tokens(Plain(), dict(**clean, layout="schema")),
                )
                if arm in ("sft_opd", "opd_verdict"):
                    self.assertEqual(mode, "opd_verdict")
                    teacher = tokens(Plain(), item, True)[1]
                    self.assertNotIn("Reference formulas available", teacher)
                    self.assertIn("correct solver verdict is " + item["y"], teacher)
                elif arm != "sft":
                    self.assertEqual(mode, "grpo")

    def test_continuation(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(regimes, "work", return_value=Path(tmp)),
        ):
            sft = regimes.path(73, 2, "sft")
            sft.mkdir(parents=True)
            ids = [x["id"] for x in prompts(2, 73, "prompt")]
            recipe = {"experiment": {"arm": "sft"}, "ids": ids, "ad": ""}
            (sft / "recipe.json").write_text(json.dumps(recipe))
            for arm, mode in [("sft_opd", "opd_verdict"), ("sft_grpo", "grpo")]:
                with patch.object(regimes, "fit") as fit:
                    regimes.train(arm, 2, 73)
                    args = fit.call_args
                    self.assertEqual(args.args[0], mode)
                    self.assertEqual(args.args[4], str(sft))
                    self.assertEqual([r["id"] for r in args.kwargs["data"]], ids)
            recipe["ids"] = ids[::-1]
            (sft / "recipe.json").write_text(json.dumps(recipe))
            with self.assertRaises(AssertionError):
                regimes.train("sft_opd", 2, 73)

    def test_queue(self):
        from . import run_regimes

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run_regimes, "work", return_value=Path(tmp)),
            patch.object(
                run_regimes,
                "path",
                side_effect=lambda seed, n, arm: Path(tmp) / str(n) / arm,
            ),
            patch.object(run_regimes, "report"),
            patch.object(run_regimes.subprocess, "check_output", return_value=""),
            patch.object(run_regimes.subprocess, "run") as call,
            patch.object(run_regimes.Path, "exists", return_value=False),
        ):
            run_regimes.run(73, [16, 64, 256], False)
            self.assertEqual(len(call.call_args_list), 30)
            actions = [c.args[0][3:6] for c in call.call_args_list]
            self.assertEqual(
                actions,
                [
                    [op, arm, str(n)]
                    for n in (16, 64, 256)
                    for arm in regimes.ORDER
                    for op in ("train", "score")
                ],
            )


if __name__ == "__main__":
    unittest.main()
