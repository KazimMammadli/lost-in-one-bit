import importlib.util, math, pathlib, sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "eval_kernel", pathlib.Path(__file__).resolve().parents[1] / "kaggle/phase1/eval.py")
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)


def top(*pairs):
    return [{"token": t, "logprob": math.log(p)} for t, p in pairs]


def close(got, want):
    assert got.keys() == want.keys() and all(math.isclose(got[x], want[x]) for x in want), (got, want)


assert k.mc_prompt("Q?", ["w", "x", "y", "z"], "Text.") == (
    "Read the passage and answer the question. Reply with the letter of the correct option only.\n\n"
    "Passage: Text.\n\nQuestion: Q?\nA. w\nB. x\nC. y\nD. z\n\nAnswer:")
assert k.mc_prompt("Q?", ["v", "w", "x", "y", "z"]) == (
    "Answer the question. Reply with the letter of the correct option only.\n\n"
    "Question: Q?\nA. v\nB. w\nC. x\nD. y\nE. z\n\nAnswer:")

close(k.pick_letters(top((" A", 0.5), ("B", 0.2), ("E", 0.1)), 4), {"A": 0.5, "B": 0.2})
close(k.pick_letters(top((" A", 0.5), ("E", 0.1)), 5), {"A": 0.5, "E": 0.1})
close(k.pick_letters(top(("A", 0.1), (" A", 0.6), ("\nA", 0.2)), 4), {"A": 0.6})
assert k.pick_letters(top(("a", 0.9), (" b", 0.05)), 4) == {}
assert k.pick_letters(top(("The", 0.4), ("AB", 0.3), (" ", 0.2), ("", 0.1)), 4) == {}

assert k.parse_choices("['x', \"it's\", 'z']") == ["x", "it's", "z"]
assert k.parse_choices(["x", "y"]) == ["x", "y"]
print("ok")
