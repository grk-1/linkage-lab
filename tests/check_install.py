"""Exercise the installed wheel from a working directory outside the checkout."""
import json
import shutil
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT/"examples"/(name+".json")).read_text(encoding="utf8"))


def main():
    with TemporaryDirectory() as work:
        shutil.copytree(ROOT/"examples", Path(work)/"examples")
        def run(command, data, lines=False):
            result = subprocess.run([sys.executable, "-m", "linkage_lab", command],
                                    cwd=work, input=json.dumps(data), text=True,
                                    capture_output=True)
            if result.returncode:
                raise RuntimeError(f"{command} failed\n{result.stderr}")
            print("ok", command, flush=True)
            if lines:
                return [json.loads(x) for x in result.stdout.splitlines()]
            return json.loads(result.stdout)

        for cmd in ("design", "unit_choices", "unit_design", "synthesize", "tree", "mate",
                    "moments", "inverse", "terminals", "operators", "compare", "fourbars", "box"):
            run(cmd, example(cmd))
        for cmd in ("planar", "surfaces"):
            graph = example("pentagon")
            ans = run(cmd, graph)
            assert run("verify" if cmd == "planar" else "verify_surfaces", dict(graph, result=ans))
        for filename in ("orbit", "center"):
            assert len(run("flow", example(filename), lines=True)) == 11
        batch = run("sample", dict(example("sample"), states=True), lines=True)
        assert run("dimension", dict(G=[x["G"] for x in batch]))["moving"] > 0
        model = example("hidden")
        verdict = run("certify", model)
        assert verdict["equal"] and run("verify_certificate", dict(model, result=verdict))
        p = example("schedule")
        plan = run("moment_plan", p)
        run("distance_tree", dict(depths=plan["depths"], distances=plan["distances"]))
        run("recover_diagonal", dict(p, rows=run("leaf_moments", p)))
        assert len(run("recover_sweep", run("sweep", example("subdivided")))["parents"]) == 15
        run("volume_bounds", example("hub"))
        y = run("channels", example("shift"))
        run("recover_shift", y)
        run("enclose_shift", dict(run("channels", dict(example("shift"), shift=.125, exact=False)),
                                 parents=example("shift")["parents"], atol=1.e-11))
        run("infer_reduced", dict(static=[[1, 1], [1, 2]],
                                   shifted=[[.4, .2], [.2, .6]], shift=1.))

        assert run("tree_profile", dict(parents=[0, 1, 1], dimension=10, rational=True))["overlap"] == "5/4"
        assert run("compliance", dict(shifts=[0, 1], values=[1, "1/2"], end_mass=1))["unconditional"]

        assert run("common_bar", example("loops"))["component_count"] == 6
        assert run("port_bounds", example("ports"))["identified"]
        docs = [*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("benchmarks/*.md")]
        count = 0
        for file in docs:
            md = file.read_text(encoding="utf8")
            for link in re.findall(r"\]\(([^)]+)\)", md):
                if "://" not in link:
                    assert (file.parent/link.split("#")[0]).exists(), (file.name, link)
            for source in re.findall(r"```python\n(.*?)```", md, flags=re.S):
                subprocess.run([sys.executable, "-c", source], cwd=work, check=True,
                               stdout=subprocess.DEVNULL)
                count += 1
        print(f"Executed {count} documented Python blocks")


if __name__ == "__main__":
    main()
