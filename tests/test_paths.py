"""Path configuration: defaults, environment overrides, .env parsing.

Run with `python tests/test_paths.py` (no pytest needed).
"""
import importlib
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# hermetic: no directories created, and a developer's .env is ignored
os.environ["SPATIALMEM_NO_MKDIR"] = "1"
os.environ["SPATIALMEM_NO_DOTENV"] = "1"


KEEP = ("SPATIALMEM_NO_MKDIR", "SPATIALMEM_NO_DOTENV")


def reload_paths(**env):
    for key in list(os.environ):
        if key.startswith(("SPATIALMEM_", "VSI_", "OPENEQA_", "SCANNET")) and key not in KEEP:
            del os.environ[key]
    os.environ.update(env)
    import spatialmem.paths as paths
    return importlib.reload(paths)


def test_defaults_are_repo_relative():
    p = reload_paths()
    assert p.DATA_ROOT == os.path.join(REPO, "data")
    assert p.SCENES_ROOT == os.path.join(REPO, "work", "scenes")
    assert p.VSI_QUESTIONS == os.path.join(REPO, "data", "vsi_bench", "test.jsonl")
    assert p.OPENEQA_VIDEO_ROOT == os.path.join(REPO, "data", "vsi_bench", "scannet")


def test_roots_propagate_and_single_overrides_win():
    p = reload_paths(SPATIALMEM_WORK_ROOT="/abs/work", SPATIALMEM_SCENES_ROOT="/elsewhere/scenes")
    assert p.SUITE_RESULTS == "/abs/work/suite_results"
    assert p.SCENES_ROOT == "/elsewhere/scenes"


def test_relative_override_resolves_against_repo():
    p = reload_paths(SPATIALMEM_DATA_ROOT="my_data")
    assert p.DATA_ROOT == os.path.join(REPO, "my_data")


def test_dotenv_parser_does_not_override_environment():
    p = reload_paths()
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
        f.write("# comment\nexport SPATIALMEM_TEST_A='quoted value'\n"
                "SPATIALMEM_TEST_B=bare # trailing comment\nSPATIALMEM_TEST_C=from_file\n")
    os.environ["SPATIALMEM_TEST_C"] = "from_env"
    try:
        p._load_dotenv(f.name)
        assert os.environ["SPATIALMEM_TEST_A"] == "quoted value"
        assert os.environ["SPATIALMEM_TEST_B"] == "bare"
        assert os.environ["SPATIALMEM_TEST_C"] == "from_env"
    finally:
        os.unlink(f.name)


def test_use_registers_script_directories():
    p = reload_paths()
    p.use("vsi_bench")
    assert os.path.join(REPO, "benchmarks", "vsi_bench") in sys.path


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
