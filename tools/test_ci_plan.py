"""Tests of the CI build planner on a small synthetic tree (and a few facts of this repository's own CMake files).

    python3 -m pytest tools/test_ci_plan.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ci_plan as cp

REPO = Path(__file__).resolve().parent.parent

TREE = {
    "CMakeLists.txt": "include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)\n"
                      "include(${CMAKE_CURRENT_LIST_DIR}/cmake/core.cmake)\n"
                      "include(${CMAKE_CURRENT_LIST_DIR}/cmake/model_libs.cmake)\n",
    "cmake/models.cmake": "set(BASALT_BUILTIN_MODELS alpha beta gamma gammamoe delta eps zeta)\nset(BASALT_DEPRECATED_MODELS)\n",
    "cmake/core.cmake": "add_library(core STATIC src/core/a.cpp src/models/alpha/kernels/shared.cu)\n"
                        "add_executable(tool src/core/main.cpp)  # src/core/commented.cpp\n"
                        "target_include_directories(core PRIVATE src/models/zeta/serve)\n",
    "cmake/model_libs.cmake": """
if(BASALT_MODEL_ALPHA)
  add_library(model_alpha src/models/alpha/adapter.cpp src/models/alpha/model.cpp)
  include(src/models/alpha/alpha.cmake)
  if(BUILD_TESTING)
    add_executable(alpha_test tests/models/alpha/alpha_test.cpp)
  endif()
else()
  add_library(stub src/models/alpha/stub.cpp)
endif()
if(BASALT_MODEL_GAMMA OR BASALT_MODEL_GAMMAMOE)
  add_library(model_gamma src/models/gamma/adapter.cpp src/dense/dense.cpp)
endif()
if(NOT BASALT_MODEL_BETA)
  add_library(not_beta src/core/not_beta.cpp)
endif()
if(BASALT_MODEL_BETA)
  add_library(model_beta src/models/beta/adapter.cpp)
endif()
if(BASALT_MODEL_BETA AND BASALT_MODEL_DELTA)
  add_library(both src/models/delta/both.cpp)
endif()
if(BASALT_MODEL_DELTA)
  add_library(model_delta src/models/delta/adapter.cpp)
  if(BASALT_MODEL_DELTA OR BASALT_MODEL_EPS)
    add_library(nested src/models/delta/nested.cpp)
  endif()
  if(BASALT_MODEL_EPS)
    add_library(never src/models/delta/never.cpp)
  endif()
endif()
if(BASALT_MODEL_EPS)
  add_library(model_eps src/models/eps/adapter.cpp)
endif()
if(BASALT_MODEL_ZETA)
  add_library(model_zeta src/models/zeta/adapter.cpp)
  add_test(NAME py COMMAND python tests/models/zeta/check.py [[a[/]b]] tests/models/zeta/arg.json)
endif()
""",
    "src/models/alpha/alpha.cmake": "add_library(alpha_k src/models/alpha/kernels/k.cu)\n",
    "src/core/a.cpp": '#include "util.hpp"\n#include "basalt/core/pub.hpp"\n',
    "src/core/util.hpp": "",
    "src/core/own.hpp": "",
    "include/basalt/core/pub.hpp": "",
    "src/models/alpha/model.cpp": '#include "model.hpp"\n#include "../../core/own.hpp"\n#include <basalt/models/alpha/api.hpp>\n',
    "src/models/alpha/adapter.cpp": '#include "util.hpp"\n',
    "src/models/alpha/model.hpp": "",
    "src/models/alpha/unused.hpp": "",
    "include/basalt/models/alpha/api.hpp": "",
    "include/basalt/models/alpha/kernels/shared.hpp": "",
    "src/models/alpha/kernels/shared.cu": '#include "shared.cuh"\n#include "basalt/models/alpha/kernels/shared.hpp"\n',
    "src/models/alpha/kernels/shared.cuh": "",
    "src/models/alpha/kernels/k.cu": '#include "k.cuh"\n',
    "src/models/alpha/kernels/k.cuh": "",
    "src/models/gamma/adapter.cpp": "",
    "src/dense/dense.cpp": "",
    "src/models/zeta/serve/extra.hpp": "",
    "src/models/zeta/adapter.cpp": "",
    "data/bench/gamma/rows.json": "",
    "data/bench/delta-x/rows.json": "",
    "src/models/deltax/adapter.cpp": "",
    "tests/data/beta/blob.bin": "",
    "tests/models/alpha/alpha_test.cpp": "",
}


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    for rel, text in TREE.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def own(tree):
    return cp.Ownership(tree, cp.builtin_models(tree))


MODELS = ["alpha", "beta", "gamma", "gammamoe", "delta", "eps", "zeta"]


def jobs(matrix):
    return sorted((e["os"], e["models"]) for e in matrix)


def plan_of(files, own, event_everything=False, draft=False):
    plan = cp.classify(files, own)
    return plan, cp.matrix(plan, MODELS, event_everything, draft)


# ---- who compiles what ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("path,owner", [
    ("src/models/alpha/adapter.cpp", {"alpha"}),                       # inside if(BASALT_MODEL_ALPHA)
    ("src/models/alpha/alpha.cmake", {"alpha"}),                       # included inside it
    ("src/models/alpha/kernels/k.cu", {"alpha"}),                      # compiled by the included file
    ("tests/models/alpha/alpha_test.cpp", {"alpha"}),                  # a test, inside BUILD_TESTING inside the if
    ("src/models/alpha/kernels/shared.cu", None),                      # a folder's file that a shared library compiles
    ("src/models/alpha/stub.cpp", None),                               # the else branch builds when alpha is left out
    ("src/models/gamma/adapter.cpp", {"gamma", "gammamoe"}),           # a folder two models share, one of them folder-less
    ("src/dense/dense.cpp", {"gamma", "gammamoe"}),                    # shared code of models only
    ("src/core/a.cpp", None),
    ("src/core/not_beta.cpp", None),                                   # NOT BASALT_MODEL_X is every other build
    ("src/models/delta/both.cpp", None),                               # needs two models at once: no single build has it
    ("src/models/delta/adapter.cpp", {"delta"}),
    ("src/models/delta/nested.cpp", {"delta"}),                        # nested ifs: both must hold
    ("src/models/delta/never.cpp", None),                              # delta and eps together: never built singly
    ("CMakeLists.txt", None),
    ("cmake/model_libs.cmake", None),
    ("src/core/commented.cpp", None),                                  # a comment names it: the files beside it decide
    ("tests/models/zeta/check.py", {"zeta"}),                          # a script a test runs
    ("tests/models/zeta/arg.json", {"zeta"}),
])
def test_ownership_from_cmake(own, path, owner):
    got = own.owner(path)
    assert got == owner


@pytest.mark.parametrize("path,owner", [
    ("src/models/alpha/model.hpp", {"alpha"}),                         # only model.cpp includes it
    ("src/core/util.hpp", None),                                       # a shared file includes it, so does a model's
    ("src/core/own.hpp", {"alpha"}),                                   # a shared folder's header only a model includes
    ("include/basalt/models/alpha/api.hpp", {"alpha"}),                # angle include of the public folder
    ("src/models/alpha/kernels/shared.cuh", None),                     # included by the shared-compiled kernel
    ("include/basalt/models/alpha/kernels/shared.hpp", None),
    ("src/models/alpha/kernels/k.cuh", {"alpha"}),
    ("src/models/beta/unused.hpp", {"beta"}),                          # no includer: the files beside it decide
    ("src/models/alpha/unused.hpp", None),                             # ... and the else branch of alpha builds in the folder
    ("src/models/zeta/serve/extra.hpp", None),                         # a folder a shared target names as include path
    ("data/bench/gamma/rows.json", {"gamma", "gammamoe"}),            # a data folder takes its model folder's models
    ("data/bench/delta-x/rows.json", None),                            # no src/models folder of that name: shared
    ("tests/data/beta/blob.bin", {"beta"}),
])
def test_ownership_of_headers_and_data(own, path, owner):
    assert own.owner(path) == owner


def test_unknown_path_is_shared(own):
    plan = cp.classify(["src/never/heard/of.cpp", "Dockerfile"], own)
    assert plan.shared and not plan.models


# ---- the table of rows -----------------------------------------------------------------------------------------

def assert_jobs(matrix, runners, models):
    assert jobs(matrix) == sorted((r, m) for m in models for r in runners)


X64 = ["ubuntu-24.04", "windows-2022"]
ARM = ["ubuntu-24.04-arm", "windows-11-arm"]


@pytest.mark.parametrize("files", [
    ["serve/service.py", "serve/web/app.js"],
    ["tools/convert/x.py", "tools/test_ci_plan.py", "tools/check_cu_includes.sh", "tools/platform_boundary.allow"],
    ["docs/running.md", "README.md", "src/models/alpha/NOTES.md", "pytest.ini", "uv.lock", "pyproject.toml"],
    [".github/workflows/review.yml", ".github/workflows/release.yml", ".github/PULL_REQUEST_TEMPLATE.md"],
    ["LICENSE", "assets/logo.svg", ".gitignore"],
    [],
])
def test_row_python_docs_only_builds_nothing(own, files):
    plan, matrix = plan_of(files, own)
    assert matrix == []


def test_row_one_model_builds_that_model_on_x64(own):
    plan, matrix = plan_of(["src/models/alpha/model.cpp", "tests/models/alpha/alpha_test.cpp", "docs/x.md"], own)
    assert_jobs(matrix, X64, ["alpha"])
    assert all(e["save"] == "false" and e["cache_key"] == e["os"] for e in matrix)


def test_row_models_without_a_folder_build_every_model_that_uses_it(own):
    plan, matrix = plan_of(["src/models/gamma/adapter.cpp"], own)
    assert_jobs(matrix, X64, ["gamma", "gammamoe"])


def test_row_several_models_build_each_pair(own):
    plan, matrix = plan_of(["src/models/alpha/model.cpp", "src/models/beta/adapter.cpp", "src/models/eps/adapter.cpp"], own)
    assert_jobs(matrix, X64, ["alpha", "beta", "eps"])


def test_row_many_models_are_the_shared_row_when_that_is_no_dearer(own):
    files = [f"src/models/{m}/adapter.cpp" for m in ("alpha", "beta", "gamma", "delta")]   # gamma is two models: five
    plan, matrix = plan_of(files, own)
    assert len(plan.models) == cp.FULL_BUILD_IN_MODEL_BUILDS
    assert_jobs(matrix, X64, ["all"])
    plan, matrix = plan_of(files[:3], own)             # alpha, beta, gamma and gammamoe: four
    assert_jobs(matrix, X64, ["alpha", "beta", "gamma", "gammamoe"])


def test_row_shared_code_builds_full_on_x64(own):
    plan, matrix = plan_of(["src/core/a.cpp", "src/models/alpha/adapter.cpp"], own)
    assert_jobs(matrix, X64, ["all"])
    assert not plan.arm


@pytest.mark.parametrize("path", [
    "src/kernels/cpu/mxfp4_neon.cpp", "include/basalt/kernels/cpu/neon.hpp", "src/platform/cpu.cpp",
    "include/basalt/platform/cpu.hpp", "CMakeLists.txt", "cmake/core.cmake", "cmake/other/new.cmake", "CMakePresets.json",
])
def test_row_cpu_kernels_platform_cmake_add_the_arm_builds(own, path):
    plan, matrix = plan_of([path], own)
    assert_jobs(matrix, X64 + ARM, ["all"])


def test_arm_builds_only_when_the_shared_file_is_one_of_those(own):
    plan, matrix = plan_of(["src/core/a.cpp", "src/models/alpha/model.cpp"], own)
    assert not plan.arm
    plan, matrix = plan_of(["src/models/alpha/alpha.cmake"], own)   # a model's own CMake file is that model's
    assert_jobs(matrix, X64, ["alpha"])
    assert cp.entry("windows-11-arm", "all")["cuda_version"] == "13.5.0"
    assert cp.entry("windows-2022", "all")["cuda_version"] == ""


@pytest.mark.parametrize("path", [
    "cmake/models.cmake", ".github/workflows/ci.yml", ".github/actions/toolchain/action.yml", "tools/ci_plan.py",
])
def test_row_ci_files_build_everything(own, path):
    plan, matrix = plan_of([path], own)
    assert plan.everything
    assert sorted(e["os"] for e in matrix if e["models"] == "all") == sorted(cp.FULL_RUNNERS)
    assert sorted((e["os"], e["models"]) for e in matrix if e["models"] != "all") == \
        sorted(("ubuntu-24.04", m) for m in MODELS)


def test_events_other_than_pull_requests_build_everything(own):
    plan, matrix = plan_of([], own, event_everything=True)
    assert len(matrix) == len(cp.FULL_RUNNERS) + len(MODELS)
    full = [e for e in matrix if e["models"] == "all"]
    assert all(e["save"] == "true" for e in full) and all(e["save"] == "false" for e in matrix if e not in full)


def test_a_draft_builds_nothing_even_with_everything_changed(own):
    plan, matrix = plan_of(["cmake/models.cmake"], own, draft=True)
    assert matrix == []
    assert cp.matrix(cp.Plan(), MODELS, True, True) == []


# ---- edge cases ------------------------------------------------------------------------------------------------------

def test_a_shared_file_in_a_model_folder_is_shared(own):
    plan = cp.classify(["src/models/alpha/kernels/shared.cu"], own)
    assert plan.shared and not plan.models


def test_a_rename_counts_both_paths(own):
    # git diff --no-renames lists the old path and the new one: moving a model's file into shared code is shared
    plan = cp.classify(["src/models/alpha/model.cpp", "src/core/model.cpp"], own)
    assert plan.shared


def test_a_deleted_file_still_in_cmake_counts(own):
    plan = cp.classify(["src/models/beta/adapter.cpp"], own)   # nothing on disk: cmake still names it
    assert plan.models == {"beta"} and not plan.shared


@pytest.mark.parametrize("path", ["tools/vision/vision.cpp", "tools/vision/CMakeLists.txt", "tools/convert/k.cu", "tools/new/x.cpp"])
def test_native_code_under_tools_is_not_exempt(own, path):
    plan, matrix = plan_of([path], own)
    assert plan.shared and matrix


@pytest.mark.parametrize("path", ["tools/tokenizer.py", "tools/check_benchmarks.py", "tools/iq_fixture.py"])
def test_tools_the_cpu_tests_run_build_like_shared_code(own, path):
    plan, matrix = plan_of([path], own)
    assert_jobs(matrix, X64, ["all"])


def test_cmake_wins_over_the_python_and_docs_exemption(own):
    plan = cp.classify(["tests/models/zeta/check.py"], own)
    assert plan.models == {"zeta"}


def test_hostile_names_are_data(own):
    files = ["src/models/alpha/$(touch pwned).cpp", "::error::x", "a\nb", "tools/`id`.py", "src/models/alpha/'; rm -rf ~.cpp"]
    plan, matrix = plan_of(files, own)
    assert plan.shared                       # '::error::x', 'a\nb' are unknown paths
    text = json.dumps(matrix)
    assert "$(" not in text and "::" not in text and "\n" not in text
    assert all(" " not in e["models"] for e in matrix)


def test_a_log_line_for_a_path_never_starts_a_workflow_command():
    assert not cp.safe("::set-output name=x::y").lstrip().startswith("::")
    assert cp.safe("a\nb") == '  "a\\nb"'


@pytest.mark.parametrize("cond,expected", [
    ("BUILD_TESTING", ("plain", None)),
    ("BASALT_MODEL_ALPHA", ("models", {"alpha"})),
    ("BASALT_MODEL_ALPHA AND BUILD_TESTING", ("models", {"alpha"})),
    ("BASALT_MODEL_ALPHA OR BASALT_MODEL_BETA", ("models", {"alpha", "beta"})),
    ("BASALT_MODEL_ALPHA AND BASALT_MODEL_BETA", ("shared", None)),
    ("NOT BASALT_MODEL_ALPHA", ("shared", None)),
    ("BASALT_MODEL_ALPHA OR BUILD_TESTING", ("shared", None)),
    ("(BASALT_MODEL_ALPHA)", ("shared", None)),
    ("BASALT_MODEL_NOPE", ("shared", None)),
    ("BASALT_MODELS", ("plain", None)),                                # the list variable is no model
])
def test_cmake_conditions(cond, expected):
    assert cp.condition(cond, {"ALPHA": "alpha", "BETA": "beta"}) == expected


def test_cmake_scanner_handles_comments_quotes_and_bracket_arguments():
    text = ('add_library(x a.cpp # b.cpp)\n  c.cpp "d (e).cpp" [[f)g]])\n#[[ h(i) ]]\nset(y 1) # tail\n'
            'if(A)\nendif()\n')
    got = list(cp.commands(text))
    assert [n for n, _ in got] == ["add_library", "set", "if", "endif"]
    assert "b.cpp" not in got[0][1] and "c.cpp" in got[0][1] and "f)g" in got[0][1]


# ---- the planner's command ----------------------------------------------------------------------------------------

def run_plan(monkeypatch, tmp_path, tree, event, files=(), draft=False, labels=(), capsys=None):
    out = tmp_path / "out.txt"
    summary = tmp_path / "summary.md"
    out.write_text("")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setattr(cp, "ROOT", tree)
    monkeypatch.setattr(cp, "gh_pull", lambda repo, n: (draft, set(labels)))
    monkeypatch.setattr(cp, "changed_files", lambda base, head: list(files))
    argv = ["plan", "--event", event]
    if event == "pull_request":
        argv += ["--repo", "o/r", "--pr", "7", "--base", "a" * 40, "--head", "b" * 40]
    assert cp.main(argv) == 0
    kv = dict(line.split("=", 1) for line in out.read_text().splitlines())
    run_plan.held = kv["held"]
    return kv["builds"], json.loads(kv["matrix"])["include"]


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_command_builds_everything_outside_pull_requests(monkeypatch, tmp_path, tree, event):
    builds, matrix = run_plan(monkeypatch, tmp_path, tree, event)
    assert builds == "true" and len(matrix) == len(cp.FULL_RUNNERS) + len(MODELS)
    assert all(e["os"] == "ubuntu-24.04" for e in matrix if e["models"] != "all")


def test_command_full_ci_label_builds_everything_and_keeps_applying(monkeypatch, tmp_path, tree):
    for _ in range(2):   # the label is read on every run, so a later push keeps it
        builds, matrix = run_plan(monkeypatch, tmp_path, tree, "pull_request", ["serve/x.py"], labels=["full-ci", "bug"])
        assert builds == "true" and len(matrix) == len(cp.FULL_RUNNERS) + len(MODELS)
    builds, matrix = run_plan(monkeypatch, tmp_path, tree, "pull_request", ["serve/x.py"], labels=["bug"])
    assert builds == "false" and matrix == []


def test_command_draft_builds_nothing_even_with_the_label(monkeypatch, tmp_path, tree):
    builds, matrix = run_plan(monkeypatch, tmp_path, tree, "pull_request", ["src/core/a.cpp"], draft=True, labels=["full-ci"])
    assert builds == "false" and matrix == [] and run_plan.held == "true"


@pytest.mark.parametrize("files,labels,draft,held", [
    (["src/core/a.cpp"], [], True, "true"),                 # a draft that needs builds: held
    (["src/models/alpha/model.cpp"], [], True, "true"),
    (["serve/x.py", "docs/a.md"], [], True, "false"),       # a draft that needs none stays green
    ([], [], True, "false"),
    (["serve/x.py"], ["full-ci"], True, "true"),            # the label counts as held
    (["src/core/a.cpp"], [], False, "false"),               # a ready pull request is never held
    (["serve/x.py"], ["full-ci"], False, "false"),
])
def test_command_held_is_a_draft_whose_builds_were_held_back(monkeypatch, tmp_path, tree, files, labels, draft, held):
    builds, matrix = run_plan(monkeypatch, tmp_path, tree, "pull_request", files, draft=draft, labels=labels)
    assert run_plan.held == held
    assert (builds == "true") == (not draft and (bool(matrix)))


def test_held_is_false_outside_pull_requests(monkeypatch, tmp_path, tree):
    run_plan(monkeypatch, tmp_path, tree, "push")
    assert run_plan.held == "false"


def test_command_pull_request_needs_its_arguments():
    with pytest.raises(SystemExit):
        cp.main(["plan", "--event", "pull_request"])


def test_command_output_holds_only_fixed_words(monkeypatch, tmp_path, tree):
    builds, matrix = run_plan(monkeypatch, tmp_path, tree, "pull_request", ["src/models/alpha/$(id)\n.cpp", "::x"])
    allowed = set(MODELS) | {"all"}
    assert builds == "true" and all(e["models"] in allowed and e["os"] in cp.FULL_RUNNERS for e in matrix)


# ---- reading the files of a change with git ----------------------------------------------------------------------

def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args], check=True,
                   capture_output=True)


def test_changed_files_lists_old_and_new_path_of_a_rename_and_odd_names(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "old.cpp").write_text("int a;\n" * 50)
    (tmp_path / "gone.cpp").write_text("x\n")
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "base")
    base = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git(tmp_path, "mv", "old.cpp", "new name\n$(x).cpp")
    git(tmp_path, "rm", "-q", "gone.cpp")
    git(tmp_path, "commit", "-qm", "head")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert sorted(cp.changed_files(base, head, tmp_path)) == sorted(["old.cpp", "gone.cpp", "new name\n$(x).cpp"])


@pytest.mark.parametrize("sha", ["main", "--output=x", "abc", "a" * 39, ("a" * 40) + "; id"])
def test_changed_files_takes_only_commit_ids(sha):
    with pytest.raises(SystemExit):
        cp.changed_files(sha, "a" * 40)


# ---- this repository's own CMake files ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def repo_own():
    return cp.Ownership(REPO, cp.builtin_models(REPO))


def test_repo_models_are_read_from_cmake_models():
    models = cp.builtin_models(REPO)
    assert "qwen4exp" in models and len(models) == len(set(models))


def test_deprecated_model_is_explicit_only(repo_own):
    models = cp.builtin_models(REPO)
    deprecated = cp.model_list(REPO, "BASALT_DEPRECATED_MODELS")
    assert "qwen35moe" in deprecated
    jobs = cp.matrix(cp.Plan(), models, True, False, deprecated)
    assert {j["models"] for j in jobs} == {"all", *models} - set(deprecated)
    plan = cp.classify(["tests/models/qwen35/moe_parity_test.cpp"], repo_own)
    assert_jobs(cp.matrix(plan, models, False, False, deprecated), X64, ["qwen35moe"])
    plan.shared = True
    assert_jobs(cp.matrix(plan, models, False, False, deprecated), X64, ["all", "qwen35moe"])


def test_repo_a_model_without_a_folder_shares_the_folder_of_the_model_it_is_built_from(repo_own):
    assert repo_own.owner("src/models/qwen35/adapter.cpp") == {"qwen35", "qwen35moe"}
    assert repo_own.owner("src/dense/model.cpp") == {"qwen35", "qwen35moe"}


def test_repo_every_model_folder_adapter_belongs_to_a_built_model(repo_own):
    models = set(cp.builtin_models(REPO))
    folders = [p.name for p in (REPO / "src/models").iterdir() if p.is_dir() and (p / "adapter.cpp").exists()]
    assert folders
    for folder in folders:
        owner = repo_own.owner(f"src/models/{folder}/adapter.cpp")
        assert owner and owner <= models and (folder in owner or folder not in models), folder


def test_repo_files_shared_libraries_compile_out_of_model_folders_are_shared(repo_own):
    text = (REPO / "cmake/core_libs.cmake").read_text()
    for name in ("src/models/qwen4exp/kernels/dec_moe.cu", "src/models/mistral5/kernels/peer.cu"):
        assert name in text and repo_own.owner(name) is cp.SHARED


def test_repo_ci_files_and_models_cmake_build_everything(repo_own):
    for path in ("cmake/models.cmake", ".github/workflows/ci.yml", ".github/actions/toolchain/action.yml", "tools/ci_plan.py"):
        assert cp.classify([path], repo_own).everything


def test_repo_every_cmake_referenced_path_under_src_models_is_a_file_or_folder_that_exists(repo_own):
    # a ref to a path that is gone would be a CMake error; this catches the scanner reading a word that is no path
    missing = [p for p in repo_own.refs if p.startswith(("src/models/", "include/basalt/models/", "tests/models/"))
               and not (REPO / p).exists()]
    assert missing == []


@pytest.mark.parametrize("path", [
    "assets/basalt-lockup-light.png",       # read by the hy4flash and inkling2 vision CPU tests
    "tools/check_model_layering.sh",        # run by the model_layering test
])
def test_repo_a_file_cmake_names_under_assets_and_tools_builds(repo_own, path):
    plan = cp.classify([path], repo_own)
    assert plan.shared or plan.models, path


def test_repo_the_lockup_image_belongs_to_the_models_whose_tests_read_it(repo_own):
    plan = cp.classify(["assets/basalt-lockup-light.png"], repo_own)
    assert plan.models == {"hy4flash", "inkling2"} and not plan.shared


@pytest.mark.parametrize("path", [
    "tools/check_isa_isolation.py",         # the build job runs it
    "tools/check_spills.py",                # the build job runs it
    "tools/spill_baseline.txt",             # the data that gate checks against
    "tools/tokenizer.py", "tools/check_benchmarks.py", "tools/iq_fixture.py",
])
def test_repo_tools_the_cpu_tests_or_the_build_run_are_shared(repo_own, path):
    assert cp.classify([path], repo_own).shared


def test_repo_python_under_tools_stays_exempt_though_cmake_names_it(repo_own):
    named = [p for p in repo_own.refs if p.startswith("tools/") and p.endswith(".py") and p not in cp.TOOLS_RUN_BY_CPU_TESTS]
    assert "tools/test_bench_flags.py" in named
    for path in named + ["tools/convert/anything.py", "tools/migrations/m.py", "tools/flags/gen.py", "tools/check_ci.py"]:
        plan = cp.classify([path], repo_own)
        assert not (plan.shared or plan.models or plan.everything), path


@pytest.mark.parametrize("path", ["docs/configuration/index.md", "docs/assets/basalt-format.png", "serve/service.py",
                                  "pyproject.toml", "uv.lock", "README.md"])
def test_repo_docs_and_server_files_tests_read_stay_no_build(repo_own, path):
    plan = cp.classify([path], repo_own)
    assert not (plan.shared or plan.models or plan.everything)
