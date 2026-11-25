"""M1.4: every shared module must resolve inside residual_ppo/, never the old drone_code/.

No Isaac Sim needed: importlib.util.find_spec locates a module without executing it, so this
also works for drone_sim (which imports omni at module level). Names such as controller,
sim_config, motor and drone_diagnostics also exist in the old drone_code/ PD experiments;
importing one of those silently would invalidate the experiment.

Run from residual_ppo/ with either interpreter:
    python -m unittest discover -s tests -p "test_*.py" -v
"""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

RESIDUAL_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = RESIDUAL_DIR.parent
sys.path.insert(0, str(RESIDUAL_DIR))

SHARED = [
    "path_sac_env", "path_sac_policy", "path_sac_config", "path_reference",
    "hover_env", "hover_task", "hover_ppo_config", "sensor_config",
    "state_estimation", "model_contract", "controller", "sim_config",
    "drone_sim", "motor", "wind", "drone_diagnostics",
    "hover_sac_policy", "hover_sac_config",
]
# Same names in the old PD experiments (drone_code/); these are the dangerous ones.
SHADOWED = ["controller", "sim_config", "motor", "drone_diagnostics"]


def load_sync_shared():
    spec = importlib.util.spec_from_file_location("sync_shared", RESIDUAL_DIR / "tools" / "sync_shared.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["sync_shared"] = module  # dataclasses need the module registered before exec
    spec.loader.exec_module(module)
    return module


# Loaded once at import so skipUnless below can see where the team source is.
sync_shared = load_sync_shared()
SOURCE_SKIP_REASON = (
    f"team source repo not found at {sync_shared.TEAM_REPO}; set {sync_shared.TEAM_REPO_ENV} "
    "to the drone_team_newpid path to run the manifest-vs-source check"
)


def run_quietly(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn()
    return rc, buf.getvalue()


def load_manifest():
    return json.loads((RESIDUAL_DIR / "SHARED_MANIFEST.json").read_text(encoding="utf-8"))


def git_blob(rel_path):
    out = subprocess.run(["git", "-C", str(REPO_DIR), "hash-object", "--", rel_path],
                         capture_output=True, check=True)
    return out.stdout.decode("ascii").strip()


class ImportPathTests(unittest.TestCase):
    def test_residual_ppo_is_first_on_sys_path(self):
        self.assertEqual(Path(sys.path[0]).resolve(), RESIDUAL_DIR)

    def test_every_shared_module_resolves_inside_residual_ppo(self):
        for name in SHARED:
            with self.subTest(module=name):
                spec = importlib.util.find_spec(name)
                self.assertIsNotNone(spec, f"{name} not found")
                self.assertEqual(Path(spec.origin).resolve().parent, RESIDUAL_DIR, spec.origin)

    def test_shadowed_names_are_not_the_old_pd_code(self):
        old = REPO_DIR / "drone_code"
        for name in SHADOWED:
            with self.subTest(module=name):
                origin = Path(importlib.util.find_spec(name).origin).resolve()
                self.assertNotEqual(origin.parent, old.resolve(), origin)

    def test_no_drone_code_on_sys_path(self):
        bad = [p for p in sys.path if p.rstrip("\\/").lower().endswith("drone_code")]
        self.assertEqual(bad, [])

    def test_already_imported_shared_modules_come_from_residual_ppo(self):
        # Catches a module imported earlier in this process (e.g. by another test) from elsewhere.
        for name in SHARED:
            mod = sys.modules.get(name)
            if mod is None:
                continue
            with self.subTest(module=name):
                self.assertEqual(Path(mod.__file__).resolve().parent, RESIDUAL_DIR, mod.__file__)


class ManifestTests(unittest.TestCase):
    def test_controller_blob_matches_manifest(self):
        manifest = load_manifest()
        self.assertEqual(git_blob("residual_ppo/controller.py"), manifest["files"]["controller.py"])
        # New PID (team main f0ea730, pole placement). The old-PID blob e34bd619... is pinned at tag oldpid-m9.
        self.assertEqual(manifest["files"]["controller.py"], "ff839e7e4b47b5150ab9f9d439a9653f7a10a43a")
        self.assertEqual(manifest["source_commit"], "f0ea730172f6fb19240557b9a056a9e5e79b55b6")

    def test_local_files_match_manifest(self):
        # (a) Always runs; needs no external repo. Every local shared file's git blob ID == manifest.
        rc, out = run_quietly(sync_shared.check_local)
        self.assertEqual(rc, 0, out)

    @unittest.skipUnless(sync_shared.team_repo_configured(), SOURCE_SKIP_REASON)
    def test_manifest_matches_team_source(self):
        # (b) Manifest and local files vs the team commit (sync_shared.EXPECTED_COMMIT). Runs when the
        # default sibling drone_team_newpid exists or SYNC_SHARED_TEAM_REPO is set (a wrong path then FAILS, not skips).
        rc, out = run_quietly(sync_shared.check)
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
