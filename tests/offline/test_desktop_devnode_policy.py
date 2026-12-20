"""Offline tests for desktop boot/reload device-node policy helpers (PR B of #1970 split)."""
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
DESKTOP_RELEASE = ROOT / "tools/desktop_release.sh"
INSTALL_BOOT = ROOT / "tools/install_desktop_boot.sh"
RELOAD_STAGE1 = ROOT / "tools/reload_stage1.sh"


@unittest.skipUnless(shutil.which("bash"), "requires bash")
class DesktopDevnodePolicy(unittest.TestCase):
    def run_bash(self, body, env=None):
        full_env = {"PATH": "/usr/bin:/bin"}
        if env:
            full_env.update(env)
        script = f"set -euo pipefail\nsource {shlex.quote(str(DESKTOP_RELEASE))}\n{body}\n"
        return subprocess.run(
            ["bash", "-c", script],
            env=full_env,
            capture_output=True,
            text=True,
            timeout=5,
        )

    def test_is_u32_dec_boundaries(self):
        valid = ["0", "0000", "44", "438", "1000", "4294967295", "00004294967295"]
        invalid = ["", "-1", "+1", "0x10", "4294967296", "18446744073709551621", "abc", "12 34"]
        for val in valid:
            p = self.run_bash(f"nv_rs_is_u32_dec {val!r}")
            self.assertEqual(p.returncode, 0, f"expected valid: {val!r}, stderr={p.stderr}")
        for val in invalid:
            p = self.run_bash(f"nv_rs_is_u32_dec {val!r}")
            self.assertNotEqual(p.returncode, 0, f"expected invalid: {val!r}")

    def test_load_devnode_policy_valid_and_masked(self):
        with tempfile.TemporaryDirectory() as td:
            params = Path(td) / "params"
            params.write_text(
                "ModifyDeviceFiles: 0\nDeviceFileUID: 1000\nDeviceFileGID: 44\nDeviceFileMode: 4016\n",
                encoding="utf-8",
            )
            p = self.run_bash(
                'nv_rs_load_devnode_policy && printf "%s:%s:%s\\n" "$NV_RS_DEVFILE_UID" "$NV_RS_DEVFILE_GID" "$NV_RS_DEVFILE_MODE_OCT"',
                env={"NV_RS_PROC_PARAMS": str(params)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            # 4016 = 07660 octal; masked with 0666 -> 0660
            self.assertEqual(p.stdout.strip(), "1000:44:0660")

            params.write_text(
                "DeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 0\n",
                encoding="utf-8",
            )
            p = self.run_bash(
                'nv_rs_load_devnode_policy && printf "%s:%s:%s\\n" "$NV_RS_DEVFILE_UID" "$NV_RS_DEVFILE_GID" "$NV_RS_DEVFILE_MODE_OCT"',
                env={"NV_RS_PROC_PARAMS": str(params)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "0:0:0000")

    def test_load_devnode_policy_fails_closed_on_missing_or_invalid(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no-such-params"
            p = self.run_bash(
                'nv_rs_load_devnode_policy && printf "%s:%s:%s:%s\\n" "$NV_RS_DEVFILE_POLICY_PRESENT" "$NV_RS_DEVFILE_UID" "$NV_RS_DEVFILE_GID" "$NV_RS_DEVFILE_MODE_OCT"',
                env={"NV_RS_PROC_PARAMS": str(missing)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "0:0:0:0600")

            incomplete = Path(td) / "incomplete"
            incomplete.write_text("DeviceFileUID: 1000\nDeviceFileGID: 44\n", encoding="utf-8")
            p = self.run_bash("nv_rs_load_devnode_policy", env={"NV_RS_PROC_PARAMS": str(incomplete)})
            self.assertNotEqual(p.returncode, 0)

            overflow = Path(td) / "overflow"
            overflow.write_text(
                "DeviceFileUID: 4294967296\nDeviceFileGID: 0\nDeviceFileMode: 438\n",
                encoding="utf-8",
            )
            p = self.run_bash("nv_rs_load_devnode_policy", env={"NV_RS_PROC_PARAMS": str(overflow)})
            self.assertNotEqual(p.returncode, 0)

            sentinel = Path(td) / "sentinel"
            sentinel.write_text(
                "DeviceFileUID: 4294967295\nDeviceFileGID: 0\nDeviceFileMode: 432\n",
                encoding="utf-8",
            )
            p = self.run_bash("nv_rs_load_devnode_policy", env={"NV_RS_PROC_PARAMS": str(sentinel)})
            self.assertNotEqual(p.returncode, 0)

    def test_parse_u32_any_matches_kernel_kstrtouint(self):
        valid = [
            ("0", "0"),
            ("+0", "0"),
            ("00", "0"),
            ("432", "432"),
            ("+432", "432"),
            ("0660", "432"),
            ("+0660", "432"),
            ("0x1b0", "432"),
            ("+0x1b0", "432"),
            ("0X000001B0", "432"),
            ("037777777777", "4294967295"),
            ("0xffffffff", "4294967295"),
        ]
        invalid = [
            "",
            "+",
            "++1",
            "-1",
            "08",
            "09",
            "+08",
            "078",
            "0x",
            "0xg",
            "040000000000",
            "0x100000000",
            "4294967296",
        ]
        for raw, expected in valid:
            with self.subTest(raw=raw):
                p = self.run_bash(f"nv_rs_parse_u32_any {shlex.quote(raw)}")
                self.assertEqual(p.returncode, 0, f"{raw!r}: {p.stderr}")
                self.assertEqual(p.stdout.strip(), expected)
        for raw in invalid:
            with self.subTest(raw=raw):
                p = self.run_bash(f"nv_rs_parse_u32_any {shlex.quote(raw)}")
                self.assertNotEqual(p.returncode, 0, f"expected invalid: {raw!r}")

    def _make_mock_bin(self, root, *, stat_output="0 0 600", dev_ino="1 100", chown_status=0):
        bin_dir = root / "bin"
        bin_dir.mkdir(exist_ok=True)
        for name in ("chmod", "chown"):
            cmd = bin_dir / name
            status = chown_status if name == "chown" else 0
            cmd.write_text(
                '#!/bin/sh\n'
                'printf "%s\\n" "${0##*/} $*" >> "$CMD_LOG"\n'
                f'exit {status}\n',
                encoding="utf-8",
            )
            cmd.chmod(0o755)
        stat_cmd = bin_dir / "stat"
        stat_cmd.write_text(
            f'#!/bin/sh\necho "{stat_output} {dev_ino}"\n',
            encoding="utf-8",
        )
        stat_cmd.chmod(0o755)
        return bin_dir

    def test_apply_devnode_policy_order_and_symlink_skip(self):
        if not Path("/dev/null").is_char_device():
            self.skipTest("/dev/null char device not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = self._make_mock_bin(root, stat_output="0 0 600")
            log = root / "cmd.log"
            link = root / "dev-link"
            link.symlink_to("/dev/null")
            state_dir = root / "handoff-state"
            p = self.run_bash(
                f'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                f'nv_rs_apply_devnode_policy {shlex.quote(str(link))} 0\n'
                f'nv_rs_apply_devnode_policy /dev/null 0\n',
                env={
                    "PATH": f"{bin_dir}:/usr/bin:/bin",
                    "CMD_LOG": str(log),
                    "NV_RS_HANDOFF_STATE_DIR": str(state_dir),
                },
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    "chmod 0000 /dev/null",
                    "chown --no-dereference 1000:44 /dev/null",
                    "chmod 0660 /dev/null",
                ],
            )
            # Marker is cleared on successful handoff.
            self.assertEqual(list(state_dir.iterdir()), [])

    def test_apply_devnode_policy_stops_before_final_chmod_and_recovers_on_retry(self):
        if not Path("/dev/null").is_char_device():
            self.skipTest("/dev/null char device not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state_dir = root / "handoff-state"
            bin_fail = self._make_mock_bin(root, stat_output="0 0 600", dev_ino="1 42", chown_status=1)
            log = root / "cmd.log"
            p = self.run_bash(
                'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                'rc=0; nv_rs_apply_devnode_policy /dev/null 0 || rc=$?\n'
                'printf "rc=%d\\n" "$rc"\n',
                env={
                    "PATH": f"{bin_fail}:/usr/bin:/bin",
                    "CMD_LOG": str(log),
                    "NV_RS_HANDOFF_STATE_DIR": str(state_dir),
                },
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "rc=1")
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    "chmod 0000 /dev/null",
                    "chown --no-dereference 1000:44 /dev/null",
                ],
            )

            # Retrying on a DIFFERENT inode at 0:0/0000 (e.g. admin-closed node) stays untouched.
            log.unlink()
            bin_other = self._make_mock_bin(root, stat_output="0 0 0", dev_ino="1 99", chown_status=0)
            p_other = self.run_bash(
                'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                'nv_rs_apply_devnode_policy /dev/null 0\n',
                env={
                    "PATH": f"{bin_other}:/usr/bin:/bin",
                    "CMD_LOG": str(log),
                    "NV_RS_HANDOFF_STATE_DIR": str(state_dir),
                },
            )
            self.assertEqual(p_other.returncode, 0, p_other.stderr)
            self.assertFalse(log.exists())

            # Re-seed marker via failed handoff on inode 1:42, then retry on inode 1:42 at 0:0/0000.
            bin_fail2 = self._make_mock_bin(root, stat_output="0 0 600", dev_ino="1 42", chown_status=1)
            self.run_bash(
                'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                'nv_rs_apply_devnode_policy /dev/null 0 || true\n',
                env={
                    "PATH": f"{bin_fail2}:/usr/bin:/bin",
                    "CMD_LOG": str(log),
                    "NV_RS_HANDOFF_STATE_DIR": str(state_dir),
                },
            )
            log.unlink()
            bin_ok = self._make_mock_bin(root, stat_output="0 0 0", dev_ino="1 42", chown_status=0)
            p_retry = self.run_bash(
                'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                'nv_rs_apply_devnode_policy /dev/null 0\n',
                env={
                    "PATH": f"{bin_ok}:/usr/bin:/bin",
                    "CMD_LOG": str(log),
                    "NV_RS_HANDOFF_STATE_DIR": str(state_dir),
                },
            )
            self.assertEqual(p_retry.returncode, 0, p_retry.stderr)
            self.assertEqual(
                log.read_text(encoding="utf-8").splitlines(),
                [
                    "chmod 0000 /dev/null",
                    "chown --no-dereference 1000:44 /dev/null",
                    "chmod 0660 /dev/null",
                ],
            )
            self.assertEqual(list(state_dir.iterdir()), [])

    def test_apply_devnode_policy_never_widens_stricter_existing_mode(self):
        if not Path("/dev/null").is_char_device():
            self.skipTest("/dev/null char device not available")
        cases = [
            # Stock 0:0/0666 policy leaves an admin-tightened 0600 node untouched.
            ("0 0 600", "1", "0", "0", "0666", []),
            # Root-only 0660 leaves existing nodes untouched (kernel already set initial mode; udev owns further changes).
            ("0 0 600", "1", "0", "0", "0660", []),
            ("0 0 666", "1", "0", "0", "0660", []),
            # Matching UID:GID with stricter 0600 stays 0600 (not widened to 0660).
            ("1000 44 600", "1", "1000", "44", "0660", []),
            # Different non-root ownership (e.g. admin udev rule set 0:44/0600) is NOT widened or chowned.
            ("0 44 600", "1", "1000", "44", "0660", []),
            # Intentionally closed 0:0/0000 node (with no helper failure marker) is NOT widened.
            ("0 0 0", "1", "1000", "44", "0660", []),
            # Mode 0 (udev-only) leaves existing node untouched.
            ("0 44 660", "1", "0", "0", "0000", []),
            # Absent procfs params leaves existing node untouched.
            ("0 0 600", "0", "0", "0", "0600", []),
        ]
        for stat_out, present, uid, gid, mode_oct, expected in cases:
            with self.subTest(stat_out=stat_out, uid=uid, gid=gid, mode_oct=mode_oct):
                with tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    bin_dir = self._make_mock_bin(root, stat_output=stat_out)
                    log = root / "cmd.log"
                    p = self.run_bash(
                        f'NV_RS_DEVFILE_POLICY_PRESENT={present} NV_RS_DEVFILE_UID={uid} '
                        f'NV_RS_DEVFILE_GID={gid} NV_RS_DEVFILE_MODE_OCT={mode_oct}\n'
                        'nv_rs_apply_devnode_policy /dev/null 0\n',
                        env={
                            "PATH": f"{bin_dir}:/usr/bin:/bin",
                            "CMD_LOG": str(log),
                            "NV_RS_HANDOFF_STATE_DIR": str(root / "handoff-state"),
                        },
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
                    self.assertEqual(lines, expected)

    def test_apply_devnode_policy_all_covers_backing_devices(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dev_root = root / "dev"
            dev_root.mkdir()
            expected_nodes = [
                "nvidiactl",
                "nvidia0",
                "nvidia-rs-rmapi-ctl",
                "nvidia-rs-rmapi-gpu0",
                "nvidia-rs-uvm",
                "nvidia-rs-modeset",
            ]
            for name in expected_nodes + ["nvidia0bad", "nvidia-rs-rmapi-gpuX"]:
                (dev_root / name).write_text("", encoding="utf-8")
            p = self.run_bash(
                f'NV_RS_DEV_ROOT={shlex.quote(str(dev_root))}\n'
                'NV_RS_DEVFILE_POLICY_PRESENT=1\n'
                'nv_rs_apply_devnode_policy() { printf "%s\\n" "$1"; }\n'
                'nv_rs_apply_devnode_policy_all\n',
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            got = [Path(line).name for line in p.stdout.splitlines()]
            self.assertEqual(got, expected_nodes)

    def test_embedded_boot_helpers_pass_bash_syntax_check(self):
        p = self.run_bash(
            'declare -f nv_rs_is_u32_dec nv_rs_parse_u32_any nv_rs_split_option_tokens '
            'nv_rs_record_devfile_opt nv_rs_collect_configured_devfile_args '
            'nv_rs_load_devnode_policy nv_rs_apply_devnode_policy nv_rs_apply_devnode_policy_all'
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        with tempfile.TemporaryDirectory() as td:
            snippet = Path(td) / "embedded.sh"
            snippet.write_text("#!/bin/bash\nset -euo pipefail\n" + p.stdout, encoding="utf-8")
            chk = subprocess.run(["bash", "-n", str(snippet)], capture_output=True, text=True, timeout=5)
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_collect_configured_devfile_args_from_modprobe_and_cmdline(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            showconfig_file = root / "showconfig.txt"
            mock_mp = bin_dir / "modprobe"
            mock_mp.write_text(
                '#!/bin/sh\ncat "$MOCK_SHOWCONFIG"\n',
                encoding="utf-8",
            )
            mock_mp.chmod(0o755)

            showconfig_file.write_text(
                'options nvidia_rs NVreg_DeviceFileUID=1000 NVreg_DeviceFileMode=bogus '
                'NVreg_RegistryDwords="Foo=1; NVreg_DeviceFileMode=0600"\n'
                'options nvidia_rs NVreg-DeviceFileGID="44" NVreg_DeviceFileMode=+0x1b0\n',
                encoding="utf-8",
            )
            cmdline = root / "cmdline"
            cmdline.write_text("root=/dev/sda1 quiet\n", encoding="utf-8")
            base_env = {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "MOCK_SHOWCONFIG": str(showconfig_file),
                "NV_RS_PROC_CMDLINE": str(cmdline),
            }
            p = self.run_bash(
                'nv_rs_collect_configured_devfile_args && printf "%s\\n" "${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"',
                env=base_env,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(
                p.stdout.splitlines(),
                [
                    "NVreg_DeviceFileUID=1000",
                    "NVreg_DeviceFileGID=44",
                    "NVreg_DeviceFileMode=432",
                ],
            )

            # /proc/cmdline overrides modprobe.d (including replacing a stale invalid modprobe value).
            showconfig_file.write_text(
                'options nvidia_rs NVreg_DeviceFileUID=1000 NVreg-DeviceFileGID="44" NVreg_DeviceFileMode=bogus\n',
                encoding="utf-8",
            )
            cmdline.write_text(
                "root=/dev/sda1 nvidia_rs.NVreg_DeviceFileMode=+0600 nvidia-rs.NVreg_DeviceFileUID=2000\n",
                encoding="utf-8",
            )
            p = self.run_bash(
                'nv_rs_collect_configured_devfile_args && printf "%s\\n" "${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"',
                env=base_env,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(
                p.stdout.splitlines(),
                [
                    "NVreg_DeviceFileUID=2000",
                    "NVreg_DeviceFileGID=44",
                    "NVreg_DeviceFileMode=384",
                ],
            )

            # Invalid winning value (e.g. invalid octal 08, bogus string, or 4294967295 sentinel) fails closed.
            cmdline.write_text("root=/dev/sda1 quiet\n", encoding="utf-8")
            for bad_line in (
                "options nvidia_rs NVreg_DeviceFileMode=bogus\n",
                "options nvidia_rs NVreg_DeviceFileUID=08\n",
                "options nvidia_rs NVreg_DeviceFileUID=4294967295\n",
            ):
                showconfig_file.write_text(bad_line, encoding="utf-8")
                p = self.run_bash(
                    "nv_rs_collect_configured_devfile_args",
                    env=base_env,
                )
                self.assertNotEqual(p.returncode, 0, bad_line)

    def test_created_node_cleanup_on_chown_failure(self):
        if not Path("/dev/null").is_char_device():
            self.skipTest("/dev/null char device not available")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = self._make_mock_bin(root, stat_output="0 0 0", chown_status=1)
            rm_cmd = bin_dir / "rm"
            rm_cmd.write_text(
                '#!/bin/sh\nprintf "rm %s\\n" "$*" >> "$CMD_LOG"\nexit 0\n',
                encoding="utf-8",
            )
            rm_cmd.chmod(0o755)
            log = root / "cmd.log"
            p = self.run_bash(
                'NV_RS_DEVFILE_POLICY_PRESENT=1 NV_RS_DEVFILE_UID=1000 NV_RS_DEVFILE_GID=44 NV_RS_DEVFILE_MODE_OCT=0660\n'
                'rc=0; nv_rs_apply_devnode_policy /dev/null 1 || rc=$?\n'
                'printf "rc=%d\\n" "$rc"\n',
                env={"PATH": f"{bin_dir}:/usr/bin:/bin", "CMD_LOG": str(log)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "rc=1")
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                lines,
                [
                    "chmod 0000 /dev/null",
                    "chown --no-dereference 1000:44 /dev/null",
                    "rm -f /dev/null",
                ],
            )

    def test_save_live_devfile_args(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            p = self.run_bash(
                'nv_rs_save_live_devfile_args && printf "count=%d\\n" "${#SAVED_DEVFILE_ARGS[@]}"',
                env={"NV_RS_MODULE_PARAMS_DIR": str(empty_dir)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.strip(), "count=0")

            live_dir = root / "live"
            live_dir.mkdir()
            (live_dir / "NVreg_DeviceFileUID").write_text("1000\n", encoding="utf-8")
            (live_dir / "NVreg_DeviceFileGID").write_text("44\n", encoding="utf-8")
            (live_dir / "NVreg_DeviceFileMode").write_text("432\n", encoding="utf-8")
            p = self.run_bash(
                'nv_rs_save_live_devfile_args && printf "%s\\n" "${SAVED_DEVFILE_ARGS[@]}"',
                env={"NV_RS_MODULE_PARAMS_DIR": str(live_dir)},
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(
                p.stdout.splitlines(),
                [
                    "NVreg_DeviceFileUID=1000",
                    "NVreg_DeviceFileGID=44",
                    "NVreg_DeviceFileMode=432",
                ],
            )

            partial_dir = root / "partial"
            partial_dir.mkdir()
            (partial_dir / "NVreg_DeviceFileUID").write_text("1000\n", encoding="utf-8")
            p = self.run_bash(
                "nv_rs_save_live_devfile_args",
                env={"NV_RS_MODULE_PARAMS_DIR": str(partial_dir)},
            )
            self.assertNotEqual(p.returncode, 0)

    def test_rendered_boot_hook_syntax_and_devfile_forwarding(self):
        installer = INSTALL_BOOT.read_text(encoding="utf-8")
        parts = installer.split("\n{\n    cat <<'EOF'\n#!/usr/bin/env bash\n", 1)
        self.assertEqual(len(parts), 2)
        renderer = "{\n    cat <<'EOF'\n#!/usr/bin/env bash\n" + parts[1]
        renderer = renderer.split("\n} > /usr/local/sbin/nvidia-rs-boot.sh\n", 1)[0] + "\n}\n"
        render_script = f'. {shlex.quote(str(DESKTOP_RELEASE))}\nPCI_BDF=0000:01:00.0\nNV_RS_FORM=580\n' + renderer
        rendered = subprocess.run(
            ["bash", "-c", render_script],
            capture_output=True,
            text=True,
            timeout=5,
        )
        self.assertEqual(rendered.returncode, 0, rendered.stderr)
        with tempfile.TemporaryDirectory() as td:
            boot_sh = Path(td) / "nvidia-rs-boot.sh"
            boot_sh.write_text(rendered.stdout, encoding="utf-8")
            chk = subprocess.run(["bash", "-n", str(boot_sh)], capture_output=True, text=True, timeout=5)
            self.assertEqual(chk.returncode, 0, chk.stderr)
        self.assertIn("nv_rs_collect_configured_devfile_args", rendered.stdout)
        self.assertIn('"${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"', rendered.stdout)
        self.assertIn("nv_rs_apply_devnode_policy /dev/nvidia-modeset 0", rendered.stdout)

    def test_reload_restore_module_propagates_policy_load_errors(self):
        reload_src = RELOAD_STAGE1.read_text(encoding="utf-8")
        # Extract restore_module() body and run both branches against a malformed params file.
        start = reload_src.index("restore_module() {")
        end = reload_src.index("\nwait_nvidia_rs_unloadable()", start)
        restore_fn = reload_src[start:end]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_params = root / "bad_params"
            bad_params.write_text("DeviceFileUID: broken\n", encoding="utf-8")
            for mod in ("nvidia_modeset", "nvidia_rs_modeset"):
                with self.subTest(mod=mod):
                    p = self.run_bash(
                        f'STOCK_MODESET=/fake/nvidia-modeset.ko\n'
                        f'MOD_DIR=/fake\n'
                        f'SAVED_MODESET_ARGS=()\n'
                        f'insmod() {{ return 0; }}\n'
                        f'mknod() {{ return 0; }}\n'
                        f'rm() {{ return 0; }}\n'
                        f'ln() {{ return 0; }}\n'
                        f'{restore_fn}\n'
                        f'rc=0; restore_module {mod} || rc=$?\n'
                        f'printf "rc=%d\\n" "$rc"\n',
                        env={"NV_RS_PROC_PARAMS": str(bad_params)},
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(p.stdout.strip(), "rc=1")

    def test_scripts_have_no_hardcoded_0666_and_valid_syntax(self):
        install_src = INSTALL_BOOT.read_text(encoding="utf-8")
        reload_src = RELOAD_STAGE1.read_text(encoding="utf-8")
        self.assertNotIn('MODE="0666"', install_src)
        self.assertNotIn("chmod 0666", install_src)
        self.assertNotIn("mknod -m 0666", install_src)
        self.assertNotIn("chmod 0666", reload_src)
        self.assertNotIn("mknod -m 0666", reload_src)
        self.assertIn('KERNEL=="nvidia-rs-uvm", SYMLINK+="nvidia-uvm"', install_src)
        self.assertIn('KERNEL=="nvidia-rs-modeset", SYMLINK+="nvidia-modeset"', install_src)
        for path in (DESKTOP_RELEASE, INSTALL_BOOT, RELOAD_STAGE1):
            p = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, timeout=5)
            self.assertEqual(p.returncode, 0, f"bash -n failed for {path}: {p.stderr}")


if __name__ == "__main__":
    unittest.main()
