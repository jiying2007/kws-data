"""No-model checks for finite installation and non-repeating recovery ownership."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import voxcpm_observer_recovery as recovery


class EnvironmentContractTests(unittest.TestCase):
    def test_deadline_kills_entire_process_group_before_return(self):
        process = mock.Mock(pid=12345)
        process.wait.side_effect = [subprocess.TimeoutExpired(['native'], 2), -9]
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(recovery.subprocess, 'Popen', return_value=process) as popen, \
             mock.patch.object(recovery.os, 'killpg') as kill:
            with self.assertRaises(subprocess.TimeoutExpired):
                recovery.bounded_process(['native'], env={}, log=Path(temp)/'private.log', timeout=2, check=False)
            self.assertTrue(popen.call_args.kwargs['start_new_session'])
            kill.assert_called_once_with(12345, recovery.signal.SIGKILL)
            self.assertEqual(process.wait.call_count, 2)

    def _fixture(self, root):
        blind = root / 'blind'
        blind.mkdir()
        rows = []
        for index in range(12):
            name = f'clip-{index:020x}'
            folder = blind / name
            folder.mkdir()
            (folder / 'audio.wav').write_bytes(b'wav')
            (folder / 'audio.pcm').write_bytes(b'pcm')
            rows.append({'id': name, 'wav_path': f'{name}/audio.wav',
                         'pcm_path': f'{name}/audio.pcm'})
        return blind, rows

    def _patches(self, rows):
        return (
            mock.patch.object(recovery, 'verify_recovery_context'),
            mock.patch.object(recovery.platform, 'python_version', return_value=recovery.RUNTIME_PYTHON),
            mock.patch.object(recovery.observe, 'source_check'),
            mock.patch.object(recovery.generate, 'validate_blind_source', return_value=({}, rows)),
            mock.patch.object(recovery.generate, 'inspect_wav', return_value=(b'pcm', 1, {})),
            mock.patch.object(recovery, 'resource_snapshot', return_value={
                'cpu_count': 4, 'disk_free_bytes': 20 * 1024**3,
                'memory_total_bytes': 16 * 1024**3, 'memory_available_bytes': 12 * 1024**3}),
        )

    def test_wrong_python_blocks_before_environment_or_model(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with mock.patch.object(recovery, 'verify_recovery_context'), \
                 mock.patch.object(recovery.platform, 'python_version', return_value='3.12.14'), \
                 mock.patch.object(recovery, 'bounded_process') as process:
                with self.assertRaisesRegex(ValueError, 'FIXED_RECOVERY_PYTHON'):
                    recovery.run_all(root/'blind', root/'out', root/'assets', root/'env')
                process.assert_not_called()
                self.assertFalse((root/'out').exists())

    def test_install_failure_is_bounded_unknown_and_never_invokes_observer(self):
        import contextlib
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            root = Path(temp)
            blind, rows = self._fixture(root)
            for patch in self._patches(rows):
                stack.enter_context(patch)
            process = stack.enter_context(mock.patch.object(
                recovery, 'bounded_process', side_effect=subprocess.CalledProcessError(1, ['venv'])))
            result = recovery.run_all(blind, root/'out', root/'assets', root/'env')
            self.assertEqual(process.call_count, 4)
            self.assertEqual(set(result['providers']), set(recovery.observe.PROVIDERS))
            for call in process.call_args_list:
                self.assertIn('venv', call.args[0])
                self.assertNotIn('--run', call.args[0])
                self.assertGreater(call.kwargs['timeout'], 0)
                self.assertLessEqual(call.kwargs['timeout'], recovery.INSTALL_TIMEOUT_SECONDS)
                self.assertEqual(call.kwargs['env']['PIP_RETRIES'], '0')
            for provider in recovery.observe.PROVIDERS:
                receipt = json.loads((root/'out'/provider/'UNOBSERVED.json').read_text())
                self.assertIsNone(receipt['actual_model_calls'])
                self.assertFalse(receipt['missing_terminal_is_zero'])
                self.assertEqual(receipt['environment_status'], 'DEPENDENCY_FAILED')
                self.assertFalse((root/'out'/provider/'RESULT.json').exists())

    def test_existing_output_prevents_any_second_process(self):
        import contextlib
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            root = Path(temp)
            blind, rows = self._fixture(root)
            (root/'out').mkdir()
            for patch in self._patches(rows):
                stack.enter_context(patch)
            process = stack.enter_context(mock.patch.object(recovery, 'bounded_process'))
            with self.assertRaisesRegex(ValueError, 'FRESH_RUNTIME_ROOT'):
                recovery.run_all(blind, root/'out', root/'assets', root/'env')
            process.assert_not_called()

    def test_wav_pcm_mismatch_stops_before_install(self):
        import contextlib
        with tempfile.TemporaryDirectory() as temp, contextlib.ExitStack() as stack:
            root = Path(temp)
            blind, rows = self._fixture(root)
            for patch in self._patches(rows):
                stack.enter_context(patch)
            (blind/rows[0]['pcm_path']).write_bytes(b'different')
            process = stack.enter_context(mock.patch.object(recovery, 'bounded_process'))
            with self.assertRaisesRegex(ValueError, 'WAV_PCM_BYTE_EQUALITY'):
                recovery.run_all(blind, root/'out', root/'assets', root/'env')
            process.assert_not_called()


if __name__ == '__main__':
    unittest.main()
