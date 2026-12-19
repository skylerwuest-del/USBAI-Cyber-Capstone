"""No worker, real editor, or download may run in these tests."""
import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capstone
import menu
import models_menu
from settings_check import load_settings
import task_loop


class RuntimeGuards(unittest.TestCase):
    def test_conflicting_actions_and_blank_queries(self):
        modes = [['--chat'], ['--run'], ['--status'], ['--query', 'hello'],
                 ['--check'], ['--serve-only']]
        if (Path(capstone.__file__).parent / 'fit_benchmark.py').exists():
            modes.append(['--benchmark-installed'])
        invalid = [a + b for a, b in itertools.permutations(modes, 2)]
        invalid.extend([['--query', ''], ['--query', '  '], ['--ru']])
        with patch('subprocess.Popen', side_effect=AssertionError('unexpected process')), \
             patch.object(Path, 'read_text', side_effect=AssertionError('unexpected read')), \
             contextlib.redirect_stderr(io.StringIO()):
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(SystemExit) as result:
                    capstone.main(args)
                self.assertEqual(result.exception.code, 2)

    def test_uppercase_extension_and_invalid_shards(self):
        first = 'part-00001-of-00002.GGUF'
        parts = [first, 'part-00002-of-00002.GGUF']
        self.assertEqual(models_menu.shard_group(first, parts), parts)
        for name in (first, 'part-00001-of-00000.gguf'):
            with self.assertRaises(ValueError):
                models_menu.shard_group(name, [name])

    def test_airllm_menu_does_not_start_downloader(self):
        import airllm_menu
        with patch('builtins.input', side_effect=['3', '']), \
             patch('urllib.request.urlopen', side_effect=AssertionError('network')), \
             patch('subprocess.Popen', side_effect=AssertionError('process')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            airllm_menu.main()
        self.assertIn('Offline mode', output.getvalue())

    def test_offline_menu(self):
        with patch('builtins.input', side_effect=['5', '0']), \
             patch('urllib.request.urlopen', side_effect=AssertionError('network')), \
             patch('subprocess.Popen', side_effect=AssertionError('process')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(menu.main(), 0)
        self.assertIn('Offline mode', output.getvalue())
        self.assertFalse(hasattr(models_menu, 'pull'))

    def test_malformed_settings_and_truncated_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = root / 'config.json'
            for value in ([], {}, {'model': None}, {'model': 'a', 'server': None}):
                config.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    load_settings(root)
            config.write_text('{"model":"old.gguf","server":"server"}')
            original = config.read_bytes()
            model = root / 'broken.gguf'
            model.write_bytes(b'GGUF')
            with patch.object(models_menu, 'ROOT', root), self.assertRaises(ValueError):
                models_menu.set_model(model)
            self.assertEqual(original, config.read_bytes())

    def test_invalid_progress_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / 'state.json'
            for value in ([], {'version': 2, 'tasks': {'test': None}}):
                state.write_text(json.dumps(value))
                original = state.read_bytes()
                with self.assertRaises(ValueError):
                    task_loop.run_queue([], state, {}, None)
                self.assertEqual(state.read_bytes(), original)
