"""Actual shell handoff, isolated fake executables: no network, packages or models."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class LauncherEnvironmentTests(unittest.TestCase):
    def test_runtime_host_and_model_store_reach_desktop_process(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'scripts').mkdir();(root/'.venv/bin').mkdir(parents=True);(root/'vendor/ollama').mkdir(parents=True);(root/'bin').mkdir()
            shutil.copyfile(Path(__file__).resolve().parents[1]/'scripts/run_shelf.sh',root/'scripts/run_shelf.sh')
            (root/'Run-Shelf.sh').write_text('')
            (root/'.venv/bin/activate').write_text('')
            scripts={
                root/'.venv/bin/python': '#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\nprintf "%s\\n" "${SHELF_OLLAMA_HOST-unset}" "${OLLAMA_HOST-unset}" "${OLLAMA_MODELS-unset}" > "$SHELF_TEST_CAPTURE"\n',
                root/'vendor/ollama/ollama':'#!/bin/sh\necho "ollama version is 0.40.21"\n',
                root/'bin/curl':'#!/bin/sh\ncase "$*" in *11434*) echo \'{"version":"0.22.0"}\';; *) echo \'{"version":"0.40.21"}\';; esac\n'}
            for path,text in scripts.items():path.write_text(text);path.chmod(0o700)
            env=os.environ.copy()
            for key in ['SHELF_OLLAMA_HOST','OLLAMA_HOST','OLLAMA_MODELS']:env.pop(key,None)
            env['PATH']=str(root/'bin')+os.pathsep+env['PATH'];env['SHELF_TEST_CAPTURE']=str(root/'captured')
            result=subprocess.run(['bash',str(root/'scripts/run_shelf.sh')],env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((root/'captured').read_text().splitlines(),['127.0.0.1:11435','127.0.0.1:11435',str(root/'data/ollama-models')])
            env.update(SHELF_OLLAMA_HOST='127.0.0.1:11437',OLLAMA_MODELS=str(root/'chosen-models'))
            result=subprocess.run(['bash',str(root/'scripts/run_shelf.sh')],env=env,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual((root/'captured').read_text().splitlines(),['127.0.0.1:11437','127.0.0.1:11437',str(root/'chosen-models')])


if __name__=='__main__':unittest.main()
