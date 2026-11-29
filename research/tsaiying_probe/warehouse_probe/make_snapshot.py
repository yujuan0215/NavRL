"""Freeze training scripts and config without touching shared experiments."""
import hashlib
import json
import shutil
from pathlib import Path

root=Path(__file__).resolve().parent
src=Path('/workspace/NavRL/isaac-training')
dst=root/'snapshot'
if dst.exists():raise SystemExit('Refusing to overwrite snapshot')
(dst/'scripts').mkdir(parents=True)
for p in (src/'training/scripts').glob('*.py'):shutil.copy2(p,dst/'scripts'/p.name)
shutil.copytree(src/'training/cfg',dst/'cfg')
(dst/'third_party').symlink_to(src/'third_party',target_is_directory=True)
shutil.copy2('/workspace/NavRL/quick-demos/ckpts/navrl_checkpoint.pt',root/'pretrained.pt')
manifest={str(p.relative_to(dst)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in dst.rglob('*') if p.is_file() and not p.is_symlink()}
(root/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Frozen source scripts, configuration and pretrained checkpoint')
