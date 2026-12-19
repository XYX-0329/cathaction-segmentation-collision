"""Refresh the local source-only archive; no traces, sample images, raw data or model weights."""
from zipfile import ZipFile,ZIP_DEFLATED
from pathlib import Path
import hashlib,json
R=Path(__file__).resolve().parent;P=R.parent;T=P/'task2'
def package():
    paths=[P/'.vscode/tasks.json',P/'.vscode/settings.json',P/'protocol.json',T/'config.json']
    for folder in [P,R,T]:
        paths.extend(folder.glob('*.py'))
        paths.append(folder/'README.md')
        if (folder/'requirements.txt').exists():paths.append(folder/'requirements.txt')
    dest=R/'CATHACTION_实验与制图代码.zip'
    tmp=dest.with_suffix('.tmp')
    hashes={}
    with ZipFile(tmp,'w',ZIP_DEFLATED) as z:
        for file in sorted(set(paths)):
            data=file.read_bytes();name='CATHACTION/'+file.relative_to(P).as_posix()
            z.writestr(name,data);hashes[name]=hashlib.sha256(data).hexdigest()
        z.writestr('SHA256.json',json.dumps(hashes,indent=2))
    with ZipFile(tmp) as z:
        assert not z.testzip()
        for key,h in hashes.items():assert hashlib.sha256(z.read(key)).hexdigest()==h
    tmp.replace(dest)
    print(dest,len(hashes),'verified files')
if __name__=='__main__':package()
