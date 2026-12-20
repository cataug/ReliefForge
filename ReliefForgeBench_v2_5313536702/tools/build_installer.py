"""Build a deterministic, self-contained shell installer from this source tree."""
import base64
import hashlib
import io
import sys
import textwrap
import zipfile
from pathlib import Path


def main():
    source=Path(__file__).resolve().parent.parent
    output=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else source.parent/"ReliefForgeBench_install.sh"
    buffer=io.BytesIO()
    included=[]
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix==".pyc":continue
            name=path.relative_to(source).as_posix()
            info=zipfile.ZipInfo(name,date_time=(2026,11,7,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=(0o100755 if path.suffix==".sh" else 0o100644)<<16
            archive.writestr(info,path.read_bytes())
            included.append(name)
    payload=buffer.getvalue()
    checksum=hashlib.sha256(payload).hexdigest()
    header='''#!/usr/bin/env bash
set -euo pipefail
rf_installer="${BASH_SOURCE[0]}"
rf_root="${1:-/home/tahiti/ReliefForge}"
rf_code_dir="$rf_root/ReliefForgeBench_v2_HASHSHORT"
python3 - "$rf_installer" "$rf_code_dir" <<'RF_UNPACK_PY'
import base64,hashlib,io,sys,zipfile
from pathlib import Path,PurePosixPath
installer,destination=map(Path,sys.argv[1:])
marker="\\n: <<'RF_ARCHIVE_PAYLOAD'\\n"
encoded=installer.read_text().rsplit(marker,1)[1].split("\\nRF_ARCHIVE_PAYLOAD",1)[0]
payload=base64.b64decode(encoded,validate=False)
if hashlib.sha256(payload).hexdigest()!="CHECKSUM":
    raise RuntimeError("Installer payload checksum mismatch")
destination.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for info in archive.infolist():
        rel=PurePosixPath(info.filename)
        if rel.is_absolute() or ".." in rel.parts:raise RuntimeError("Unsafe archive path")
        path=destination.joinpath(*rel.parts)
        data=archive.read(info)
        if path.exists():
            if path.read_bytes()!=data:
                raise RuntimeError(f"Existing source was modified; preserved: {path}")
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        if path.suffix==".sh":path.chmod(0o755)
print("Source extracted:",destination,flush=True)
RF_UNPACK_PY
bash "$rf_code_dir/setup.sh" "$rf_root"

: <<'RF_ARCHIVE_PAYLOAD'
'''
    header=header.replace("HASHSHORT",checksum[:10]).replace("CHECKSUM",checksum)
    encoded="\n".join(textwrap.wrap(base64.b64encode(payload).decode(),100))
    output.write_text(header+encoded+"\nRF_ARCHIVE_PAYLOAD\n")
    output.chmod(0o755)
    print(f"Built {output}: {len(included)} source files, {output.stat().st_size} bytes; SHA256 payload {checksum}")


if __name__=="__main__":main()
