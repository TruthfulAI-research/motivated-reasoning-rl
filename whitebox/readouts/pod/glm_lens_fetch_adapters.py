"""On the pod: downloads the Tinker exports named in /root/adapters/urls.json to /root/adapters/<name>/, removes the
URL file, and converts each (glm_lens_convert.py) into /root/adapters/<name>/converted, the folder that the engine
loads a policy from.

    /root/venv-glm-lens/bin/python glm_lens_fetch_adapters.py

urls.json is {<name>: {"identity": {...}, "files": {"adapter_config.json": <signed URL>,
"adapter_model.safetensors": <signed URL>}}}, as readouts/glm_lens.py urls prints it; the host pipes it to the pod
over ssh (readouts/podrun.py pipe), so that it is in no file on the host and on no command line. No URL is printed
or logged here (a failed download is reported by the file's name and the kind of error), and the file is removed
whether it parses and the downloads work or not. An adapter is about 10 GB.

Which checkpoint a folder holds. The identity names the checkpoint the export was made from: the policy's name and
the Tinker paths of its sampler weights and of its saved training state. It is written to
/root/adapters/<name>/identity.json before the first byte is downloaded, and when both files are there, their sizes
and sha256 are added. The converter copies it into converted/manifest.json, where the engine reads it: a read names
the sampler path it expects, and every readout's record holds the identity. A folder is used again only for the
same checkpoint: a name that is given another checkpoint's export stops this script (it names both; remove the
folder on the pod, or use another policy name), and so does a folder with files and no identity. For the same
checkpoint, files that are there are not downloaded again, and a converted folder is kept when its manifest holds
this identity.

The download loop is the run folder's script of 2026-11-30; the identity, the report of a failed download and the
removal of a URL file that does not parse are new.
"""
import hashlib, json, os, shutil, sys, time

ROOT = "/root/adapters"
SAME = ("policy", "sampler_path", "state_path")  # what must be equal for a folder to be used again
FILES = ("adapter_config.json", "adapter_model.safetensors")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def claim(folder, identity):
    """Makes the export's folder this checkpoint's, or stops when it is another one's. Returns the identity the
    folder holds (with the files' sizes and hashes when an earlier run finished the downloads)."""
    missing = [k for k in SAME if not identity.get(k)]
    if missing:
        sys.exit(f"{os.path.basename(folder)}: the identity given has no {missing}")
    record = f"{folder}/identity.json"
    if os.path.exists(record):
        held = json.load(open(record))
        if any(held.get(k) != identity[k] for k in SAME):
            sys.exit(f"{folder} holds the export of {held.get('sampler_path')} (policy {held.get('policy')}), not of "
                     f"{identity['sampler_path']} (policy {identity['policy']}): remove the folder on the pod, or "
                     "give this checkpoint another policy name")
        return held
    if os.path.isdir(folder) and os.listdir(folder):
        sys.exit(f"{folder} has files and no identity.json, so it is not known which checkpoint it holds: remove it")
    os.makedirs(folder, exist_ok=True)
    json.dump(identity, open(record, "w"), indent=1)
    return dict(identity)


def download(url, dst, label):
    """One file from its signed URL. A failure is reported without the URL."""
    import requests
    t = time.time()
    try:
        with requests.get(url, stream=True, timeout=600) as r, open(dst + ".part", "wb") as f:
            if r.status_code != 200:
                print(f"{label}: HTTP {r.status_code}", flush=True); sys.exit(1)
            for chunk in r.iter_content(1 << 24): f.write(chunk)
    except requests.RequestException as e:  # its message can hold the signed URL: only its kind is printed
        print(f"{label}: the download failed ({type(e).__name__})", flush=True); sys.exit(1)
    os.replace(dst + ".part", dst)
    print(f"{label}: {os.path.getsize(dst)} bytes in {time.time() - t:.0f} s", flush=True)


def fetch(root=ROOT, download=download, convert=None):
    """Downloads and converts what <root>/urls.json names; returns the names. download(url, dst, label) and
    convert(src, out) can be given (the tests' stand-ins)."""
    if convert is None:
        from glm_lens_convert import convert
    url_file = f"{root}/urls.json"
    try:
        wanted = json.load(open(url_file))
        for name, entry in wanted.items():
            if sorted(entry.get("files", {})) != sorted(FILES):
                sys.exit(f"{name}: the export's files are {sorted(entry.get('files', {}))}, not {sorted(FILES)}")
            if entry.get("identity", {}).get("policy", name) != name:
                sys.exit(f"{name}: the identity given is of the policy {entry['identity']['policy']!r}")
        for name, entry in wanted.items():
            folder = f"{root}/{name}"
            held = claim(folder, dict(entry["identity"], policy=entry["identity"].get("policy", name)))
            for fn in FILES:
                if not os.path.exists(f"{folder}/{fn}"):
                    download(entry["files"][fn], f"{folder}/{fn}", f"{name}/{fn}")
            if "files" not in held:  # both files are there now: their sizes and hashes complete the identity
                held["files"] = {fn: {"bytes": os.path.getsize(f"{folder}/{fn}"),
                                      "sha256": file_sha256(f"{folder}/{fn}")} for fn in FILES}
                json.dump(held, open(f"{folder}/identity.json", "w"), indent=1)
    finally:
        if os.path.exists(url_file): os.remove(url_file)  # also when it did not parse
    for name in wanted:
        folder = f"{root}/{name}"
        held, manifest = json.load(open(f"{folder}/identity.json")), f"{folder}/converted/manifest.json"
        if os.path.exists(manifest) and json.load(open(manifest)).get("identity") == held:
            continue
        shutil.rmtree(f"{folder}/converted", ignore_errors=True)  # of an interrupted or an older conversion
        convert(folder, f"{folder}/converted")
        print(f"{name}: converted", flush=True)
    return list(wanted)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    fetch()
    print("ALL DONE", flush=True)
