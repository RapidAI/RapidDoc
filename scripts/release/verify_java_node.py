"""Read-only checks against public registries after Java and Node publication."""

import base64
import hashlib
import json
import urllib.request

from common import ort_package_version, version
from npm_packages import PLATFORMS


def check_npm(name, release):
    url = "https://registry.npmjs.org/" + name.replace("/", "%2f")
    with urllib.request.urlopen(url, timeout=45) as response:
        metadata = json.load(response)
    latest = metadata["dist-tags"]["latest"]
    if latest != release:
        raise ValueError(f"{name}: expected latest {release}, found {latest}")
    package = metadata["versions"][release]
    dist = package["dist"]
    if not dist["tarball"].startswith("https://registry.npmjs.org/"):
        raise ValueError("Unexpected npm tarball URL")
    with urllib.request.urlopen(dist["tarball"], timeout=120) as response:
        digest = hashlib.file_digest(response, "sha512").digest()
    if "sha512-" + base64.b64encode(digest).decode() != dist["integrity"]:
        raise ValueError("Integrity mismatch: " + name)
    print("Verified npm:", name, release, flush=True)
    return package


def check_node():
    release = version()
    deps = check_npm("rapid-doc", release)["optionalDependencies"]
    for name, _ in PLATFORMS.values():
        if deps.get(name) != release and deps.get(name.split("/")[-1]) != f"npm:{name}@{release}":
            raise ValueError("Missing or incorrect platform dependency: " + name)
        check_npm(name, release)


def check_java():
    root = "https://repo.maven.apache.org/maven2/io/github/rapidai"
    for name, release in [("rapid-doc", version()), ("rapid-doc-native", version()),
                          ("rapid-doc-ort", ort_package_version())]:
        prefix = f"{root}/{name}/{release}/{name}-{release}"
        jars = [".jar"] if name == "rapid-doc" else [f"-{p}.jar" for p in PLATFORMS]
        for suffix in [".pom", *jars]:
            with urllib.request.urlopen(prefix + suffix + ".sha1", timeout=45) as response:
                expected = response.read().decode().strip().split()[0]
            with urllib.request.urlopen(prefix + suffix, timeout=120) as response:
                if hashlib.file_digest(response, "sha1").hexdigest() != expected:
                    raise ValueError("Checksum mismatch: " + prefix + suffix)
            print("Verified Maven:", name + "-" + release + suffix, flush=True)


if __name__ == "__main__":
    check_node()
    check_java()
