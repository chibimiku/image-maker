#!/usr/bin/env python3
"""Copy files to QNAP over SFTP, then remove SHA-256-verified originals."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import uuid


CHUNK_SIZE = 1024 * 1024


class MoveError(Exception):
    pass


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def local_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def require_local_directory(path):
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if local_link(info) or not stat.S_ISDIR(info.st_mode):
            raise MoveError(f"Local path component is not a plain directory: {part}")


def local_signature(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def snapshot(source):
    files = []
    skipped = 0
    pending = [source]
    while pending:
        directory = pending.pop()
        require_local_directory(directory)
        with os.scandir(directory) as scan:
            entries = sorted(scan, key=lambda entry: entry.name)
        for entry in entries:
            path = Path(entry.path)
            # On Windows, DirEntry.stat can omit the inode and device numbers.
            info = path.lstat()
            if local_link(info):
                emit("skipped", file=path.relative_to(source).as_posix(), reason="link or reparse point")
                skipped += 1
            elif stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                files.append((path, local_signature(info), info.st_size))
            else:
                emit("skipped", file=path.relative_to(source).as_posix(), reason="not a regular file")
                skipped += 1
    files.sort(key=lambda entry: entry[0].relative_to(source).as_posix())
    return files, skipped


def plan_fingerprint(args, source, root, host_key, files):
    digest = hashlib.sha256()
    connection = (str(source), args.host, args.port, args.user, str(args.dest), str(root), host_key)
    digest.update(json.dumps(connection).encode("ascii"))
    for path, signature, _ in files:
        digest.update(json.dumps((path.relative_to(source).as_posix(), signature)).encode("ascii"))
    return digest.hexdigest()


def require_source(path, expected):
    require_local_directory(path.parent)
    info = path.lstat()
    if local_link(info) or local_signature(info) != expected:
        raise MoveError(f"Local source changed: {path}")


def hash_stream(stream, size, output=None):
    digest = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = stream.read(min(CHUNK_SIZE, remaining))
        if not chunk:
            raise MoveError("File ended before its expected size")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
        remaining -= len(chunk)
    if stream.read(1):
        raise MoveError("File grew beyond its expected size")
    return digest.hexdigest()


def local_hash(path, expected, size, output=None):
    require_source(path, expected)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if local_signature(os.fstat(stream.fileno())) != expected:
            raise MoveError(f"Local source changed before reading: {path}")
        digest = hash_stream(stream, size, output)
        if local_signature(os.fstat(stream.fileno())) != expected:
            raise MoveError(f"Local source changed while reading: {path}")
    require_source(path, expected)
    return digest


def remote_stat(sftp, path):
    try:
        return sftp.lstat(str(path))
    except FileNotFoundError:
        return None


def require_remote_directory(info, path):
    if info is None or info.st_mode is None or not stat.S_ISDIR(info.st_mode):
        raise MoveError(f"NAS path is not a plain directory: {path}")


def remote_parent(sftp, root, parts, *, create=False):
    for path in (*reversed(root.parents), root):
        require_remote_directory(remote_stat(sftp, path), path)
    path = root
    for name in parts:
        path = path / name
        info = remote_stat(sftp, path)
        if info is None:
            if not create:
                return False
            sftp.mkdir(str(path))
            info = remote_stat(sftp, path)
        require_remote_directory(info, path)
    return True


def remote_file_signature(info, path, size):
    if (info is None or info.st_mode is None or not stat.S_ISREG(info.st_mode)
            or info.st_size != size or info.st_mtime is None):
        raise MoveError(f"NAS file is missing, is not regular, or has a different size: {path}")
    return info.st_mode, info.st_size, info.st_mtime


def remote_hash(sftp, path, size):
    expected = remote_file_signature(remote_stat(sftp, path), path, size)
    with sftp.open(str(path), "rb") as stream:
        if remote_file_signature(stream.stat(), path, size) != expected:
            raise MoveError(f"NAS file changed before reading: {path}")
        digest = hash_stream(stream, size)
        if remote_file_signature(stream.stat(), path, size) != expected:
            raise MoveError(f"NAS file changed while reading: {path}")
    if remote_file_signature(remote_stat(sftp, path), path, size) != expected:
        raise MoveError(f"NAS file changed while reading: {path}")
    return digest, expected


def stage_or_verify(sftp, path, expected, size, target):
    if remote_stat(sftp, target) is not None:
        digest = local_hash(path, expected, size)
        nas_digest, _ = remote_hash(sftp, target, size)
        if nas_digest != digest:
            raise MoveError(f"NAS already has different content: {target}")
        return digest, "existing"

    staging = target.parent / f".qnap-move-{uuid.uuid4().hex}.part"
    # The file is exclusively created. Only this invocation may clean it up.
    output = sftp.open(str(staging), "wx")
    try:
        with output:
            emit("staging", remote=str(staging))
            output.set_pipelined(True)
            digest = local_hash(path, expected, size, output)
        nas_digest, _ = remote_hash(sftp, staging, size)
        if nas_digest != digest:
            raise MoveError(f"SHA-256 mismatch after upload: {target}")
        # Standard SFTP rename fails if the target already exists.
        sftp.rename(str(staging), str(target))
    except (Exception, KeyboardInterrupt):
        try:
            sftp.remove(str(staging))
        except FileNotFoundError:
            pass
        except Exception as cleanup_error:
            emit("staging_cleanup_failed", remote=str(staging), detail=str(cleanup_error))
        raise
    return digest, "uploaded"


def run(sftp, source, root, files, mode, counts):
    verified = []
    for path, expected, size in files:
        relative = path.relative_to(source)
        target = root.joinpath(*relative.parts)
        if mode == "dry-run":
            parent_exists = remote_parent(sftp, root, relative.parts[:-1])
            info = remote_stat(sftp, target) if parent_exists else None
            if info is not None:
                remote_file_signature(info, target, size)
            emit("planned", file=relative.as_posix(), remote=str(target), bytes=size,
                 destination="verify existing file" if info is not None else "new file")
            continue
        try:
            remote_parent(sftp, root, relative.parts[:-1], create=True)
            digest, origin = stage_or_verify(sftp, path, expected, size, target)
        except (MoveError, OSError, EOFError) as error:
            raise MoveError(f"Copy or verify failed for {relative.as_posix()}: {error}") from error
        verified.append((path, expected, size, relative, target, digest))
        counts["verified"] += 1
        emit("verified", file=relative.as_posix(), remote=str(target), bytes=size,
             sha256=digest, destination=origin)

    if mode != "apply":
        return
    emit("delete_phase", files=len(verified))
    for path, expected, size, relative, target, digest in verified:
        try:
            if not remote_parent(sftp, root, relative.parts[:-1]):
                raise MoveError(f"NAS destination directory disappeared: {target.parent}")
            nas_digest, nas_info = remote_hash(sftp, target, size)
            if nas_digest != digest or local_hash(path, expected, size) != digest:
                raise MoveError("SHA-256 changed after verification")
            if remote_file_signature(remote_stat(sftp, target), target, size) != nas_info:
                raise MoveError(f"NAS file changed after verification: {target}")
            require_source(path, expected)
            path.unlink()
        except (MoveError, OSError, EOFError) as error:
            raise MoveError(f"Deletion stopped at {relative.as_posix()}: {error}") from error
        counts["deleted"] += 1
        emit("deleted", file=relative.as_posix(), remote=str(target), sha256=digest)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="local directory whose contents will be moved")
    parser.add_argument("--host", required=True, help="NAS hostname or IP, as listed in known_hosts")
    parser.add_argument("--user", required=True, help="NAS SSH account")
    parser.add_argument("--port", type=int, default=22, help="SSH port (default: 22)")
    parser.add_argument("--dest", required=True, help="existing absolute NAS directory")
    parser.add_argument("--known-hosts", type=Path, default=Path("~/.ssh/known_hosts"),
                        help="trusted OpenSSH known_hosts file")
    parser.add_argument("--key-file", type=Path, help="SSH private key; otherwise use agent/default keys")
    parser.add_argument("--expect-plan", metavar="SHA256",
                        help="stop before changing files if the dry-run plan fingerprint no longer matches")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="mode", action="store_const", const="dry-run",
                      help="list the plan without modifying files (default)")
    mode.add_argument("--copy-only", dest="mode", action="store_const", const="copy-only",
                      help="copy and verify, retaining all local files")
    mode.add_argument("--apply", dest="mode", action="store_const", const="apply",
                      help="copy and verify the batch, then recheck and delete originals one by one")
    parser.set_defaults(mode="dry-run")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.expect_plan is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", args.expect_plan):
        parser.error("--expect-plan must be a 64-character SHA-256 hex digest")
    target = PurePosixPath(args.dest)
    if target.anchor != "/" or len(target.parts) == 1 or ".." in target.parts:
        parser.error("--dest must be an absolute NAS directory below /, with no '..' components")
    args.dest = target
    return args


def local_source(argument):
    source = Path(os.path.abspath(Path(argument).expanduser()))
    if source == source.parent:
        raise MoveError("Select a local directory below the filesystem root")
    if os.name == "nt":
        import ctypes

        drive_type = ctypes.windll.kernel32.GetDriveTypeW(source.anchor)
        if source.anchor.startswith("\\\\") or drive_type not in (2, 3, 6):
            raise MoveError("Select a local drive. UNC and mapped network drives are not supported")
    require_local_directory(source)
    return source


def main():
    args = arguments()
    try:
        import paramiko
    except ImportError:
        emit("error", detail="Install the dependencies listed in scripts/requirements.txt")
        return 2

    counts = dict(planned=0, skipped=0, verified=0, deleted=0)
    exit_code = 0
    try:
        source = local_source(args.source)
        known_hosts = args.known_hosts.expanduser().resolve(strict=True)
        key = args.key_file.expanduser().resolve(strict=True) if args.key_file else None
        if args.mode == "apply" and any(
            item.is_relative_to(source) for item in (known_hosts, key, Path(__file__).resolve()) if item
        ):
            raise MoveError("Keep the SSH key, known_hosts, and this script outside the source directory")
        files, counts["skipped"] = snapshot(source)
        counts["planned"] = len(files)

        with paramiko.SSHClient() as client:
            client.load_host_keys(str(known_hosts))
            client.set_missing_host_key_policy(paramiko.RejectPolicy())
            client.connect(args.host, port=args.port, username=args.user,
                           key_filename=str(key) if key else None, allow_agent=key is None,
                           look_for_keys=key is None, timeout=20, banner_timeout=20,
                           auth_timeout=20, channel_timeout=60)
            transport = client.get_transport()
            transport.set_keepalive(20)
            host_key = hashlib.sha256(transport.get_remote_server_key().asbytes()).hexdigest()
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(60)
                root = PurePosixPath(sftp.normalize(str(args.dest)))
                if root.anchor != "/" or len(root.parts) == 1 or ".." in root.parts:
                    raise MoveError("NAS destination must resolve to an absolute directory below /")
                remote_parent(sftp, root, ())
                plan = plan_fingerprint(args, source, root, host_key, files)
                if args.expect_plan is not None and plan != args.expect_plan.lower():
                    raise MoveError("Plan changed since dry-run. Preview again before moving or copying")
                emit("start", mode=args.mode, source=str(source), host=args.host, port=args.port,
                     user=args.user, requested_dest=str(args.dest), dest=str(root), files=len(files),
                     bytes=sum(size for _, _, size in files), plan_sha256=plan)
                run(sftp, source, root, files, args.mode, counts)
    except KeyboardInterrupt:
        emit("error", detail="Interrupted")
        exit_code = 130
    except (MoveError, OSError, EOFError, ValueError, paramiko.SSHException) as error:
        emit("error", detail=str(error))
        exit_code = 1
    emit("summary", mode=args.mode, status="stopped" if exit_code else "ok", **counts)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
