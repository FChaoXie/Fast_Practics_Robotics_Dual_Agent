"""Run as python -I -S in a fresh process. Apply restrictions BEFORE importing wheels."""
from contextlib import redirect_stdout
import ctypes
import importlib
import json
import os
import resource
import sys
from pathlib import Path


def restrict(package_dir):
    # Linux Landlock ABI 1, x86_64/aarch64. Deny all filesystem mutations and
    # execution. Permit reading only the interpreter, libraries and staged wheels.
    if sys.platform != "linux" or os.uname().machine not in ("x86_64", "aarch64"):
        raise RuntimeError("Package workers require Linux Landlock and libseccomp")
    libc = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL("libseccomp.so.2")
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024**2, 1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def check(value):
        if value < 0:
            raise OSError(ctypes.get_errno(), "Cannot isolate wheel interpreter")
        return value

    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    abi = check(libc.syscall(444, 0, 0, 1))
    mask = ctypes.c_uint64((1 << (13 + int(abi >= 2) + int(abi >= 3))) - 1)
    ruleset = check(libc.syscall(444, ctypes.byref(mask), ctypes.sizeof(mask), 0))

    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("path_fd", ctypes.c_int32)]

    for directory in {Path(package_dir), Path(os.__file__).parent, Path(sys.base_prefix) / "lib",
                      Path("/usr/lib"), Path("/lib"), Path("/lib64")}:
        if directory.is_dir():
            fd = os.open(directory, os.O_PATH | os.O_CLOEXEC)
            check(libc.syscall(445, ruleset, 1, ctypes.byref(Rule(12, fd)), 0))
            os.close(fd)
    check(libc.syscall(446, ruleset, 0))
    os.close(ruleset)
    # Allow only single-process computation and read-only imports. No sockets,
    # subprocesses, ptrace, signals to other processes or device operations.
    sec.seccomp_init.restype = ctypes.c_void_p
    policy = ctypes.c_void_p(sec.seccomp_init(0x00050001))  # EPERM
    if not policy:
        raise RuntimeError("seccomp initialization failed")
    for name in """read write readv writev close fstat stat lstat newfstatat statx lseek pread64
                   getdents64 readlink readlinkat access faccessat faccessat2 getcwd
                   mmap munmap mprotect mremap brk madvise futex rt_sigaction rt_sigprocmask
                   rt_sigreturn sigaltstack arch_prctl clock_gettime clock_getres gettimeofday
                   getpid gettid getuid geteuid getgid getegid getrandom sched_getaffinity
                   uname getrusage sysinfo times fcntl dup dup2 dup3 exit exit_group""".split():
        number = sec.seccomp_syscall_resolve_name(name.encode())
        if number >= 0:
            check(sec.seccomp_rule_add(policy, 0x7fff0000, number, 0))
    # Landlock ABI <3 does not control O_TRUNC. Only permit read-only openat.
    class Comparison(ctypes.Structure):
        _fields_ = [("argument", ctypes.c_uint), ("op", ctypes.c_int),
                    ("mask", ctypes.c_uint64), ("value", ctypes.c_uint64)]
    flags = os.O_ACCMODE | os.O_TRUNC | os.O_CREAT | os.O_APPEND
    readonly = Comparison(2, 7, flags, 0)  # SCMP_CMP_MASKED_EQ
    check(sec.seccomp_rule_add_array(policy, 0x7fff0000, sec.seccomp_syscall_resolve_name(b"openat"),
                                     1, ctypes.byref(readonly)))
    check(sec.seccomp_load(policy))


def main():
    request = json.load(sys.stdin)
    directory = os.path.realpath(sys.argv[1])
    restrict(directory)
    sys.path.append(directory)
    mod, attr = request["entrypoint"].split(":")
    with redirect_stdout(sys.stderr):
        module = importlib.import_module(mod)
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise ValueError("Entry point must belong to a staged package")
        result = getattr(module, attr)(*request["args"], **request["kwargs"])

    def convert(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError("Package output must be JSON compatible")

    print(json.dumps(result, default=convert, allow_nan=False))


if __name__ == "__main__":
    main()
