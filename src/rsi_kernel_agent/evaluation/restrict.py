"""Restrict new filesystem reads, writes and execution in a preloaded Linux worker."""
import ctypes
import errno
import os
import platform
import sys


def confine(probe):
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "aarch64"}:
        return "unavailable"
    libc=ctypes.CDLL(None, use_errno=True)
    # Linux UAPI landlock_create_ruleset and landlock_restrict_self.
    abi=libc.syscall(444,None,0,1)
    if abi < 3:
        return "unavailable"
    rights=ctypes.c_uint64((1<<15)-1)
    fd=libc.syscall(444,ctypes.byref(rights),ctypes.sizeof(rights),0)
    if fd < 0:
        raise OSError(ctypes.get_errno(),"landlock_create_ruleset")
    try:
        if libc.prctl(38,1,0,0,0) or libc.syscall(446,fd,0):
            raise OSError(ctypes.get_errno(),"landlock_restrict_self")
    finally:
        os.close(fd)
    try:
        with open(probe,"rb"):
            raise PermissionError("isolation probe was readable")
    except PermissionError as exc:
        if exc.errno not in (errno.EPERM,errno.EACCES):
            raise
    return "denied"
