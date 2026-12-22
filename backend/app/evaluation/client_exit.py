"""Observe the local Windows desktop client without changing Flutter's protocol."""
import asyncio
import logging
import os
import subprocess

log = logging.getLogger("uvicorn.error")


def _open_process(port):
    import ctypes
    from ctypes import wintypes
    # Match the client endpoint, not the listening uvicorn process.
    output = subprocess.check_output([os.path.join(os.environ["SystemRoot"], "System32", "netstat.exe"),
                                      "-ano", "-p", "tcp"],
                                     creationflags=subprocess.CREATE_NO_WINDOW, timeout=4)
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD,wintypes.BOOL,wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE,wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    from ..config import SETTINGS
    for line in output.decode("ascii","ignore").splitlines():
        parts = line.split()
        if (len(parts)==5 and parts[1]==f"127.0.0.1:{port}" and
                parts[2]==f"127.0.0.1:{SETTINGS.port}" and parts[4].isdigit()):
            pid = int(parts[4])
            if pid and pid != os.getpid():
                handle = kernel.OpenProcess(0x00100000,False,pid)  # SYNCHRONIZE only
                if handle:
                    return kernel,handle,pid
    return None


class ClientExit:
    def __init__(self):
        self.task = None

    @property
    def active(self):
        return self.task is not None and not self.task.done()

    async def attach(self, client, on_exit):
        if self.active or os.name!="nt" or not client or client.host!="127.0.0.1":
            return
        try:
            result = await asyncio.to_thread(_open_process,client.port)
        except (OSError,subprocess.SubprocessError):
            result = None
        if result is None:
            log.warning("No local client handle. Will export on last stream disconnect or server shutdown.")
            return
        kernel, handle, pid = result
        log.info("Full Debug linked to desktop process %d",pid)
        async def watch():
            try:
                while kernel.WaitForSingleObject(handle,0)==258:
                    await asyncio.sleep(.35)
                await on_exit()
            finally:
                kernel.CloseHandle(handle)
        self.task = asyncio.create_task(watch())

    async def close(self):
        if self.active:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        self.task = None
