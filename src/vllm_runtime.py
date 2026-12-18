"""Process ownership fix for vLLM 0.27 shared-memory cleanup on Python 3.12."""
import os


def install_shared_memory_cleanup():
    """Only the process that creates a ring buffer may unlink its segment.

    Forked workers inherit is_creator=True from the parent. Without the PID
    check they can unlink the parent's segment before its own cleanup runs.
    """
    from vllm.distributed.device_communicators.shm_broadcast import ShmRingBuffer

    if getattr(ShmRingBuffer, '_project_owner_cleanup', False):
        return
    original_init = ShmRingBuffer.__init__

    def initialise(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._project_creator_pid = os.getpid() if self.is_creator else None
        self._project_cleanup_done = False

    def cleanup(self):
        if getattr(self, '_project_cleanup_done', False):
            return
        segment = getattr(self, 'shared_memory', None)
        if segment is None:
            return
        self._project_cleanup_done = True
        segment.close()
        if self.is_creator and getattr(self, '_project_creator_pid', None) == os.getpid():
            try:
                segment.unlink()
            except FileNotFoundError:
                # Another teardown path may already have removed this segment.
                pass

    ShmRingBuffer.__init__ = initialise
    ShmRingBuffer.__del__ = cleanup
    ShmRingBuffer._project_owner_cleanup = True
