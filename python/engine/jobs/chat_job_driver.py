"""
Chat-turn driver: runs one ``ChatJob`` per turn — the composition-root
body between the host's scaffolding and the kernel job. Convention:
every job type in this package is a ``<name>_job.py`` (the kernel Job
declaration) + ``<name>_job_driver.py`` (its run driver).
"""
from __future__ import annotations

from kernel.execution_env import ExecutionEnv

from engine.jobs.chat_job import ChatJob


def run_chat_turn(ctx, mode, execution_env: ExecutionEnv, cancel_token=None):
    """Run one chat turn on the kernel; returns the ``TurnResult``. ``ctx``
    is a ``chatbot_turn.TurnContext`` (its ``tracked_complete`` is replaced
    with the kernel-backed one, and its ``embed_texts`` with the job's
    query-embed step). The env comes from the caller — the host (the
    chat runner) builds it job-agnostically via ``build_env``.

    ``cancel_token`` (a hosted ``engine.job_cancel.CancelToken``, None for
    eval/ad-hoc callers) is bound to the turn-job's kernel
    ``CancellationManager`` for the duration of the run — the SAME
    pattern ``run_pipeline_job`` uses — so an in-process chat Stop aborts
    the live generation (TEE stream close / mlx owner poll) and this
    raises ``RunCancelled`` instead of returning a result.
    """
    from engine.job_cancel import RunCancelled, bound_to

    job = ChatJob(ctx, mode)
    job.bind_query_embed(execution_env)
    with bound_to(cancel_token, job.cancellation_manager):
        result = job.run(job.initial_input(), execution_env)
    if cancel_token is not None and cancel_token.cancelled:
        raise RunCancelled()
    return result.data["result"]
