"""
Real job types (#618) — with a STRICT file convention: every job type
in this package is a PAIR —

  ``<name>_job.py``          the kernel ``Job`` declaration: a
                             ``ComposedJob`` subclass (phase
                             composition + ``JobName``) and its
                             ``JOB_TYPE`` string. Small by design.
  ``<name>_job_driver.py``   its run driver: the composition-root body
                             between the runner's scaffolding and the
                             kernel job — compose inputs + the
                             per-stage root-persistence hooks (which
                             live beside their stages in
                             ``engine.phases``) into one initial, the
                             ONE ``Job.run(initial, env)`` call, and
                             post-run persistence.

Jobs compose phases from ``engine.phases`` (one phase per file there);
phase logic lives ONLY in phases — hook builders are pure root
persistence. Stages are not jobs: a run of one stage's phases is the
real job restricted to that slice (``<JobClass>(initial, only=...)``),
never a stage-as-job wrapper. Jobs NEVER build envs — THE env is
created by the runner/sidecar (``engine.env.build_env``, job-agnostic)
and received here. All of this is enforced by
``engine/tests/test_layering.py`` + the pins in
``engine/jobs/tests/test_run_phases_contract.py``.

- ``pipeline_job`` / ``pipeline_job_driver`` — the full run as ONE
  ``Job.run`` (``run_pipeline_job``). The driver only COMPOSES: the
  per-stage hook builders + resume loaders stay beside their stages in
  ``engine.phases.<stage>``.
- ``ingestion_fast_job`` / ``ingestion_fast_job_driver`` — per-file
  fast ingestion: vision + chunk/embed, chat-usable in seconds.
- ``ingestion_full_job`` / ``ingestion_full_job_driver`` — all
  pipeline steps per file batch (shares the pipeline driver body),
  re-embedding at the end to replace the fast rows in the set dbs.
- ``consolidation_job`` / ``consolidation_job_driver`` — per-set
  synthesis over the merged facts + the set-retagged embed and set-db
  refresh; the driver also owns the trigger (``should_consolidate``).
- ``chat_job`` / ``chat_job_driver`` — one kernel job per chat turn,
  composing ``ChatPhase``; the turn's query embed is this job's own
  EMBEDDINGS step (there is no separate embed job).
"""
