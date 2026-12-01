"""r2/: R2's code (plan v2). Package TS3 forks the E7 code R2 needs, each copy under a provenance header
that names its e7 source file, that file's sha256 and the copied name:
    families.py     the task families of e7/make_tasks.py
    plans.py        prompts, tool-call markup and the scripted solver of e7/run_e7.py
    drive.py        the episode machinery of e7/run_e7.py, the example driver of e7/sft_data.py, the TS3 dry build
    loss_labels.py  the loss mask of e7/sft_data.py
    r2_inputs.py    which design/primitives files r2 reads, and the no-E7 guard (gate G28)
    loss_labels_r3a.py  R3a's loss mask and C13 count with the pinned system text as a parameter (R2i-a; a fork of
                    loss_labels.py, not of e7)
    sft_r3a.py      R3a's SFT writer for the 250 arm: train_line, keep_problems, build (R2i-a)
No r2 module imports or path-loads anything under design/primitives/e7/ or E7's frozen inputs (plan v2 section 6);
r2/tests/test_no_e7.py checks it at run time and r2/tests/test_fork_equiv.py checks the copies against E7.

r2/ is a package loaded by path (python -I keeps design/primitives off sys.path), e.g.
    spec = importlib.util.spec_from_file_location('r2', R2 + '/__init__.py', submodule_search_locations=[R2])
    sys.modules['r2'] = mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    drive = importlib.import_module('r2.drive')
This file imports nothing; each entry module activates r2_inputs and runs its guard when it is imported.
"""
ENTRY_POINTS = ('r2.r2_inputs', 'r2.families', 'r2.plans', 'r2.loss_labels', 'r2.drive', 'r2.loss_labels_r3a',
                'r2.sft_r3a')
